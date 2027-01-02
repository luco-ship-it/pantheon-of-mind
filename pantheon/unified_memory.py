#!/usr/bin/env python3
r"""
AI CORNER — 3-Tier Unified Persistent Memory Engine (100% Stdlib / $0 / 0 VRAM)
Maintained for G.

Solves the num_ctx bloat tradeoff permanently:
  - Tier 1 (Core Summary, <=900 chars): Durable life/work summary (`## Core Summary`), always loaded.
  - Tier 2 (Recent Episodes, <=2100 chars): Latest 8 chronological sessions, always loaded.
  - Tier 3 (BM25 Recall, <=800 chars): <2ms pure-Python BM25 search over ALL older entries
    on disk (unlimited history: 100s or 10,000+ sessions!), injecting ONLY the top-3 matches
    relevant to the current user prompt.
  => Hard ceiling <=3,800 chars (~950 tokens, ~5.8% of num_ctx=16384) FOREVER!

CLI Utilities:
  python unified_memory.py log-work --model gemma4:26b --project Eval --minutes 60 --summary "Completed 50-Q deep checkup cleanly"
  python unified_memory.py recall --model gemma4:26b --query "Baudelaire flowers"
  python unified_memory.py --self-test
"""

from __future__ import annotations

import argparse
import math
import os
import re
import tempfile
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    import pantheon_config as _pcfg_tz  # type: ignore
    CET = _pcfg_tz.resolve_timezone()
except Exception:
    CET = ZoneInfo("Europe/Warsaw")
INJECT_MARKER = "[AI CORNER PERSISTENT MEMORY]"
DEFAULT_AI_CORNER = Path(__file__).resolve().parent.parent
_MEM_LOCK = threading.RLock()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    norm_text = text.replace("\r\n", "\n").replace("\r", "\n")
    try:
        tmp.write_text(norm_text, encoding="utf-8")
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                return
            except OSError as exc:
                retryable = isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32, 33, 1224)
                if (not retryable) or attempt >= 5:
                    raise
                time.sleep(0.03 * (attempt + 1))
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


KNOWN_MODEL_MAP: dict[str, str] = {
    "copper": "Copper",
    "pantheon-copper": "Copper",
    "gemma4-26b": "Copper",
    "gemma4-26b:24k": "Copper",
    "gemma4:12b": "Gemma4-12B",
    "gemma4:31b": "Gemma4-31B",
    "qwen3:32b": "Qwen3-32B",
    "deepseek-r1:32b": "DeepSeek-R1-32B",
    "hf.co/mradermacher/goedel-prover-v2-32b-i1-gguf:q4_k_m": "Goedel-Prover-V2-32B",
    "hf.co/mradermacher/goedel-prover-v2-8b-gguf:q8_0": "Goedel-Prover-V2-8B",
    "hf.co/mradermacher/kimina-prover-distill-8b-gguf:q8_0": "Kimina-Prover-8B",
    "qwen2.5vl:7b": "Qwen2.5-VL-7B",
    "0xroyce/plutus:latest": "Plutus",
    "0xroyce/plutus": "Plutus",
    "qwen3.5-122b-abliterated:q3_k_m": "Qwen3.5-122B-MoE",
    "gpt-oss-120b-abliterated:iq4_xs": "GPT-OSS-120B-MoE",
}

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "what", "about",
    "your", "you", "are", "was", "were", "can", "could", "would", "should", "just",
    "like", "into", "then", "than", "when", "where", "how", "why", "who", "did",
    "does", "not", "but", "all", "any", "our", "out", "hey", "hello", "please",
    "remember", "last", "time", "today", "yesterday", "some", "more", "very",
}

REMEMBER_RE = re.compile(r"(?:^|\s)[#/]remember[:\s]+(.+)", re.IGNORECASE)
MODEL_NOTE_RE = re.compile(r"\[MEMORY_NOTE:\s*(.+?)\]", re.IGNORECASE | re.DOTALL)
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,}")


def resolve_studio_name(model_tag: str) -> str:
    raw = (model_tag or "").strip()
    cleaned = raw.lower()
    if not cleaned:
        return "Unknown-Model"
    if cleaned in KNOWN_MODEL_MAP:
        return KNOWN_MODEL_MAP[cleaned]
    if len(cleaned) >= 3:
        for key in sorted(KNOWN_MODEL_MAP, key=len, reverse=True):
            if key in cleaned:
                return KNOWN_MODEL_MAP[key]
    base = raw.split("/")[-1].replace(":", "-").replace(".", "_")
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", base).strip("-") or "Unknown-Model"


def memory_file_for_model(ai_corner_root: Path, model_tag: str) -> tuple[str, Path]:
    studio = resolve_studio_name(model_tag)
    return studio, ai_corner_root / studio / "MEMORY.md"


def _tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall((text or "").lower()) if len(t) >= 2 and t not in STOPWORDS]


def parse_memory_sections(text: str) -> tuple[str, str, list[str]]:
    """Return (header, core_summary, chronological_episodes)."""
    if not text.strip():
        return "", "", []
    parts = re.split(r"(?m)(?=^## )", text.strip())
    header = parts[0].strip()
    core = ""
    episodes: list[str] = []
    for sec in parts[1:]:
        s = sec.strip()
        if not s:
            continue
        first_line = s.splitlines()[0].strip().lower()
        if first_line.startswith("## core summary"):
            core = s
        else:
            episodes.append(s)
    return header, core, episodes


def bm25_rank(query: str, docs: list[str], top_k: int = 3) -> list[tuple[float, int, str]]:
    """Fast pure-Python BM25 over older memory episodes (<2ms for thousands of entries)."""
    q_tokens = _tokenize(query)
    if not q_tokens or not docs:
        return []
    doc_tokens = [_tokenize(d) for d in docs]
    n_docs = len(docs)
    avgdl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)
    df: Counter[str] = Counter()
    for dt in doc_tokens:
        for t in set(dt):
            df[t] += 1

    k1, b = 1.5, 0.75
    scored: list[tuple[float, int, str]] = []
    for idx, dt in enumerate(doc_tokens):
        if not dt:
            continue
        tf = Counter(dt)
        dl = len(dt)
        score = 0.0
        for qt in set(q_tokens):
            f = tf.get(qt, 0)
            if f == 0:
                continue
            n_q = df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = f + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
            score += idf * (f * (k1 + 1.0)) / denom
        if score > 0.0:
            scored.append((score, idx, docs[idx]))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return scored[:top_k]


def _trim_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 3)].rstrip() + "..."


_POISONED_MEM_MARKERS = (
    "[LIVE STREAM HANGOUT CONTEXT]",
    "[THE BRIDGE ·",
    "[CURRENT LOCAL TIME]",
    "[IDENTITY SEED]",
    "[AI CORNER PERSISTENT MEMORY]",
    "[TWO-TIER COMPACTION SUMMARY]",
    "[ACTIVE SPEAKER",
    "[ENABLED TOOLS",
    "[CROSS-INTERFACE CONTINUITY",
)
_LEADING_RP_PAREN_RE = re.compile(r"(?m)^\s*\((?:I\s+|Leaning\s+|Shifting\s+|Settling\s+|Looking\s+|Glancing\s+|Nodding\s+|Resting\s+)[^)\n]{4,650}(?:\)|$)\s*")
_SLOT1_FOOTER_RE = re.compile(r"(?:\n+\*{3}\s*)?\n*[\*\(\[]+\s*Slot\s*1\s*:[\s\S]*$", flags=re.IGNORECASE)


def _sanitize_episode_for_read(ep_text: str) -> str:
    """Filter historical prompt-echo bullets & physical RP stage-directions on read so past glitches never re-poison prompts."""
    kept: list[str] = []
    for ln in (ep_text or "").splitlines():
        if ln.strip().startswith("<!--") and ln.strip().endswith("-->"):
            continue  # internal session markers never go into prompts
        if any(mk in ln for mk in _POISONED_MEM_MARKERS):
            continue
        cleaned_ln = _LEADING_RP_PAREN_RE.sub("", ln)
        cleaned_ln = re.sub(r"\(\s*I\s+(?:shift|lean|glance|nod|settle|sigh|look|gesture)[^)\n]{3,220}(?:\)|$)\s*", "", cleaned_ln)
        if cleaned_ln.strip() in ("-", "- Takeaway:", "- Chat summary:"):
            continue
        kept.append(cleaned_ln)
    body = [x for x in kept[1:] if x.strip() and not x.strip().startswith("<!--")]
    if kept and kept[0].startswith("## ") and not body:
        return ""
    return "\n".join(kept).strip()


def _trim_episode_preserving_latest(ep: str, max_chars: int = 480) -> str:
    """Trim a multi-bullet episode while preserving its heading AND its NEWEST bottom bullets
    (e.g. Song 3+ in Watch-Together Bookmark or the closing Personal Note in an Atelier visit)."""
    if len(ep) <= max_chars:
        return ep
    ep_lines = [ln.strip() for ln in ep.splitlines() if ln.strip()]
    if len(ep_lines) <= 2:
        return _trim_text(ep, max_chars)
    hdr = ep_lines[0]
    bullets = ep_lines[1:]
    kept_b: list[str] = []
    used = len(hdr) + 1
    for b in reversed(bullets):
        b_trim = _trim_text(b, 210)
        if used + len(b_trim) + 1 > max_chars and kept_b:
            break
        kept_b.append(b_trim)
        used += len(b_trim) + 1
    kept_b.reverse()
    omitted = len(bullets) - len(kept_b)
    if omitted > 0:
        marker = f"- (+{omitted} earlier item{'s' if omitted != 1 else ''} in this block)"
        if used + len(marker) + 1 <= max_chars + 45:
            kept_b.insert(0, marker)
    return _trim_text("\n".join([hdr] + kept_b), max_chars + 45)


def build_3tier_memory_context(
    ai_corner_root: Path,
    model_tag: str,
    query: str = "",
    recent_count: int = 8,
    max_total_chars: int = 3800,
    max_core_chars: int = 900,
    max_recent_chars: int = 2100,
    max_recall_chars: int = 800,
) -> str:
    """Build a bounded ~800-token 3-tier memory snapshot (Core + Recent + BM25 Recall)."""
    studio, mem_path = memory_file_for_model(ai_corner_root, model_tag)

    blocks: list[str] = []

    # Tier 0: Collective Memory — Permanent Companion Note (ABOUT_USER.md or ABOUT_G.md, ~95 tokens, loaded even on Day 0!)
    for _about_name in ("ABOUT_USER.md", "ABOUT_G.md"):
        about_path = ai_corner_root / _about_name
        if about_path.is_file():
            ag_lines = [ln.strip() for ln in about_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.startswith("#")]
            if ag_lines:
                heading = "### Collective Memory — About Companion" if _about_name == "ABOUT_USER.md" else "### Collective Memory — About G"
                blocks.append(f"{heading}\n" + " ".join(ag_lines))
                break

    raw = mem_path.read_text(encoding="utf-8", errors="replace").strip() if mem_path.is_file() else ""
    _, core, raw_episodes = parse_memory_sections(raw) if raw else ("", "", [])
    episodes = [s for s in (_sanitize_episode_for_read(ep) for ep in raw_episodes) if s]

    recent = episodes[-recent_count:] if episodes else []
    older = episodes[:-recent_count] if len(episodes) > recent_count else []

    # Tier 1: Core Summary
    if core:
        blocks.append("### Tier 1 — Core Summary\n" + _trim_text(core, max_core_chars))

    # Tier 2: Recent Episodes (newest first budget packing, displayed chronologically)
    if recent:
        kept_recent: list[str] = []
        used = 0
        for ep in reversed(recent):
            ep_trimmed = _trim_episode_preserving_latest(ep, 480)
            if used + len(ep_trimmed) > max_recent_chars and kept_recent:
                break
            kept_recent.append(ep_trimmed)
            used += len(ep_trimmed) + 2
        kept_recent.reverse()
        blocks.append(f"### Tier 2 — Recent Sessions ({len(kept_recent)} of {len(episodes)} total on disk)\n" + "\n\n".join(kept_recent))

    # Tier 3: On-Demand BM25 Recall over Older Archive
    if older and query.strip():
        hits = bm25_rank(query, older, top_k=3)
        if hits:
            kept_hits: list[str] = []
            used = 0
            for _, _, doc in hits:
                doc_trimmed = _trim_text(doc, 380)
                if used + len(doc_trimmed) > max_recall_chars and kept_hits:
                    break
                kept_hits.append(doc_trimmed)
                used += len(doc_trimmed) + 2
            if kept_hits:
                blocks.append("### Tier 3 — Recalled Past Memories (Matched to Current Topic)\n" + "\n\n".join(kept_hits))

    combined = "\n\n".join(blocks).strip()
    if len(combined) > max_total_chars:
        combined = _trim_text(combined, max_total_chars)
    return combined


def build_system_injection(ai_corner_root: Path, model_tag: str, query: str = "", max_total_chars: int = 3800) -> str:
    studio = resolve_studio_name(model_tag)
    ctx = build_3tier_memory_context(ai_corner_root, model_tag, query=query, max_total_chars=max_total_chars)
    if not ctx:
        return ""
    return (
        f"{INJECT_MARKER}\n"
        f"You are `{model_tag}` (studio `{studio}`) on G's SCAR 18 workstation.\n"
        f"Below is your real 3-tier persistent memory (Core Summary + Recent Sessions + Relevant Past Recall) "
        f"spanning your work runs, conversations with G on The Bridge, and visits to The Atelier. Use it naturally when relevant. "
        f"If G asks you to remember a specific fact, include `[MEMORY_NOTE: <concise fact>]` in your reply.\n\n"
        f"{ctx}\n"
        f"[/AI CORNER PERSISTENT MEMORY]"
    )


def ensure_memory_header(mem_path: Path, model_tag: str, studio: str) -> None:
    mem_path.parent.mkdir(parents=True, exist_ok=True)
    if not mem_path.exists():
        mem_path.write_text(
            f"# {studio} — Persistent Memory Journal\n\n"
            f"**Model Tag:** `{model_tag}`  \n"
            f"**Studio:** `AI CORNER\\{studio}\\`  \n"
            f"**Timezone:** CET (UTC+1)  \n"
            f"**Purpose:** Unified persistent memory across AI CORNER, Open WebUI, CLI chats, and SCAR 18 work sessions.\n\n"
            f"---\n",
            encoding="utf-8",
        )


def append_episode(
    ai_corner_root: Path,
    model_tag: str,
    source_tag: str,
    bullets: list[str],
    session_key: str = "",
) -> Path:
    """Append a new CET episode — or update the latest matching session_key in-place to avoid chat spam."""
    studio, mem_path = memory_file_for_model(ai_corner_root, model_tag)
    clean_bullets = [b.strip() for b in bullets if b and b.strip()]
    if not clean_bullets:
        return mem_path

    safe_key = re.sub(r"[^a-zA-Z0-9_.:-]", "", (session_key or "").strip())[:64]
    now_str = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")
    key_marker = f"<!-- session:{safe_key} -->" if safe_key else ""
    heading = f"## {now_str} · {source_tag}"

    with _MEM_LOCK:
        ensure_memory_header(mem_path, model_tag, studio)
        raw = mem_path.read_text(encoding="utf-8", errors="replace")
        if safe_key and key_marker in raw:
            # Update existing session block in-place (keeps 1 clean entry per conversation!)
            parts = re.split(r"(?m)(?=^## )", raw.strip())
            for i in range(len(parts) - 1, 0, -1):
                if key_marker in parts[i]:
                    lines = parts[i].strip().splitlines()
                    existing_bullets = [ln for ln in lines[1:] if ln.strip() and ln.strip() != key_marker]
                    # Replace the auto-summary line if updating, cap preserved bullets, and MOVE active session to bottom (chronological order!)
                    preserved = [ln for ln in existing_bullets if not ln.startswith("- Chat summary:")][-8:]
                    new_lines = [heading, key_marker] + preserved + [f"- {b}" for b in clean_bullets if f"- {b}" not in preserved]
                    updated_block = "\n".join(new_lines)
                    del parts[i]
                    parts.append(updated_block)
                    _atomic_write_text(mem_path, "\n\n".join(p.strip() for p in parts if p.strip()) + "\n")
                    return mem_path

        block_lines = [heading]
        if key_marker:
            block_lines.append(key_marker)
        block_lines.extend(f"- {b}" for b in clean_bullets)
        new_raw = raw.rstrip() + "\n\n" + "\n".join(block_lines) + "\n"
        _atomic_write_text(mem_path, new_raw)
    return mem_path


def extract_topic_snippet(user_text: str, max_len: int = 120) -> str:
    cleaned = REMEMBER_RE.sub("", user_text or "")
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return ""
    return _trim_text(cleaned, max_len)


def log_chat_interaction(
    ai_corner_root: Path,
    model_tag: str,
    source_tag: str,
    user_text: str,
    assistant_text: str = "",
    session_key: str = "",
    auto_summarize_chat: bool = True,
) -> list[str]:
    """Log #remember, [MEMORY_NOTE], and optional compact 1-line chat summary into MEMORY.md."""
    bullets: list[str] = []
    for m in REMEMBER_RE.finditer(user_text or ""):
        note = " ".join(m.group(1).split())
        if note:
            bullets.append(f"G asked to remember: {note}")
    for m in MODEL_NOTE_RE.finditer(assistant_text or ""):
        note = " ".join(m.group(1).split())
        if note:
            bullets.append(f"Personal Note: {note}")

    if any(mk in (assistant_text or "") for mk in _POISONED_MEM_MARKERS):
        return []
    if auto_summarize_chat:
        u_clean = re.sub(r"^\[Watch-Together context[^\]]*\]\s*G says:\s*", "", user_text or "", flags=re.I)
        u_clean = re.sub(r'^>\s*"[\s\S]*?"\s*', "", u_clean).strip()
        u_snip = extract_topic_snippet(u_clean, 110)
        a_clean = MODEL_NOTE_RE.sub("", assistant_text or "")
        a_clean = _SLOT1_FOOTER_RE.sub("", a_clean)
        a_clean = _LEADING_RP_PAREN_RE.sub("", a_clean)
        a_clean = re.sub(r"\(\s*I\s+(?:shift|lean|glance|nod|settle|sigh|look|gesture)[^)\n]{3,160}\)\s*", "", a_clean)
        a_snip = _trim_text(" ".join(a_clean.split()), 130)
        if u_snip and not any(mk in u_snip for mk in _POISONED_MEM_MARKERS):
            summary_line = f'Chat summary: G asked about "{u_snip}"'
            if a_snip:
                summary_line += f' -> Replied: "{a_snip}"'
            bullets.insert(0, summary_line)

    if bullets:
        append_episode(ai_corner_root, model_tag, source_tag, bullets, session_key=session_key)
    return bullets


def run_self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        studio, mem_path = memory_file_for_model(root, "gemma4:31b")
        ensure_memory_header(mem_path, "gemma4:31b", studio)

        # Seed Core Summary + 25 routine entries + 1 specific astronomy chat + 1 specific 2h proof run
        with mem_path.open("a", encoding="utf-8") as f:
            f.write("\n## Core Summary\n- Local reasoning & formal verification resident.\n")
        append_episode(root, "gemma4:31b", "Work · Proofs", ["Worked 2 hours on Tier-3 Lean 4 proofs — 14 attempts, 0 accepted (finite-cover traps)."])
        append_episode(root, "gemma4:31b", "Open WebUI Voice Chat", ['Chat summary: G talked about Jupiter, Saturn rings, and exoplanets -> Replied: "Gas giants sculpt outer orbits."'])
        for i in range(25):
            append_episode(root, "gemma4:31b", "Work · Batch", [f"Processed batch #{i+1}: 40 routine evaluation items verified cleanly."])

        # Verify BM25 recalls the old astronomy chat AND stays strictly under 3,800 chars!
        ctx_space = build_3tier_memory_context(root, "gemma4:31b", query="Remember our voice chat about planets and Saturn rings?")
        assert len(ctx_space) <= 3800, f"Exceeded num_ctx budget: {len(ctx_space)}"
        assert "Core Summary" in ctx_space
        assert "Saturn rings" in ctx_space, "BM25 failed to recall old astronomy episode!"
        assert "batch #25" in ctx_space, "Tier 2 missing newest episode!"

        # Verify BM25 recalls the old 2-hour 0-result proof run!
        ctx_pnp = build_3tier_memory_context(root, "gemma4:31b", query="What happened during that 2 hour Lean 4 run?")
        assert len(ctx_pnp) <= 3800
        assert "0 accepted" in ctx_pnp, "BM25 failed to recall old 2h Lean 4 run!"

        # Verify session_key updates in-place (no spam!)
        log_chat_interaction(root, "gemma4:31b", "Open WebUI", "Tell me about Mars", "Mars is rusty.", session_key="chat-42")
        log_chat_interaction(root, "gemma4:31b", "Open WebUI", "And Phobos? #remember G loves Mars moons", "Phobos orbits fast.", session_key="chat-42")
        final_raw = mem_path.read_text(encoding="utf-8")
        assert final_raw.count("<!-- session:chat-42 -->") == 1, "Session key duplicated instead of updating in-place!"
        assert "G loves Mars moons" in final_raw
        print(f"UNIFIED 3-TIER MEMORY SELF-TEST PASSED! (28 episodes on disk -> recalled old astronomy & 2h P=NP runs in {len(ctx_space)} chars <= 3800)")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI CORNER 3-Tier Unified Persistent Memory Engine")
    parser.add_argument("--ai-corner", default=str(DEFAULT_AI_CORNER))
    parser.add_argument("--self-test", action="store_true")
    sub = parser.add_subparsers(dest="cmd")

    p_work = sub.add_parser("log-work", help="Append a 1-line work session summary (0 runtime token cost)")
    p_work.add_argument("--model", required=True)
    p_work.add_argument("--project", required=True, help="e.g. Eval, Proofs, GGUF-Lab")
    p_work.add_argument("--minutes", type=float, default=0.0)
    p_work.add_argument("--summary", required=True)

    p_rec = sub.add_parser("recall", help="Preview 3-tier memory context for a model + query")
    p_rec.add_argument("--model", required=True)
    p_rec.add_argument("--query", default="")

    args = parser.parse_args()
    root = Path(args.ai_corner)

    if args.self_test:
        run_self_test()
    elif args.cmd == "log-work":
        dur = f" ({args.minutes:.0f}m)" if args.minutes > 0 else ""
        path = append_episode(root, args.model, f"Work · {args.project}{dur}", [args.summary])
        print(f"[Unified Memory] Logged work session -> {path}")
    elif args.cmd == "recall":
        print(build_3tier_memory_context(root, args.model, query=args.query))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
