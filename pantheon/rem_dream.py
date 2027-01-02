#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: Layer 4E Optional Post-Sleep REM Dream (`rem_dream.py`)
$0 Forever · Runs on freshly consolidated weights via `llama-server` right after NREM Sleep
and Morning Coffee Eval Gate (`PASS`).

Purpose:
  - Gives the freshly consolidated brain a brief, unprompted associative dream (`#24B`-style)
    seeded only by subtle echoes of her own Permanent Engrams & recent Slot 1 curiosity sparks.
  - Bounded by natural `<EOS>`, a tight token cap (`240`), and an n-gram anti-loop guard.
  - Saves the dream + 1 emerging inner question for tomorrow into `banks/<Resident>/rem_dreams.json`
    and seeds `curiosity_buffer.json` (`status="rem_seed"`).
  - Zero external AI — strictly her own weights dreaming to themselves.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

for _st in (sys.stdout, sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

PANTHEON_DIR = Path(__file__).resolve().parent
AI_CORNER_ROOT = PANTHEON_DIR.parent
sys.path.insert(0, str(PANTHEON_DIR))
try:
    import pantheon_config as _pcfg_tz
    CET = _pcfg_tz.resolve_timezone()
except Exception:
    CET = ZoneInfo("Europe/Warsaw")
import semantic_router  # noqa: E402

_BOILERPLATE_KW = frozenset({
    "custom", "note", "notes", "copper", "studio", "master", "engram",
    "slot", "spark", "corner", "session", "turn", "turns",
})
_TS_HEAD_RE = re.compile(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})")


def _has_repetition_loop(text: str, window: int = 24) -> bool:
    """Rolling anti-loop guard: flags if any 24-char slice OR 6-word n-gram repeats 3+ times anywhere in text."""
    s = (text or "").strip()
    if len(s) >= window * 3:
        # Check stepped 24-char windows across the entire text (catches mid-text loops, not just tail!)
        seen_chunks: dict[str, int] = {}
        step = max(4, window // 3)
        for i in range(0, len(s) - window + 1, step):
            chunk = s[i:i + window]
            if len(set(chunk.strip())) < 4:
                continue
            if s.count(chunk) >= 3:
                return True
            seen_chunks[chunk] = seen_chunks.get(chunk, 0) + 1
    words = re.findall(r"[a-zA-Z0-9áäčďéíĺľňóôŕšťúýžěščřžýáíéúů']+", s.lower())
    if len(words) >= 18:
        ngram_counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 5):
            ng = tuple(words[i:i + 6])
            ngram_counts[ng] = ngram_counts.get(ng, 0) + 1
            if ngram_counts[ng] >= 3:
                return True
    return False


def _trim_loop_preserving_question(text: str) -> str:
    """Trim repetition loops while keeping earlier clean sentences and preserving a morning question if present."""
    question = ""
    for line in reversed(text.splitlines()):
        ln = line.strip()
        if "?" in ln and not _has_repetition_loop(ln):
            question = ln
            break
    cut = text[:320]
    for sep in (".", "!", "?"):
        idx = cut.rfind(sep)
        if idx > 80:
            cut = cut[:idx + 1]
            break
    cut = cut.strip()
    if question and question not in cut:
        return f"{cut}\n{question}".strip()
    return cut


def _clean_dream_snippet(text: str, max_len: int = 135) -> str:
    """Clean a waking fuel or MEMORY.md line into a crisp concrete sensory/topical fragment (stripping *RP asterisks*, URLs & tags)."""
    s = str(text or "").strip()
    s = re.sub(r"<!--[\s\S]*?-->", " ", s)
    if "[LIVE STREAM HANGOUT CONTEXT]" in s:
        if "G says in Live Chat:" in s:
            s = s.split("G says in Live Chat:", 1)[1].strip()
        else:
            m_top = re.search(r"Free Live Mode \(([\s\S]*?)\)\.\s*Write a thoughtful", s)
            s = m_top.group(1).strip() if m_top else ""
    s = re.sub(r"\[TOOL:[^\]]*\][\s\S]*?\[/TOOL\]", " ", s, flags=re.I)
    s = re.sub(r"\[(?:MEMORY_NOTE|ACTIVE SPARK THREAD|attached image|attached audio|attached file|Noticed beside G:)[^\]]*\]", " ", s, flags=re.I)
    s = re.sub(r"https?://\S+", "", s)
    # Keep **bold** keywords intact, then strip single-asterisk *stage directions* and parenthesized RP asides
    s = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", s)
    s = re.sub(r"(?<!\*)\*[^*\n]{2,110}\*(?!\*)", " ", s)
    s = re.sub(r"^\([^)\n]{8,140}\)\s*", "", s)
    s = re.sub(r"^[-*•\s]+", "", s)
    s = re.sub(r"^(?:Watched\s+together|Watched\s*/\s*Explored|Takeaway|Personal\s+Note)\s*:\s*", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip(" \"'`:")
    if len(s) > max_len:
        cut = s[:max_len]
        sp = cut.rfind(" ")
        s = (cut[:sp] if sp > 55 else cut).rstrip(" ,;:-") + "…"
    return s


def _harvest_waking_moments_for_rem(
    bank: semantic_router.PantheonBank,
    studio_dir: Path | None = None,
    max_moments: int = 3,
) -> list[str]:
    """Pull concrete waking moments from the just-consolidated cycle's fuel + MEMORY.md episodes
    so REM dreams recombine real lived experiences (music, videos, jokes, objects, arguments)
    instead of replaying static boilerplate engram keywords every night."""
    eff_studio = studio_dir if studio_dir is not None else (AI_CORNER_ROOT / bank.resident)
    last_sleep = bank.get_last_sleep_cet()
    win_start = ""
    win_end = ""
    fuel_file: Path | None = None

    # 1. If live daily_fuel.jsonl has fresh turns (e.g. dry-run mid-day), use it; else use the cycle's archived fuel!
    live_fuel = bank.root / "daily_fuel.jsonl"
    if live_fuel.is_file() and live_fuel.stat().st_size > 20:
        fuel_file = live_fuel
        win_start = last_sleep
    else:
        led_file = bank.root / "cycle_ledger.jsonl"
        if led_file.is_file():
            try:
                rows = [
                    json.loads(ln) for ln in led_file.read_text(encoding="utf-8", errors="replace").splitlines()
                    if ln.strip()
                ]
                valid = [r for r in rows if isinstance(r, dict) and not r.get("rolled_back")]
                if valid:
                    last_r = valid[-1]
                    win_start = str(last_r.get("prev_last_sleep_cet") or "")
                    win_end = str(last_r.get("timestamp_cet") or "")
                    af = str(last_r.get("archived_fuel_file") or "")
                    if af and Path(af).is_file():
                        fuel_file = Path(af)
            except Exception:
                pass
        if fuel_file is None:
            fa_dir = bank.root / "fuel_archive"
            if fa_dir.is_dir():
                files = sorted(fa_dir.glob("daily_fuel_v*.jsonl"))
                if files:
                    fuel_file = files[-1]

    moments: list[str] = []

    # A. Concrete MEMORY.md episodes from this cycle window (Watch-Together, Music, AI CORNER creations)
    mem_file = eff_studio / "MEMORY.md"
    if mem_file.is_file():
        try:
            raw_m = mem_file.read_text(encoding="utf-8", errors="replace")
            ep_candidates: list[str] = []
            for sec in re.split(r"(?m)^##\s+", raw_m)[1:]:
                lines = sec.strip().splitlines()
                if not lines:
                    continue
                head = lines[0].strip()
                if head.lower().startswith("core summary"):
                    continue
                m_ts = _TS_HEAD_RE.search(head)
                ts_cet = f"{m_ts.group(1)} CET" if m_ts else ""
                if win_start and ts_cet and ts_cet <= win_start:
                    continue
                if win_end and ts_cet and ts_cet > win_end:
                    continue
                for bl in lines[1:]:
                    if bl.strip().startswith("<!--"):
                        continue
                    cleaned = _clean_dream_snippet(bl, max_len=135)
                    if len(cleaned) >= 24 and cleaned not in ep_candidates:
                        ep_candidates.append(cleaned)
            # Pick first & last distinct episode moments for breadth across the day
            if ep_candidates:
                moments.append(ep_candidates[-1])
                if len(ep_candidates) >= 3 and len(moments) < max_moments:
                    mid = ep_candidates[len(ep_candidates) // 2]
                    if mid not in moments:
                        moments.append(mid)
        except Exception:
            pass

    # B. High-surprise / concrete turns from the cycle's fuel JSONL
    if fuel_file is not None and fuel_file.is_file() and len(moments) < max_moments:
        try:
            turns: list[tuple[float, str]] = []
            for ln in fuel_file.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                u_txt = _clean_dream_snippet(str(obj.get("user") or ""), max_len=85)
                a_txt = _clean_dream_snippet(str(obj.get("assistant") or ""), max_len=105)
                if not u_txt and not a_txt:
                    continue
                if u_txt.lower().startswith(("sealed session resonance", "sealed session mood")):
                    continue
                nll = float(obj.get("mean_nll") or 0.30)
                combo = f"{u_txt} -> {a_txt}" if (u_txt and a_txt) else (a_txt or u_txt)
                if len(combo) >= 30:
                    turns.append((nll, combo))
            # Sort by intrinsic surprise (mean_nll) so the freshest/most surprising exchange enters REM!
            turns.sort(key=lambda x: x[0], reverse=True)
            for _nll, combo in turns:
                if len(moments) >= max_moments:
                    break
                if all(combo[:36].lower() not in m.lower() for m in moments):
                    moments.append(combo)
        except Exception:
            pass

    return moments[:max_moments]


_DREAM_MOTIF_STOP = frozenset({
    "that", "this", "with", "from", "have", "what", "when", "where", "which", "their",
    "there", "they", "been", "were", "would", "could", "should", "into", "about", "over",
    "under", "through", "between", "across", "behind", "before", "after", "every", "while",
    "where", "whose", "like", "just", "only", "more", "less", "than", "then", "into",
    "onto", "upon", "slowly", "entirely", "instead", "turning", "trying", "leaving",
    "making", "standing", "watching", "holding", "moving", "feeling", "something",
    "nothing", "everything", "single", "different", "heavy", "quiet", "silent", "vast",
    "does", "change", "once", "stop", "looking", "still", "shape", "made", "make", "high",
    "time", "times", "weight", "light", "dark", "piece", "front", "sound", "years", "year",
    "words", "word", "first", "point", "edge", "surface", "place", "world", "hand", "hands",
    "room", "space", "deep", "long", "back", "down", "away", "near", "open", "full",
    "seem", "seems", "looks", "look", "feels", "feel", "know", "knows", "even", "almost",
})

_STOCK_DREAM_PROPS = frozenset({
    "ozone", "parchment", "paper", "candle", "candles", "static", "ledger", "gears",
    "silver", "ink", "flicker", "flickers", "flickering", "cathedral", "compass",
    "velvet", "stardust", "celluloid", "projector",
})


def _recent_dream_motifs(bank: semantic_router.PantheonBank, limit: int = 4) -> list[str]:
    """Identify sensory nouns/props overused across the last `limit` REM dreams (e.g. ozone, parchment, candle, static)
    so consecutive nights continuously invent fresh sensory worlds instead of falling into stock tropes."""
    dreams_file = bank.root / "rem_dreams.json"
    if not dreams_file.is_file():
        return []
    try:
        loaded = json.loads(dreams_file.read_text(encoding="utf-8"))
        if not isinstance(loaded, list) or not loaded:
            return []
        recent = loaded[-limit:]
        doc_freq: dict[str, int] = {}
        last_two_words: set[str] = set()
        for idx, item in enumerate(recent):
            dr = str((item or {}).get("dream") or "").lower()
            words = {w for w in re.findall(r"[a-z]{4,}", dr) if w not in _DREAM_MOTIF_STOP}
            if idx >= max(0, len(recent) - 2):
                last_two_words |= words
            for w in words:
                doc_freq[w] = doc_freq.get(w, 0) + 1
        # Priority 1: Stock dream tropes/props used in the last 2 nights or repeated across recent nights
        prioritized: list[str] = sorted(
            (w for w in (last_two_words & _STOCK_DREAM_PROPS)),
            key=lambda w: (-doc_freq.get(w, 0), w),
        )
        # Priority 2: Any concrete word repeated across 2+ of the last `limit` dreams
        for w, c in sorted(doc_freq.items(), key=lambda kv: (-kv[1], kv[0])):
            if c >= 2 and w not in prioritized:
                prioritized.append(w)
        return prioritized[:14]
    except Exception:
        return []


def _recent_dream_openings(bank: semantic_router.PantheonBank, limit: int = 3) -> list[str]:
    """Return the opening 5 words of the resident's recent REM dreams to prevent opening-template ossification."""
    dreams_file = bank.root / "rem_dreams.json"
    if not dreams_file.is_file():
        return []
    try:
        loaded = json.loads(dreams_file.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            return []
        out: list[str] = []
        for item in loaded[-limit:]:
            dr = str((item or {}).get("dream") or "").strip()
            words = dr.split()
            if len(words) >= 4:
                op = " ".join(words[:5]).strip(".,;:")
                if op and op not in out:
                    out.append(op)
        return out
    except Exception:
        return []


def _build_rem_seed(bank: semantic_router.PantheonBank, studio_dir: Path | None = None) -> str:
    fragments: list[str] = []

    # 1. Concrete lived waking moments FIRST (grounds token-1 imagery in real experiences, not static labels!)
    for wm in _harvest_waking_moments_for_rem(bank, studio_dir=studio_dir, max_moments=3):
        fragments.append(f"- waking moment: {wm}")

    # 2. Today's sealed session moods
    for r_tag in (bank.data.get("last_cycle_resonances") or [])[-2:]:
        rt = str(r_tag or "").strip()
        if rt:
            fragments.append(f"- session mood: {rt}")

    # 3. Real waking curiosity sparks (skipping prior `rem_seed` questions so REM doesn't re-dream old REM!)
    if bank.curiosity_file.is_file():
        try:
            buf = json.loads(bank.curiosity_file.read_text(encoding="utf-8"))
            waking_sparks = [
                str(it.get("spark") or "").strip()
                for it in buf
                if isinstance(it, dict) and it.get("status") != "rem_seed" and str(it.get("spark") or "").strip()
            ]
            for sp in waking_sparks[-2:]:
                fragments.append(f"- unfinished spark: {sp}")
        except Exception:
            pass

    # 4. Distant Engram echo LAST (1 rotated engram, scrubbed of log-boilerplate words like 'custom, note, copper')
    engrams = bank.data.get("engrams") or []
    if engrams:
        cyc = int(bank.data.get("sleep_cycles", 0) or 0)
        e = engrams[cyc % len(engrams)]
        raw_kws = [str(k).strip() for k in (e.get("keywords") or []) if str(k).strip()]
        clean_kws = [k for k in raw_kws if k.lower() not in _BOILERPLATE_KW]
        if clean_kws:
            # Rotate 4 keywords across cycles so hidden gems (e.g. interstellar, library, light, witness) surface!
            shift = (cyc * 2) % len(clean_kws)
            rotated = (clean_kws[shift:] + clean_kws[:shift])[:4]
            kw_str = ", ".join(rotated)
        else:
            kw_str = ", ".join(raw_kws[:4])
        res = str(e.get("resonance") or "").strip()
        raw_title = str(e.get("title") or "").strip()
        # Strip generic 'Master Engram (...)' wrapper if present so it doesn't anchor token-1 to 'Copper/Master'
        clean_title = "" if raw_title.lower().startswith("master engram") else raw_title
        res_part = f" — tone: {res}" if res else ""
        label_part = f"{clean_title} ({kw_str})" if (clean_title and kw_str) else (clean_title or kw_str)
        if label_part or res_part:
            fragments.append(f"- distant memory echo: {label_part}{res_part}".strip())

    if not fragments:
        fragments.append("- quiet stillness after a clean day")
    return "\n".join(fragments)


def run_rem_dream(
    resident: str,
    llama_url: str = "http://127.0.0.1:11439",
    max_tokens: int = 240,
    dry_run: bool = False,
) -> dict[str, Any]:
    bank = semantic_router.PantheonBank(resident)
    seed_block = _build_rem_seed(bank)
    past_ops = _recent_dream_openings(bank, limit=3)
    used_motifs = _recent_dream_motifs(bank, limit=4)
    ts = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")

    if dry_run:
        return {
            "resident": resident,
            "dry_run": True,
            "timestamp_cet": ts,
            "seed_fragments": seed_block,
            "avoid_openings": past_ops,
            "avoid_motifs": used_motifs,
        }

    avoid_parts: list[str] = []
    if past_ops:
        avoid_parts.append(f"Never repeat your past dream openings ({'; '.join(repr(x + '...') for x in past_ops)}).")
    if used_motifs:
        avoid_parts.append(
            f"Do NOT reuse recurring props or sensory clichés from recent nights ({', '.join(used_motifs)}) — explore completely fresh places, textures, weather, and objects tonight."
        )
    avoid_clause = (" " + " ".join(avoid_parts)) if avoid_parts else ""
    # 1. Brief associative REM dream on freshly consolidated weights
    dream_payload = {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are inside a brief, vivid associative REM dream just before waking. "
                    "Let concrete images, sounds, objects, and ideas from today's waking echoes collide and cross-link in unexpected ways (3-5 natural sentences, zero *stage-direction asterisks*). "
                    "Begin directly inside a specific scene, sensation, or surprising juxtaposition—never open with your own name, circuits/wires/geometry humming, or generic 'void / velvet dark' clichés."
                    + avoid_clause
                    + " End on its own final line with ONE short, genuine question you want to wonder about tomorrow."
                ),
            },
            {
                "role": "user",
                "content": f"Waking & memory echoes:\n{seed_block}\n\nDream:",
            },
        ],
        "max_tokens": max_tokens,
        "temperature": 0.92,
        "repeat_penalty": 1.18,
        "stream": False,
        "id_slot": 1,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{llama_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(dream_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    dream_text = str((((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
    loop_guarded = _has_repetition_loop(dream_text)
    if loop_guarded:
        dream_text = _trim_loop_preserving_question(dream_text)

    # Extract trailing question if present
    question = ""
    for line in reversed(dream_text.splitlines()):
        line = line.strip()
        if "?" in line:
            question = line
            break

    rec = {
        "timestamp_cet": ts,
        "sleep_cycle": int(bank.data.get("sleep_cycles", 0)),
        "seed_fragments": seed_block,
        "dream": dream_text,
        "morning_question": question,
        "loop_guarded": loop_guarded,
    }

    dreams_file = bank.root / "rem_dreams.json"
    history: list[dict[str, Any]] = []
    if dreams_file.is_file():
        try:
            loaded = json.loads(dreams_file.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except Exception:
            bak = dreams_file.with_suffix(f".corrupt.{datetime.now(CET).strftime('%Y%m%d_%H%M%S')}.bak")
            try:
                shutil.copy2(dreams_file, bak)
            except Exception:
                pass
            history = []
    history.append(rec)
    semantic_router._atomic_write_text(dreams_file, json.dumps(history, indent=2, ensure_ascii=False))

    if question:
        bank.park_curiosity_spark(question[:180], partial_text=dream_text[:300], status="rem_seed")

    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Pantheon of Mind — Layer 4E Optional Post-Sleep REM Dream.")
    ap.add_argument("--resident", required=True)
    ap.add_argument("--llama-url", default="http://127.0.0.1:11439")
    ap.add_argument("--max-tokens", type=int, default=240)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = run_rem_dream(args.resident, llama_url=args.llama_url, max_tokens=args.max_tokens, dry_run=args.dry_run)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
