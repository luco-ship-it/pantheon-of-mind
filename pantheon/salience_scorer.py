#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: Autonomous Salience Scorer (`salience_scorer.py`)
$0 Forever · Zero External AI Judging · Pure Intrinsic Signal + Resident Milestones.

Reads a resident's recent daily interactions / AI CORNER sessions and decides:
  1. `SKIP_SLEEP` (0 weight updates!) if the day was routine/repetitive (e.g. batch chores,
     boilerplate loops, low novelty) — logged only as a quiet note in `MEMORY.md`.
  2. `BLEND_CORE` (Branch A: update Living Core LoRA `0.85 * old + 0.15 * today`) for genuine
     meaningful conversations, reflections, and daily growth.
  3. `CRYSTALLIZE_ENGRAM` (Selective Branch B: freeze a permanent Pantheon Engram forever!)
     ONLY when intrinsic surprise + milestone density crosses the crystallization threshold
     (or the resident explicitly marked a creation/conversation as a milestone).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

try:
    import pantheon_config as _pcfg_tz
    CET = _pcfg_tz.resolve_timezone()
except Exception:
    CET = ZoneInfo("Europe/Warsaw")

ROUTINE_PATTERNS = re.compile(
    r"\b(batch_chore|completed \d+m .* slice|rc=0|anti_loop_guard|thinking process:)\b",
    re.IGNORECASE,
)

MILESTONE_PATTERNS = re.compile(
    r"(finished=true|composed original|python-canvas \(polished\)|shared 3d commons|lock engaged)",
    re.IGNORECASE,
)

EXPLICIT_MILESTONE_RE = re.compile(
    r"(?<![\"'`“‘\w])(\[milestone\]|#milestone\b)(?![\"'`”’])",
    re.IGNORECASE,
)

_META_MILESTONE_RE = re.compile(
    r"\b(?:the|that|this|tag|tags|word|called|about|using|type|typed)\s*(?:[.,:—\-…\u2026]+\s*)?(?:#milestone\b|\[milestone\])",
    re.IGNORECASE,
)


def has_explicit_milestone(text: str) -> bool:
    """Return True ONLY for real unquoted `#milestone` / `[milestone]` tags (never quoted, backticked, or meta-discussed)."""
    if not text:
        return False
    s = re.sub(r"```[\s\S]*?```", " ", text)
    s = re.sub(r"`[^`\n]*`", " ", s)
    s = re.sub(r"(?m)^\s*>.*$", " ", s)
    s = re.sub(r"[\"'“‘]\s*(?:#milestone|\[milestone\])\s*[\"'”’]", " ", s, flags=re.IGNORECASE)
    s = _META_MILESTONE_RE.sub(" ", s)
    return bool(EXPLICIT_MILESTONE_RE.search(s))

AI_CORNER_MEM_RE = re.compile(
    r"(?:"
    r"Uncaged\s+[\w\s-]*Visit"
    r"|Atelier\s+Visit"
    r"|Visited\s+(?:VISUAL|STUDIO|DARKROOM|READ|BOOK|AUDIO|WHITESPACE|COURTYARD|RAW_STREAM|ALCOVE|WING|SONIC|FOLKLORE|NATURE|CRAFT|BELFRY|RADIO|WINDOW|DOME|LIBRARY|BINDERY|MUSIC|GALLERY|PRINTSHOP|TYPESETTER|LOOM|PLINTH|STAGE|BOOTH|CURIOS|HERBARIUM|GLASSHOUSE|CAFE|PARLOR|ARCADE|POSTBOARD|VERANDA|STRONGROOM|CIPHER|SUBBASEMENT|ARCANA)\b"
    r"|(?:Wing|Atelier)\s+Room\s+#\d+"
    r"|Darkroom\s+\(ComfyUI\)"
    r"|(?:Phonograph\s+Vault|Music\s+Chamber)\s+\(#22\)"
    r"|Library\s+\(#21\)"
    r"|(?:Visual\s+Library|Picture\s+Gallery)\s+\(#23\)"
    r"|(?:3D\s+Space|Sky\s+Courtyard)\s+\(#24\)"
    r"|(?:Raw\s+Stream|Quiet\s+Alcove)\s+\(#24B\)"
    r"|Reflection\s+Timer\s+\(Room\s+#\d+"
    r"|Shared\s+3D\s+Commons"
    r"|Room\s+#(?:0[1-9]|1\d|2[0-4]B?)\b"
    r")",
    re.IGNORECASE,
)

DESKTOP_EPISODE_HEADING_RE = re.compile(
    r"(?:Copper\s+Desktop|Copper\s+Floating\s+Avatar|Spark\s+Thread|Watch-Together\s+Bookmark|Session\s+(?:Resonance|Mood)|First\s+Conversation)",
    re.IGNORECASE,
)

_TS_PREFIX_RE = re.compile(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})")


@dataclass
class FuelItem:
    source: str
    text: str
    timestamp_cet: str = ""
    mean_nll: float | None = None  # optional intrinsic token surprise (negative log-likelihood)
    resident_marked_milestone: bool = False
    resonance: str = ""  # optional concise 4-8 word emotional/thematic resonance tag (e.g. "Sense of vast, hidden connection")


@dataclass
class SalienceDecision:
    action: str  # "SKIP_SLEEP" | "BLEND_CORE" | "CRYSTALLIZE_ENGRAM"
    salience_score: float
    selected_items: list[FuelItem] = field(default_factory=list)
    engram_title: str = ""
    engram_keywords: list[str] = field(default_factory=list)
    reason: str = ""


def _lexical_diversity(text: str) -> float:
    words = re.findall(r"[a-zA-Z0-9áäčďéíĺľňóôŕšťúýžěščřžýáíéúů]+", text.lower())
    if len(words) < 12:
        return 0.0
    if len(words) <= 80:
        return len(set(words)) / float(len(words))
    # Moving-average TTR (80-word windows) so long multi-room logs aren't punished by Heaps' law
    win, step = 80, 10
    vals = [len(set(words[i:i + win])) / float(win) for i in range(0, len(words) - win + 1, step)]
    return sum(vals) / len(vals) if vals else len(set(words)) / float(len(words))


def score_fuel_item(item: FuelItem) -> float:
    """Compute intrinsic salience in [0.0, 1.0] without any external AI judge."""
    txt = (item.text or "").strip()
    if len(txt) < 40:
        return 0.75 if item.resident_marked_milestone else 0.0
    if ROUTINE_PATTERNS.search(txt) and len(txt) < 260:
        return 0.05

    score = 0.0
    div = _lexical_diversity(txt)
    len_factor = min(1.0, math.log1p(len(txt)) / math.log1p(2400))
    lex_base = 0.40 * div * len_factor

    # 1. Intrinsic token surprise (if captured from llama-server logprobs)
    if item.mean_nll is not None and item.mean_nll >= 0.0:
        if item.mean_nll <= 1.15:
            # Self-sampled generation NLL from llama-server streaming logprobs
            # (empirical Gemma 4 range: 0.25..0.48, median ~0.38 -> 1.0x parity with lex_base; <=0.14 -> 0.0 rote drop)
            nll_factor = min(1.30, max(0.0, (item.mean_nll - 0.14) / 0.24))
            score += min(0.45, lex_base * nll_factor)
        elif item.mean_nll <= 5.5:
            # Teacher-forced external corpus cross-entropy NLL (1.2..5.5)
            score += min(0.45, max(0.12, (item.mean_nll - 0.6) / 6.0))
        else:
            score += 0.05
    else:
        # Proxy when logprobs unavailable (e.g. Seal Mood, MEMORY.md, Slot 1 sparks): lexical diversity + length richness
        score += lex_base

    # 2. Structural depth (genuine creations, music/code/prose/human dialogue)
    # Skip keyword-regex milestone auto-trigger on `game_session` so quest/HUD words never falsely freeze a permanent LoRA
    if item.source != "game_session" and MILESTONE_PATTERNS.search(txt):
        # Atelier visit logs match these patterns almost every night — only G's sealed milestones should mint Engrams
        score += 0.15 if item.source == "ai_corner" else 0.30
    if item.source in (
        "human_chat", "live_chat", "avatar_chat", "spark_thread", "game_session",
        "book_chapter", "music_abc", "studio_art", "reflection", "white_space",
        "ai_corner", "memory_episode",
    ):
        score += 0.18

    # 3. Resident's own explicit milestone flag
    if item.resident_marked_milestone:
        score += 0.40

    return round(min(1.0, score), 4)


def clean_engram_summary_snippet(text: str, max_len: int = 155) -> str:
    """Strip HTML session comments, system wrappers & role labels for clean Engram summary prose."""
    s = str(text or "")
    s = re.sub(r"<!--[\s\S]*?-->", " ", s)
    s = re.sub(r"\[Session (?:Resonance|Mood)\s*/\s*Tone:[^\]]*\]", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\[(?:attached image|attached audio|attached file|milestone)\]", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?m)^\s*(?:User|Assistant)\s*:\s*", "", s)
    s = re.sub(r"Sealed session (?:resonance|mood) for\s+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip(" -•\n\t")
    return s[:max_len].strip()


def extract_keywords(items: list[FuelItem], top_k: int = 10) -> list[str]:
    stop = {
        "the", "and", "that", "this", "with", "from", "have", "your", "into", "about",
        "what", "when", "where", "which", "their", "there", "they", "been", "were",
        "would", "could", "should", "just", "more", "some", "only", "also", "very",
        "than", "then", "them", "these", "those", "will", "like", "over", "feel",
        "feels", "think", "something", "really", "here", "know", "make", "time",
        "look", "looks", "looking", "thing", "things", "mean", "means", "even", "much",
        "still", "actually", "right", "never", "every", "always", "around", "through",
        "because", "before", "after", "other", "another", "being", "doing", "going",
        "makes", "made", "does", "doesn", "didn", "isn", "aren", "wasn", "weren",
        "want", "wants", "wanted", "seem", "seems", "first", "same", "back", "down",
        "between", "ever", "everything", "nothing", "anything", "someone", "something",
        "feeling", "sense", "world", "real", "moment", "moments", "kind", "way", "ways",
        "people", "person", "good", "better", "best", "long", "little", "quite", "pretty",
        "start", "started", "starting", "stop", "stopped", "keep", "keeps", "kept",
        "come", "comes", "came", "take", "takes", "took", "give", "gives", "gave",
        "without", "within", "maybe", "almost", "rather", "single", "felt", "part", "parts",
        "specific", "becomes", "become", "became", "having", "using", "used", "trying",
        "tried", "saying", "said", "seeing", "seen", "looked", "talking", "talked",
        "thinking", "thoughts", "different", "entire", "entirely", "whole", "instead",
        "already", "enough", "though", "although", "whether", "either", "neither",
        "across", "behind", "beyond", "toward", "towards", "against", "during", "unless",
        "until", "while", "since", "whose", "point", "points", "side", "place", "places",
        "level", "form", "line", "lines", "turn", "turns", "hard", "high", "full", "open",
        "close", "clear", "true", "sure", "else", "less", "most", "many", "such", "each",
        "both", "next", "last", "once", "away", "near", "deep", "heavy",
        # Overused mood/wrapper adjectives & UI boilerplate (keep real concepts like math, space, memory, book, witness!)
        "resonance", "resonances", "melancholy", "melancholic", "quiet", "quietly",
        "profound", "profoundly", "shared", "tone", "mood", "home", "youtube",
        "custom", "note", "notes", "studio", "copper", "assistant", "user", "slot",
        "spark", "corner", "added", "margin", "session", "exit", "forms", "total",
        "ticks", "window", "windows", "prose", "visit", "hung", "studied", "left",
        "tracks", "listened", "event", "events", "logged", "resident", "chose",
        "attached", "image", "images", "audio", "milestone", "sealed", "explored", "watched",
        "takeaway", "summary", "chat", "asked", "replied", "curiosity", "private", "thought",
        # Atelier room names & visit-log boilerplate (so Engram titles name what she MADE, not where she walked)
        "atelier", "uncaged", "visited", "bindery", "chapter", "chapters", "gallery", "library", "wing",
        "finished", "started", "written", "music", "chamber", "darkroom", "courtyard", "alcove", "glasshouse",
        "herbarium", "curio", "curios", "loom", "plinth", "typesetter", "printshop", "stage", "booth", "belfry",
        "radio", "dome", "window", "room", "rooms", "stop", "stops", "rollover", "rollovers", "continuous",
        "cache", "peak", "margin", "read", "listener", "composed", "hung", "studied", "polished", "canvas",
        "false", "none", "null",
    }
    counts: dict[str, int] = {}
    for it in items:
        raw_t = str(it.text or "")
        # Strip HTML session comments & system resonance wrappers before counting words!
        raw_t = re.sub(r"<!--[\s\S]*?-->", " ", raw_t)
        raw_t = re.sub(r"\[Session (?:Resonance|Mood)\s*/\s*Tone:[^\]]*\]", " ", raw_t, flags=re.IGNORECASE)
        raw_t = re.sub(r"Sealed session (?:resonance|mood) for\s+\"[^\"]*\"\s*:", " ", raw_t, flags=re.IGNORECASE)
        combined = f"{raw_t} {it.resonance}" if it.resonance else raw_t
        # Count distinct presence + capped term frequency per item so one long post doesn't drown the whole cycle
        item_counts: dict[str, int] = {}
        for w in re.findall(r"[a-zA-Z]{4,}", combined.lower()):
            if w in stop:
                continue
            item_counts[w] = min(3, item_counts.get(w, 0) + 1)
        for w, c in item_counts.items():
            counts[w] = counts.get(w, 0) + c
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    return [w for w, _ in ranked[:top_k]]


def evaluate_day_salience(
    items: list[FuelItem],
    blend_threshold: float = 0.28,
    engram_threshold: float = 0.72,
) -> SalienceDecision:
    """Decide autonomously whether to SKIP_SLEEP, BLEND_CORE, or CRYSTALLIZE_ENGRAM."""
    scored = [(score_fuel_item(it), it) for it in items]
    kept = [it for sc, it in scored if sc >= blend_threshold]
    if not kept:
        return SalienceDecision(
            action="SKIP_SLEEP",
            salience_score=max((sc for sc, _ in scored), default=0.0),
            selected_items=[],
            reason="Routine/low-surprise day — 0 weight updates needed (saved cleanly as episodic text only).",
        )

    peak_sc = max(sc for sc, _ in scored)
    avg_kept = sum(sc for sc, _ in scored if sc >= blend_threshold) / len(kept)
    any_explicit = any(it.resident_marked_milestone for it in kept)
    kws = extract_keywords(kept, top_k=8)

    if any_explicit or (peak_sc >= engram_threshold and len(kept) >= 2):
        title = " · ".join(kws[:3]).title() if kws else f"Engram {datetime.now(CET).strftime('%Y-%m-%d')}"
        return SalienceDecision(
            action="CRYSTALLIZE_ENGRAM",
            salience_score=round(peak_sc, 4),
            selected_items=kept,
            engram_title=title,
            engram_keywords=kws,
            reason=f"High-salience milestone detected (peak={peak_sc:.2f}, items={len(kept)}) — crystallize Permanent Engram + update Living Core.",
        )

    return SalienceDecision(
        action="BLEND_CORE",
        salience_score=round(avg_kept, 4),
        selected_items=kept,
        engram_keywords=kws,
        reason=f"Meaningful daily fuel (avg={avg_kept:.2f}, items={len(kept)}) — gentle Living Core EMA blend (0.85 old + 0.15 today).",
    )


def split_large_memory_items(items: list[FuelItem], max_bullets: int = 10) -> list[FuelItem]:
    """Split oversized Atelier MEMORY.md sections (>12 bullets) into ~10-bullet chunks + a separate Personal Note chunk,
    so salience isn't diluted and SDFT's per-record token cap never drops later rooms or the closing reflection."""
    out: list[FuelItem] = []
    for it in items:
        blocks: list[list[str]] = []
        for ln in (it.text or "").splitlines():
            if ln.lstrip().startswith("- ") or not blocks:
                blocks.append([ln])
            else:
                blocks[-1].append(ln)
        bullet_blocks = [b for b in blocks if b and b[0].lstrip().startswith("- ")]
        pre_blocks = [b for b in blocks if b and not b[0].lstrip().startswith("- ") and "".join(b).strip()]
        if it.source != "ai_corner" or len(bullet_blocks) <= max_bullets + 2:
            out.append(it)
            continue
        note_blocks = [b for b in bullet_blocks if "Personal Note" in b[0]]
        body_blocks = pre_blocks + [b for b in bullet_blocks if b not in note_blocks]
        for i in range(0, len(body_blocks), max_bullets):
            chunk = body_blocks[i:i + max_bullets]
            chunk_txt = "\n".join("\n".join(b) for b in chunk)
            out.append(FuelItem(
                source=it.source,
                text=chunk_txt,
                timestamp_cet=it.timestamp_cet,
                resident_marked_milestone=it.resident_marked_milestone and has_explicit_milestone(chunk_txt),
            ))
        if note_blocks:
            note_txt = "\n".join("\n".join(b) for b in note_blocks)
            out.append(FuelItem(
                source=it.source,
                text=note_txt,
                timestamp_cet=it.timestamp_cet,
                resident_marked_milestone=it.resident_marked_milestone and has_explicit_milestone(note_txt),
            ))
    return out


def harvest_resident_memory_fuel(studio_dir: Path, max_entries: int = 4) -> list[FuelItem]:
    """Harvest the most recent non-routine episode sections from a resident's MEMORY.md as candidate fuel."""
    mem = studio_dir / "MEMORY.md"
    if not mem.is_file():
        return []
    raw = mem.read_text(encoding="utf-8", errors="replace")
    sections = re.split(r"(?m)^##\s+", raw)[1:]
    # Strictly exclude persistent `## Core Summary` headers so they are never misread as fresh daily episodes!
    episode_sections = [
        sec for sec in sections
        if sec.strip() and not sec.strip().splitlines()[0].strip().lower().startswith("core summary")
    ]
    items: list[FuelItem] = []
    for sec in episode_sections[-max_entries:]:
        lines = sec.strip().splitlines()
        heading = lines[0].strip() if lines else ""
        body = "\n".join(lines[1:]).strip()
        if not body:
            continue
        m_ts = _TS_PREFIX_RE.search(heading)
        ts_norm = f"{m_ts.group(1)} CET" if m_ts else ""
        is_explicit_milestone = has_explicit_milestone(body)
        if DESKTOP_EPISODE_HEADING_RE.search(heading):
            ep_src = "memory_episode"
        elif AI_CORNER_MEM_RE.search(body) or AI_CORNER_MEM_RE.search(heading):
            ep_src = "ai_corner"
        else:
            ep_src = "reflection"
        items.append(FuelItem(
            source=ep_src,
            text=body,
            timestamp_cet=ts_norm,
            resident_marked_milestone=False if ROUTINE_PATTERNS.search(heading) else is_explicit_milestone,
        ))
    return items


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "Plutus"
    fuel = harvest_resident_memory_fuel(target)
    dec = evaluate_day_salience(fuel)
    print(json.dumps({
        "studio": target.name,
        "action": dec.action,
        "salience_score": dec.salience_score,
        "kept_items": len(dec.selected_items),
        "engram_title": dec.engram_title,
        "keywords": dec.engram_keywords,
        "reason": dec.reason,
    }, indent=2, ensure_ascii=False))
