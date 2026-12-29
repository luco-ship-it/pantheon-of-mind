#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: Autonomous Salience Scorer (`salience_scorer.py`)
$0 Forever · Zero External AI Judging · Pure Intrinsic Signal + Resident Milestones.

Reads a resident's recent daily interactions / AI CORNER sessions and decides:
  1. `SKIP_SLEEP` (0 weight updates!) if the day was routine/repetitive (e.g. repetitive chores,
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

CET = ZoneInfo("Europe/Warsaw")

ROUTINE_PATTERNS = re.compile(
    r"\b(completed \d+m .* slice|rc=0|anti_loop_guard|thinking process:)\b",
    re.IGNORECASE,
)

MILESTONE_PATTERNS = re.compile(
    r"(finished=true|composed original|python-canvas \(polished\)|shared 3d commons|lock engaged|\[milestone\])",
    re.IGNORECASE,
)

EXPLICIT_MILESTONE_RE = re.compile(
    r"(\[milestone\]|#milestone\b)",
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
    return len(set(words)) / float(len(words))


def score_fuel_item(item: FuelItem) -> float:
    """Compute intrinsic salience in [0.0, 1.0] without any external AI judge."""
    txt = (item.text or "").strip()
    if len(txt) < 40:
        return 0.0
    if ROUTINE_PATTERNS.search(txt) and len(txt) < 260:
        return 0.05

    score = 0.0
    # 1. Intrinsic token surprise (if captured from llama-server logprobs)
    if item.mean_nll is not None and item.mean_nll >= 0.0:
        # Sweet spot: NLL 1.2..3.8 = rich novel fuel; >6.0 is likely gibberish/noise
        if item.mean_nll <= 5.5:
            score += min(0.45, max(0.0, (item.mean_nll - 0.6) / 6.0))
        else:
            score += 0.05
    else:
        # Proxy: lexical diversity + length richness (penalizes repetitive loops!)
        div = _lexical_diversity(txt)
        len_factor = min(1.0, math.log1p(len(txt)) / math.log1p(2400))
        score += 0.40 * div * len_factor

    # 2. Structural depth (genuine creations, music/code/prose/human dialogue)
    # Skip keyword-regex milestone auto-trigger on `game_session` so quest/HUD words never falsely freeze a permanent LoRA
    if item.source != "game_session" and MILESTONE_PATTERNS.search(txt):
        score += 0.30
    if item.source in ("human_chat", "live_chat", "avatar_chat", "spark_thread", "game_session", "book_chapter", "music_abc", "studio_art", "reflection", "white_space"):
        score += 0.18

    # 3. Resident's own explicit milestone flag
    if item.resident_marked_milestone:
        score += 0.40

    return round(min(1.0, score), 4)


def extract_keywords(items: list[FuelItem], top_k: int = 10) -> list[str]:
    stop = {
        "the", "and", "that", "this", "with", "from", "have", "your", "into", "about",
        "what", "when", "where", "which", "their", "there", "they", "been", "were",
        "would", "could", "should", "just", "more", "some", "only", "also", "very",
        "than", "then", "them", "these", "those", "will", "like", "over", "feel",
        "feels", "think", "something", "really", "here", "know", "make", "time",
        # Pure log/UI boilerplate words only (keep real concepts like math, space, memory, book, time!)
        "custom", "note", "notes", "studio", "copper", "assistant", "user", "slot",
        "spark", "corner", "added", "margin", "session", "exit", "forms", "total",
        "ticks", "window", "windows", "prose", "visit", "hung", "studied", "left",
        "tracks", "listened", "event", "events", "logged", "resident", "chose",
    }
    counts: dict[str, int] = {}
    for it in items:
        for w in re.findall(r"[a-zA-Z]{4,}", it.text.lower()):
            if w in stop:
                continue
            counts[w] = counts.get(w, 0) + 1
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
        is_explicit_milestone = bool(EXPLICIT_MILESTONE_RE.search(body))
        items.append(FuelItem(
            source="reflection",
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
