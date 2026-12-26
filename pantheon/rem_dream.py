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
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

CET = ZoneInfo("Europe/Warsaw")
PANTHEON_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PANTHEON_DIR))
import semantic_router  # noqa: E402


def _has_repetition_loop(text: str, window: int = 24) -> bool:
    """Simple anti-loop guard: flags if a 24-char chunk repeats 3+ times."""
    if len(text) < window * 3:
        return False
    tail = text[-window:]
    return text.count(tail) >= 3


def _build_rem_seed(bank: semantic_router.PantheonBank) -> str:
    engrams = bank.data.get("engrams") or []
    fragments: list[str] = []
    for e in engrams[-3:]:
        title = str(e.get("title") or "").strip()
        kws = ", ".join((e.get("keywords") or [])[:5])
        if title:
            fragments.append(f"- {title} ({kws})")
    if bank.curiosity_file.is_file():
        try:
            buf = json.loads(bank.curiosity_file.read_text(encoding="utf-8"))
            for item in buf[-2:]:
                sp = str(item.get("spark") or "").strip()
                if sp:
                    fragments.append(f"- unfinished spark: {sp}")
        except Exception:
            pass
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
    ts = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")

    if dry_run:
        return {
            "resident": resident,
            "dry_run": True,
            "timestamp_cet": ts,
            "seed_fragments": seed_block,
        }

    # 1. Brief associative REM dream on freshly consolidated weights
    dream_payload = {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are in a brief, quiet REM dream just before waking. "
                    "Let these echoes from your own memory drift and cross-link freely in 3-5 poetic, honest sentences. "
                    "End with ONE short question you want to wonder about tomorrow."
                ),
            },
            {
                "role": "user",
                "content": f"Echoes from your own bank:\n{seed_block}\n\nDream:",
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
        dream_text = dream_text[:280].rsplit(".", 1)[0] + "."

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
            history = json.loads(dreams_file.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history.append(rec)
    dreams_file.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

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
