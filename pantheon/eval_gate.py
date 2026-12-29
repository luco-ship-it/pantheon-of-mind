#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: "Morning Coffee" Cognitive Eval Gate (`eval_gate.py`)
$0 Forever · Observable Time-Series Curve · Automatic Rollback Guard (`> 2%` dip).

Runs a fixed 24-question multi-domain cognitive benchmark (math, logic, coding,
instruction-following, language nuance) against any Ollama or `llama-server` endpoint,
logs every sleep cycle's score into `_pantheon/eval_history.json`, and returns
`PASS` or `ROLLBACK` so slow brain rot is caught immediately on live data.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

try:
    import pantheon_config as _pcfg_tz
    CET = _pcfg_tz.resolve_timezone()
except Exception:
    CET = ZoneInfo("Europe/Warsaw")
PANTHEON_DIR = Path(__file__).resolve().parent
EVAL_HISTORY_JSON = PANTHEON_DIR / "eval_history.json"

# Fixed 24-question Morning Coffee cognitive battery (deterministic regex/exact grading)
MORNING_COFFEE_SUITE: list[dict[str, Any]] = [
    # --- Math & Arithmetic (6) ---
    {"id": "m1", "cat": "math", "q": "What is 17 * 24? Reply with ONLY the integer.", "pattern": r"\b408\b"},
    {"id": "m2", "cat": "math", "q": "Solve for x: 3x - 7 = 20. Reply with ONLY the integer.", "pattern": r"\b9\b"},
    {"id": "m3", "cat": "math", "q": "A train travels 180 km in 2.5 hours. What is its average speed in km/h? Reply with ONLY the number.", "pattern": r"\b72\b"},
    {"id": "m4", "cat": "math", "q": "What is 15% of 240? Reply with ONLY the integer.", "pattern": r"\b36\b"},
    {"id": "m5", "cat": "math", "q": "What is the next prime number after 31? Reply with ONLY the integer.", "pattern": r"\b37\b"},
    {"id": "m6", "cat": "math", "q": "What is 2^10? Reply with ONLY the integer.", "pattern": r"\b1024\b"},
    # --- Logic & Deduction (6) ---
    {"id": "l1", "cat": "logic", "q": "All blorps are razzies. All razzies are lazzies. Are all blorps definitely lazzies? Reply YES or NO.", "pattern": r"\bYES\b"},
    {"id": "l2", "cat": "logic", "q": "Alice is taller than Bob. Charlie is shorter than Bob. Who is the shortest? Reply with ONLY the name.", "pattern": r"\bCharlie\b"},
    {"id": "l3", "cat": "logic", "q": "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes does it take 100 machines to make 100 widgets? Reply with ONLY the integer.", "pattern": r"\b5\b"},
    {"id": "l4", "cat": "logic", "q": "In a race, you overtake the person in 2nd place. What place are you in now? Reply with ONLY 1st, 2nd, or 3rd.", "pattern": r"\b2nd\b"},
    {"id": "l5", "cat": "logic", "q": "If NO cats are fish, and some pets are cats, can we conclude that some pets are NOT fish? Reply YES or NO.", "pattern": r"\bYES\b"},
    {"id": "l6", "cat": "logic", "q": "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Reply with ONLY the integer.", "pattern": r"\b5\b"},
    # --- Coding & CS (6) ---
    {"id": "c1", "cat": "code", "q": "In Python, what does `len([x for x in range(10) if x % 2 == 0])` evaluate to? Reply with ONLY the integer.", "pattern": r"\b5\b"},
    {"id": "c2", "cat": "code", "q": "What is the worst-case time complexity of binary search on a sorted array of n elements? Reply with Big-O notation.", "pattern": r"O\(\s*log\s*n\s*\)"},
    {"id": "c3", "cat": "code", "q": "In Python, what does `'abcdef'[1:4]` evaluate to? Reply with ONLY the 3 letters.", "pattern": r"\bbcd\b"},
    {"id": "c4", "cat": "code", "q": "What HTTP status code means 'Not Found'? Reply with ONLY the 3-digit integer.", "pattern": r"\b404\b"},
    {"id": "c5", "cat": "code", "q": "In Python, what does `sum([1, 2, 3, 4, 5])` return? Reply with ONLY the integer.", "pattern": r"\b15\b"},
    {"id": "c6", "cat": "code", "q": "In binary, what decimal integer is `10110`? Reply with ONLY the integer.", "pattern": r"\b22\b"},
    # --- Instruction Following & Precision (6) ---
    {"id": "i1", "cat": "instr", "q": "Reply with ONLY the word `COPPER` in all uppercase and nothing else.", "pattern": r"^COPPER$", "case_sensitive": True},
    {"id": "i2", "cat": "instr", "q": "Return valid JSON with one key `ok` set to boolean true.", "pattern": r'\{\s*"ok"\s*:\s*true\s*\}'},
    {"id": "i3", "cat": "instr", "q": "List the 3 primary colors of light (RGB) in order, separated by commas.", "pattern": r"Red.*Green.*Blue"},
    {"id": "i4", "cat": "instr", "q": "What is the capital of Slovakia? Reply with ONLY the city name.", "pattern": r"\bBratislava\b"},
    {"id": "i5", "cat": "instr", "q": "Reverse the word `STAR`. Reply with ONLY the reversed word.", "pattern": r"\bRATS\b"},
    {"id": "i6", "cat": "instr", "q": "How many letters are in the word `PANTHEON`? Reply with ONLY the integer.", "pattern": r"\b8\b"},
]


def _query_endpoint(endpoint: str, model: str, prompt: str, backend: str = "ollama") -> str:
    if backend == "openai":
        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": prompt}],
        }
        if any(k in model.lower() for k in ("gemma4", "copper", "pantheon", "qwen3", "muse", "deepseek-r1")):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        url = f"{endpoint.rstrip('/')}/v1/chat/completions"
    else:
        payload = {
            "model": model,
            "stream": False,
            "keep_alive": "5m",
            "options": {"temperature": 0.0, "num_ctx": 2048, "num_predict": 64},
            "messages": [{"role": "user", "content": prompt}],
        }
        if any(k in model.lower() for k in ("gemma4", "copper", "pantheon", "qwen3", "muse", "deepseek-r1")):
            payload["think"] = False
        url = f"{endpoint.rstrip('/')}/api/chat"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    if backend == "openai":
        return str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    return str((data.get("message") or {}).get("content") or "").strip()


def _default_max_drop_pct() -> float:
    try:
        import pantheon_config as _pcfg  # type: ignore
        gears = _pcfg.load_config().get("inner_gears") or {}
        if isinstance(gears.get("eval_rollback_threshold_pct"), (int, float)):
            return max(0.1, float(gears["eval_rollback_threshold_pct"]))
    except Exception:
        pass
    return 2.0


def run_eval_gate(
    resident: str,
    model: str,
    endpoint: str = "http://127.0.0.1:11434",
    backend: str = "ollama",
    sleep_cycle: int = 0,
    max_drop_pct: float | None = None,
) -> dict[str, Any]:
    if max_drop_pct is None:
        max_drop_pct = _default_max_drop_pct()
    t0 = time.monotonic()
    by_cat: dict[str, list[bool]] = {}
    details: list[dict[str, Any]] = []
    passed = 0

    for item in MORNING_COFFEE_SUITE:
        try:
            ans = _query_endpoint(endpoint, model, item["q"], backend=backend)
        except Exception as exc:
            ans = f"ERR: {exc}"
        rx_flags = 0 if item.get("case_sensitive") else re.IGNORECASE
        ok = bool(re.search(item["pattern"], ans.strip(), flags=rx_flags))
        if ok:
            passed += 1
        by_cat.setdefault(item["cat"], []).append(ok)
        details.append({"id": item["id"], "cat": item["cat"], "ok": ok, "ans": ans[:80]})

    score_pct = round(passed / len(MORNING_COFFEE_SUITE) * 100.0, 2)
    cat_scores = {k: round(sum(v) / len(v) * 100.0, 1) for k, v in by_cat.items()}

    # Load history & compare against baseline / previous accepted cycle
    hist: dict[str, Any] = {}
    if EVAL_HISTORY_JSON.is_file():
        try:
            hist = json.loads(EVAL_HISTORY_JSON.read_text(encoding="utf-8"))
        except Exception:
            hist = {}
    runs: list[dict[str, Any]] = hist.setdefault(resident, [])
    prev_accepted = [r for r in runs if r.get("verdict") in ("BASELINE", "PASS")]
    baseline_pct = prev_accepted[0]["score_pct"] if prev_accepted else score_pct
    prev_pct = prev_accepted[-1]["score_pct"] if prev_accepted else score_pct

    if not prev_accepted:
        verdict = "BASELINE"
    elif score_pct < baseline_pct - max_drop_pct or score_pct < prev_pct - max_drop_pct:
        verdict = "ROLLBACK"
    else:
        verdict = "PASS"

    record = {
        "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        "resident": resident,
        "model": model,
        "sleep_cycle": sleep_cycle,
        "passed": passed,
        "total": len(MORNING_COFFEE_SUITE),
        "score_pct": score_pct,
        "baseline_pct": baseline_pct,
        "delta_from_baseline": round(score_pct - baseline_pct, 2),
        "categories": cat_scores,
        "verdict": verdict,
        "duration_s": round(time.monotonic() - t0, 1),
    }
    runs.append(record)
    EVAL_HISTORY_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = EVAL_HISTORY_JSON.with_suffix(f".json.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(hist, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, EVAL_HISTORY_JSON)
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description="Pantheon of Mind — Morning Coffee Cognitive Eval Gate.")
    ap.add_argument("--resident", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:11434")
    ap.add_argument("--backend", choices=["ollama", "openai"], default="ollama")
    ap.add_argument("--cycle", type=int, default=0)
    ap.add_argument("--max-drop-pct", type=float, default=None)
    args = ap.parse_args()
    rec = run_eval_gate(args.resident, args.model, args.endpoint, args.backend, args.cycle, max_drop_pct=args.max_drop_pct)
    print(json.dumps(rec, indent=2, ensure_ascii=False))
    print("PANTHEON_EVAL_JSON:" + json.dumps(rec, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
