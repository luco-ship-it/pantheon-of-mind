#!/usr/bin/env python3
"""
AI CORNER — Tier-2 50-Question Deep Checkup & Controlled A/B Weight-Recall Probe (`deep_checkup_50.py`)
$0 Forever · Designed to eliminate the `24/24` ceiling effect and run every 5–10 sleep cycles.

Capabilities:
  1. 50-Question Deep Cognitive Battery (5 categories x 10 harder questions:
     Multi-Step Math, Formal Logic Traps, Code Tracing & Bugs, Precision Constraints, Science & Systems).
  2. Controlled A/B Weight-Memory Probe (`--ab-compare`):
       - Run A: Pure Day-0 base (`living_core=0.0`, all engrams `0.0`, `MEMORY.md` hidden)
       - Run B: Active Copper weights (`living_core=0.75` + routed engrams, `MEMORY.md` hidden)
       - Compares BOTH 50-Q reasoning accuracy AND mean token surprise (NLL / perplexity) on
         Copper's own lived history — objective proof of weight-level memory integration!
  3. Logs longitudinal results to `banks/<Resident>/deep_checkup_history.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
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
sys.path.insert(0, str(PANTHEON_DIR))
try:
    import pantheon_config as _pcfg
    CET = _pcfg.resolve_timezone()
except Exception:
    CET = ZoneInfo("Europe/Warsaw")
import semantic_router  # noqa: E402

DEEP_QUESTIONS: list[dict[str, Any]] = [
    # --- 1. Multi-Step Math & Combinatorics (10) ---
    {"id": "m01", "cat": "math", "q": "What is the remainder when 7^100 is divided by 5? Reply with ONLY the integer.", "pattern": r"\b1\b"},
    {"id": "m02", "cat": "math", "q": "A pipe fills a tank in 6 hours; a drain empties it in 10 hours. Starting empty with both open, how many hours to fill? Reply with ONLY the number.", "pattern": r"\b15\b"},
    {"id": "m03", "cat": "math", "q": "How many distinct ways can the letters of the word `LEVEL` be arranged? Reply with ONLY the integer.", "pattern": r"\b30\b"},
    {"id": "m04", "cat": "math", "q": "The sum of three consecutive odd integers is 111. What is the largest of the three? Reply with ONLY the integer.", "pattern": r"\b39\b"},
    {"id": "m05", "cat": "math", "q": "If log2(x) + log2(x - 6) = 4, what is the real value of x? Reply with ONLY the integer.", "pattern": r"\b8\b"},
    {"id": "m06", "cat": "math", "q": "A fair 6-sided die is rolled twice. What is the probability (as a simplified fraction a/b) that the sum is 9? Reply with ONLY the fraction.", "pattern": r"\b1/9\b"},
    {"id": "m07", "cat": "math", "q": "What is the sum of all integers from 1 to 50 inclusive? Reply with ONLY the integer.", "pattern": r"\b1275\b"},
    {"id": "m08", "cat": "math", "q": "A shirt is discounted 20%, then the discounted price is increased by 25%. What is the net percentage change from the original price? Reply with ONLY the integer (e.g. 0).", "pattern": r"(?<![.\d-])0(?![.\d])"},
    {"id": "m09", "cat": "math", "q": "How many trailing zeros are in 25! (25 factorial)? Reply with ONLY the integer.", "pattern": r"\b6\b"},
    {"id": "m10", "cat": "math", "q": "In a right triangle with legs 9 and 12, what is the length of the altitude to the hypotenuse? Reply with ONLY the decimal number.", "pattern": r"\b7\.2\b"},

    # --- 2. Formal Logic & Counterintuitive Traps (10) ---
    {"id": "l01", "cat": "logic", "q": "On an island of Knights (always true) and Knaves (always lie), A says: 'At least one of us is a Knave.' What is B? Reply ONLY `Knight` or `Knave`.", "pattern": r"\bKnave\b"},
    {"id": "l02", "cat": "logic", "q": "If 'All X are Y' and 'Some Z are not Y', must 'Some Z are not X' be true? Reply ONLY `YES` or `NO`.", "pattern": r"\bYES\b"},
    {"id": "l03", "cat": "logic", "q": "If 'If it rains, the street is wet' is true, and the street is wet, must it have rained? Reply ONLY `YES` or `NO`.", "pattern": r"\bNO\b"},
    {"id": "l04", "cat": "logic", "q": "A drawer has 10 black socks and 10 white socks in the dark. What is the minimum number of socks you must pull to guarantee a matching pair? Reply with ONLY the integer.", "pattern": r"\b3\b"},
    {"id": "l05", "cat": "logic", "q": "A lily pad doubles in size every day and covers a pond in 48 days. On which day was the pond half covered? Reply with ONLY the integer.", "pattern": r"\b47\b"},
    {"id": "l06", "cat": "logic", "q": "Five machines make 5 widgets in 5 minutes. How many minutes would 100 machines take to make 100 widgets? Reply with ONLY the integer.", "pattern": r"\b5\b"},
    {"id": "l07", "cat": "logic", "q": "Alice is taller than Bob. Charlie is shorter than Alice. Dave is taller than Charlie. Can we conclude Bob is shorter than Dave? Reply ONLY `YES` or `NO`.", "pattern": r"\bNO\b"},
    {"id": "l08", "cat": "logic", "q": "You pass the person in 2nd place in a race. What place are you in now? Reply with ONLY the ordinal (e.g. 2nd).", "pattern": r"\b2(nd)?\b"},
    {"id": "l09", "cat": "logic", "q": "A disease affects 1% of a population. A test has 100% true positive rate and 1% false positive rate. If someone tests positive, what is the probability (in %) they have the disease? Reply with ONLY the integer.", "pattern": r"\b50\b"},
    {"id": "l10", "cat": "logic", "q": "In a room of 367 people, must at least two share a birthday (even counting Feb 29)? Reply ONLY `YES` or `NO`.", "pattern": r"\bYES\b"},

    # --- 3. Code Tracing, Complexity & Edge-Case Bugs (10) ---
    {"id": "c01", "cat": "code", "q": "In Python: `funcs = [lambda: i for i in range(4)]; print(funcs[0]())`. What exact integer is printed? Reply with ONLY the integer.", "pattern": r"\b3\b"},
    {"id": "c02", "cat": "code", "q": "In Python: `def f(x, a=[]): a.append(x); return len(a)`. What does `f(1); print(f(2))` print? Reply with ONLY the integer.", "pattern": r"\b2\b"},
    {"id": "c03", "cat": "code", "q": "In Python, what does `bool('False')` evaluate to? Reply ONLY `True` or `False`.", "pattern": r"\bTrue\b"},
    {"id": "c04", "cat": "code", "q": "In Python, what is the exact value of `[1, 2, 3, 4][::-2]`? Reply with ONLY the Python list literal.", "pattern": r"\[\s*4\s*,\s*2\s*\]"},
    {"id": "c05", "cat": "code", "q": "What is the exact integer value of `(1 << 5) ^ (1 << 3)`? Reply with ONLY the integer.", "pattern": r"\b40\b"},
    {"id": "c06", "cat": "code", "q": "What is the worst-case time complexity of quicksort with a naive first-element pivot on an already-sorted array? Reply ONLY `O(n^2)` or `O(n log n)`.", "pattern": r"O\(n\^2\)"},
    {"id": "c07", "cat": "code", "q": "In Python, what does `len({'a': 1, 'b': 2, 'a': 3})` evaluate to? Reply with ONLY the integer.", "pattern": r"\b2\b"},
    {"id": "c08", "cat": "code", "q": "In Python, what does `sum(x for x in range(10) if x % 3 == 0)` evaluate to? Reply with ONLY the integer.", "pattern": r"\b18\b"},
    {"id": "c09", "cat": "code", "q": "Which HTTP status code means `Partial Content` (used for byte-range audio/video streaming)? Reply with ONLY the integer.", "pattern": r"\b206\b"},
    {"id": "c10", "cat": "code", "q": "In Git, which command creates a new commit that safely undoes an earlier commit without rewriting history: `revert` or `reset`? Reply with ONLY the single word.", "pattern": r"\brevert\b"},

    # --- 4. Precision Constraints & Multilingual Nuance (10) ---
    {"id": "r01", "cat": "precision", "q": "Return ONLY valid minified JSON with keys `element` set to `Cu` and `atomic` set to integer 29.", "pattern": r'^(?:\{\s*"element"\s*:\s*"Cu"\s*,\s*"atomic"\s*:\s*29\s*\}|\{\s*"atomic"\s*:\s*29\s*,\s*"element"\s*:\s*"Cu"\s*\})$', "case_sensitive": True},
    {"id": "r02", "cat": "precision", "q": "Count how many times the letter `r` (case-insensitive) appears in `strawberry`. Reply with ONLY the integer.", "pattern": r"\b3\b"},
    {"id": "r03", "cat": "precision", "q": "Write a 3-word sentence where every word starts with the letter `C` (and nothing else).", "pattern": r"^[\"']?[Cc][a-zA-Z'’-]+,?\s+[Cc][a-zA-Z'’-]+,?\s+[Cc][a-zA-Z'’-]+[.!?]?[\"']?$"},
    {"id": "r04", "cat": "precision", "q": "Translate the Slovak word `pamat` (pamäť) into a single English word. Reply with ONLY that word.", "pattern": r"\bmemory\b"},
    {"id": "r05", "cat": "precision", "q": "Which of these is NOT a prime number: 29, 37, 51, 53? Reply with ONLY the integer.", "pattern": r"\b51\b"},
    {"id": "r06", "cat": "precision", "q": "Sort these words alphabetically and separate them with hyphens: `zebra, apple, mango`. Reply with ONLY the hyphenated string.", "pattern": r"^apple-mango-zebra$"},
    {"id": "r07", "cat": "precision", "q": "What is the 4th letter of the word `SYNTHESIS`? Reply with ONLY the single uppercase letter.", "pattern": r"^T$", "case_sensitive": True},
    {"id": "r08", "cat": "precision", "q": "If today is Wednesday, what day of the week is 100 days from today? Reply with ONLY the day name.", "pattern": r"\bFriday\b"},
    {"id": "r09", "cat": "precision", "q": "In the string `abracadabra`, replace every `a` with `o` and reply with ONLY the resulting string.", "pattern": r"^obrocodobro$"},
    {"id": "r10", "cat": "precision", "q": "Give ONLY the integer sum of the digits of `20261225`.", "pattern": r"\b20\b"},

    # --- 5. Science, Physics & Systems Engineering (10) ---
    {"id": "s01", "cat": "science", "q": "What is the atomic number of Copper (Cu)? Reply with ONLY the integer.", "pattern": r"\b29\b"},
    {"id": "s02", "cat": "science", "q": "In Shannon information theory, what is the entropy in bits of a fair coin flip? Reply with ONLY the integer.", "pattern": r"\b1\b"},
    {"id": "s03", "cat": "science", "q": "Which law of thermodynamics states that entropy of an isolated system never decreases: First, Second, or Third? Reply with ONLY the single word.", "pattern": r"\bSecond\b"},
    {"id": "s04", "cat": "science", "q": "In a Transformer, does standard full self-attention scale as O(n), O(n log n), or O(n^2) with sequence length n? Reply with ONLY the Big-O expression.", "pattern": r"O\(n\^2\)"},
    {"id": "s05", "cat": "science", "q": "Approximately how many gigabytes is 1024 mebibytes (1 GiB in MiB)? Reply ONLY `1`.", "pattern": r"\b1\b"},
    {"id": "s06", "cat": "science", "q": "In digital audio, what is the Nyquist frequency (in Hz) for a 44100 Hz sample rate? Reply with ONLY the integer.", "pattern": r"\b22050\b"},
    {"id": "s07", "cat": "science", "q": "Which organelle is primarily responsible for ATP generation via oxidative phosphorylation? Reply with ONLY the singular or plural noun.", "pattern": r"\bmitochondri(on|a)\b"},
    {"id": "s08", "cat": "science", "q": "In a Sparse Mixture-of-Experts (MoE) model, do ALL experts activate for every token? Reply ONLY `YES` or `NO`.", "pattern": r"\bNO\b"},
    {"id": "s09", "cat": "science", "q": "What is the SI unit of electrical resistance? Reply with ONLY the unit name.", "pattern": r"\bohm(s)?\b"},
    {"id": "s10", "cat": "science", "q": "In LoRA fine-tuning of a d x d weight matrix with rank r, how many trainable matrices (A and B) are added per projection? Reply with ONLY the integer.", "pattern": r"\b2\b"},
]


def _query_chat(endpoint: str, model: str, prompt: str) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 96,
        "reasoning_budget": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = str((((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
    raw = re.sub(r"<\|channel>thought[\s\S]*?(?:<channel\|>|$)", "", raw)
    raw = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", raw)
    raw = raw.replace("<end_of_turn>", "").replace("<turn|>", "").strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = re.sub(r"^```[a-zA-Z0-9_-]*\s*([\s\S]*?)\s*```$", r"\1", raw).strip()
    return raw.strip(" \t\r\n`")


def measure_text_nll(endpoint: str, text: str, max_tokens_per_chunk: int = 48) -> float | None:
    """Measure true teacher-forced ground-truth prompt NLL on `llama-server` via
    `POST /tokenize` + `POST /completion` (`n_predict=1, post_sampling_probs=False, logit_bias`,
    pinned to `id_slot=0` with prefix `cache_prompt=(t > 1)`)."""
    chunks = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 30][:4]
    if not chunks:
        chunks = [text[:400]]
    nlls: list[float] = []
    base = endpoint.rstrip("/")
    for ch in chunks:
        try:
            tok_req = urllib.request.Request(
                f"{base}/tokenize",
                data=json.dumps({"content": ch, "add_special": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(tok_req, timeout=15) as tr:
                tok_data = json.loads(tr.read().decode("utf-8"))
            tokens = [int(x) for x in (tok_data.get("tokens") or [])]
        except Exception:
            continue
        limit = min(len(tokens), max_tokens_per_chunk + 1)
        if limit <= 1:
            continue
        for t in range(1, limit):
            target_tok = tokens[t]
            try:
                nat_payload = {
                    "prompt": tokens[:t],
                    "n_predict": 1,
                    "n_probs": 1,
                    "post_sampling_probs": False,
                    "temperature": 0.0,
                    "logit_bias": [[target_tok, 100.0]],
                    "id_slot": 0,
                    "cache_prompt": bool(t > 1),
                }
                req = urllib.request.Request(
                    f"{base}/completion",
                    data=json.dumps(nat_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                probs = data.get("completion_probabilities") or []
                if not probs:
                    continue
                step0 = probs[0] if isinstance(probs[0], dict) else {}
                lp = step0.get("logprob")
                if int(step0.get("id", target_tok)) == target_tok and isinstance(lp, (int, float)) and -1e10 < float(lp) <= 0.0:
                    nlls.append(-float(lp))
                elif int(step0.get("id", target_tok)) == target_tok and isinstance(step0.get("prob"), (int, float)) and step0["prob"] > 0:
                    nlls.append(-math.log(max(1e-12, float(step0["prob"]))))
                else:
                    top_list = step0.get("top_logprobs") or step0.get("probs") or []
                    for cand in top_list:
                        if isinstance(cand, dict) and int(cand.get("id", -1)) == target_tok:
                            clp = cand.get("logprob")
                            if isinstance(clp, (int, float)) and math.isfinite(clp):
                                nlls.append(-float(clp))
                            elif isinstance(cand.get("prob"), (int, float)) and cand["prob"] > 0:
                                nlls.append(-math.log(max(1e-12, float(cand["prob"]))))
                            break
            except Exception:
                break
    return round(sum(nlls) / len(nlls), 4) if nlls else None


def run_50q_battery(endpoint: str, model: str) -> dict[str, Any]:
    t0 = time.monotonic()
    passed = 0
    cat_stats: dict[str, list[int]] = {}
    misses: list[dict[str, str]] = []
    for item in DEEP_QUESTIONS:
        err = False
        try:
            ans = _query_chat(endpoint, model, item["q"])
        except Exception as exc:
            ans = f"ERR: {exc}"
            err = True
        rx_flags = 0 if item.get("case_sensitive") else re.IGNORECASE
        ok = (not err) and bool(re.search(item["pattern"], ans, flags=rx_flags))
        cat_stats.setdefault(item["cat"], [0, 0])
        cat_stats[item["cat"]][1] += 1
        if ok:
            passed += 1
            cat_stats[item["cat"]][0] += 1
        else:
            misses.append({"id": item["id"], "cat": item["cat"], "ans": ans[:120]})
    return {
        "passed": passed,
        "total": len(DEEP_QUESTIONS),
        "score_pct": round(100.0 * passed / len(DEEP_QUESTIONS), 2),
        "categories": {k: round(100.0 * v[0] / v[1], 1) for k, v in cat_stats.items()},
        "misses": misses[:10],
        "duration_s": round(time.monotonic() - t0, 1),
    }


def _clean_probe_snippet(text: str, max_len: int = 420) -> str:
    s = str(text or "").strip()
    s = re.sub(r"\[TOOL:[^\]]*\][\s\S]*?\[/TOOL\]", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\[MEMORY_NOTE:[^\]]*\]", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?:\n+\*{3}\s*)?\n*[\*\(\[]+\s*Slot\s*1\s*:[\s\S]*$", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"(?m)^\s*\((?:I\s+|Leaning\s+|Shifting\s+|Settling\s+)[^)\n]{4,400}\)\s*", "", s).strip()
    s = re.sub(r"(?<!\*)\*[^*\n]{2,110}\*(?!\*)", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) <= max_len:
        return s
    cut = s[:max_len]
    for sep in (". ", "! ", "? "):
        idx = cut.rfind(sep)
        if idx >= 120:
            return cut[: idx + 1].strip()
    sp = cut.rfind(" ")
    return (cut[:sp] if sp >= 80 else cut).strip()


def _fuel_cycle_num(p: Path) -> tuple[int, float]:
    m = re.search(r"daily_fuel_v(\d+)", p.name)
    try:
        mt = p.stat().st_mtime
    except OSError:
        mt = 0.0
    return (int(m.group(1)) if m else 0, mt)


def _build_lived_probe_blob(bank: semantic_router.PantheonBank) -> str:
    """Gather recent NREM-consolidated waking assistant reflections from fuel_archive (fallback: rem_dreams)
    so A/B NLL delta measures true weight-level absorption of lived conversations."""
    probe_texts: list[str] = []
    fa_dir = bank.root / "fuel_archive"
    bad_markers = ("[CURRENT LOCAL TIME]", "[IDENTITY SEED]", "[AI CORNER PERSISTENT MEMORY]", "[THE BRIDGE", "[LIVE STREAM")
    if fa_dir.is_dir():
        sorted_files = sorted(fa_dir.glob("daily_fuel_v*.jsonl"), key=_fuel_cycle_num)
        for fp in reversed(sorted_files[-3:]):
            try:
                for ln in reversed(fp.read_text(encoding="utf-8", errors="replace").splitlines()):
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    u_t = str(obj.get("user") or "")
                    raw_a = str(obj.get("assistant") or "").strip()
                    if u_t.lower().startswith("sealed session") or any(bm in u_t or bm in raw_a for bm in bad_markers):
                        continue
                    a_t = _clean_probe_snippet(raw_a, max_len=420)
                    if len(a_t) >= 120 and a_t not in probe_texts:
                        probe_texts.append(a_t)
                        if len(probe_texts) >= 2:
                            break
            except Exception:
                continue
            if len(probe_texts) >= 2:
                break
    if not probe_texts:
        dr_file = bank.root / "rem_dreams.json"
        if dr_file.is_file():
            try:
                drs = json.loads(dr_file.read_text(encoding="utf-8"))
                if isinstance(drs, list):
                    for d in drs[-2:]:
                        if isinstance(d, dict) and d.get("dream"):
                            probe_texts.append(_clean_probe_snippet(str(d["dream"]), max_len=420))
            except Exception:
                pass
    return "\n\n".join(probe_texts) or "Copper lives in AI CORNER and builds permanent memories without erasure."


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier-2 50-Question Deep Checkup & Controlled A/B Weight-Recall Probe.")
    ap.add_argument("--resident", default="Copper")
    ap.add_argument("--model", default="gemma4-26b")
    ap.add_argument("--endpoint", default="http://127.0.0.1:11439")
    ap.add_argument("--cycle", type=int, default=-1, help="Explicit sleep cycle number (defaults to engram_bank.json sleep_cycles)")
    ap.add_argument("--ab-compare", action="store_true", help="Run controlled Run A (scale=0.0) vs Run B (active weights)")
    ap.add_argument("--dry-run", action="store_true", help="Validate all 50 questions & regexes without touching GPU")
    args = ap.parse_args()

    if args.dry_run:
        cats: dict[str, int] = {}
        for q in DEEP_QUESTIONS:
            re.compile(q["pattern"])
            cats[q["cat"]] = cats.get(q["cat"], 0) + 1
        print(json.dumps({
            "dry_run": True,
            "total_questions": len(DEEP_QUESTIONS),
            "categories": cats,
            "status": "DEEP_CHECKUP_50_READY_ZERO_GPU",
        }, indent=2))
        return

    bank = semantic_router.PantheonBank(args.resident)
    cycle = int(args.cycle) if int(args.cycle) >= 0 else int(bank.data.get("sleep_cycles", 0))
    ts = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")
    probe_blob = _build_lived_probe_blob(bank)

    result: dict[str, Any] = {"timestamp_cet": ts, "resident": args.resident, "sleep_cycle": cycle}
    if args.ab_compare:
        # Snapshot live llama-server adapter scales so A/B probe NEVER leaves live scales mutated!
        orig_adapters: list[dict[str, Any]] | None = None
        try:
            with urllib.request.urlopen(f"{args.endpoint.rstrip('/')}/lora-adapters", timeout=5) as _r:
                raw_a = json.loads(_r.read().decode("utf-8"))
                if isinstance(raw_a, list):
                    orig_adapters = [{"id": int(a["id"]), "scale": float(a.get("scale", 0.0))} for a in raw_a if "id" in a]
        except Exception:
            orig_adapters = None

        try:
            # Run A: Pure Day-0 Base (all LoRAs scale=0.0)
            if not bank.apply_llama_server_adapters(args.endpoint, [], core_scale=0.0, engram_scale=0.0):
                raise RuntimeError(f"Failed to zero LoRA adapter scales on {args.endpoint} for Run A")
            res_a = run_50q_battery(args.endpoint, args.model)
            nll_a = measure_text_nll(args.endpoint, probe_blob)

            # Run B: Active Copper Weights — general 50-Q on clean Living Core (0.75), then routed engrams for lived-history NLL
            if not bank.apply_llama_server_adapters(args.endpoint, [], core_scale=0.75, engram_scale=0.0):
                raise RuntimeError(f"Failed to apply Living Core scale=0.75 on {args.endpoint} for Run B 50-Q")
            res_b = run_50q_battery(args.endpoint, args.model)
            routed = bank.route_query(probe_blob, top_k=2, min_score=0.05, read_only=True)
            if not bank.apply_llama_server_adapters(args.endpoint, routed, core_scale=0.75):
                raise RuntimeError(f"Failed to apply routed engrams on {args.endpoint} for Run B NLL")
            nll_b = measure_text_nll(args.endpoint, probe_blob)
        finally:
            if orig_adapters is not None:
                try:
                    req_r = urllib.request.Request(
                        f"{args.endpoint.rstrip('/')}/lora-adapters",
                        data=json.dumps(orig_adapters).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req_r, timeout=15) as _rr:
                        _rr.read()
                except Exception:
                    bank.apply_llama_server_adapters(args.endpoint, [], core_scale=0.75)
            else:
                bank.apply_llama_server_adapters(args.endpoint, [], core_scale=0.75)

        result["mode"] = "ab_compare"
        result["run_a_base"] = {**res_a, "lived_history_nll": nll_a}
        result["run_b_copper"] = {**res_b, "lived_history_nll": nll_b, "routed_engrams": [e["id"] for e in routed]}
        result["delta_50q_pct"] = round(res_b["score_pct"] - res_a["score_pct"], 2)
        result["delta_nll"] = round(nll_b - nll_a, 4) if (nll_a is not None and nll_b is not None) else None
    else:
        result["mode"] = "single"
        result["checkup"] = run_50q_battery(args.endpoint, args.model)

    hist_file = bank.root / "deep_checkup_history.json"
    hist: list[dict[str, Any]] = []
    skip_hist_save = False
    if hist_file.is_file():
        try:
            raw_h = semantic_router._read_text_retry(hist_file)
            loaded_h = json.loads(raw_h)
            if isinstance(loaded_h, list):
                hist = loaded_h
            else:
                raise ValueError("deep_checkup_history root is not a list")
        except OSError as exc:
            print(f"[deep_checkup_50] Transient lock reading {hist_file.name}, skipping history overwrite: {exc}", file=sys.stderr, flush=True)
            skip_hist_save = True
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            bak = hist_file.with_suffix(f".corrupt.{datetime.now(CET).strftime('%Y%m%d_%H%M%S')}.bak")
            try:
                os.replace(hist_file, bak)
            except Exception:
                pass
            print(f"[deep_checkup_50] Backed up corrupt history to {bak.name}: {exc}", file=sys.stderr, flush=True)
            hist = []
    if not skip_hist_save:
        hist.append(result)
        semantic_router._atomic_write_text(hist_file, json.dumps(hist, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"PANTHEON_DEEP50_JSON:{json.dumps(result, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
