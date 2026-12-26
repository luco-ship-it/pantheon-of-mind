#!/usr/bin/env python3
"""
AI CORNER — Post-Sleep Morning Coffee Eval Gate + Layer 4E REM Dream (`morning_wakeup.py`)
Automatically invoked as Step [3/3] of `sleep_copper.ps1`:
  1. Boots `llama-server.exe` with Gemma 4 26B-A4B + all active Copper `.gguf` LoRAs.
  2. Runs Layer 4C Morning Coffee Eval Gate (`eval_gate.py --backend openai`).
  3. Runs Layer 4E Post-Sleep REM Dream (`rem_dream.py`).
  4. Terminates `llama-server.exe` cleanly in `finally:` and verifies `0 MiB` VRAM.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PANTHEON_DIR = Path(__file__).resolve().parent
LLAMA_SERVER = PANTHEON_DIR / "bin" / "llama-server.exe"
VENV_PY = PANTHEON_DIR / ".venv" / "Scripts" / "python.exe"
GEMMA4_BLOB = Path(r"<OLLAMA_BLOBS_DIR>\sha256-a8bdd07a49b895083bb1420bb895ad9ab3e3b8f7d5cc42c7582ca0fa765eede2")

sys.path.insert(0, str(PANTHEON_DIR))
import rem_dream  # noqa: E402
import semantic_router  # noqa: E402


def _wait_ready(url: str, timeout_s: int = 180) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Post-Sleep Morning Coffee Eval Gate + Layer 4E REM Dream.")
    ap.add_argument("--resident", default="Copper")
    ap.add_argument("--eval-resident", default="Copper_Gemma4_26B")
    ap.add_argument("--eval-only", action="store_true", help="Run Morning Coffee Eval Gate only (skip REM dream)")
    args = ap.parse_args()

    bank = semantic_router.PantheonBank(args.resident)
    cycle_num = int(bank.data.get("sleep_cycles", 1))
    bank_dir = bank.root

    loras: list[str] = []
    core = bank_dir / "living_core.gguf"
    if core.is_file():
        loras.append(str(core))
    for eng in sorted(list(bank_dir.glob("master_*.gguf")) + list(bank_dir.glob("engram_*.gguf"))):
        loras.append(str(eng))

    log_file = PANTHEON_DIR / "copper_morning_llama.log"
    proc = None
    try:
        with open(log_file, "w", encoding="utf-8") as lf:
            cmd = [
                str(LLAMA_SERVER),
                "-m", str(GEMMA4_BLOB),
                "--host", "127.0.0.1",
                "--port", "11439",
                "-ngl", "99",
                "-c", "16384",
                "--parallel", "2",
                "--flash-attn", "on",
            ]
            if loras:
                cmd += ["--lora", ",".join(loras), "--lora-init-without-apply"]

            print(f"[Morning Wakeup] Booting {args.resident} with {len(loras)} LoRA(s) for Cycle #{cycle_num} Eval + REM Dream...", flush=True)
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            if not _wait_ready("http://127.0.0.1:11439/health", timeout_s=180):
                raise RuntimeError(f"llama-server failed to start! Check {log_file}")
            # Apply clean baseline Living Core scale + 1-token CUDA PTX JIT warmup before timed Eval Gate!
            bank.apply_llama_server_adapters("http://127.0.0.1:11439", [])
            try:
                warm_req = urllib.request.Request(
                    "http://127.0.0.1:11439/v1/chat/completions",
                    data=json.dumps({
                        "model": "gemma4-26b", "max_tokens": 2, "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [{"role": "user", "content": "OK"}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(warm_req, timeout=120) as _wr:
                    _wr.read()
            except Exception:
                pass

            print(f"[Morning Coffee Eval Gate — Cycle #{cycle_num}]", flush=True)
            ev_proc = subprocess.run(
                [
                    str(VENV_PY),
                    str(PANTHEON_DIR / "eval_gate.py"),
                    "--resident", args.eval_resident,
                    "--model", "gemma4-26b",
                    "--backend", "openai",
                    "--endpoint", "http://127.0.0.1:11439",
                    "--cycle", str(cycle_num),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            )
            print(ev_proc.stdout.strip(), flush=True)
            ev_json: dict = {}
            try:
                ev_json = json.loads(ev_proc.stdout.strip())
            except Exception:
                ev_json = {}

            dream_q = ""
            if not args.eval_only:
                print(f"\n[Layer 4E REM Dream — Cycle #{cycle_num}]", flush=True)
                dream = rem_dream.run_rem_dream(args.resident, llama_url="http://127.0.0.1:11439", max_tokens=240)
                print(dream.get("dream", ""), flush=True)
                dream_q = str(dream.get("morning_question") or "")
                print(f"\nMorning Question: {dream_q}", flush=True)

            # Update latest matching cycle row in cycle_ledger.jsonl with Morning Coffee Eval + REM Question!
            ledger_file = bank_dir / "cycle_ledger.jsonl"
            if ledger_file.is_file() and ev_json:
                try:
                    rows = [json.loads(ln) for ln in ledger_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    for r in reversed(rows):
                        if int(r.get("sleep_cycle", -1)) == cycle_num:
                            r["eval_passed"] = ev_json.get("passed")
                            r["eval_total"] = ev_json.get("total", 24)
                            r["eval_score_pct"] = ev_json.get("score_pct")
                            r["eval_delta_pct"] = ev_json.get("delta_from_baseline")
                            r["eval_categories"] = ev_json.get("categories")
                            r["eval_verdict"] = ev_json.get("verdict")
                            if dream_q:
                                r["rem_morning_question"] = dream_q
                            break
                    ledger_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
                except Exception:
                    pass
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        time.sleep(1.5)
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        print(f"\n[Morning Wakeup Cleanup] Final RTX 5090 VRAM: {smi.stdout.strip()}", flush=True)


if __name__ == "__main__":
    main()
