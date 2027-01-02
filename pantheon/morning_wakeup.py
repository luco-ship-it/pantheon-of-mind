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
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

for _st in (sys.stdout, sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

PANTHEON_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PANTHEON_DIR))
import pantheon_config  # noqa: E402
import export_lora_gguf  # noqa: E402
import rem_dream  # noqa: E402
import semantic_router  # noqa: E402

LLAMA_SERVER = Path(pantheon_config.resolve_llama_server())
VENV_PY = Path(pantheon_config.resolve_venv_python())
GEMMA4_BLOB = pantheon_config.resolve_model_gguf()


def _port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _wait_ready(url: str, proc: subprocess.Popen | None = None, timeout_s: int = 180) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def _parse_eval_gate_json(stdout_text: str) -> dict[str, Any]:
    """Parse eval_gate.py output cleanly even when stderr/stdout warnings precede JSON."""
    text = (stdout_text or "").strip()
    for ln in reversed(text.splitlines()):
        s = ln.strip()
        if s.startswith("PANTHEON_EVAL_JSON:"):
            return json.loads(s[len("PANTHEON_EVAL_JSON:"):])
    try:
        return json.loads(text)
    except Exception:
        pass
    # Fallback: extract last top-level balanced JSON object
    dec = json.JSONDecoder()
    for idx in range(len(text) - 1, -1, -1):
        if text[idx] == "{":
            try:
                obj, _ = dec.raw_decode(text[idx:])
                if isinstance(obj, dict) and "verdict" in obj:
                    return obj
            except Exception:
                continue
    raise ValueError(f"No valid eval_gate JSON found in output tail: {text[-240:]}")


def _has_eval_baseline(eval_resident: str) -> bool:
    ev_file = PANTHEON_DIR / "eval_history.json"
    if not ev_file.is_file():
        return False
    try:
        hist = json.loads(ev_file.read_text(encoding="utf-8"))
        runs = hist.get(eval_resident) if isinstance(hist, dict) else []
        return any(isinstance(r, dict) and r.get("verdict") in ("BASELINE", "PASS") for r in (runs or []))
    except Exception:
        return False


def _update_ledger_row(ledger_file: Path, cycle_num: int, updates: dict[str, Any]) -> None:
    if not ledger_file.is_file():
        return
    try:
        rows = [json.loads(ln) for ln in ledger_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for r in reversed(rows):
            if int(r.get("sleep_cycle", -1)) == cycle_num:
                r.update(updates)
                break
        semantic_router._atomic_write_text(
            ledger_file,
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        )
    except Exception:
        pass


def _cycle_row_is_pending(ledger_file: Path, cycle_num: int) -> bool:
    """True only if the ledger has a row for this exact cycle that has not been evaluated yet (safe to roll back)."""
    if cycle_num <= 0 or not ledger_file.is_file():
        return False
    try:
        for ln in reversed(ledger_file.read_text(encoding="utf-8", errors="replace").splitlines()):
            if not ln.strip():
                continue
            d = json.loads(ln)
            if int(d.get("sleep_cycle", -1)) == cycle_num:
                return str(d.get("eval_verdict") or "PENDING").upper() == "PENDING" and not d.get("rolled_back")
    except Exception:
        return False
    return False


def execute_cognitive_rollback(
    resident: str,
    cycle_num: int,
    ev_json: dict[str, Any],
    arch: str = "gemma4",
) -> dict[str, Any]:
    """Automatic Layer 4C Cognitive Rollback:
    1. Restores pre-sleep `living_core_lora/` and `living_core.gguf` from backup (or clears if Cycle 1).
    2. Quarantines any newly crystallized Engram from the failed cycle into `quarantine/rollback_vXXX/`.
    3. Reverts `sleep_cycles` and `last_sleep_cet` in `engram_bank.json` and marks `cycle_ledger.jsonl`
       as `ROLLED_BACK` so bad weights NEVER poison future cycles or Deep Meditation.
    """
    bank = semantic_router.PantheonBank(resident)
    bank_dir = bank.root
    ledger_file = bank_dir / "cycle_ledger.jsonl"

    # Look up recorded backup paths & crystallized engram ID from cycle_ledger.jsonl
    row_meta: dict[str, Any] = {}
    if ledger_file.is_file():
        try:
            for ln in reversed(ledger_file.read_text(encoding="utf-8").splitlines()):
                if not ln.strip():
                    continue
                d = json.loads(ln)
                if int(d.get("sleep_cycle", -1)) == cycle_num:
                    row_meta = d
                    break
        except Exception:
            row_meta = {}

    quarantine_dir = bank_dir / "quarantine" / f"rollback_v{cycle_num:03d}"
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    # 1. Restore Living Core PEFT dir & GGUF
    core_dir = bank_dir / "living_core_lora"
    core_gguf = bank_dir / "living_core.gguf"
    backup_dir_str = str(row_meta.get("core_backup_dir") or "").strip()
    backup_dir = Path(backup_dir_str) if backup_dir_str else (bank_dir / f"living_core_backup_v{cycle_num - 1:03d}")
    backup_gguf_str = str(row_meta.get("core_gguf_backup") or "").strip()
    backup_gguf = Path(backup_gguf_str) if backup_gguf_str else (bank_dir / f"living_core_backup_v{cycle_num - 1:03d}.gguf")

    # Quarantine the rejected living_core artifacts before restoring
    if core_dir.is_dir():
        q_core = quarantine_dir / "rejected_living_core_lora"
        if q_core.exists():
            shutil.rmtree(q_core, ignore_errors=True)
        shutil.move(str(core_dir), str(q_core))
    if core_gguf.is_file():
        shutil.move(str(core_gguf), str(quarantine_dir / "rejected_living_core.gguf"))

    restored_core = False
    if backup_dir.is_dir():
        shutil.copytree(backup_dir, core_dir)
        restored_core = True
        if backup_gguf.is_file():
            shutil.copy2(backup_gguf, core_gguf)
        else:
            export_lora_gguf.export_peft_to_gguf(core_dir, core_gguf, arch=arch)
        bank.data["living_core_lora"] = str(core_dir)
        bank.data["living_core_gguf"] = str(core_gguf)
    else:
        bank.data["living_core_lora"] = ""
        bank.data["living_core_gguf"] = ""

    # 2. Quarantine any engram crystallized in this failed cycle
    quarantined_engram_id = None
    engram_id = str(row_meta.get("engram_id") or "").strip()
    if engram_id:
        kept_engrams: list[dict[str, Any]] = []
        for eg in bank.data.get("engrams") or []:
            if str(eg.get("id") or "") == engram_id:
                quarantined_engram_id = engram_id
                lp = Path(str(eg.get("lora_path") or ""))
                if lp.is_file() and lp.parent.resolve() == bank_dir.resolve():
                    shutil.move(str(lp), str(quarantine_dir / lp.name))
                pp = Path(str(eg.get("peft_path") or ""))
                if pp.is_dir() and pp.parent.resolve() == bank_dir.resolve():
                    dst = quarantine_dir / pp.name
                    if dst.exists():
                        shutil.rmtree(dst, ignore_errors=True)
                    shutil.move(str(pp), str(dst))
                for sib in sorted(bank_dir.glob(f"{engram_id}_*")):
                    dst = quarantine_dir / sib.name
                    if dst.exists():
                        shutil.rmtree(dst, ignore_errors=True) if dst.is_dir() else dst.unlink()
                    shutil.move(str(sib), str(dst))
            else:
                kept_engrams.append(eg)
        bank.data["engrams"] = kept_engrams

    # 3. Restore archived daily_fuel from the rolled-back cycle so lived chat turns are NEVER lost!
    restored_fuel_file = None
    arch_fuel_str = str(row_meta.get("archived_fuel_file") or "").strip()
    if arch_fuel_str:
        arch_fuel_path = Path(arch_fuel_str)
        arch_root = (bank_dir / "fuel_archive").resolve()
        try:
            if arch_fuel_path.is_file() and arch_fuel_path.resolve().is_relative_to(arch_root):
                restored_lines = [
                    ln for ln in arch_fuel_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if ln.strip()
                ]
                daily_file = bank_dir / "daily_fuel.jsonl"
                existing_lines: list[str] = []
                if daily_file.is_file():
                    existing_lines = [
                        ln for ln in daily_file.read_text(encoding="utf-8", errors="replace").splitlines()
                        if ln.strip()
                    ]
                if restored_lines:
                    merged_text = "\n".join(restored_lines + existing_lines) + "\n"
                    semantic_router._atomic_write_text(daily_file, merged_text)
                dst_arch = quarantine_dir / arch_fuel_path.name
                shutil.move(str(arch_fuel_path), str(dst_arch))
                restored_fuel_file = str(dst_arch)
        except Exception:
            pass

    # 4. Revert bank counters & persist (and give back the mood tags this cycle consumed)
    rb_tags = [str(t) for t in (row_meta.get("resonance_tags") or []) if str(t).strip()]
    if rb_tags:
        existing_tags = [str(t) for t in (bank.data.get("pending_resonances") or [])]
        bank.data["pending_resonances"] = rb_tags + [t for t in existing_tags if t not in rb_tags]
    bank.data["sleep_cycles"] = max(0, cycle_num - 1)
    if "prev_last_sleep_cet" in row_meta:
        bank.data["last_sleep_cet"] = str(row_meta.get("prev_last_sleep_cet") or "")
    bank.get_active_lora_paths(persist_ids=False)
    bank.save()

    # 5. Mark cycle_ledger.jsonl row as ROLLED_BACK
    _update_ledger_row(ledger_file, cycle_num, {
        "eval_passed": ev_json.get("passed"),
        "eval_total": ev_json.get("total", 24),
        "eval_score_pct": ev_json.get("score_pct"),
        "eval_delta_pct": ev_json.get("delta_from_baseline"),
        "eval_categories": ev_json.get("categories"),
        "eval_verdict": "ROLLED_BACK",
        "rolled_back": True,
        "restored_fuel_file": restored_fuel_file,
        "quarantine_dir": str(quarantine_dir),
    })

    return {
        "rolled_back": True,
        "cycle": cycle_num,
        "restored_previous_core": restored_core,
        "restored_fuel_file": restored_fuel_file,
        "quarantined_engram_id": quarantined_engram_id,
        "quarantine_dir": str(quarantine_dir),
        "sleep_cycles_after": bank.data["sleep_cycles"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Post-Sleep Morning Coffee Eval Gate + Automatic Rollback + Layer 4E REM Dream.")
    ap.add_argument("--resident", default="Copper")
    ap.add_argument("--eval-resident", default="", help="Override eval_history.json key (defaults to --resident)")
    ap.add_argument("--model", default="", help="Model name for eval_gate.py (defaults to gemma4-26b or preset)")
    ap.add_argument("--arch", default="gemma4")
    ap.add_argument("--eval-only", action="store_true", help="Run Morning Coffee Eval Gate only (skip REM dream)")
    ap.add_argument(
        "--deep-checkup-every",
        type=int,
        default=pantheon_config.resolve_deep_checkup_every(20),
        help="Run Tier-2 50-Q Deep Checkup + A/B Weight Probe every N cycles (default 20: C20, C40, C60, C80, C100; 0 disables)",
    )
    ap.add_argument("--force-deep-checkup", action="store_true", help="Run 50-Q Deep Checkup on this cycle regardless of interval")
    args = ap.parse_args()

    srv_cfg = pantheon_config.resolve_server_config()
    llama_host = str(srv_cfg["llama_host"])
    llama_port = int(srv_cfg["llama_port"])
    llama_url = f"http://{llama_host}:{llama_port}"
    parallel_slots = pantheon_config.resolve_parallel_slots()
    eval_resident = (args.eval_resident or "").strip() or args.resident
    eval_model = (args.model or "").strip() or ("gemma4-26b" if args.arch == "gemma4" else args.resident.lower())
    py_exe = str(VENV_PY) if VENV_PY.is_file() else sys.executable
    bank = semantic_router.PantheonBank(args.resident)
    cycle_num = int(bank.data.get("sleep_cycles", 1))
    bank_dir = bank.root

    if _port_in_use(llama_port, llama_host):
        raise RuntimeError(f"Port {llama_host}:{llama_port} is already in use — stop the live brain before running Morning Wakeup!")

    loras = bank.get_active_lora_paths(persist_ids=True)

    log_file = PANTHEON_DIR / "copper_morning_llama.log"
    proc = None
    exit_code = 0
    verdict_reached = False
    try:
        with open(log_file, "w", encoding="utf-8") as lf:
            cmd = [
                str(LLAMA_SERVER),
                "-m", str(GEMMA4_BLOB),
                "--host", llama_host,
                "--port", str(llama_port),
                "-ngl", "99",
                "-c", "16384",
                "--parallel", str(parallel_slots),
                "--kv-unified",
                "--flash-attn", "on",
            ]
            if loras:
                cmd += ["--lora", ",".join(loras), "--lora-init-without-apply"]

            print(f"[Morning Wakeup] Booting {args.resident} with {len(loras)} LoRA(s) for Cycle #{cycle_num} Eval + REM Dream...", flush=True)
            proc = subprocess.Popen(
                cmd, stdout=lf, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if not _wait_ready(f"{llama_url}/health", proc=proc, timeout_s=180):
                raise RuntimeError(f"llama-server failed to start (rc={proc.poll()})! Check {log_file}")

            # 1-token CUDA PTX JIT warmup before timed Eval Gate!
            try:
                warm_req = urllib.request.Request(
                    f"{llama_url}/v1/chat/completions",
                    data=json.dumps({
                        "model": eval_model, "max_tokens": 2, "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [{"role": "user", "content": "OK"}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(warm_req, timeout=120) as _wr:
                    _wr.read()
            except Exception:
                pass

            # Cycle-1 Blindspot Guard: if eval_history.json has NO prior BASELINE/PASS for this resident yet,
            # score the pure Day-0 base model (`scale=0.0`) FIRST so Cycle #1 is truly gated against Day-0!
            if loras and not _has_eval_baseline(eval_resident):
                print(f"[Morning Coffee Day-0 Baseline — Pure Base (scale=0.0) for {eval_resident}]", flush=True)
                if not bank.apply_llama_server_adapters(llama_url, [], core_scale=0.0, engram_scale=0.0):
                    raise RuntimeError("Failed to zero LoRA adapter scales (scale=0.0) on llama-server before Day-0 baseline!")
                base_proc = subprocess.run(
                    [
                        py_exe,
                        str(PANTHEON_DIR / "eval_gate.py"),
                        "--resident", eval_resident,
                        "--model", eval_model,
                        "--backend", "openai",
                        "--endpoint", llama_url,
                        "--cycle", "0",
                    ],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                )
                print(base_proc.stdout.strip(), flush=True)
                if base_proc.returncode != 0:
                    raise RuntimeError(f"Day-0 baseline eval_gate.py exited with rc={base_proc.returncode}")

            # Apply clean post-sleep Living Core scale (0.75) before running the real Cycle #N Eval Gate!
            if loras and not bank.apply_llama_server_adapters(llama_url, []):
                raise RuntimeError("Failed to apply post-sleep Living Core adapter scales on llama-server before Eval Gate!")

            print(f"[Morning Coffee Eval Gate — Cycle #{cycle_num}]", flush=True)
            ev_proc = subprocess.run(
                [
                    py_exe,
                    str(PANTHEON_DIR / "eval_gate.py"),
                    "--resident", eval_resident,
                    "--model", eval_model,
                    "--backend", "openai",
                    "--endpoint", llama_url,
                    "--cycle", str(cycle_num),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            )
            print(ev_proc.stdout.strip(), flush=True)
            if ev_proc.stderr.strip():
                print(ev_proc.stderr.strip(), file=sys.stderr, flush=True)
            if ev_proc.returncode != 0:
                raise RuntimeError(f"eval_gate.py exited with rc={ev_proc.returncode}")
            try:
                ev_json: dict[str, Any] = _parse_eval_gate_json(ev_proc.stdout)
            except Exception as exc:
                raise RuntimeError(f"Failed to parse eval_gate.py JSON output: {exc}") from exc

            verdict = str(ev_json.get("verdict") or "").upper()
            verdict_reached = True
            if verdict == "ROLLBACK":
                print(
                    f"\n[ROLLBACK TRIGGERED] Cycle #{cycle_num} scored {ev_json.get('score_pct')}% "
                    f"(delta {ev_json.get('delta_from_baseline')}%) — restoring pre-sleep Living Core and skipping REM Dream!",
                    flush=True,
                )
                # Terminate llama-server before moving/replacing GGUF files on Windows (avoids file-lock errors!)
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                rb_info = execute_cognitive_rollback(args.resident, cycle_num, ev_json, arch=args.arch)
                print(f"[ROLLBACK COMPLETE] {json.dumps(rb_info, ensure_ascii=False)}", flush=True)
                exit_code = 2
            else:
                # Save the PASS verdict FIRST so a dream hiccup can never leave this cycle looking un-evaluated
                updates: dict[str, Any] = {
                    "eval_passed": ev_json.get("passed"),
                    "eval_total": ev_json.get("total", 24),
                    "eval_score_pct": ev_json.get("score_pct"),
                    "eval_delta_pct": ev_json.get("delta_from_baseline"),
                    "eval_categories": ev_json.get("categories"),
                    "eval_verdict": verdict,
                }
                _update_ledger_row(bank_dir / "cycle_ledger.jsonl", cycle_num, updates)

                # Milestone Tier-2 50-Q Deep Checkup & A/B Weight Probe (every 20 cycles: C20, C40, C60, C80, C100 — 5 per 100)
                run_deep50 = bool(
                    args.force_deep_checkup
                    or (args.deep_checkup_every > 0 and cycle_num > 0 and (cycle_num % args.deep_checkup_every == 0))
                )
                adapters_clean_for_rem = True
                if run_deep50:
                    print(f"\n[Milestone Tier-2 50-Q Deep Checkup & A/B Probe — Cycle #{cycle_num}]", flush=True)
                    try:
                        dc_proc = subprocess.run(
                            [
                                py_exe,
                                str(PANTHEON_DIR / "deep_checkup_50.py"),
                                "--resident", args.resident,
                                "--model", eval_model,
                                "--endpoint", llama_url,
                                "--cycle", str(cycle_num),
                                "--ab-compare",
                            ],
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=600,
                            check=False,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        )
                        if dc_proc.stdout.strip():
                            for ln_dc in dc_proc.stdout.splitlines():
                                if not ln_dc.startswith("PANTHEON_DEEP50_JSON:"):
                                    print(ln_dc, flush=True)
                        if dc_proc.returncode != 0 and dc_proc.stderr.strip():
                            print(f"[50-Q Deep Checkup stderr (rc={dc_proc.returncode})] {dc_proc.stderr.strip()}", file=sys.stderr, flush=True)
                        for ln_dc in reversed(dc_proc.stdout.splitlines()):
                            if ln_dc.strip().startswith("PANTHEON_DEEP50_JSON:"):
                                dc_obj = json.loads(ln_dc.strip()[len("PANTHEON_DEEP50_JSON:"):])
                                rb_cu = dc_obj.get("run_b_copper") or dc_obj.get("checkup") or {}
                                ra_bs = dc_obj.get("run_a_base") or {}
                                dc_updates: dict[str, Any] = {
                                    "deep_50q_passed": rb_cu.get("passed"),
                                    "deep_50q_total": rb_cu.get("total", 50),
                                    "deep_50q_score_pct": rb_cu.get("score_pct"),
                                }
                                if ra_bs:
                                    dc_updates["deep_50q_base_pct"] = ra_bs.get("score_pct")
                                    dc_updates["deep_50q_delta_pct"] = dc_obj.get("delta_50q_pct")
                                    dc_updates["deep_50q_nll_delta"] = dc_obj.get("delta_nll")
                                _update_ledger_row(bank_dir / "cycle_ledger.jsonl", cycle_num, dc_updates)
                                break
                    except Exception as dc_exc:
                        print(f"[50-Q Deep Checkup skipped] {dc_exc!r}", flush=True)
                    finally:
                        # Guarantee clean Living Core (0.75, 0 engrams) is restored before Layer 4E REM Dream!
                        if loras:
                            restored_ok = False
                            for _att in range(3):
                                if bank.apply_llama_server_adapters(llama_url, []):
                                    restored_ok = True
                                    break
                                time.sleep(0.6)
                            if not restored_ok:
                                adapters_clean_for_rem = False
                                print("[Morning Wakeup Warning] Could not confirm Living Core scale restore after 50-Q checkup — skipping REM Dream to avoid wrong-scale dream.", file=sys.stderr, flush=True)

                dream_q = ""
                if not args.eval_only and adapters_clean_for_rem:
                    print(f"\n[Layer 4E REM Dream — Cycle #{cycle_num}]", flush=True)
                    try:
                        dream = rem_dream.run_rem_dream(args.resident, llama_url=llama_url, max_tokens=240)
                        print(dream.get("dream", ""), flush=True)
                        dream_q = str(dream.get("morning_question") or "")
                        print(f"\nMorning Question: {dream_q}", flush=True)
                    except Exception as dream_exc:
                        print(f"[REM Dream skipped] {dream_exc!r}", flush=True)
                if dream_q:
                    _update_ledger_row(bank_dir / "cycle_ledger.jsonl", cycle_num, {"rem_morning_question": dream_q})
    except BaseException as wake_exc:
        safety_rolled_back = False
        # Safety net: never leave UNVERIFIED post-sleep weights live if boot/eval crashed before a verdict.
        if not verdict_reached and _cycle_row_is_pending(bank_dir / "cycle_ledger.jsonl", cycle_num):
            print(
                f"\n[SAFETY ROLLBACK] Morning Wakeup failed before the Eval Gate verdict ({wake_exc!r}) — "
                f"restoring the pre-sleep Living Core so unverified weights never stay live.",
                flush=True,
            )
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            try:
                rb_info = execute_cognitive_rollback(
                    args.resident,
                    cycle_num,
                    {"verdict": "ROLLBACK", "reason": f"wake_failure: {wake_exc}"[:300], "passed": None, "score_pct": None},
                    arch=args.arch,
                )
                print(f"[SAFETY ROLLBACK COMPLETE] {json.dumps(rb_info, ensure_ascii=False)}", flush=True)
                safety_rolled_back = True
                exit_code = 2
            except Exception as rb_exc:
                print(f"[SAFETY ROLLBACK FAILED] {rb_exc!r}", flush=True)
        if not safety_rolled_back or isinstance(wake_exc, KeyboardInterrupt):
            raise
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        time.sleep(1.5)
        try:
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
                capture_output=True, text=True, check=False,
            )
            print(f"\n[Morning Wakeup Cleanup] Final RTX 5090 VRAM: {smi.stdout.strip()}", flush=True)
        except FileNotFoundError:
            pass

    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
