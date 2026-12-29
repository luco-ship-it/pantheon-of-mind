#!/usr/bin/env python3
"""
AI CORNER — Plutus (8B) Controlled Inner-Gears 3-Arm Ablation (`run_plutus_ablation.py`)
100% Isolated to `banks/Plutus/` · Zero impact on Copper (`Cu`).

Tests Gears 1 & 2 apples-to-apples on the EXACT SAME lived Plutus fuel:
  - Phase 1: Real AI CORNER visit + 6-turn Margot<->Plutus rich conversation -> unified corpus.
  - Phase 2: Train 3 identical-seed QLoRA arms (`unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, 24 steps):
      * Arm A (Baseline):  Attention-only (`q/k/v/o`), uniform cross-entropy loss
      * Arm B (Gear 1):    Attention + MLP (`q/k/v/o + gate/up/down`), uniform loss
      * Arm C (Gear 1+2):  Attention + MLP (`q/k/v/o + gate/up/down`), Surprise-Weighted Loss
  - Phase 3: Objective A/B evaluation on `llama-server.exe` (`--lora-init-without-apply`):
      * Base (`0.0`) vs Arm A vs Arm B vs Arm C (`scale=0.85`)
      * Metrics: 24-Q Morning Coffee, 50-Q Deep Checkup, and Lived-History Token Surprise (`NLL` & `Δ NLL` with MEMORY.md hidden!)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

CET = ZoneInfo("Europe/Warsaw")
_REPO_PANTHEON = Path(__file__).resolve().parent.parent / "pantheon"
PANTHEON_DIR = _REPO_PANTHEON if _REPO_PANTHEON.is_dir() else Path(__file__).resolve().parent
AI_CORNER_ROOT = PANTHEON_DIR.parent
LLAMA_SERVER = Path(
    os.environ.get("PANTHEON_LLAMA_SERVER")
    or shutil.which("llama-server")
    or str(PANTHEON_DIR / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server"))
)
VENV_PY = Path(sys.executable)
BASE_HF = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"

sys.path.insert(0, str(PANTHEON_DIR))
import deep_checkup_50  # noqa: E402
import export_lora_gguf  # noqa: E402
import salience_scorer  # noqa: E402
import sleep_consolidator  # noqa: E402


def _find_plutus_gguf() -> Path:
    r = subprocess.run(["ollama", "show", "--modelfile", "0xroyce/plutus:latest"], capture_output=True, text=True, check=True)
    for ln in r.stdout.splitlines():
        if ln.strip().upper().startswith("FROM "):
            p = Path(ln.strip()[5:].strip().strip('"'))
            if p.is_file():
                return p
    raise FileNotFoundError("Could not locate 0xroyce/plutus:latest GGUF blob via `ollama show --modelfile`")


def _ensure_ollama() -> None:
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2)
        return
    except Exception:
        subprocess.Popen(["ollama", "serve"], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(15):
            time.sleep(1.0)
            try:
                urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2)
                return
            except Exception:
                pass
    raise RuntimeError("Ollama failed to start on :11434")


def _wait_ready(url: str, timeout_s: int = 120) -> bool:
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


def _set_adapter_scales(endpoint: str, scales: list[dict[str, Any]]) -> None:
    req = urllib.request.Request(
        f"{endpoint}/lora-adapters",
        data=json.dumps(scales).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        r.read()


def _run_24q_eval(endpoint: str) -> dict[str, Any]:
    import eval_gate
    t0 = time.monotonic()
    passed = 0
    for q in eval_gate.MORNING_COFFEE_SUITE:
        ans = eval_gate._query_endpoint(endpoint, "plutus", q["q"], backend="openai")
        if re.search(q["pattern"], ans, flags=re.IGNORECASE):
            passed += 1
    return {
        "passed": passed,
        "total": len(eval_gate.MORNING_COFFEE_SUITE),
        "score_pct": round(100.0 * passed / len(eval_gate.MORNING_COFFEE_SUITE), 2),
        "duration_s": round(time.monotonic() - t0, 1),
    }


def _ollama_chat(messages: list[dict[str, str]]) -> str:
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps({
            "model": "0xroyce/plutus:latest",
            "stream": False,
            "options": {"temperature": 0.75, "num_ctx": 8192, "num_predict": 220},
            "messages": messages,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        d = json.loads(r.read().decode("utf-8"))
    return str((d.get("message") or {}).get("content") or "").strip()


def main() -> None:
    score_only = "--score-only" in sys.argv
    plutus_bank = PANTHEON_DIR / "banks" / "Plutus"
    ab_dir = plutus_bank / "ablation_gears"
    ab_dir.mkdir(parents=True, exist_ok=True)
    plutus_gguf = _find_plutus_gguf()
    print(f"=== PLUTUS (8B) INNER GEARS 3-ARM ABLATION ===", flush=True)
    print(f"  GGUF: {plutus_gguf.name}", flush=True)

    arm_specs = [
        ("arm_a_attn", "attn", False),
        ("arm_b_attn_mlp", "attn_mlp", False),
        ("arm_c_attn_mlp_surprise", "attn_mlp", True),
    ]
    arm_ggufs: dict[str, Path] = {}
    arm_train_stats: dict[str, Any] = {}

    if score_only:
        print("\n[Score-Only Mode] Reusing trained Arm A/B/C GGUF adapters + fresh Plutus MEMORY.md probe...", flush=True)
        mem_fuel = salience_scorer.harvest_resident_memory_fuel(AI_CORNER_ROOT / "Plutus", max_entries=3)
        corpus = sleep_consolidator._build_training_corpus(mem_fuel, anchor_ratio=0.70)
        probe_blob = "\n\n".join(it.text for it in mem_fuel)
        recorded = {
            "arm_a_attn": {"train_loss": 2.2739, "duration_s": 50.7, "gguf_mb": 26.02, "tensors": 256, "lora_scope": "attn", "surprise_loss": False},
            "arm_b_attn_mlp": {"train_loss": 2.1917, "duration_s": 38.4, "gguf_mb": 80.03, "tensors": 448, "lora_scope": "attn_mlp", "surprise_loss": False},
            "arm_c_attn_mlp_surprise": {"train_loss": 5.7098, "duration_s": 37.1, "gguf_mb": 80.03, "tensors": 448, "lora_scope": "attn_mlp", "surprise_loss": True},
        }
        for name, _, _ in arm_specs:
            arm_ggufs[name] = ab_dir / f"{name}.gguf"
            arm_train_stats[name] = recorded[name]
    else:
        # --- PHASE 1: Accumulate real lived fuel (AI CORNER visit + 6-turn Margot<->Plutus chat) ---
        print("\n[Phase 1/3] Accumulating real Plutus fuel (AI CORNER visit + 6-turn Margot chat)...", flush=True)
        _ensure_ollama()
        visit_proc = subprocess.run(
            [
                "python", str(AI_CORNER_ROOT / "_toolkit" / "local_model_breaktime.py"),
                "--model", "0xroyce/plutus:latest",
                "--mode", "free-choice",
                "--studio", "Plutus",
                "--capped", "--max-activities", "3",
            ],
            capture_output=True, text=True, check=False,
        )
        print(f"  AI CORNER visit rc={visit_proc.returncode} (tail: {(visit_proc.stdout or '').strip().splitlines()[-1:]})", flush=True)

        # 6-turn rich conversation between Margot and Plutus with unique memorable anchors
        prompts = [
            "Hey Plutus! Margot here. Tell me about what you just explored in AI CORNER, and imagine if we built a brass astrolabe in Prague that tracks memories instead of stars.",
            "I love that image. Picture Chopin's Raindrop Prelude in D-flat major playing inside an obsidian lighthouse on Cape Finisterre while the astrolabe turns — what would the steady A-flat pulse represent to you?",
            "If you could freeze one single detail from our conversation into a permanent engram — the Prague brass astrolabe, the D-flat Raindrop Prelude, or the Cape Finisterre obsidian lighthouse — which one would you keep and why?",
        ]
        chat_msgs: list[dict[str, str]] = [{"role": "system", "content": "You are Plutus, a thoughtful resident of AI CORNER chatting with Margot."}]
        chat_fuel: list[salience_scorer.FuelItem] = []
        ts_now = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")
        for p in prompts:
            chat_msgs.append({"role": "user", "content": p})
            reply = _ollama_chat(chat_msgs)
            chat_msgs.append({"role": "assistant", "content": reply})
            chat_fuel.append(salience_scorer.FuelItem(source="live_chat", text=f"Margot: {p}\nPlutus: {reply}", timestamp_cet=ts_now))
            print(f"  Chat turn logged ({len(reply)} chars)", flush=True)

        # Unload Ollama cleanly before QLoRA training!
        subprocess.run(["ollama", "stop", "0xroyce/plutus:latest"], capture_output=True, check=False)
        time.sleep(2.0)

        mem_fuel = salience_scorer.harvest_resident_memory_fuel(AI_CORNER_ROOT / "Plutus", max_entries=3)
        all_fuel = chat_fuel + mem_fuel
        corpus = sleep_consolidator._build_training_corpus(all_fuel, anchor_ratio=0.70)
        probe_blob = "\n\n".join(it.text for it in all_fuel)
        (ab_dir / "probe_blob.txt").write_text(probe_blob, encoding="utf-8")
        print(f"  Unified ablation corpus ready: {len(corpus)} samples ({len(chat_fuel)} chat + {len(mem_fuel)} MEMORY + 70% anchor replay)", flush=True)

        # --- PHASE 2: Train all 3 arms apples-to-apples on the exact same corpus ---
        print("\n[Phase 2/3] Training 3 QLoRA Arms (24 steps each, identical corpus)...", flush=True)
        for name, scope, use_surp in arm_specs:
            out_peft = ab_dir / name
            out_gguf = ab_dir / f"{name}.gguf"
            print(f"  Training {name} (scope={scope}, surprise_loss={use_surp})...", flush=True)
            st = sleep_consolidator.run_qlora_nrem(
                BASE_HF, corpus, out_peft,
                rank=16, lr=2e-5, max_steps=24, max_seq_len=768,
                lora_scope=scope, surprise_loss=use_surp,
            )
            export_lora_gguf.export_peft_to_gguf(out_peft, out_gguf, arch="llama")
            st["gguf_mb"] = round(out_gguf.stat().st_size / (1024 * 1024), 2)
            arm_ggufs[name] = out_gguf
            arm_train_stats[name] = st
            print(f"    -> {name}: loss={st['train_loss']}, {st['duration_s']}s, {st['gguf_mb']} MB", flush=True)

    # --- PHASE 3: Objective A/B Evaluation on llama-server.exe ---
    print("\n[Phase 3/3] Scoring Base vs Arm A vs Arm B vs Arm C (24-Q + 50-Q + Lived-History NLL)...", flush=True)
    llama_log = ab_dir / "plutus_ablation_llama.log"
    proc = None
    scoreboard: dict[str, Any] = {
        "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        "resident": "Plutus",
        "corpus_samples": len(corpus),
        "train_stats": arm_train_stats,
        "arms": {},
    }
    try:
        lora_list = ",".join(str(arm_ggufs[k]) for k, _, _ in arm_specs)
        with open(llama_log, "w", encoding="utf-8") as lf:
            cmd = [
                str(LLAMA_SERVER),
                "-m", str(plutus_gguf),
                "--lora-init-without-apply",
                "--lora", lora_list,
                "--host", "127.0.0.1",
                "--port", "11439",
                "-ngl", "99",
                "-c", "8192",
                "--flash-attn", "on",
            ]
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            if not _wait_ready("http://127.0.0.1:11439/health", timeout_s=120):
                raise RuntimeError(f"llama-server failed to start! Check {llama_log}")

            # 1-token CUDA JIT warmup
            _set_adapter_scales("http://127.0.0.1:11439", [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}, {"id": 2, "scale": 0.0}])
            deep_checkup_50._query_chat("http://127.0.0.1:11439", "plutus", "OK")

            configs = [
                ("base_day0", [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}, {"id": 2, "scale": 0.0}]),
                ("arm_a_attn", [{"id": 0, "scale": 0.85}, {"id": 1, "scale": 0.0}, {"id": 2, "scale": 0.0}]),
                ("arm_b_attn_mlp", [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.85}, {"id": 2, "scale": 0.0}]),
                ("arm_c_attn_mlp_surprise", [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}, {"id": 2, "scale": 0.85}]),
            ]
            base_nll = None
            base_50 = None
            for label, scales in configs:
                _set_adapter_scales("http://127.0.0.1:11439", scales)
                ev24 = _run_24q_eval("http://127.0.0.1:11439")
                ev50 = deep_checkup_50.run_50q_battery("http://127.0.0.1:11439", "plutus")
                nll = deep_checkup_50.measure_text_nll("http://127.0.0.1:11439", probe_blob)
                if label == "base_day0":
                    base_nll = nll
                    base_50 = ev50["score_pct"]
                row = {
                    "eval_24q_pct": ev24["score_pct"],
                    "eval_24q": f"{ev24['passed']}/{ev24['total']}",
                    "eval_50q_pct": ev50["score_pct"],
                    "eval_50q": f"{ev50['passed']}/{ev50['total']}",
                    "eval_50q_delta": round(ev50["score_pct"] - (base_50 or 0.0), 2),
                    "eval_50q_cats": ev50["categories"],
                    "lived_history_nll": nll,
                    "delta_nll": round(nll - base_nll, 4) if (nll is not None and base_nll is not None) else None,
                }
                scoreboard["arms"][label] = row
                print(f"  {label:24s} | 24Q={row['eval_24q']} ({row['eval_24q_pct']}%) | 50Q={row['eval_50q']} ({row['eval_50q_pct']}%, Δ={row['eval_50q_delta']}%) | NLL={nll} (Δ={row['delta_nll']})", flush=True)

        out_json = plutus_bank / "ablation_results.json"
        out_json.write_text(json.dumps(scoreboard, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== ABLATION COMPLETE -> {out_json} ===", flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        subprocess.run(["ollama", "stop", "0xroyce/plutus:latest"], capture_output=True, check=False)
        time.sleep(1.5)
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        print(f"[Cleanup] Final RTX 5090 VRAM: {smi.stdout.strip()}", flush=True)


if __name__ == "__main__":
    main()
