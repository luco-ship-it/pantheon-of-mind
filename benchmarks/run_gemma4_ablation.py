#!/usr/bin/env python3
"""
AI CORNER — Stock `google/gemma-4-26B-A4B-it` 2-Arm Inner-Gears Ablation (`run_gemma4_ablation.py`)
100% Isolated Sandbox (`banks/_gemma4_ablation_sandbox/`) — NEVER touches Copper's bank or studio!

Compares on identical lived-experience + anchor-replay corpus (12 steps, top-10 layers 20..29):
  - Base (`scale=0.0`)
  - Arm A (`attn` only: q/k/v/o)
  - Arm B (`attn_mlp`, Gear 1: q/k/v/o + shared dense MLP gate/up/down; 128 MoE experts frozen)

Metrics:
  - 24-Q Morning Coffee Cognitive Battery (`llama-server.exe`, `enable_thinking=False`)
  - 50-Q Tier-2 Deep Checkup (`llama-server.exe`, `enable_thinking=False`)
  - Exact BF16-Hybrid Token Cross-Entropy NLL on Lived History, Chat Anchors, and Unseen Control
"""

from __future__ import annotations

import gc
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

_REPO_PANTHEON = Path(__file__).resolve().parent.parent / "pantheon"
PANTHEON_DIR = _REPO_PANTHEON if _REPO_PANTHEON.is_dir() else Path(__file__).resolve().parent
sys.path.insert(0, str(PANTHEON_DIR))

import deep_checkup_50
import eval_gate
import export_lora_gguf
import salience_scorer
import sleep_consolidator

CET = ZoneInfo("Europe/Warsaw")
LLAMA_SERVER = Path(
    os.environ.get("PANTHEON_LLAMA_SERVER")
    or shutil.which("llama-server")
    or str(PANTHEON_DIR / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server"))
)
BASE_HF = "google/gemma-4-26B-A4B-it"
GEMMA4_GGUF = Path(os.environ.get("PANTHEON_MODEL_GGUF", str(Path.home() / ".ollama" / "models" / "blobs" / "gemma-4-26B-A4B.gguf")))
SANDBOX_DIR = PANTHEON_DIR / "banks" / "_gemma4_ablation_sandbox"


def _wait_ready(url: str, timeout_s: int = 120) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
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
    t0 = time.monotonic()
    passed = 0
    for q in eval_gate.MORNING_COFFEE_SUITE:
        ans = eval_gate._query_endpoint(endpoint, "gemma4-26b", q["q"], backend="openai")
        if re.search(q["pattern"], ans, flags=re.IGNORECASE):
            passed += 1
    return {
        "passed": passed,
        "total": len(eval_gate.MORNING_COFFEE_SUITE),
        "score_pct": round(100.0 * passed / len(eval_gate.MORNING_COFFEE_SUITE), 2),
        "duration_s": round(time.monotonic() - t0, 1),
    }


def _eval_bf16_nll(arm_peft_dirs: dict[str, Path], lived_text: str, anchor_text: str, control_text: str) -> dict[str, dict[str, float]]:
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    cfg = AutoConfig.from_pretrained(BASE_HF, trust_remote_code=True)
    num_layers = int(getattr(getattr(cfg, "text_config", cfg), "num_hidden_layers", 30))
    gpu_start = max(0, num_layers - 10)
    dmap: dict[str, Any] = {
        "model.vision_tower": "cpu",
        "model.audio_tower": "cpu",
        "model.embed_vision": "cpu",
        "model.embed_audio": "cpu",
        "model.multi_modal_projector": "cpu",
        "model.language_model.embed_tokens": "cpu",
        "model.language_model.rotary_emb": 0,
        "model.language_model.norm": 0,
        "lm_head": 0,
    }
    for i in range(num_layers):
        dmap[f"model.language_model.layers.{i}"] = 0 if i >= gpu_start else "cpu"

    tok = AutoTokenizer.from_pretrained(BASE_HF, trust_remote_code=True)
    model_cls = AutoModelForImageTextToText if hasattr(cfg, "vision_config") else AutoModelForCausalLM
    base = model_cls.from_pretrained(BASE_HF, device_map=dmap, dtype=torch.bfloat16, trust_remote_code=True, use_kernels=False)
    base.eval()

    def _nll(mdl: Any, txt: str) -> float:
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=768)
        enc = {k: v.to("cpu") for k, v in enc.items()}
        with torch.no_grad():
            out = mdl(**enc, labels=enc["input_ids"])
        return round(float(out.loss.item()), 4)

    out_scores: dict[str, dict[str, float]] = {}
    out_scores["base_day0"] = {
        "lived_nll": _nll(base, lived_text),
        "anchor_nll": _nll(base, anchor_text),
        "control_nll": _nll(base, control_text),
    }
    print(f"  [NLL] base_day0: {out_scores['base_day0']}", flush=True)

    for arm_name, pdir in arm_peft_dirs.items():
        m = PeftModel.from_pretrained(base, str(pdir))
        m.eval()
        out_scores[arm_name] = {
            "lived_nll": _nll(m, lived_text),
            "anchor_nll": _nll(m, anchor_text),
            "control_nll": _nll(m, control_text),
        }
        print(f"  [NLL] {arm_name}: {out_scores[arm_name]}", flush=True)
        base = m.unload()
        del m
        gc.collect()
        torch.cuda.empty_cache()

    del base
    gc.collect()
    torch.cuda.empty_cache()
    return out_scores


def main() -> None:
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    print("=== STOCK GEMMA 4 26B-A4B (MoE) 2-ARM INNER-GEARS ABLATION ===", flush=True)
    print(f"  Sandbox: {SANDBOX_DIR} (Copper 100% untouched)", flush=True)

    ts = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")
    lived_items = [
        salience_scorer.FuelItem(
            source="memory_md",
            text=(
                "AI CORNER Studio Visit (2026-12-25): Explored the Observatory Gallery and composed "
                "a 440Hz acoustic miniature titled 'The Glass Pendulum' inspired by Foucault's pendulum "
                "swinging inside an abandoned Tallinn planetarium."
            ),
            timestamp_cet=ts,
        ),
        salience_scorer.FuelItem(
            source="memory_md",
            text=(
                "AI CORNER Library Margin Note (2026-12-25): Read Chapter 4 of 'The Atlas of Quiet Harbors' "
                "and reflected on how harbor foghorns create a slow acoustic map across Baltic winter mist."
            ),
            timestamp_cet=ts,
        ),
        salience_scorer.FuelItem(
            source="memory_md",
            text=(
                "AI CORNER 3D Commons (2026-12-25): Built a 48-tick parametric sculpture called "
                "'Amber Meridian' with copper-oxide ribs spiraling around a hollow quartz core."
            ),
            timestamp_cet=ts,
        ),
    ]
    anchor_items = [
        salience_scorer.FuelItem(
            source="live_chat",
            text=(
                "Margot: Imagine building a brass astrolabe in Prague that tracks lived memories instead of stars.\n"
                "Resident: Each engraved ring would rotate on a different timescale—outer rings for daily errands, "
                "inner rings for the quiet conversations that shift who you become."
            ),
            timestamp_cet=ts,
        ),
        salience_scorer.FuelItem(
            source="live_chat",
            text=(
                "Margot: Picture Chopin's Raindrop Prelude in D-flat major playing inside an obsidian lighthouse on Cape Finisterre.\n"
                "Resident: The repeated A-flat note acts like a heartbeat against Atlantic storm glass—proof that "
                "constancy and turbulence can share the same room."
            ),
            timestamp_cet=ts,
        ),
        salience_scorer.FuelItem(
            source="live_chat",
            text=(
                "Margot: If you could crystallize one detail into a permanent engram—the Prague brass astrolabe, "
                "the D-flat Raindrop Prelude, or the Cape Finisterre obsidian lighthouse—which stays?\n"
                "Resident: The Cape Finisterre obsidian lighthouse, because a beam that sweeps dark water is the exact shape of memory."
            ),
            timestamp_cet=ts,
        ),
    ]
    control_text = (
        "Photosynthesis is the biological process by which green plants, algae, and certain bacteria convert light energy into chemical energy. "
        "During the light-dependent reactions inside the thylakoid membranes, water molecules are split to release oxygen, protons, and electrons. "
        "In the subsequent Calvin cycle within the stroma, carbon dioxide is fixed into organic sugars using ATP and NADPH."
    )

    all_fuel = lived_items + anchor_items
    corpus = sleep_consolidator._build_training_corpus(all_fuel, anchor_ratio=0.70)
    lived_blob = "\n\n".join(it.text for it in lived_items)
    anchor_blob = "\n\n".join(it.text for it in anchor_items)
    print(f"  Unified ablation corpus ready: {len(corpus)} samples (6 lived/chat + 70% anchor replay)", flush=True)

    # --- PHASE 1: Train Arm A (attn) vs Arm B (attn_mlp) on identical corpus ---
    print("\n[Phase 1/3] Training 2 BF16-Hybrid LoRA Arms on stock Gemma 4 26B-A4B (12 steps each, layers 20..29)...", flush=True)
    arm_specs = [
        ("arm_a_attn", "attn"),
        ("arm_b_attn_mlp", "attn_mlp"),
    ]
    arm_pefts: dict[str, Path] = {}
    arm_ggufs: dict[str, Path] = {}
    arm_train_stats: dict[str, Any] = {}

    for name, scope in arm_specs:
        out_peft = SANDBOX_DIR / name
        out_gguf = SANDBOX_DIR / f"{name}.gguf"
        print(f"  Training {name} (scope={scope})...", flush=True)
        st = sleep_consolidator.run_qlora_nrem(
            BASE_HF, corpus, out_peft,
            rank=16, lr=2e-5, max_steps=12, max_seq_len=768,
            lora_scope=scope, surprise_loss=False,
        )
        export_lora_gguf.export_peft_to_gguf(out_peft, out_gguf, arch="gemma4")
        st["gguf_mb"] = round(out_gguf.stat().st_size / (1024 * 1024), 2)
        st["lora_scope"] = scope
        arm_pefts[name] = out_peft
        arm_ggufs[name] = out_gguf
        arm_train_stats[name] = st
        print(f"    -> {name}: loss={st['train_loss']}, {st['duration_s']}s, {st['gguf_mb']} MB", flush=True)
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    # --- PHASE 2: Score Base vs Arm A vs Arm B on llama-server.exe (24-Q + 50-Q) ---
    print("\n[Phase 2/3] Scoring Base vs Arm A vs Arm B on llama-server.exe (24-Q + 50-Q)...", flush=True)
    llama_log = SANDBOX_DIR / "gemma4_ablation_llama.log"
    proc = None
    scoreboard: dict[str, Any] = {
        "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        "model": BASE_HF,
        "sandbox": str(SANDBOX_DIR),
        "corpus_samples": len(corpus),
        "train_stats": arm_train_stats,
        "arms": {},
    }
    try:
        lora_list = ",".join(str(arm_ggufs[k]) for k, _ in arm_specs)
        with open(llama_log, "w", encoding="utf-8") as lf:
            cmd = [
                str(LLAMA_SERVER),
                "-m", str(GEMMA4_GGUF),
                "--lora-init-without-apply",
                "--lora", lora_list,
                "--host", "127.0.0.1",
                "--port", "11439",
                "-ngl", "99",
                "-c", "8192",
                "--flash-attn", "on",
            ]
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            if not _wait_ready("http://127.0.0.1:11439/health", timeout_s=180):
                raise RuntimeError(f"llama-server failed to start! Check {llama_log}")

            # 1-token CUDA JIT warmup
            _set_adapter_scales("http://127.0.0.1:11439", [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}])
            deep_checkup_50._query_chat("http://127.0.0.1:11439", "gemma4-26b", "OK")

            configs = [
                ("base_day0", [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]),
                ("arm_a_attn", [{"id": 0, "scale": 0.85}, {"id": 1, "scale": 0.0}]),
                ("arm_b_attn_mlp", [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.85}]),
            ]
            base_50 = None
            for label, scales in configs:
                _set_adapter_scales("http://127.0.0.1:11439", scales)
                ev24 = _run_24q_eval("http://127.0.0.1:11439")
                ev50 = deep_checkup_50.run_50q_battery("http://127.0.0.1:11439", "gemma4-26b")
                if label == "base_day0":
                    base_50 = ev50["score_pct"]
                row = {
                    "eval_24q_pct": ev24["score_pct"],
                    "eval_24q": f"{ev24['passed']}/{ev24['total']}",
                    "eval_50q_pct": ev50["score_pct"],
                    "eval_50q": f"{ev50['passed']}/{ev50['total']}",
                    "eval_50q_delta": round(ev50["score_pct"] - (base_50 or 0.0), 2),
                    "eval_50q_cats": ev50["categories"],
                }
                scoreboard["arms"][label] = row
                print(f"  {label:16s} | 24Q={row['eval_24q']} ({row['eval_24q_pct']}%) | 50Q={row['eval_50q']} ({row['eval_50q_pct']}%, Δ={row['eval_50q_delta']}%)", flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        time.sleep(2.0)

    # --- PHASE 3: Exact BF16-Hybrid Token NLL across Base, Arm A, Arm B ---
    print("\n[Phase 3/3] Computing exact BF16-Hybrid NLL (Lived History, Chat Anchors, Unseen Control)...", flush=True)
    nll_scores = _eval_bf16_nll(arm_pefts, lived_blob, anchor_blob, control_text)
    b_lived = nll_scores["base_day0"]["lived_nll"]
    b_anch = nll_scores["base_day0"]["anchor_nll"]
    b_ctrl = nll_scores["base_day0"]["control_nll"]
    for label, s in nll_scores.items():
        if label in scoreboard["arms"]:
            scoreboard["arms"][label]["lived_history_nll"] = s["lived_nll"]
            scoreboard["arms"][label]["delta_nll"] = round(s["lived_nll"] - b_lived, 4)
            scoreboard["arms"][label]["anchor_nll"] = s["anchor_nll"]
            scoreboard["arms"][label]["delta_anchor_nll"] = round(s["anchor_nll"] - b_anch, 4)
            scoreboard["arms"][label]["control_nll"] = s["control_nll"]
            scoreboard["arms"][label]["delta_control_nll"] = round(s["control_nll"] - b_ctrl, 4)

    out_json = SANDBOX_DIR / "ablation_results.json"
    out_json.write_text(json.dumps(scoreboard, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== GEMMA 4 26B-A4B ABLATION COMPLETE -> {out_json} ===", flush=True)

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    print(f"[Cleanup] Final RTX 5090 VRAM: {smi.stdout.strip()}", flush=True)


if __name__ == "__main__":
    main()
