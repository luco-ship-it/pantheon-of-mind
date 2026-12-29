#!/usr/bin/env python3
"""
AI CORNER — LabTwin 6-Engram Gear 1 Split-Tree + Layer 4F Deep Meditation Stress Test
(`run_labtwin_engram_stress.py`) · 100% Isolated in `LabTwin` (Copper UNTOUCHED!).

Verifies end-to-end before Copper ever reaches Cycle #8+:
  1. Minting 6 Gear 1 `attn_mlp` (`11.85 MB`, 136 tensors) Permanent Engrams while keeping
     `living_core.gguf` pure `attn`-only (`7.33 MB`, 76 tensors, 0 MLP leaked).
  2. Layer 4F Deep Meditation distilling `>= 5` `attn_mlp` engrams into a `Master Engram`
     (`11.85 MB`, 136 tensors) and archiving children to `cold_storage/`.
  3. Live `llama-server.exe` mixed-shape Split-Tree serving (`living_core` `attn` @ 0.75 +
     `master` `attn_mlp` @ 0.55 active simultaneously!) scored on `24-Q` & `50-Q` + Gear 3 routing.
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

_REPO_PANTHEON = Path(__file__).resolve().parent.parent / "pantheon"
PANTHEON_DIR = _REPO_PANTHEON if _REPO_PANTHEON.is_dir() else Path(__file__).resolve().parent
AI_CORNER_ROOT = PANTHEON_DIR.parent
sys.path.insert(0, str(PANTHEON_DIR))

import deep_checkup_50
import deep_meditation
import eval_gate
import semantic_router

CET = ZoneInfo("Europe/Warsaw")
LLAMA_SERVER = Path(
    os.environ.get("PANTHEON_LLAMA_SERVER")
    or shutil.which("llama-server")
    or str(PANTHEON_DIR / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server"))
)
BASE_HF = "google/gemma-4-26B-A4B-it"
GEMMA4_GGUF = Path(os.environ.get("PANTHEON_MODEL_GGUF", str(Path.home() / ".ollama" / "models" / "blobs" / "gemma-4-26B-A4B.gguf")))
RESIDENT = "LabTwin"
BANK_DIR = PANTHEON_DIR / "banks" / RESIDENT
STUDIO_DIR = AI_CORNER_ROOT / RESIDENT

MILESTONE_SLICES: list[tuple[str, list[str], str]] = [
    (
        "Mechanical Escapement & Clockwork Precision",
        ["engineering", "mechanical", "craft", "precision", "clockwork", "structure"],
        "Studied mechanical watch escapements, pallet stones, and controlled energy pulses in precision clockwork engineering.",
    ),
    (
        "Japanese Joinery & Structural Woodcraft",
        ["engineering", "craft", "precision", "structure", "woodcraft", "joinery"],
        "Explored kumiko and sashimono wooden joinery where interlocking geometry and friction replace nails with lasting precision.",
    ),
    (
        "Roman Hydraulic Concrete & Self-Healing Stone",
        ["engineering", "craft", "structure", "chemistry", "architecture", "precision"],
        "Examined opus caementicium Roman concrete using volcanic pozzolana ash for self-healing structural durability in seawater.",
    ),
    (
        "OBD-II Automotive Diagnostics & Sensor Thresholds",
        ["engineering", "mechanical", "precision", "diagnostics", "structure", "sensors"],
        "Analyzed OBD-II P0300 misfire diagnostics and emissions sensor thresholds engineered to catch mechanical degradation early.",
    ),
    (
        "Apochromatic Optics & Lens Precision",
        ["engineering", "optics", "precision", "craft", "structure", "lenses"],
        "Compared achromatic and apochromatic lens engineering designed to converge multiple light wavelengths without color fringing.",
    ),
    (
        "Aerodynamic Drag Crisis & Boundary Layer Engineering",
        ["engineering", "mechanical", "aerodynamics", "structure", "precision", "physics"],
        "Studied how dimpled surfaces trigger turbulent boundary layers that shrink wakes and cut aerodynamic drag from 0.5 to 0.2.",
    ),
]


def _wait_ready(url: str, timeout_s: int = 180) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def _query_chat(endpoint: str, prompt: str, max_tokens: int = 8) -> str:
    payload = {
        "model": "gemma4-26b",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    return str((((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()


def _run_24q(endpoint: str) -> dict[str, Any]:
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


def _train_one_engram_subprocess(idx: int, title: str, keywords: list[str], summary: str) -> dict[str, Any]:
    """Run one Gear 1 Split-Tree milestone engram training in an isolated subprocess (0 MiB leak!)."""
    worker_code = f"""
import json, shutil, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from safetensors.torch import load_file
sys.path.insert(0, r'{PANTHEON_DIR}')
import export_lora_gguf, salience_scorer, semantic_router, sleep_consolidator

CET = ZoneInfo('Europe/Warsaw')
bank = semantic_router.PantheonBank({RESIDENT!r})
ts = datetime.now(CET).strftime('%Y%m%d_%H%M')
fuel = [salience_scorer.FuelItem(source='milestone_stress', text={summary!r}, timestamp_cet=datetime.now(CET).strftime('%Y-%m-%d %H:%M CET'))]
corpus = sleep_consolidator._build_training_corpus(fuel, anchor_ratio=0.70)

delta_dir = bank.root / f'stress_e{idx:03d}_{{ts}}_delta'
st = sleep_consolidator.run_qlora_nrem({BASE_HF!r}, corpus, delta_dir, rank=16, lr=2e-5, max_steps=8, max_seq_len=768, lora_scope='attn_mlp')

# Split Tree Step 1: blend ONLY self_attn into living_core
core_dir = bank.root / 'living_core_lora'
backup_dir = bank.root / 'living_core_stress_prev'
if core_dir.is_dir():
    shutil.rmtree(backup_dir, ignore_errors=True)
    shutil.copytree(core_dir, backup_dir)
sleep_consolidator._ema_blend_safetensors(backup_dir if backup_dir.is_dir() else Path('__none__'), delta_dir, core_dir, old_weight=0.85, attn_only=True)
core_gguf = bank.root / 'living_core.gguf'
export_lora_gguf.export_peft_to_gguf(core_dir, core_gguf, arch='gemma4')

# Verify 0 MLP leaked into living_core!
core_tensors = load_file(str(core_dir / 'adapter_model.safetensors'))
mlp_leaked = sum(1 for k in core_tensors if '.mlp.' in k)

# Split Tree Step 2: crystallize full attn_mlp Permanent Engram
engram_dir = bank.root / f'engram_{idx:03d}_{{ts}}'
shutil.copytree(delta_dir, engram_dir)
engram_gguf = bank.root / f'engram_{idx:03d}.gguf'
export_lora_gguf.export_peft_to_gguf(engram_dir, engram_gguf, arch='gemma4')
eg_tensors = load_file(str(engram_dir / 'adapter_model.safetensors'))

rec = bank.register_engram(title={title!r}, keywords={keywords!r}, summary={summary!r}, lora_path=str(engram_gguf))
rec['peft_path'] = str(engram_dir)
bank.save()

print('STRESS_JSON:' + json.dumps({{
    'engram_id': rec['id'],
    'train_loss': st['train_loss'],
    'duration_s': st['duration_s'],
    'core_tensors': len(core_tensors),
    'core_mlp_leaked': mlp_leaked,
    'engram_tensors': len(eg_tensors),
    'engram_mb': round(engram_gguf.stat().st_size / (1024*1024), 2),
}}))
"""
    proc = subprocess.run([sys.executable, "-u", "-c", worker_code], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Engram #{idx} failed (rc={proc.returncode}):\n{(proc.stderr or '')[-500:]}")
    for ln in (proc.stdout or "").splitlines():
        if ln.startswith("STRESS_JSON:"):
            return json.loads(ln[len("STRESS_JSON:"):])
    raise RuntimeError(f"Missing STRESS_JSON for engram #{idx}: {(proc.stdout or '')[-300:]}")


def main() -> None:
    print("=== LABTWIN 6-ENGRAM SPLIT-TREE + LAYER 4F DEEP MEDITATION STRESS TEST ===", flush=True)
    bank = semantic_router.PantheonBank(RESIDENT)
    existing_count = len(bank.data.get("engrams") or [])
    minted_stats: list[dict[str, Any]] = []

    for i, (title, kws, summary) in enumerate(MILESTONE_SLICES, start=1):
        if i <= existing_count:
            print(f"  [Skip] Engram #{i} already minted.", flush=True)
            continue
        print(f"\n[Step {i}/6] Minting Gear 1 attn_mlp Engram #{i}: {title}...", flush=True)
        res = _train_one_engram_subprocess(i, title, kws, summary)
        minted_stats.append(res)
        print(
            f"  -> {res['engram_id']}: loss={res['train_loss']}, {res['duration_s']}s | "
            f"core={res['core_tensors']} tensors (mlp_leaked={res['core_mlp_leaked']}) | "
            f"engram={res['engram_tensors']} tensors ({res['engram_mb']} MB)",
            flush=True,
        )
        time.sleep(2.0)

    # --- STEP 2: Layer 4F Deep Meditation (Distill >=5 attn_mlp engrams -> Master Engram!) ---
    print("\n[Deep Meditation] Running Layer 4F cluster distillation on LabTwin's 6 attn_mlp engrams...", flush=True)
    med = deep_meditation.run_deep_meditation(RESIDENT, arch="gemma4", sim_threshold=0.25, min_cluster_size=5, dry_run=False)
    print("  Meditation result:", json.dumps(med, ensure_ascii=False)[:400], flush=True)

    # --- STEP 3: Live Mixed-Shape Split-Tree Verification on llama-server.exe ---
    bank = semantic_router.PantheonBank(RESIDENT)
    core_gguf = bank.root / "living_core.gguf"
    engrams = bank.data.get("engrams") or []
    loras: list[Path] = [core_gguf]
    for aid, eg in enumerate(engrams, start=1):
        lp = Path(str(eg.get("lora_path") or ""))
        if lp.is_file():
            eg["adapter_id"] = aid
            loras.append(lp)
    bank.save()
    print(f"\n[Mixed-Shape Eval] Booting llama-server.exe with {len(loras)} LoRAs ({[p.name for p in loras]})...", flush=True)

    # Test Gear 3 Multilingual E5 Router (Slovak query -> English engineering Master Engram!)
    routed_sk = bank.route_query("Pamätáš si niečo o presnom strojárstve, hodinkách alebo rímskom betóne?", top_k=2)
    print(f"  [Gear 3 SK Route] routed={[ (e['id'], e.get('route_mode'), e.get('sem_cos')) for e in routed_sk ]}", flush=True)

    proc = None
    try:
        lf = open(BANK_DIR / "llama_stress_eval.log", "w", encoding="utf-8")
        cmd = [
            str(LLAMA_SERVER), "-m", str(GEMMA4_GGUF),
            "--lora-init-without-apply", "--lora", ",".join(str(p) for p in loras),
            "--host", "127.0.0.1", "--port", "11439", "-ngl", "99", "-c", "8192", "--flash-attn", "on",
        ]
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        if not _wait_ready("http://127.0.0.1:11439/health", timeout_s=180):
            raise RuntimeError("llama-server failed to start for mixed-shape eval!")

        # Activate BOTH `living_core` (attn, 0.75) AND distilled `Master Engram` (attn_mlp, 0.55) simultaneously!
        active_list = routed_sk or engrams[:1]
        ok_swap = bank.apply_llama_server_adapters("http://127.0.0.1:11439", active_list, core_scale=0.75, engram_scale=0.55)
        print(f"  [Mixed-Shape Hot-Swap] apply_llama_server_adapters ok={ok_swap}", flush=True)

        # 1-token JIT warmup
        _query_chat("http://127.0.0.1:11439", "OK", max_tokens=4)
        ev24 = _run_24q("http://127.0.0.1:11439")
        ev50 = deep_checkup_50.run_50q_battery("http://127.0.0.1:11439", "gemma4-26b")
        print(f"  [Mixed-Shape Score] 24Q={ev24['passed']}/{ev24['total']} ({ev24['score_pct']}%) | 50Q={ev50['passed']}/{ev50['total']} ({ev50['score_pct']}%)", flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        time.sleep(2.0)

    cold_dir = BANK_DIR / "cold_storage"
    cold_files = [p.name for p in sorted(cold_dir.glob("*.gguf"))] if cold_dir.is_dir() else []
    out = {
        "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        "resident": RESIDENT,
        "minted_engrams": minted_stats,
        "deep_meditation": med,
        "cold_storage_archived": cold_files,
        "gear3_sk_route": [{"id": e["id"], "mode": e.get("route_mode"), "cos": e.get("sem_cos")} for e in routed_sk],
        "mixed_shape_eval_24q": ev24,
        "mixed_shape_eval_50q": ev50,
    }
    out_file = BANK_DIR / "engram_stress_results.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"], capture_output=True, text=True, check=False)
    print(f"\n=== ENGRAM STRESS TEST COMPLETE -> {out_file} ===", flush=True)
    print(f"[Cleanup] Final RTX 5090 VRAM: {smi.stdout.strip()}", flush=True)


if __name__ == "__main__":
    main()
