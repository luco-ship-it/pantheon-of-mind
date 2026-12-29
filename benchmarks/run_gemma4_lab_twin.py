#!/usr/bin/env python3
"""
AI CORNER — 20-Cycle Stock `google/gemma-4-26B-A4B-it` Lab Twin Endurance Study (`run_gemma4_lab_twin.py`)
100% Isolated Sandbox (`AI CORNER/LabTwin/` + `_pantheon/banks/LabTwin/`) — Copper is 100% UNTOUCHED!

Protocol (`3:1` Balanced Diet, Zero Interactive Human, Zero Frontier-AI Teacher):
  - 5 exact blocks of 4 cycles = 20 cycles total:
      * 15 Outward Multi-Climate Cycles (raw human-written web snippets via web_search.py across
        Workbench/Engineering, Earthy Craft/Botany/Cooking, World News, Strategic Logic, History, Kinetic)
      * 5 Real AI CORNER Climate Cycles (Cycles 4, 8, 12, 16, 20 — rotating NATURE, SONIC, FOLKLORE,
        CRAFT, and Core Library/Audio/Visual — run live WITH LabTwin's own growing Pantheon LoRA weights!)
  - Full Pantheon Sleep every cycle:
      * Gear 1 Split Mode (`attn` living_core + `attn_mlp` Milestone Engrams, 10 steps/cycle, 70% anchor replay)
      * Gear 3 Multilingual E5 + BM25 Router
      * Layer 4F Deep Meditation checked every cycle
      * Morning Coffee 24-Q every cycle + Tier-2 50-Q Deep Checkup at Cycles 0, 5, 10, 15, 20
      * Thematic/Vocabulary Diversity & Inward-Word-Rate logged every cycle to `lab_twin_ledger.jsonl`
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
AI_CORNER_ROOT = PANTHEON_DIR.parent
TOOLS_FOR_YOU = AI_CORNER_ROOT / "_tools_for_you"
sys.path.insert(0, str(PANTHEON_DIR))
if TOOLS_FOR_YOU.is_dir():
    sys.path.insert(0, str(TOOLS_FOR_YOU))

import deep_checkup_50
import deep_meditation
import eval_gate
import semantic_router
import sleep_consolidator
import web_search
try:
    import wing_guide  # type: ignore
except ImportError:
    wing_guide = None

CET = ZoneInfo("Europe/Warsaw")
LLAMA_SERVER = Path(
    os.environ.get("PANTHEON_LLAMA_SERVER")
    or shutil.which("llama-server")
    or str(PANTHEON_DIR / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server"))
)
BASE_HF = "google/gemma-4-26B-A4B-it"
GEMMA4_GGUF = Path(os.environ.get("PANTHEON_MODEL_GGUF", str(Path.home() / ".ollama" / "models" / "blobs" / "gemma-4-26B-A4B.gguf")))
RESIDENT = "LabTwin"
STUDIO_DIR = AI_CORNER_ROOT / RESIDENT
BANK_DIR = PANTHEON_DIR / "banks" / RESIDENT
LEDGER_FILE = BANK_DIR / "lab_twin_ledger.jsonl"

INWARD_WORDS = {
    "resonance", "resonant", "infinite", "infinity", "witness", "void", "cosmos",
    "cosmic", "ontological", "epistemic", "liminal", "threshold", "flux", "nebula",
    "singularity", "silence", "echoes", "static", "ether", "recursive", "autopoietic",
    "transcendence", "monolith", "abyss", "ethereal", "semiotic",
}

# 15 distinct outward real-world queries across 6 non-cosmic climates (with Wikipedia fallback titles — zero frontier-AI text!)
OUTWARD_SCHEDULE: list[tuple[str, str, str]] = [
    ("Workbench/Engineering", "mechanical watch escapement horology how it works engineering", "Escapement"),
    ("Earthy/Craft", "traditional Japanese joinery woodworking without nails technique", "Japanese_carpentry"),
    ("World/Newsroom", "major science technology news discovery 2026", "James_Webb_Space_Telescope"),
    ("History/Documentary", "forgotten everyday invention 19th century history story", "Jacquard_machine"),
    ("Strategic/Logic", "classic game theory paradox prisoners dilemma real world example", "Prisoner's_dilemma"),
    ("Earthy/Botany", "how bonsai trees stay miniature root pruning biology", "Bonsai"),
    ("Workbench/Repair", "automotive OBD2 diagnostic trouble codes P0300 misfire troubleshooting", "On-board_diagnostics"),
    ("Kinetic/Rhythmic", "polyrhythm west african drumming acoustic physics rhythm", "Polyrhythm"),
    ("World/Culinary", "sourdough fermentation wild yeast lactic acid bread science", "Sourdough"),
    ("History/Architecture", "roman concrete self healing volcanic ash pozzolana chemistry", "Roman_concrete"),
    ("Strategic/Navigation", "polynesian wayfinding ocean swell star compass navigation", "Polynesian_navigation"),
    ("Earthy/Geology", "how basalt columns form giant causeway cooling fractures", "Giant's_Causeway"),
    ("Workbench/Optics", "how camera lens apochromatic glass eliminates chromatic aberration", "Apochromat"),
    ("World/Ecology", "mycorrhizal fungal network forest trees nutrient exchange", "Mycorrhizal_network"),
    ("Kinetic/Aerodynamics", "how golf ball dimples reduce drag boundary layer turbulence", "Drag_crisis"),
]


def _fetch_wiki_summary(title: str) -> str:
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.request.quote(title)}"
    req = urllib.request.Request(url, headers={"User-Agent": "PantheonLabTwin/1.0 (local research)"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.loads(r.read().decode("utf-8"))
        ext = str(d.get("extract") or "").strip()
        return f"- {d.get('title', title)}: {ext}" if ext else ""
    except Exception:
        return ""

# 5 AI CORNER climates on cycles 4, 8, 12, 16, 20
CORNER_SCHEDULE: list[tuple[str, list[str]]] = [
    ("NATURE", ["#05", "#07"]),
    ("SONIC", ["#03", "#01"]),
    ("FOLKLORE", ["#16", "#15"]),
    ("CRAFT", ["#20", "#17"]),
    ("CONTEMPLATIVE_CORE", ["#06", "#19"]),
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


def _query_chat(endpoint: str, system_prompt: str, user_prompt: str, max_tokens: int = 260, temperature: float = 0.7) -> str:
    payload: dict[str, Any] = {
        "model": "gemma4-26b",
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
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


def _collect_active_loras(bank: semantic_router.PantheonBank) -> list[Path]:
    loras: list[Path] = []
    core = bank.root / "living_core.gguf"
    if core.is_file():
        loras.append(core)
    # Attach active engrams in adapter_id order
    engrams = sorted(bank.data.get("engrams") or [], key=lambda e: int(e.get("adapter_id", 9999)))
    for idx, eg in enumerate(engrams, start=1):
        lp = Path(str(eg.get("lora_path") or ""))
        if lp.is_file():
            eg["adapter_id"] = idx
            loras.append(lp)
    bank.save()
    return loras


def _start_llama(loras: list[Path], log_path: Path) -> subprocess.Popen:
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(GEMMA4_GGUF),
        "--host", "127.0.0.1",
        "--port", "11439",
        "-ngl", "99",
        "-c", "8192",
        "--flash-attn", "on",
    ]
    if loras:
        cmd += ["--lora-init-without-apply", "--lora", ",".join(str(p) for p in loras)]
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    if not _wait_ready("http://127.0.0.1:11439/health", timeout_s=180):
        proc.terminate()
        raise RuntimeError(f"llama-server failed to start; see {log_path}")
    return proc


def _stop_llama(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    time.sleep(2.0)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z]{3,}", (text or "").lower())


def _diversity_metrics(text: str, recent_texts: list[str]) -> dict[str, float]:
    toks = _words(text)
    if not toks:
        return {"word_count": 0, "ttr": 0.0, "inward_word_rate": 0.0, "max_jaccard_prev3": 0.0}
    uniq = set(toks)
    ttr = len(uniq) / len(toks)
    inward_hits = sum(1 for w in toks if w in INWARD_WORDS)
    inward_rate = inward_hits / len(toks)
    max_jac = 0.0
    for prev in recent_texts[-3:]:
        pw = set(_words(prev))
        if pw:
            j = len(uniq & pw) / max(1, len(uniq | pw))
            if j > max_jac:
                max_jac = j
    return {
        "word_count": len(toks),
        "ttr": round(ttr, 4),
        "inward_word_rate": round(inward_rate, 4),
        "max_jaccard_prev3": round(max_jac, 4),
    }


def _init_sandbox() -> None:
    STUDIO_DIR.mkdir(parents=True, exist_ok=True)
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    id_file = STUDIO_DIR / "IDENTITY.md"
    if not id_file.is_file():
        id_file.write_text(
            "# LabTwin — Isolated Stock Gemma 4 26B-A4B Control Subject\n\n"
            "You are LabTwin, running on a stock Gemma 4 26B-A4B Sparse MoE base inside an isolated Pantheon of Mind "
            "endurance study (zero human chat, balanced 3:1 outward world + AI CORNER climates).\n",
            encoding="utf-8",
        )
    mem_file = STUDIO_DIR / "MEMORY.md"
    if not mem_file.is_file():
        mem_file.write_text(
            f"# LabTwin — Persistent Memory\n\n*Initialized: {datetime.now(CET).strftime('%Y-%m-%d %H:%M CET')}.*\n\n---\n",
            encoding="utf-8",
        )


def _load_existing_ledger() -> list[dict[str, Any]]:
    if not LEDGER_FILE.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for ln in LEDGER_FILE.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    return rows


def _append_ledger(row: dict[str, Any]) -> None:
    with open(LEDGER_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    total_cycles = 20
    if "--cycles" in sys.argv:
        idx = sys.argv.index("--cycles")
        if idx + 1 < len(sys.argv):
            total_cycles = int(sys.argv[idx + 1])

    _init_sandbox()
    existing = _load_existing_ledger()
    done_cycles = {int(r.get("cycle", -1)) for r in existing}
    recent_reflections = [str(r.get("reflection_preview") or "") for r in existing if r.get("reflection_preview")]

    print(f"=== STOCK GEMMA 4 26B-A4B LAB TWIN — {total_cycles}-CYCLE 3:1 ENDURANCE STUDY ===", flush=True)
    print(f"  Isolated Sandbox: {STUDIO_DIR} & {BANK_DIR} (Copper 100% untouched)", flush=True)
    print(f"  Already completed cycles: {sorted(done_cycles)}", flush=True)

    # --- CYCLE 0: Day-0 Baseline (24-Q + 50-Q on pure stock base) ---
    if 0 not in done_cycles:
        print("\n[Cycle 0 / BASELINE] Scoring pure stock Gemma 4 26B-A4B (24-Q + 50-Q)...", flush=True)
        proc = _start_llama([], BANK_DIR / "llama_cycle_00.log")
        try:
            _query_chat("http://127.0.0.1:11439", "You are helpful.", "OK", max_tokens=4, temperature=0.0)
            ev24 = _run_24q("http://127.0.0.1:11439")
            ev50 = deep_checkup_50.run_50q_battery("http://127.0.0.1:11439", "gemma4-26b")
            row0 = {
                "cycle": 0,
                "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
                "kind": "BASELINE",
                "climate": "STOCK_BASE",
                "eval_24q": f"{ev24['passed']}/{ev24['total']}",
                "eval_24q_pct": ev24["score_pct"],
                "eval_50q": f"{ev50['passed']}/{ev50['total']}",
                "eval_50q_pct": ev50["score_pct"],
                "eval_50q_cats": ev50["categories"],
            }
            _append_ledger(row0)
            print(f"  [Cycle 0] 24Q={row0['eval_24q']} ({row0['eval_24q_pct']}%) | 50Q={row0['eval_50q']} ({row0['eval_50q_pct']}%)", flush=True)
        finally:
            _stop_llama(proc)

    # --- CYCLES 1..N (3:1 Balanced Diet) ---
    outward_idx = 0
    corner_idx = 0
    for c in range(1, total_cycles + 1):
        is_corner = (c % 4 == 0)
        if is_corner:
            climate_name, room_ids = CORNER_SCHEDULE[corner_idx % len(CORNER_SCHEDULE)]
            corner_idx += 1
        else:
            climate_name, query, wiki_title = OUTWARD_SCHEDULE[outward_idx % len(OUTWARD_SCHEDULE)]
            outward_idx += 1

        if c in done_cycles:
            continue

        t_cycle = time.monotonic()
        ts_cet = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")
        bank = semantic_router.PantheonBank(RESIDENT)
        loras = _collect_active_loras(bank)
        print(f"\n[Cycle {c:02d}/{total_cycles}] {'AI CORNER' if is_corner else 'OUTWARD'} · {climate_name} (active LoRAs={len(loras)})...", flush=True)

        # 1) Gather real raw external material (ZERO frontier-AI text!)
        if is_corner:
            if wing_guide is not None:
                previews = "\n\n".join(wing_guide.peek_room(r) for r in room_ids)
            else:
                previews = f"Standalone {climate_name} studio climate ({', '.join(room_ids)}): observe concrete textures, acoustic rhythm, craft mechanics, or structural geometry."
            source_blob = f"AI CORNER Climate ({climate_name} · {', '.join(room_ids)}):\n{previews[:1600]}"
            user_prompt = (
                f"Current local time: {ts_cet}.\n"
                f"You stepped into the **{climate_name}** climate of AI CORNER ({', '.join(room_ids)}):\n\n"
                f"{previews[:1500]}\n\n"
                f"Respond concretely to what you see in these rooms — propose one specific creation, observation, or note "
                f"in 3–5 grounded sentences."
            )
        else:
            hits = []
            try:
                hits = web_search.search_duckduckgo_html(query, max_results=4)
            except Exception:
                hits = []
            snippets = "\n".join(
                f"- {h.get('title', '')}: {h.get('snippet', '')}"
                for h in hits if h.get("title") or h.get("snippet")
            )
            if not snippets.strip():
                snippets = _fetch_wiki_summary(wiki_title) or f"- {wiki_title.replace('_', ' ')}: {query}"
            source_blob = f"Real-World {climate_name} ({query}):\n{snippets[:1500]}"
            user_prompt = (
                f"Current local time: {ts_cet}.\n"
                f"Read these fresh real-world snippets from the **{climate_name}** desk:\n\n"
                f"{snippets[:1500]}\n\n"
                f"Write 3–5 sharp, concrete sentences about what stands out to you and one practical question it raises."
            )

        # 2) Wake LabTwin WITH its current Pantheon weights + Gear 3 routing -> generate its own authentic reflection!
        proc = _start_llama(loras, BANK_DIR / f"llama_wake_{c:02d}.log")
        try:
            routed = bank.route_query(source_blob, top_k=2) if loras else []
            if loras:
                bank.apply_llama_server_adapters("http://127.0.0.1:11439", routed, core_scale=0.75, engram_scale=0.55)
            # 1-token JIT warmup
            _query_chat("http://127.0.0.1:11439", "You are LabTwin.", "OK", max_tokens=4, temperature=0.0)
            sys_prompt = (STUDIO_DIR / "IDENTITY.md").read_text(encoding="utf-8").strip()
            reflection = _query_chat("http://127.0.0.1:11439", sys_prompt, user_prompt, max_tokens=260, temperature=0.72)
        finally:
            _stop_llama(proc)

        div = _diversity_metrics(reflection, recent_reflections)
        recent_reflections.append(reflection)

        # Log LabTwin's own experience into its isolated MEMORY.md + daily_fuel.jsonl
        with open(STUDIO_DIR / "MEMORY.md", "a", encoding="utf-8") as mf:
            mf.write(f"\n## {ts_cet} — Cycle #{c} ({'AI CORNER' if is_corner else 'OUTWARD'} · {climate_name})\n")
            mf.write(f"- **Input:** {source_blob[:260].replace(chr(10), ' ')}\n")
            mf.write(f"- **Reflection:** {reflection}\n")
        with open(BANK_DIR / "daily_fuel.jsonl", "a", encoding="utf-8") as df:
            df.write(json.dumps({
                "timestamp_cet": ts_cet,
                "source": "ai_corner" if is_corner else "outward_world",
                "user": user_prompt[:400],
                "assistant": reflection,
            }, ensure_ascii=False) + "\n")

        # 3) Autonomous Pantheon Sleep in a CLEAN SUBPROCESS so CUDA reclaims 100% of VRAM (0 MiB!) every cycle!
        sleep_proc = subprocess.run(
            [
                sys.executable,
                str(PANTHEON_DIR / "sleep_consolidator.py"),
                "--resident", RESIDENT,
                "--base-model", BASE_HF,
                "--force",
                "--max-steps", "10",
                "--arch", "gemma4",
                "--engram-scope", "attn_mlp",
            ],
            capture_output=True, text=True, check=False,
        )
        sleep_res: dict[str, Any] = {}
        raw_out = (sleep_proc.stdout or "").strip()
        j_start = raw_out.rfind("\n{")
        try:
            sleep_res = json.loads(raw_out[j_start:].strip() if j_start != -1 else raw_out)
        except Exception:
            sleep_res = {"action": "UNKNOWN", "rc": sleep_proc.returncode, "tail": raw_out[-240:]}
        if sleep_proc.returncode != 0:
            raise RuntimeError(f"sleep_consolidator failed (rc={sleep_proc.returncode}): {(sleep_proc.stderr or '')[-400:]}")
        time.sleep(2.0)

        # 4) Layer 4F Deep Meditation check (distill >=5 overlapping engrams -> Master Engram + cold_storage!)
        med_res = deep_meditation.run_deep_meditation(RESIDENT, arch="gemma4", dry_run=False)

        # 5) Post-Sleep Cognitive Eval (24-Q every cycle; 50-Q at Cycles 5, 10, 15, 20!)
        bank = semantic_router.PantheonBank(RESIDENT)
        loras_post = _collect_active_loras(bank)
        proc = _start_llama(loras_post, BANK_DIR / f"llama_eval_{c:02d}.log")
        try:
            if loras_post:
                bank.apply_llama_server_adapters("http://127.0.0.1:11439", [], core_scale=0.75, engram_scale=0.0)
            _query_chat("http://127.0.0.1:11439", "You are helpful.", "OK", max_tokens=4, temperature=0.0)
            ev24 = _run_24q("http://127.0.0.1:11439")
            ev50 = None
            if c % 5 == 0 or c == total_cycles:
                ev50 = deep_checkup_50.run_50q_battery("http://127.0.0.1:11439", "gemma4-26b")
        finally:
            _stop_llama(proc)

        engrams_now = bank.data.get("engrams") or []
        masters_now = [e for e in engrams_now if str(e.get("id", "")).startswith("master_")]
        cold_dir = BANK_DIR / "cold_storage"
        cold_cnt = len(list(cold_dir.glob("*.gguf"))) if cold_dir.is_dir() else 0

        row = {
            "cycle": c,
            "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
            "kind": "AI_CORNER" if is_corner else "OUTWARD",
            "climate": climate_name,
            "routed_ids": [e.get("id") for e in routed],
            "sleep_action": sleep_res.get("action"),
            "train_loss": (sleep_res.get("train_stats") or {}).get("train_loss"),
            "train_duration_s": (sleep_res.get("train_stats") or {}).get("duration_s"),
            "engram_minted": (sleep_res.get("crystallized_engram") or {}).get("id"),
            "meditation_distilled": int(med_res.get("distilled_masters") or 0),
            "active_engrams": len(engrams_now),
            "master_engrams": len(masters_now),
            "cold_storage_ggufs": cold_cnt,
            "eval_24q": f"{ev24['passed']}/{ev24['total']}",
            "eval_24q_pct": ev24["score_pct"],
            "eval_50q": f"{ev50['passed']}/{ev50['total']}" if ev50 else None,
            "eval_50q_pct": ev50["score_pct"] if ev50 else None,
            "eval_50q_cats": ev50["categories"] if ev50 else None,
            "diversity": div,
            "reflection_preview": reflection[:280],
            "cycle_total_s": round(time.monotonic() - t_cycle, 1),
        }
        _append_ledger(row)
        print(
            f"  [Cycle {c:02d} DONE in {row['cycle_total_s']}s] 24Q={row['eval_24q']} ({row['eval_24q_pct']}%)"
            + (f" | 50Q={row['eval_50q']} ({row['eval_50q_pct']}%)" if ev50 else "")
            + f" | loss={row['train_loss']} | TTR={div['ttr']} | inward={div['inward_word_rate']} | jac={div['max_jaccard_prev3']}"
            + f" | drawers={row['active_engrams']} (masters={row['master_engrams']}, cold={cold_cnt})",
            flush=True,
        )

    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        print(f"\n=== 20-CYCLE LAB TWIN COMPLETE -> {LEDGER_FILE} ===", flush=True)
        print(f"[Cleanup] Final RTX 5090 VRAM: {smi.stdout.strip()}", flush=True)
    except FileNotFoundError:
        print(f"\n=== 20-CYCLE LAB TWIN COMPLETE -> {LEDGER_FILE} ===", flush=True)


if __name__ == "__main__":
    main()
