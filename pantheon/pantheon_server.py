#!/usr/bin/env python3
"""
AI CORNER — Stage 2: Pantheon of Mind Live Proxy (`pantheon_server.py`)
$0 Forever · OpenAI-Compatible API (`:11440`) over `llama-server --parallel 2` (`:11439`).

Brings the full Era 10 Pantheon of Mind architecture to live chat (Open WebUI or AI CORNER):
  - Slot 0 (Live Human Chat, #1 priority):
      * `<1ms` Associative Semantic LoRA Router (`POST /lora-adapters`)
      * 3-Tier Unified Persistent Memory (Tier 0 ABOUT_G + Core + Recent + BM25)
      * Two-Tier In-Session Compaction (65% Tier 1 trim / 82% Tier 2 summary)
      * Live `n_probs: 5` capture with 0% lag
  - Post-<EOS> Entropy-Fork Micro-Probes:
      * Probes top high-entropy bifurcations (~3-5% of tokens) for 3 tokens on shared KV prefix
      * Filters out boring synonyms and runs an autonomous self-selection gate (0 or 1 spark)
  - Slot 1 (Background Curiosity Worker):
      * Quietly explores the selected baby idea while the user reads/types
      * When a new user message arrives on Slot 0, Slot 1 finishes its current sentence
        gracefully (never yanked mid-word!), saves partial progress to `curiosity_buffer.json`,
        and yields immediately to Slot 0!
  - Live Inspection Endpoints:
      * `GET /pantheon/status`    -> active resident, Engram Bank, Slot 1 state, last routed adapters
      * `GET /pantheon/curiosity` -> parked / paused / explored baby ideas
      * `POST /v1/chat/completions` -> standard OpenAI chat endpoint (works directly in Open WebUI!)
"""

from __future__ import annotations

import argparse
import http.server
import json
import math
import os
import re
import secrets
import socket
import socketserver
import subprocess
import sys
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
AI_CORNER_ROOT = PANTHEON_DIR.parent
TOOLKIT_DIR = AI_CORNER_ROOT / "_toolkit"

sys.path.insert(0, str(PANTHEON_DIR))
sys.path.insert(0, str(TOOLKIT_DIR))
import pantheon_config  # noqa: E402
import deep_meditation  # noqa: E402
import salience_scorer  # noqa: E402
import semantic_router  # noqa: E402
import sleep_consolidator  # noqa: E402
import urllib.parse  # noqa: E402
import voice_speak  # noqa: E402
import web_search  # noqa: E402
import tentacles  # noqa: E402
import game_companion  # noqa: E402

try:
    import unified_memory  # noqa: E402
except Exception:
    unified_memory = None
try:
    import two_tier_compaction  # noqa: E402
except Exception:
    two_tier_compaction = None


def _stop_llama_server_processes(wake_proc: subprocess.Popen[Any] | None = None) -> None:
    """Cross-platform clean termination of llama-server so GPU returns to 0 MiB."""
    _no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if wake_proc is not None and wake_proc.poll() is None:
        try:
            wake_proc.terminate()
            wake_proc.wait(timeout=6)
        except Exception:
            try:
                wake_proc.kill()
            except Exception:
                pass
    try:
        if os.name == "nt":
            subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"],
                capture_output=True, text=True, timeout=6, check=False, creationflags=_no_win,
            )
        else:
            subprocess.run(["pkill", "-f", "llama-server"], capture_output=True, text=True, timeout=6, check=False)
    except Exception:
        pass


class BackgroundCuriosityWorker:
    """Slot 1 background thinker: runs 3-token entropy micro-probes + explores 1 chosen baby idea,
    finishing its current sentence cleanly before pausing if a new user message arrives on Slot 0!"""

    def __init__(self, resident: str, llama_url: str, bank: semantic_router.PantheonBank, model_name: str = "copper") -> None:
        self.resident = resident
        self.llama_url = llama_url.rstrip("/")
        self.bank = bank
        self.model_name = model_name or "copper"
        self._pause_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.state: str = "idle"  # idle | probing | exploring | pausing_gracefully
        self.active_spark: str = ""
        self.spark_seq: int = 0
        self.last_completed_spark: dict[str, Any] | None = None

    def request_graceful_pause(self, wait_timeout_s: float = 2.5) -> None:
        """Signal Slot 1 to finish its current sentence cleanly and yield GPU to Slot 0."""
        self._pause_event.set()
        with self._lock:
            th = self._thread
            if th is not None and th.is_alive():
                self.state = "pausing_gracefully"
        if th is not None and th.is_alive():
            th.join(timeout=wait_timeout_s)

    def spawn_post_eos(self, prompt_context: str, assistant_reply: str, forks: list[dict[str, Any]]) -> None:
        if not forks:
            return
        self.request_graceful_pause(wait_timeout_s=1.0)
        with self._lock:
            self._pause_event.clear()
            self._thread = threading.Thread(
                target=self._run_worker,
                args=(prompt_context, assistant_reply, list(forks)),
                daemon=True,
            )
            self._thread.start()

    def _llama_complete(self, prompt: str, n_predict: int, slot_id: int = 1, stop: list[str] | None = None) -> str:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.72,
            "repeat_penalty": 1.18,
            "cache_prompt": True,
            "id_slot": slot_id,
        }
        if stop:
            payload["stop"] = stop
        req = urllib.request.Request(
            f"{self.llama_url}/completion",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("content") or "")

    def _llama_chat(self, messages: list[dict[str, str]], max_tokens: int, slot_id: int = 1, stop: list[str] | None = None) -> str:
        """Chat-templated Slot 1 call (thinking disabled for crisp, low-latency curiosity sparks)."""
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.72,
            "repeat_penalty": 1.15,
            "stream": False,
            "id_slot": slot_id,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if stop:
            payload["stop"] = stop
        req = urllib.request.Request(
            f"{self.llama_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = ((data.get("choices") or [{}])[0].get("message") or {})
        return str(msg.get("content") or "").strip()

    def _run_worker(self, prompt_context: str, assistant_reply: str, forks: list[dict[str, Any]]) -> None:
        try:
            self.state = "probing"
            candidates: list[str] = []
            # 1. 3-token micro-probes on top high-entropy forks (anchoring at the fork's prefix!)
            for fk in forks[:3]:
                if self._pause_event.is_set():
                    self.state = "idle"
                    return
                alt = str(fk.get("alt_token") or "").strip()
                main_tok = str(fk.get("main_token") or "").strip()
                # Slice assistant_reply cleanly up to the actual fork position when possible
                fork_prefix = assistant_reply[:300]
                if main_tok:
                    pos = assistant_reply.find(main_tok)
                    if 0 <= pos <= 1200:
                        fork_prefix = assistant_reply[max(0, pos - 300):pos].rstrip()
                probe_prompt = f"{prompt_context[-500:]}\n{fork_prefix} {alt}"
                try:
                    cont = self._llama_complete(probe_prompt, n_predict=4, slot_id=1)
                    snippet = f"{alt}{cont}".strip()
                    if len(snippet) >= 5:
                        candidates.append(snippet)
                except Exception:
                    continue

            if not candidates or self._pause_event.is_set():
                self.state = "idle"
                return

            # 2. Autonomous Self-Selection Gate (0 or 1 spark worth exploring!)
            c_list = "\n".join(f"{i+1}. \"{c}\"" for i, c in enumerate(candidates))
            gate_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are an autonomous mind's quiet curiosity filter. "
                        "Given divergent micro-sparks from your previous reply, decide if any points to a genuinely "
                        "interesting side question worth exploring privately. If NOT (boring synonyms/noise), reply ONLY `NONE`. "
                        "If YES, reply ONLY with ONE crisp side question (under 20 words, no preamble)."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Previous topic: {prompt_context[:260]}\n"
                        f"Micro-sparks:\n{c_list}\n\n"
                        f"Your choice (`NONE` or ONE short side question):"
                    ),
                },
            ]
            chosen = self._llama_chat(gate_messages, max_tokens=48, slot_id=1, stop=["\n"]).strip().strip('"').strip("'")
            if not chosen or "NONE" in chosen.upper()[:12] or self._pause_event.is_set():
                self.state = "idle"
                return

            # 3. Explore the chosen baby idea sentence-by-sentence (graceful sentence-end pause!)
            self.state = "exploring"
            self.active_spark = chosen[:180]
            accumulated = ""
            for _step in range(3):  # up to 3 crisp sentences, checking pause flag between sentences
                step_msgs = [
                    {
                        "role": "system",
                        "content": "You are quietly exploring a private side-thought. Write ONE concise, insightful next sentence only.",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Side question: {chosen}\n"
                            + (f"Thought so far: {accumulated}\nContinue with one next sentence:" if accumulated else "Begin with one opening sentence:")
                        ),
                    },
                ]
                sentence_chunk = self._llama_chat(step_msgs, max_tokens=56, slot_id=1, stop=["\n"])
                if sentence_chunk:
                    accumulated = f"{accumulated} {sentence_chunk}".strip()
                if self._pause_event.is_set():
                    # Graceful pause AFTER finishing the current sentence!
                    self.bank.park_curiosity_spark(chosen, partial_text=accumulated, status="paused_mid_thought")
                    self.state = "idle"
                    return
                if len(accumulated) > 420:
                    break

            self.bank.park_curiosity_spark(chosen, partial_text=accumulated, status="explored")
            self.spark_seq += 1
            self.last_completed_spark = {
                "seq": self.spark_seq,
                "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
                "spark": chosen,
                "thought": accumulated,
            }
            # Mature-Thread 3-Branch Crown Expansion (only while Slot 0 is idle; runs once per >=3-cycle mature thread)
            if not self._pause_event.is_set():
                try:
                    import living_threads
                    living_threads.sprout_crown_branches_if_needed(
                        self.bank.root,
                        self.llama_url,
                        getattr(self, "model_name", "copper") or "copper",
                        int(self.bank.data.get("sleep_cycles", 0) or 1),
                    )
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            self.state = "idle"


class PantheonProxyState:
    def __init__(self, resident: str, model_label: str, llama_url: str, num_ctx: int = 16384, port: int = 11440) -> None:
        self.resident = resident
        self.model_label = model_label
        self.llama_url = llama_url.rstrip("/")
        self.num_ctx = num_ctx
        self.port = port
        self.bank = semantic_router.PantheonBank(resident)
        self.curiosity = BackgroundCuriosityWorker(resident, llama_url, self.bank, model_name=model_label)
        self.compactor = two_tier_compaction.TwoTierCompactor() if two_tier_compaction else None
        self.cam_token = secrets.token_urlsafe(12)
        self.last_routed: list[dict[str, Any]] = []
        self.last_forks: list[dict[str, Any]] = []
        self.turns_served = 0
        self.identity_file = AI_CORNER_ROOT / resident / "IDENTITY.md"
        self.daily_fuel_file = self.bank.root / "daily_fuel.jsonl"
        self.prefs_file = self.bank.root / "copper_prefs.json"
        self._prefs_lock = threading.Lock()
        self.prefs = self._load_prefs()
        self.tentacles = tentacles.TentacleManager(self.bank.root)
        self.sleep_running = False
        self.sleep_status = "idle"
        self.sleep_log_file = PANTHEON_DIR / "copper_ui_sleep.log"
        self.visit_running = False
        self.visit_status = "idle"
        self.visit_log_file = PANTHEON_DIR / "copper_ui_visit.log"
        self._fuel_lock = threading.Lock()
        self.game = game_companion.GameCompanionHub(
            resident=resident,
            llama_url=llama_url,
            identity_fn=self.load_identity_seed,
            log_fuel_fn=self.log_daily_fuel,
            pause_slot1_fn=self.curiosity.request_graceful_pause,
            is_busy_fn=self._brain_busy_reason,
            brain_ready_fn=self._is_brain_ready_for_game,
            port=port,
        )
        self.latest_phone_snap: dict[str, Any] = {"seq": 0, "data_url": "", "name": ""}
        self.sessions_dir = self.bank.root / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.lan_ip = self._detect_lan_ip()
        self._wake_lock = threading.Lock()
        self.wake_proc: subprocess.Popen[Any] | None = None
        self._avatar_lock = threading.Lock()
        self.avatar_proc: subprocess.Popen[Any] | None = None
        self._activity_lock = threading.Lock()
        self._live_activity: dict[str, Any] = {
            "state": "idle",
            "seq": 0,
            "preview": "",
            "meta": "",
            "until_ts": 0.0,
        }
        self._adapters_initialized = False
        self._mmproj_phase_t0: float | None = None
        self._audio_ears_available: bool | None = None
        self._audio_ears_lock = threading.Lock()
        self._telem_lock = threading.Lock()
        self._telem_ts: float = 0.0
        self._cached_gpu: dict[str, Any] = {
            "vram_used_mib": 0, "vram_free_mib": 0, "vram_total_mib": 0,
            "gpu_util_pct": 0, "temp_c": 0, "power_w": 0.0,
        }
        self._cached_vram_str: str = "unavailable"
        self._cached_llama_alive: bool = False

    @staticmethod
    def _detect_lan_ip() -> str:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("10.255.255.255", 1))
                ip = str(s.getsockname()[0] or "")
                if ip and not ip.startswith("127."):
                    return ip
        except Exception:
            pass
        return "127.0.0.1"

    def get_gpu_and_proc_telemetry(self, ttl_s: float = 4.5) -> tuple[dict[str, Any], str, bool]:
        """Thread-safe TTL-cached nvidia-smi + llama-server process check (prevents WDDM subprocess storms)."""
        now = time.monotonic()
        with self._telem_lock:
            if (now - self._telem_ts) < ttl_s and self._cached_gpu.get("vram_total_mib", 0) > 0:
                proc_alive = (self.wake_proc is not None and self.wake_proc.poll() is None) or self._cached_llama_alive
                return dict(self._cached_gpu), self._cached_vram_str, proc_alive

        gpu_info: dict[str, Any] = {
            "vram_used_mib": 0, "vram_free_mib": 0, "vram_total_mib": 0,
            "gpu_util_pct": 0, "temp_c": 0, "power_w": 0.0,
        }
        vram_str = "unavailable"
        try:
            smi = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=3.0, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            first_line = ((smi.stdout or "").strip().splitlines() or [""])[0]
            parts = [p.strip() for p in first_line.split(",") if p.strip()]
            if len(parts) >= 5:
                pwr_raw = parts[5] if len(parts) > 5 else ""
                try:
                    pwr_val: float | None = round(float(pwr_raw), 1)
                except Exception:
                    pwr_val = None
                gpu_info = {
                    "vram_used_mib": int(float(parts[0])),
                    "vram_free_mib": int(float(parts[1])),
                    "vram_total_mib": int(float(parts[2])),
                    "gpu_util_pct": int(float(parts[3])),
                    "temp_c": int(float(parts[4])),
                    "power_w": pwr_val,
                }
                pwr_txt = f" · {pwr_val}W" if pwr_val is not None else ""
                vram_str = (
                    f"{gpu_info['vram_used_mib']} / {gpu_info['vram_total_mib']} MiB"
                    f" · {gpu_info['temp_c']}°C · {gpu_info['gpu_util_pct']}%{pwr_txt}"
                )
        except Exception:
            pass

        llama_alive = self.wake_proc is not None and self.wake_proc.poll() is None
        if not llama_alive:
            try:
                if os.name == "nt":
                    tl = subprocess.run(
                        ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/NH"],
                        capture_output=True, text=True, timeout=2.0, check=False,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    llama_alive = "llama-server.exe" in (tl.stdout or "").lower()
                else:
                    pg = subprocess.run(
                        ["pgrep", "-f", "llama-server"],
                        capture_output=True, text=True, timeout=2.0, check=False,
                    )
                    llama_alive = (pg.returncode == 0 and bool((pg.stdout or "").strip()))
            except Exception:
                llama_alive = False

        with self._telem_lock:
            self._telem_ts = time.monotonic()
            self._cached_gpu = dict(gpu_info)
            self._cached_vram_str = vram_str
            self._cached_llama_alive = llama_alive
        return gpu_info, vram_str, llama_alive

    def get_readiness_info(self) -> dict[str, Any]:
        """Unified readiness + boot-stage tracker combining /health, cached VRAM, process state & llama log."""
        ready = False
        try:
            with urllib.request.urlopen(f"{self.llama_url}/health", timeout=1) as r:
                ready = (r.status == 200)
        except Exception:
            ready = False

        if ready:
            self._mmproj_phase_t0 = None
            if not self._adapters_initialized:
                # Initialize clean baseline scales (living_core=0.75, unrouted engrams=0.0) after --lora-init-without-apply
                if self.bank.apply_llama_server_adapters(self.llama_url, []):
                    self._adapters_initialized = True
            return {
                "llama_ready": True,
                "llama_alive": True,
                "audio_ears": self.check_native_audio_ears(),
                "load_pct": 100,
                "stage": "Cu · 29 · AWAKE",
                "brain_state": "AWAKE",
            }

        self._adapters_initialized = False
        with self._audio_ears_lock:
            self._audio_ears_available = None
        if self.sleep_running:
            self._mmproj_phase_t0 = None
            return {
                "llama_ready": False,
                "llama_alive": False,
                "load_pct": 0,
                "stage": f"SLEEPING ({self.sleep_status})",
                "brain_state": "SLEEPING",
            }
        if self.visit_running:
            self._mmproj_phase_t0 = None
            return {
                "llama_ready": False,
                "llama_alive": False,
                "load_pct": 0,
                "stage": f"VISITING AI CORNER ({self.visit_status})",
                "brain_state": "VISITING",
            }

        gpu_info, _, llama_alive = self.get_gpu_and_proc_telemetry(ttl_s=1.8)
        if not llama_alive:
            self._mmproj_phase_t0 = None
            return {
                "llama_ready": False,
                "llama_alive": False,
                "load_pct": 0,
                "stage": "RESTING (0 MiB)",
                "brain_state": "RESTING (0 MiB)",
            }

        log_tail = self._clean_log_tail(PANTHEON_DIR / "copper_llama_server.log", max_lines=24)
        used_mib = float(gpu_info.get("vram_used_mib") or 0)
        if "loaded multimodal model" in log_tail or "initializing, n_slots" in log_tail:
            pct = 98
            stage = "INITIALIZING DUAL KV SLOTS..."
        elif "llama threadpool init" in log_tail or used_mib >= 17200:
            if self._mmproj_phase_t0 is None:
                self._mmproj_phase_t0 = time.monotonic()
            elapsed = max(0.0, time.monotonic() - self._mmproj_phase_t0)
            n_loras = (1 if (self.bank.root / "living_core.gguf").is_file() else 0) + len(list(self.bank.root.glob("engram_*.gguf")))
            pct = min(97, 88 + int(elapsed / 10.0))
            stage = f"LOADING {n_loras} LORA(S) & VISION PROJECTOR..."
        else:
            self._mmproj_phase_t0 = None
            pct = min(87, max(2, int(round((used_mib / 17650.0) * 87.0))))
            stage = f"LOADING GEMMA 4 WEIGHTS ({used_mib / 1024.0:.1f} GB VRAM)..."

        return {
            "llama_ready": False,
            "llama_alive": True,
            "load_pct": pct,
            "stage": stage,
            "brain_state": "WAKING",
        }

    @staticmethod
    def _clean_log_tail(path: Path, max_lines: int = 32) -> str:
        if not path.is_file():
            return ""
        try:
            raw = path.read_text(encoding="utf-8", errors="ignore")
            # Strip ANSI escape codes & collapse carriage-return progress bars cleanly
            raw = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw)
            cleaned_lines: list[str] = []
            for ln in raw.splitlines():
                if "\r" in ln:
                    ln = ln.split("\r")[-1]
                ln = ln.rstrip()
                if ln:
                    cleaned_lines.append(ln)
            return "\n".join(cleaned_lines[-max_lines:])
        except Exception:
            return ""

    def _load_prefs(self) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "extended_ctx_32k": False,
            "avatar_skin": "chibi",
            "avatar_size": 190,
            "avatar_tts": True,
            "avatar_x": None,
            "avatar_y": None,
        }
        if self.prefs_file.is_file():
            try:
                data = json.loads(self.prefs_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    defaults["extended_ctx_32k"] = bool(data.get("extended_ctx_32k", False))
                    sk = str(data.get("avatar_skin") or "chibi").lower()
                    if sk in ("chibi", "owl", "mandala"):
                        defaults["avatar_skin"] = sk
                    try:
                        raw_sz = int(data.get("avatar_size") or 190)
                        sz = {120: 150, 152: 190, 192: 240}.get(raw_sz, raw_sz)
                        if sz in (150, 190, 240, 300):
                            defaults["avatar_size"] = sz
                    except Exception:
                        pass
                    if "avatar_tts" in data:
                        defaults["avatar_tts"] = bool(data["avatar_tts"])
                    for k in ("avatar_x", "avatar_y"):
                        if isinstance(data.get(k), int) and -4000 <= data[k] <= 12000:
                            defaults[k] = data[k]
            except Exception:
                pass
        return defaults

    def save_prefs(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._prefs_lock:
            if "extended_ctx_32k" in patch:
                self.prefs["extended_ctx_32k"] = bool(patch["extended_ctx_32k"])
            if "avatar_skin" in patch:
                sk = str(patch["avatar_skin"] or "").lower()
                if sk in ("chibi", "owl", "mandala"):
                    self.prefs["avatar_skin"] = sk
            if "avatar_size" in patch:
                try:
                    raw_sz = int(patch["avatar_size"])
                    sz = {120: 150, 152: 190, 192: 240}.get(raw_sz, raw_sz)
                    if sz in (150, 190, 240, 300):
                        self.prefs["avatar_size"] = sz
                except Exception:
                    pass
            if "avatar_tts" in patch:
                self.prefs["avatar_tts"] = bool(patch["avatar_tts"])
            for k in ("avatar_x", "avatar_y"):
                if k in patch:
                    v = patch[k]
                    if v is None:
                        self.prefs[k] = None
                    elif isinstance(v, int) and not isinstance(v, bool) and -4000 <= v <= 12000:
                        self.prefs[k] = v
            snapshot = dict(self.prefs)
            try:
                self.prefs_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.prefs_file.with_name(f"{self.prefs_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
                os.replace(tmp, self.prefs_file)
            except Exception:
                pass
            return {"ok": True, **snapshot, "active_num_ctx": self.num_ctx}

    def get_prefs_snapshot(self) -> dict[str, Any]:
        with self._prefs_lock:
            return dict(self.prefs)

    def avatar_running(self) -> bool:
        with self._avatar_lock:
            if self.avatar_proc is not None and self.avatar_proc.poll() is None:
                return True
            self.avatar_proc = None
            return False

    def set_live_activity(self, state_name: str, preview: str = "", meta: str = "", hold_s: float = 0.0) -> None:
        """Broadcast Copper's live brain state (idle/listening/thinking/speaking) to the floating avatar."""
        now = time.monotonic()
        with self._activity_lock:
            cur_seq = int(self._live_activity.get("seq") or 0)
            new_seq = cur_seq + 1 if preview else cur_seq
            self._live_activity = {
                "state": str(state_name or "idle"),
                "seq": new_seq,
                "preview": str(preview or "")[:240],
                "meta": str(meta or "")[:48],
                "until_ts": (now + float(hold_s)) if hold_s > 0 else 0.0,
            }

    def get_live_activity(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._activity_lock:
            act = dict(self._live_activity)
            until = float(act.get("until_ts") or 0.0)
            if act.get("state") != "idle" and until > 0.0 and now > until:
                self._live_activity["state"] = "idle"
                self._live_activity["until_ts"] = 0.0
                act["state"] = "idle"
            return {
                "state": act.get("state", "idle"),
                "seq": int(act.get("seq") or 0),
                "preview": act.get("preview", ""),
                "meta": act.get("meta", ""),
            }

    def stop_avatar(self) -> None:
        with self._avatar_lock:
            proc = self.avatar_proc
            self.avatar_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def toggle_avatar(self, desired: bool | None = None) -> dict[str, Any]:
        running = self.avatar_running()
        want = (not running) if desired is None else bool(desired)
        if not want:
            self.stop_avatar()
            return {"ok": True, "running": False, "skin": self.prefs.get("avatar_skin", "chibi")}
        if running:
            return {"ok": True, "running": True, "skin": self.prefs.get("avatar_skin", "chibi")}
        script = PANTHEON_DIR / "copper_avatar.py"
        if not script.is_file():
            return {"ok": False, "running": False, "error": "copper_avatar.py not found."}
        with self._avatar_lock:
            if self.avatar_proc is not None and self.avatar_proc.poll() is None:
                return {"ok": True, "running": True, "skin": self.prefs.get("avatar_skin", "chibi")}
            try:
                self.avatar_proc = subprocess.Popen(
                    [sys.executable, str(script), "--port", str(self.port), "--parent-pid", str(os.getpid())],
                    cwd=str(PANTHEON_DIR),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception as exc:
                self.avatar_proc = None
                return {"ok": False, "running": False, "error": str(exc)}
        return {"ok": True, "running": True, "skin": self.prefs.get("avatar_skin", "chibi")}

    def wake_llama_server_async(self) -> tuple[bool, str]:
        with self._wake_lock:
            if self.sleep_running or self.visit_running:
                return False, "Cannot wake live chat brain while Sleep or AI CORNER Visit is running."
            try:
                with urllib.request.urlopen(f"{self.llama_url}/health", timeout=1) as r:
                    if r.status == 200:
                        return True, "Copper's brain is already awake on RTX 5090."
            except Exception:
                pass

            _, _, llama_alive = self.get_gpu_and_proc_telemetry(ttl_s=0.0)
            if llama_alive:
                return True, "Copper's brain is already loading into RTX 5090 VRAM..."

            self._adapters_initialized = False
            self._mmproj_phase_t0 = None
            with self._audio_ears_lock:
                self._audio_ears_available = None
            ext32 = bool(self.prefs.get("extended_ctx_32k", False))
            cfg = pantheon_config.load_config()
            preset = pantheon_config.get_active_preset(cfg)
            base_ctx = int(preset.get("ctx_size") or 16384)
            ctx_tokens = max(32768, base_ctx * 2) if ext32 else base_ctx
            parallel_slots = pantheon_config.resolve_parallel_slots(cfg)
            u_llama = urllib.parse.urlsplit(self.llama_url)
            llama_host = u_llama.hostname or "127.0.0.1"
            llama_port = int(u_llama.port or 11439)
            self.num_ctx = ctx_tokens
            llama_bin = pantheon_config.resolve_llama_server()
            blob = pantheon_config.resolve_model_gguf(cfg)
            mmproj = pantheon_config.resolve_mmproj_gguf(cfg)
            if not Path(llama_bin).is_file():
                return False, f"llama-server binary not found ({llama_bin}). Place it in pantheon/bin/ or on PATH."
            if not blob.is_file():
                return False, f"Model GGUF not found ({blob}). Set gguf_model_path in config.json or PANTHEON_MODEL_GGUF."
            loras = self.bank.get_active_lora_paths(persist_ids=True)
            cmd = [
                str(llama_bin), "-m", str(blob),
                "--host", llama_host, "--port", str(llama_port),
                "-ngl", "99", "-c", str(ctx_tokens), "--parallel", str(parallel_slots), "--kv-unified", "--flash-attn", "on",
            ]
            if mmproj is not None and mmproj.is_file():
                cmd += ["--mmproj", str(mmproj)]
            if ext32:
                cmd += ["-ctk", "q8_0", "-ctv", "q8_0"]
            if loras:
                cmd += ["--lora", ",".join(loras), "--lora-init-without-apply"]
            with open(PANTHEON_DIR / "copper_llama_server.log", "w", encoding="utf-8") as lf:
                self.wake_proc = subprocess.Popen(
                    cmd,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            with self._telem_lock:
                self._cached_llama_alive = True
            kv_note = f"{ctx_tokens // 1024}K (q8_0 KV)" if ext32 else f"{ctx_tokens // 1024}K (FP16 KV)"
            ears_note = mmproj.name if (mmproj and mmproj.is_file()) else "Text-Only"
            return True, f"Waking {self.resident}'s brain [{kv_note} · {ears_note}] with {len(loras)} active LoRA(s)..."

    def check_native_audio_ears(self) -> bool:
        """Return True if the live llama-server exposes modalities.audio == True (cached while awake)."""
        if self.sleep_running or self.visit_running:
            return False
        with self._audio_ears_lock:
            cached = self._audio_ears_available
        if cached is not None:
            return cached
        try:
            with urllib.request.urlopen(f"{self.llama_url}/props", timeout=2.0) as resp:
                if resp.status == 200:
                    props = json.loads(resp.read().decode("utf-8", errors="replace"))
                    has_audio = bool((props.get("modalities") or {}).get("audio", False))
                    with self._audio_ears_lock:
                        self._audio_ears_available = has_audio
                    return has_audio
        except Exception:
            pass
        return False

    def transcribe_with_native_ears(self, raw_audio: bytes) -> dict[str, Any] | None:
        """Fast (~240ms) GPU transcription via Copper's native Stage 4c Conformer ears on Slot 1.
        Returns None when Copper's brain is resting/busy, audio is non-WAV, or audio modality is unavailable,
        allowing clean fallback to CPU faster-whisper.
        """
        if self.sleep_running or self.visit_running:
            return None
        if len(raw_audio) < 44 or raw_audio[:4] != b"RIFF" or raw_audio[8:12] != b"WAVE":
            return None
        if not self.check_native_audio_ears():
            return None

        import base64 as _b64
        self.curiosity.request_graceful_pause(wait_timeout_s=1.5)
        t0 = time.perf_counter()
        payload = {
            "model": self.model_label,
            "id_slot": 1,
            "cache_prompt": False,
            "temperature": 0.0,
            "max_tokens": 256,
            "reasoning_budget": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "stop": ["<end_of_turn>", "<turn|>"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": _b64.b64encode(raw_audio).decode("ascii"),
                                "format": "wav",
                            },
                        },
                        {"type": "text", "text": "Transcribe this speech accurately."},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            f"{self.llama_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25.0) as resp:
                if resp.status != 200:
                    return None
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            ch = (data.get("choices") or [{}])[0]
            txt = str((ch.get("message") or {}).get("content") or "")
            txt = txt.replace("<end_of_turn>", "").replace("<turn|>", "").strip()
            if not txt:
                return None
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            return {
                "ok": True,
                "text": txt,
                "engine": "copper_native_ears_stage4c",
                "latency_ms": elapsed_ms,
            }
        except Exception:
            with self._audio_ears_lock:
                self._audio_ears_available = None
            return None

    def trigger_visit_async(self) -> tuple[bool, str]:
        visit_script = AI_CORNER_ROOT / "_toolkit" / "local_model_breaktime.py"
        if not visit_script.is_file():
            return False, "Optional AI CORNER sensory rooms script (`_toolkit/local_model_breaktime.py`) is not installed in this standalone repo."
        with self._wake_lock:
            if self.visit_running or self.sleep_running:
                return False, "Another GPU task (visit or sleep) is already running."
            self.visit_running = True
            self.visit_status = "stopping_llama_server"

        def _worker() -> None:
            _no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                self.game.pause_for_sleep_or_visit(wait_s=2.0)
                self.curiosity.request_graceful_pause(wait_timeout_s=2.0)
                _stop_llama_server_processes(self.wake_proc)
                time.sleep(2.0)
                # Ensure Ollama daemon is genuinely ready on :11434 (poll up to 15s)
                ollama_ok = False
                try:
                    urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2)
                    ollama_ok = True
                except Exception:
                    subprocess.Popen(["ollama", "serve"], creationflags=_no_win)
                    for _ in range(15):
                        time.sleep(1.0)
                        try:
                            urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2)
                            ollama_ok = True
                            break
                        except Exception:
                            pass
                if not ollama_ok:
                    self.visit_status = "error: ollama daemon failed to start on :11434"
                    return
                self.visit_status = "visiting_ai_corner"
                env = dict(os.environ)
                env["PYTHONUTF8"] = "1"
                env["PYTHONIOENCODING"] = "utf-8"
                cmd = [
                    sys.executable,
                    str(AI_CORNER_ROOT / "_toolkit" / "local_model_breaktime.py"),
                    "--model", "gemma4-26b:24k",
                    "--mode", "free-choice",
                    "--studio", self.resident,
                    "--num-ctx", "24576",
                ]
                with open(self.visit_log_file, "w", encoding="utf-8") as lf:
                    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, creationflags=_no_win)
                    rc = proc.wait()
                subprocess.run(["ollama", "stop", "gemma4-26b:24k"], capture_output=True, check=False, creationflags=_no_win)
                self.bank.reload_in_place()
                self.visit_status = "completed" if rc == 0 else f"failed (exit {rc})"
            except Exception as exc:
                self.visit_status = f"error: {exc}"
            finally:
                with self._wake_lock:
                    self.visit_running = False

        threading.Thread(target=_worker, daemon=True).start()
        return True, "Copper is heading into AI CORNER (releasing live chat VRAM first)..."

    def trigger_sleep_async(self, force: bool = False) -> tuple[bool, str]:
        with self._wake_lock:
            if self.sleep_running or self.visit_running:
                return False, "Another GPU task (sleep or AI CORNER visit) is already running."
            self.sleep_running = True
            self.sleep_status = "stopping_llama_server"

        def _worker() -> None:
            _no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                self.game.pause_for_sleep_or_visit(wait_s=2.0)
                self.curiosity.request_graceful_pause(wait_timeout_s=2.0)
                # Release llama-server VRAM cleanly before QLoRA/BF16 sleep starts
                _stop_llama_server_processes(self.wake_proc)
                time.sleep(2.0)
                self.sleep_status = "sleeping"
                ps1_script = PANTHEON_DIR / "sleep_copper.ps1"
                if os.name == "nt" and ps1_script.is_file():
                    cmd = [
                        "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                        "-File", str(ps1_script),
                        "-MaxSteps", "12",
                    ]
                    if force:
                        cmd.append("-Force")
                    with open(self.sleep_log_file, "w", encoding="utf-8") as lf:
                        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, creationflags=_no_win)
                        rc = proc.wait()
                else:
                    # Cross-platform pure-Python sleep pipeline: NREM -> Eval Gate + Rollback + REM -> Deep Meditation
                    cfg = pantheon_config.load_config()
                    preset = pantheon_config.get_active_preset(cfg)
                    hf_base = str(preset.get("hf_base_model") or "google/gemma-4-26B-A4B-it")
                    arch = str(preset.get("gguf_arch") or "gemma4")
                    max_steps = str(int(preset.get("sleep_max_steps") or 12))
                    rc = 0
                    with open(self.sleep_log_file, "w", encoding="utf-8") as lf:
                        s_cmd = [
                            sys.executable, "-u", str(PANTHEON_DIR / "sleep_consolidator.py"),
                            "--resident", self.resident, "--base-model", hf_base,
                            "--arch", arch, "--max-steps", max_steps,
                        ]
                        if force:
                            s_cmd.append("--force")
                        # Stream sleep_consolidator output live into sleep_log_file so Observatory updates in real time!
                        action = ""
                        p1 = subprocess.Popen(
                            s_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", creationflags=_no_win,
                        )
                        if p1.stdout is not None:
                            for _ln in p1.stdout:
                                lf.write(_ln)
                                lf.flush()
                                _s = _ln.strip()
                                if _s.startswith("PANTHEON_SLEEP_JSON:"):
                                    try:
                                        action = str(json.loads(_s[len("PANTHEON_SLEEP_JSON:"):]).get("action") or "")
                                    except Exception:
                                        pass
                        rc = p1.wait()
                        if rc == 0 and action != "SKIP_SLEEP":
                            p2 = subprocess.run(
                                [sys.executable, str(PANTHEON_DIR / "morning_wakeup.py"), "--resident", self.resident, "--arch", arch],
                                stdout=lf, stderr=subprocess.STDOUT, creationflags=_no_win,
                            )
                            rc = p2.returncode
                            if rc == 0:
                                p3 = subprocess.run(
                                    [sys.executable, str(PANTHEON_DIR / "deep_meditation.py"), "--resident", self.resident, "--arch", arch],
                                    stdout=lf, stderr=subprocess.STDOUT, creationflags=_no_win,
                                )
                                rc = p3.returncode
                # Reload bank metadata in-place so Observatory & Slot 1 worker share fresh data!
                self.bank.reload_in_place()
                if rc == 0:
                    self.sleep_status = "completed"
                elif rc == 2:
                    self.sleep_status = "rolled_back (eval gate protected previous weights)"
                else:
                    self.sleep_status = f"failed (exit {rc})"
            except Exception as exc:
                self.sleep_status = f"error: {exc}"
            finally:
                with self._wake_lock:
                    self.sleep_running = False

        threading.Thread(target=_worker, daemon=True).start()
        return True, "Copper is going to sleep (releasing llama-server VRAM first)..."

    def _is_brain_ready_for_game(self) -> bool:
        """Fast check that llama-server is awake and baseline LoRA adapters (living_core=0.75) are initialized."""
        try:
            with urllib.request.urlopen(f"{self.llama_url}/health", timeout=0.8) as r:
                if r.status != 200:
                    return False
        except Exception:
            return False
        if not self._adapters_initialized:
            if self.bank.apply_llama_server_adapters(self.llama_url, []):
                self._adapters_initialized = True
        return True

    def _brain_busy_reason(self) -> tuple[bool, str]:
        if self.sleep_running:
            return True, f"Copper is currently sleeping ({self.sleep_status})."
        if self.visit_running:
            return True, f"Copper is currently visiting AI CORNER ({self.visit_status})."
        return False, ""

    def load_identity_seed(self) -> str:
        if self.identity_file.is_file():
            try:
                return self.identity_file.read_text(encoding="utf-8").strip()
            except Exception:
                return ""
        return ""

    def log_daily_fuel(
        self,
        user_text: str,
        assistant_text: str,
        source: str = "live_chat",
        mean_nll: float | None = None,
        milestone: bool = False,
    ) -> bool:
        if not user_text.strip() and not assistant_text.strip():
            return False
        rec: dict[str, Any] = {
            "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
            "source": source,
            "user": user_text.strip(),
            "assistant": assistant_text.strip(),
        }
        if mean_nll is not None and math.isfinite(mean_nll):
            rec["mean_nll"] = round(float(mean_nll), 4)
        if milestone:
            rec["milestone"] = True
        try:
            with self._fuel_lock:
                self.daily_fuel_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self.daily_fuel_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return True
        except Exception:
            return False

    @staticmethod
    def _compute_mean_nll(lp_content: list[dict[str, Any]]) -> float | None:
        vals: list[float] = []
        for item in lp_content or []:
            if isinstance(item, dict):
                lp = item.get("logprob")
                if isinstance(lp, (int, float)) and math.isfinite(lp):
                    vals.append(-float(lp))
        return round(sum(vals) / len(vals), 4) if vals else None

    def persist_chat_to_unified_memory(
        self,
        user_text: str,
        assistant_text: str,
        source: str = "live_chat",
        session_key: str = "",
    ) -> None:
        """Persist #remember, [MEMORY_NOTE:...], and compact chat digest into 3-tier MEMORY.md
        so live desktop conversations survive across sleep cycles even after daily_fuel.jsonl archives!"""
        if unified_memory is None or source not in ("live_chat", "avatar_chat", "spark_thread"):
            return
        if not (user_text.strip() or assistant_text.strip()):
            return
        try:
            skey = session_key.strip() or f"{source}-{datetime.now(CET).strftime('%Y%m%d')}"
            label = {
                "live_chat": "Copper Desktop Chat",
                "avatar_chat": "Copper Floating Avatar",
                "spark_thread": "Copper Spark Thread",
            }.get(source, "Copper Desktop")
            unified_memory.log_chat_interaction(
                AI_CORNER_ROOT,
                self.resident,
                label,
                user_text,
                assistant_text,
                session_key=skey,
                auto_summarize_chat=True,
            )
        except Exception:
            pass

    @staticmethod
    def _meaningful_words(text: str) -> set[str]:
        stop = {"that", "this", "with", "from", "have", "what", "when", "where", "there", "about", "would", "could", "should", "their", "into", "your", "does", "just", "like", "some", "more", "than", "been", "were", "will"}
        words = set()
        for raw in text.lower().split():
            w = raw.strip(".,:;!?()[]{}\"'`-*_/\\")
            if len(w) >= 4 and w not in stop:
                words.add(w)
        return words

    def select_back_of_mind_sparks(self, query: str, is_first_turn: bool = False) -> list[dict[str, Any]]:
        """Human-style Back-of-Mind Whisper:
        - On Turn 1: gently surfaces latest `rem_seed` (morning dream question) + up to 1 `paused_mid_thought`.
        - On later turns: ONLY surfaces an unshared spark if the user's message naturally resonates (>=2 meaningful words).
        """
        if not self.bank.curiosity_file.is_file():
            return []
        try:
            buf = json.loads(self.bank.curiosity_file.read_text(encoding="utf-8"))
        except Exception:
            return []

        unshared = [item for item in buf if item.get("status") != "shared" and str(item.get("spark") or "").strip()]
        if not unshared:
            return []

        picked: list[dict[str, Any]] = []
        if is_first_turn:
            rem_items = [it for it in reversed(unshared) if it.get("status") == "rem_seed"]
            paused_items = [it for it in reversed(unshared) if it.get("status") == "paused_mid_thought"]
            if rem_items:
                picked.append(rem_items[0])
            if paused_items:
                picked.append(paused_items[0])
            return picked[:2]

        q_words = self._meaningful_words(query)
        if not q_words:
            return []
        scored: list[tuple[int, dict[str, Any]]] = []
        for it in unshared:
            s_words = self._meaningful_words(f"{it.get('spark', '')} {it.get('partial_text', '')}")
            overlap = len(q_words & s_words)
            if overlap >= 2:
                scored.append((overlap, it))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [it for _, it in scored[:2]]

    def mark_shared_sparks(self, reply_text: str, surfaced: list[dict[str, Any]]) -> None:
        """Retire a surfaced spark (`status='shared'`) once the resident naturally brings it up in chat."""
        if not surfaced or not reply_text.strip() or not self.bank.curiosity_file.is_file():
            return
        r_words = self._meaningful_words(reply_text)
        shared_keys: set[str] = set()
        for sp in surfaced:
            s_words = self._meaningful_words(str(sp.get("spark") or ""))
            if len(r_words & s_words) >= 2:
                shared_keys.add(str(sp.get("spark") or ""))
        if not shared_keys:
            return
        try:
            with semantic_router._CURIOSITY_LOCK:
                buf = json.loads(self.bank.curiosity_file.read_text(encoding="utf-8"))
                changed = False
                for item in buf:
                    if str(item.get("spark") or "") in shared_keys and item.get("status") != "shared":
                        item["status"] = "shared"
                        changed = True
                if changed:
                    semantic_router._atomic_write_text(
                        self.bank.curiosity_file,
                        json.dumps(buf, indent=2, ensure_ascii=False),
                    )
        except Exception:
            pass


def _win32_show_copper_window(sw_cmd: int) -> bool:
    """Safely find Copper Desktop's standalone Edge/Chrome window (64-bit HWND safe) and apply ShowWindow."""
    if os.name != "nt":
        return False
    try:
        import ctypes as _ct
        from ctypes import wintypes as _wt
        user32 = _ct.windll.user32
        user32.IsWindowVisible.argtypes = [_wt.HWND]
        user32.IsWindowVisible.restype = _wt.BOOL
        user32.GetWindowTextLengthW.argtypes = [_wt.HWND]
        user32.GetWindowTextLengthW.restype = _ct.c_int
        user32.GetWindowTextW.argtypes = [_wt.HWND, _wt.LPWSTR, _ct.c_int]
        user32.GetWindowTextW.restype = _ct.c_int
        user32.GetClassNameW.argtypes = [_wt.HWND, _wt.LPWSTR, _ct.c_int]
        user32.GetClassNameW.restype = _ct.c_int
        user32.ShowWindow.argtypes = [_wt.HWND, _ct.c_int]
        user32.ShowWindow.restype = _wt.BOOL
        EnumWindowsProc = _ct.WINFUNCTYPE(_wt.BOOL, _wt.HWND, _wt.LPARAM)
        user32.EnumWindows.argtypes = [EnumWindowsProc, _wt.LPARAM]
        user32.EnumWindows.restype = _wt.BOOL

        found_hwnd = 0

        def _cb(hwnd, _lparam):
            nonlocal found_hwnd
            if user32.IsWindowVisible(hwnd):
                cls_buf = _ct.create_unicode_buffer(128)
                user32.GetClassNameW(hwnd, cls_buf, 128)
                if "Chrome_WidgetWin" not in cls_buf.value:
                    return True
                ln = user32.GetWindowTextLengthW(hwnd)
                if ln > 0:
                    buf = _ct.create_unicode_buffer(ln + 1)
                    user32.GetWindowTextW(hwnd, buf, ln + 1)
                    if "Copper (Cu)" in buf.value or "Pantheon Desktop" in buf.value:
                        found_hwnd = hwnd
                        return False
            return True

        user32.EnumWindows(EnumWindowsProc(_cb), 0)
        if found_hwnd:
            user32.IsIconic.argtypes = [_wt.HWND]
            user32.IsIconic.restype = _wt.BOOL
            is_min = bool(user32.IsIconic(found_hwnd))
            if sw_cmd == 6:  # SW_MINIMIZE
                if is_min:
                    return False  # Already minimized; don't confuse screen-snap restore!
                user32.ShowWindow(found_hwnd, 6)
                return True
            if sw_cmd == 9:  # SW_RESTORE -> preserve maximized state if not iconic!
                if is_min:
                    user32.ShowWindow(found_hwnd, 9)
                else:
                    user32.ShowWindow(found_hwnd, 5)  # SW_SHOW
                try:
                    user32.BringWindowToTop.argtypes = [_wt.HWND]
                    user32.BringWindowToTop.restype = _wt.BOOL
                    user32.SetForegroundWindow.argtypes = [_wt.HWND]
                    user32.SetForegroundWindow.restype = _wt.BOOL
                    user32.BringWindowToTop(found_hwnd)
                    user32.SetForegroundWindow(found_hwnd)
                except Exception:
                    pass
                return True
            user32.ShowWindow(found_hwnd, sw_cmd)
            return True
    except Exception:
        pass
    return False


_LAN_ALLOWED_PATHS = ("/cam", "/cam/", "/pantheon/phone-snap", "/favicon.ico")


def make_handler(state: PantheonProxyState):
    class Handler(http.server.BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, fmt: str, *args: Any) -> None:
            port = self.server.server_address[1]
            print(f"[Pantheon :{port}] {fmt % args}", flush=True)

        def _req_path(self) -> str:
            return urllib.parse.urlsplit(self.path).path

        def _is_loopback(self) -> bool:
            addr = (self.client_address[0] or "").strip()
            return addr in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

        def _has_valid_cam_token(self) -> bool:
            qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            tok = (qs.get("t") or [""])[0].strip() or (self.headers.get("X-Cam-Token") or "").strip()
            return bool(tok) and secrets.compare_digest(tok, state.cam_token)

        def _allowed_origin(self) -> tuple[bool, str]:
            """Allow same-origin local/LAN desktop & mobile origins; reject cross-origin web pages."""
            origin = (self.headers.get("Origin") or "").strip()
            if not origin:
                return True, ""
            port = self.server.server_address[1]
            allowed = {
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
                f"http://{state.lan_ip}:{port}",
            }
            if origin.rstrip("/") in allowed:
                return True, origin.rstrip("/")
            return False, ""

        def _check_access(self, require_origin_check: bool = False) -> bool:
            # Anti-DNS-rebinding Host header guard (IPv6-safe + rejects empty Host)
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            if not host_hdr:
                self._send_json({"ok": False, "error": "Forbidden: missing Host header."}, 403)
                return False
            try:
                h_only = (urllib.parse.urlsplit(f"//{host_hdr}").hostname or "").lower()
            except Exception:
                h_only = ""
            if h_only not in ("127.0.0.1", "localhost", "::1", state.lan_ip.lower()):
                self._send_json({"ok": False, "error": "Forbidden: invalid Host header."}, 403)
                return False
            if (self.headers.get("Sec-Fetch-Site") or "").strip().lower() == "cross-site":
                self._send_json({"ok": False, "error": "Forbidden: cross-site request rejected."}, 403)
                return False

            req_path = self._req_path()
            # Strict default-deny LAN policy: non-loopback clients may ONLY reach paired phone-camera routes + GET/HEAD static assets!
            if not self._is_loopback():
                is_static_asset = (self.command in ("GET", "HEAD")) and ((req_path == "/favicon.ico") or req_path.startswith("/assets/"))
                is_cam_route = req_path in ("/cam", "/cam/", "/pantheon/phone-snap")
                if not (is_static_asset or is_cam_route):
                    self._send_json({"ok": False, "error": "Forbidden: endpoint is loopback-only (127.0.0.1)."}, 403)
                    return False
                if is_cam_route and not self._has_valid_cam_token():
                    self._send_json({"ok": False, "error": "Forbidden: missing or invalid phone camera pairing token."}, 403)
                    return False

            if require_origin_check:
                ok_o, _ = self._allowed_origin()
                if not ok_o:
                    self._send_json({"ok": False, "error": "Forbidden: cross-origin request rejected."}, 403)
                    return False
            return True

        def _write_body(self, data: bytes) -> None:
            if getattr(self, "_head_only", False):
                return
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _send_json(self, obj: Any, code: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            ok_o, orig = self._allowed_origin()
            if ok_o and orig:
                self.send_header("Access-Control-Allow-Origin", orig)
            self.end_headers()
            self._write_body(body)

        def _serve_file_with_range(self, fpath: Path, content_type: str, cache_control: str = "no-cache") -> None:
            """RFC 9110 Range / HTTP 206 Partial Content + HEAD file streamer required by Chromium/Edge <audio>."""
            file_size = fpath.stat().st_size
            range_hdr = (self.headers.get("Range") or "").strip()
            start = 0
            end = max(0, file_size - 1)
            is_partial = False

            if range_hdr.startswith("bytes=") and file_size > 0:
                spec = range_hdr[6:].split(",", 1)[0].strip()
                m = re.match(r"^(\d*)-(\d*)$", spec)
                if not m or (not m.group(1) and not m.group(2)):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", "0")
                    ok_o, orig = self._allowed_origin()
                    if ok_o and orig:
                        self.send_header("Access-Control-Allow-Origin", orig)
                    self.end_headers()
                    return
                s_str, e_str = m.group(1), m.group(2)
                if not s_str:
                    # Suffix byte-range: bytes=-N
                    suffix_len = int(e_str)
                    if suffix_len <= 0:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{file_size}")
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Length", "0")
                        ok_o, orig = self._allowed_origin()
                        if ok_o and orig:
                            self.send_header("Access-Control-Allow-Origin", orig)
                        self.end_headers()
                        return
                    start = max(0, file_size - suffix_len)
                    end = file_size - 1
                else:
                    start = int(s_str)
                    end = min(file_size - 1, int(e_str)) if e_str else (file_size - 1)
                if start >= file_size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", "0")
                    ok_o, orig = self._allowed_origin()
                    if ok_o and orig:
                        self.send_header("Access-Control-Allow-Origin", orig)
                    self.end_headers()
                    return
                is_partial = True

            content_len = (end - start + 1) if file_size > 0 else 0
            self.send_response(206 if is_partial else 200)
            self.send_header("Content-Type", content_type)
            self.send_header("X-Content-Type-Options", "nosniff")
            if content_type.split(";", 1)[0].strip().lower() == "image/svg+xml":
                self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; sandbox")
            self.send_header("Accept-Ranges", "bytes")
            if is_partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Cache-Control", cache_control)
            self.send_header("Content-Length", str(content_len))
            ok_o, orig = self._allowed_origin()
            if ok_o and orig:
                self.send_header("Access-Control-Allow-Origin", orig)
            self.send_header("Access-Control-Expose-Headers", "Accept-Ranges, Content-Range, Content-Length")
            self.end_headers()

            if getattr(self, "_head_only", False) or content_len <= 0:
                return

            remaining = content_len
            try:
                with open(fpath, "rb") as fp:
                    fp.seek(start)
                    while remaining > 0:
                        chunk = fp.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_OPTIONS(self) -> None:
            if not self._check_access(require_origin_check=True):
                return
            _, orig = self._allowed_origin()
            self.send_response(204)
            if orig:
                self.send_header("Access-Control-Allow-Origin", orig)
            self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, Range, X-Filename, X-Cam-Token")
            self.send_header("Access-Control-Expose-Headers", "Accept-Ranges, Content-Range, Content-Length")
            self.end_headers()

        def do_HEAD(self) -> None:
            self._head_only = True
            self.do_GET()

        def do_GET(self) -> None:
            if not self._check_access(require_origin_check=False):
                return
            req_path = self._req_path()
            if req_path.startswith("/v1/models"):
                self._send_json({
                    "object": "list",
                    "data": [{"id": state.model_label, "object": "model", "owned_by": "ai-corner-pantheon"}],
                })
                return
            if req_path.startswith("/pantheon/ready"):
                self._send_json(state.get_readiness_info())
                return
            if req_path.startswith("/pantheon/status"):
                self._send_json({
                    "resident": state.resident,
                    "model": state.model_label,
                    "lan_ip": state.lan_ip,
                    "port": self.server.server_address[1],
                    "cam_token": state.cam_token,
                    "sleep_cycles": state.bank.data.get("sleep_cycles", 0),
                    "engrams_count": len(state.bank.data.get("engrams") or []),
                    "turns_served": state.turns_served,
                    "slot1_state": state.curiosity.state,
                    "slot1_active_spark": state.curiosity.active_spark,
                    "last_routed_engrams": [{"id": e["id"], "title": e["title"], "score": e["score"]} for e in state.last_routed],
                    "last_entropy_forks": state.last_forks,
                    "last_completed_spark": state.curiosity.last_completed_spark,
                })
                return
            if req_path.startswith("/pantheon/curiosity"):
                buf = []
                if state.bank.curiosity_file.is_file():
                    try:
                        buf = json.loads(state.bank.curiosity_file.read_text(encoding="utf-8"))
                    except Exception:
                        buf = []
                self._send_json({"resident": state.resident, "curiosity_buffer": buf})
                return
            if req_path.startswith("/pantheon/wake-log"):
                r_info = state.get_readiness_info()
                self._send_json({
                    "running": bool(r_info["llama_alive"] and not r_info["llama_ready"]),
                    "ready": bool(r_info["llama_ready"]),
                    "load_pct": r_info["load_pct"],
                    "status": f"{r_info['stage']} ({r_info['load_pct']}%)" if not r_info["llama_ready"] else "AWAKE (100%)",
                    "log_tail": state._clean_log_tail(PANTHEON_DIR / "copper_llama_server.log"),
                })
                return
            if req_path.startswith("/pantheon/sleep-log"):
                self._send_json({
                    "running": state.sleep_running,
                    "status": state.sleep_status,
                    "log_tail": state._clean_log_tail(state.sleep_log_file),
                })
                return
            if req_path.startswith("/pantheon/visit-log"):
                self._send_json({
                    "running": state.visit_running,
                    "status": state.visit_status,
                    "log_tail": state._clean_log_tail(state.visit_log_file),
                })
                return
            if req_path.startswith("/pantheon/studio-media"):
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                src = (qs.get("source") or ["studio"])[0]
                fname = Path((qs.get("name") or [""])[0]).name
                roots = {
                    "studio": (AI_CORNER_ROOT / state.resident).resolve(),
                    "audio": (AI_CORNER_ROOT / "_audio_library" / "visitor_tracks").resolve(),
                    "white_space": (AI_CORNER_ROOT / "_white_space" / "plates").resolve(),
                }
                root_dir = roots.get(src)
                if not root_dir or not fname:
                    self._send_json({"error": "Invalid media request"}, 404)
                    return
                fpath = (root_dir / fname).resolve()
                if fpath.is_file() and fpath.parent == root_dir:
                    ext = fpath.suffix.lower()
                    mime_map = {
                        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                        ".svg": "image/svg+xml", ".wav": "audio/wav", ".mp3": "audio/mpeg",
                        ".mid": "audio/midi", ".md": "text/plain; charset=utf-8",
                        ".txt": "text/plain; charset=utf-8", ".abc": "text/plain; charset=utf-8",
                    }
                    cache_ctl = "public, max-age=300" if ext in (".wav", ".mp3", ".png", ".jpg", ".jpeg") else "no-cache"
                    self._serve_file_with_range(fpath, mime_map.get(ext, "application/octet-stream"), cache_control=cache_ctl)
                    return
                self._send_json({"error": "File not found"}, 404)
                return
            if req_path.startswith("/pantheon/studio-file"):
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                src = (qs.get("source") or ["studio"])[0]
                fname = Path((qs.get("name") or [""])[0]).name
                root_dir = (AI_CORNER_ROOT / "_audio_library" / "visitor_tracks").resolve() if src == "audio" else (AI_CORNER_ROOT / state.resident).resolve()
                fpath = (root_dir / fname).resolve()
                if fname and fpath.is_file() and fpath.parent == root_dir:
                    ext = fpath.suffix.lower()
                    if ext in (".png", ".jpg", ".jpeg", ".svg", ".wav", ".mp3", ".mid"):
                        self._send_json({
                            "ok": True,
                            "name": fname,
                            "kind": "image" if ext in (".png", ".jpg", ".jpeg", ".svg") else ("audio" if ext in (".wav", ".mp3") else "midi"),
                            "media_url": f"/pantheon/studio-media?source={urllib.parse.quote(src)}&name={urllib.parse.quote(fname)}",
                        })
                        return
                    try:
                        txt = fpath.read_text(encoding="utf-8", errors="replace")[:40000]
                        self._send_json({"ok": True, "name": fname, "kind": "text", "content": txt})
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, 500)
                else:
                    self._send_json({"ok": False, "error": "File not found"}, 404)
                return
            if req_path.startswith("/pantheon/plates"):
                imgs: list[dict[str, Any]] = []
                # 1. Copper's Studio PNG artworks (AI CORNER/Copper/*.png)
                studio_dir = AI_CORNER_ROOT / state.resident
                if studio_dir.is_dir():
                    for p in studio_dir.glob("*.png"):
                        st_stat = p.stat()
                        imgs.append({
                            "name": p.name,
                            "source": "studio",
                            "mtime": st_stat.st_mtime,
                            "mtime_cet": datetime.fromtimestamp(st_stat.st_mtime, tz=CET).strftime("%Y-%m-%d %H:%M CET"),
                            "size_kb": round(st_stat.st_size / 1024.0, 1),
                            "url": f"/pantheon/studio-media?source=studio&name={urllib.parse.quote(p.name)}",
                        })
                # 2. Copper's 3D White Space plates (_white_space/plates/*copper*.png)
                plates_dir = AI_CORNER_ROOT / "_white_space" / "plates"
                if plates_dir.is_dir():
                    for p in plates_dir.glob(f"*{state.resident.lower()}*.png"):
                        if any(p.name.endswith(s) for s in ("_mandala.png", "_plate.png", "_v3.png")):
                            st_stat = p.stat()
                            imgs.append({
                                "name": p.name,
                                "source": "white_space",
                                "mtime": st_stat.st_mtime,
                                "mtime_cet": datetime.fromtimestamp(st_stat.st_mtime, tz=CET).strftime("%Y-%m-%d %H:%M CET"),
                                "size_kb": round(st_stat.st_size / 1024.0, 1),
                                "url": f"/pantheon/studio-media?source=white_space&name={urllib.parse.quote(p.name)}",
                            })
                imgs.sort(key=lambda x: x["mtime"], reverse=True)
                self._send_json({"plates": imgs[:20]})
                return
            if req_path.startswith("/pantheon/plate-img"):
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                fname = Path((qs.get("name") or [""])[0]).name
                plates_dir = (AI_CORNER_ROOT / "_white_space" / "plates").resolve()
                fpath = (plates_dir / fname).resolve()
                if fname and fpath.is_file() and fpath.parent == plates_dir and fname.endswith(".png"):
                    self._serve_file_with_range(fpath, "image/png", cache_control="public, max-age=3600")
                    return
                self._send_json({"error": "Not found"}, 404)
                return
            if req_path.startswith("/pantheon/sessions"):
                items = []
                for f in sorted(state.sessions_dir.glob("*.json"), reverse=True)[:30]:
                    try:
                        d = json.loads(f.read_text(encoding="utf-8"))
                        items.append({
                            "id": f.stem,
                            "title": str(d.get("title") or f.stem)[:60],
                            "updated_cet": str(d.get("updated_cet") or ""),
                            "turns": len(d.get("messages") or []),
                        })
                    except Exception:
                        continue
                self._send_json({"sessions": items})
                return
            if req_path == "/pantheon/session":
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                sid = Path((qs.get("id") or [""])[0]).name
                fpath = (state.sessions_dir / f"{sid}.json").resolve()
                if sid and fpath.is_file() and fpath.parent == state.sessions_dir.resolve():
                    self._send_json(json.loads(fpath.read_text(encoding="utf-8")))
                else:
                    self._send_json({"error": "Session not found"}, 404)
                return
            if req_path.startswith("/pantheon/observatory"):
                # Refresh bank metadata in-place so Slot 1 & Observatory share live state!
                state.bank.reload_in_place()

                # Bug #1 Fix: eval_history.json is dict[resident_name, list[EvalRun]]
                eval_hist = []
                ev_file = PANTHEON_DIR / "eval_history.json"
                if ev_file.is_file():
                    try:
                        raw_ev = json.loads(ev_file.read_text(encoding="utf-8"))
                        flat_runs: list[dict[str, Any]] = []
                        if isinstance(raw_ev, list):
                            flat_runs = [x for x in raw_ev if isinstance(x, dict)]
                        elif isinstance(raw_ev, dict):
                            for val in raw_ev.values():
                                if isinstance(val, list):
                                    flat_runs.extend(x for x in val if isinstance(x, dict))
                        eval_hist = [x for x in flat_runs if state.resident.lower() in str(x.get("resident", "")).lower()]
                    except Exception:
                        eval_hist = []

                dreams = []
                dr_file = state.bank.root / "rem_dreams.json"
                if dr_file.is_file():
                    try:
                        dreams = json.loads(dr_file.read_text(encoding="utf-8"))
                    except Exception:
                        dreams = []

                fuel_count = 0
                if state.daily_fuel_file.is_file():
                    try:
                        fuel_count = sum(1 for ln in state.daily_fuel_file.read_text(encoding="utf-8").splitlines() if ln.strip())
                    except Exception:
                        fuel_count = 0

                # Bug #3 Fix: Structured studio_files sorted NEWEST mtime first + Copper's audio compositions!
                studio_dir = AI_CORNER_ROOT / state.resident
                studio_items: list[dict[str, Any]] = []
                if studio_dir.is_dir():
                    for f in studio_dir.iterdir():
                        if not f.is_file():
                            continue
                        ext = f.suffix.lower()
                        kind = "image" if ext in (".png", ".jpg", ".jpeg", ".svg") else ("audio" if ext in (".wav", ".mp3") else "text")
                        st_stat = f.stat()
                        studio_items.append({
                            "name": f.name, "ext": ext, "kind": kind, "source": "studio",
                            "size_kb": round(st_stat.st_size / 1024.0, 1),
                            "mtime": st_stat.st_mtime,
                            "mtime_cet": datetime.fromtimestamp(st_stat.st_mtime, tz=CET).strftime("%Y-%m-%d %H:%M CET"),
                        })
                audio_tracks: list[dict[str, Any]] = []
                vt_dir = AI_CORNER_ROOT / "_audio_library" / "visitor_tracks"
                if vt_dir.is_dir():
                    for f in vt_dir.glob(f"*{state.resident.lower()}*.wav"):
                        st_stat = f.stat()
                        abc_p = f.with_suffix(".abc")
                        audio_tracks.append({
                            "name": f.name, "kind": "audio", "source": "audio",
                            "abc_name": abc_p.name if abc_p.is_file() else "",
                            "size_kb": round(st_stat.st_size / 1024.0, 1),
                            "mtime": st_stat.st_mtime,
                            "mtime_cet": datetime.fromtimestamp(st_stat.st_mtime, tz=CET).strftime("%Y-%m-%d %H:%M CET"),
                            "url": f"/pantheon/studio-media?source=audio&name={urllib.parse.quote(f.name)}",
                        })
                studio_items.sort(key=lambda x: x["mtime"], reverse=True)
                audio_tracks.sort(key=lambda x: x["mtime"], reverse=True)

                # Developer Telemetry: Cached GPU stats (VRAM, GPU%, Temp, Power) + Brain state
                gpu_info, vram_str, _ = state.get_gpu_and_proc_telemetry(ttl_s=4.5)
                r_info = state.get_readiness_info()
                brain_state = r_info["brain_state"]

                # Enrich Engrams & Living Core with disk sizes (MB)
                engrams_enriched = []
                for e in (state.bank.data.get("engrams") or []):
                    ec = dict(e)
                    lp = Path(str(e.get("lora_path") or ""))
                    ec["size_mb"] = round(lp.stat().st_size / (1024 * 1024), 2) if lp.is_file() else 0.0
                    engrams_enriched.append(ec)
                core_path = Path(str(state.bank.data.get("living_core_gguf") or (state.bank.root / "living_core.gguf")))
                core_size_mb = round(core_path.stat().st_size / (1024 * 1024), 2) if core_path.is_file() else 0.0

                # Bug #2 Fix: Homeostasis includes BOTH live chat/sparks AND fresh MEMORY.md events since last sleep!
                homeostasis: dict[str, Any] = {}
                try:
                    last_sleep_cet = state.bank.get_last_sleep_cet()
                    live_fuel = sleep_consolidator._harvest_live_and_curiosity_fuel(state.bank, last_sleep_cet=last_sleep_cet)
                    mem_fuel_all = salience_scorer.harvest_resident_memory_fuel(studio_dir, max_entries=6)
                    fresh_mem_fuel = [
                        it for it in mem_fuel_all
                        if not last_sleep_cet or (it.timestamp_cet and it.timestamp_cet > last_sleep_cet)
                    ]
                    combined_fuel = live_fuel + fresh_mem_fuel
                    pending_dec = salience_scorer.evaluate_day_salience(combined_fuel) if combined_fuel else None
                    unshared_sparks = 0
                    if state.bank.curiosity_file.is_file():
                        try:
                            cb = json.loads(state.bank.curiosity_file.read_text(encoding="utf-8"))
                            unshared_sparks = sum(1 for x in cb if x.get("status") != "shared")
                        except Exception:
                            pass
                    engrams_list = state.bank.data.get("engrams") or []
                    clusters = deep_meditation.find_engram_clusters(engrams_list)
                    growth = deep_meditation.assess_growth_spurt_readiness(state.resident, state.bank, write_proposal=False)
                    action = pending_dec.action if pending_dec else "SKIP_SLEEP"
                    sal_score = round(float(pending_dec.salience_score), 3) if pending_dec else 0.0
                    sal_reason = pending_dec.reason if pending_dec else "No new pending fuel since last sleep — she is rested."
                    homeostasis = {
                        "sleep_action": action,
                        "salience_score": sal_score,
                        "sleep_reason": sal_reason,
                        "pending_selected_items": len(pending_dec.selected_items) if pending_dec else 0,
                        "fuel_acceptable_items": 6,
                        "fuel_recommended_items": 18,
                        "fuel_full_items": 30,
                        "salience_blend_threshold": 0.28,
                        "salience_engram_threshold": 0.72,
                        "pending_chat_turns": fuel_count,
                        "pending_memory_events": len(fresh_mem_fuel),
                        "unshared_sparks": unshared_sparks,
                        "last_sleep_cet": last_sleep_cet,
                        "meditation_ready": len(clusters) > 0,
                        "meditation_clusters": len(clusters),
                        "growth_ready": bool(growth.get("ready_for_growth_spurt")),
                        "growth_engrams": len(engrams_list),
                        "growth_threshold": int((growth.get("metrics") or {}).get("engram_threshold", 12)),
                        "growth_message": str(growth.get("message") or ""),
                    }
                except Exception as exc:
                    homeostasis = {"sleep_action": "UNKNOWN", "sleep_reason": str(exc)}

                # Living Threads (multi-cycle curiosity continuity with 0.70x decay; cached by curiosity_buffer mtime)
                threads_list: list[dict[str, Any]] = []
                try:
                    import living_threads
                    th_file = state.bank.root / "living_threads.json"
                    cur_file = state.bank.curiosity_file
                    cur_cycles = int(state.bank.data.get("sleep_cycles", 0) or 1)
                    need_sync = not th_file.is_file()
                    if not need_sync and cur_file.is_file():
                        need_sync = cur_file.stat().st_mtime > th_file.stat().st_mtime
                    if need_sync:
                        threads_list = living_threads.sync_living_threads(state.bank.root, current_sleep_cycles=cur_cycles)
                    else:
                        td = json.loads(th_file.read_text(encoding="utf-8"))
                        if int(td.get("current_sleep_cycles", 0)) != cur_cycles:
                            threads_list = living_threads.sync_living_threads(state.bank.root, current_sleep_cycles=cur_cycles)
                        else:
                            threads_list = td.get("threads") or []
                except Exception:
                    threads_list = []

                self._send_json({
                    "resident": state.resident,
                    "brain_state": brain_state,
                    "sleep_cycles": state.bank.data.get("sleep_cycles", 0),
                    "living_core": {"path": core_path.name, "size_mb": core_size_mb},
                    "engrams": engrams_enriched,
                    "eval_history": eval_hist[-12:],
                    "rem_dreams": dreams[-6:],
                    "living_threads": threads_list[:10],
                    "daily_fuel_count": fuel_count,
                    "studio_files": studio_items[:40],
                    "audio_tracks": audio_tracks[:12],
                    "last_entropy_forks": state.last_forks,
                    "last_routed_engrams": state.last_routed,
                    "vram": vram_str,
                    "gpu": gpu_info,
                    "homeostasis": homeostasis,
                })
                return
            if req_path.startswith("/pantheon/phone-snap"):
                self._send_json(state.latest_phone_snap)
                return
            if req_path.startswith("/pantheon/tentacles/draft"):
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                dname = (qs.get("name") or [""])[0].strip()
                if not dname or "/" in dname or "\\" in dname or ".." in dname:
                    self._send_json({"ok": False, "error": "Invalid draft name"}, 400)
                    return
                dp = (state.tentacles.drafts_dir / dname).resolve()
                if not dp.is_file() or not dp.is_relative_to(state.tentacles.drafts_dir.resolve()):
                    self._send_json({"ok": False, "error": "Draft not found"}, 404)
                    return
                self._send_json({"ok": True, "name": dname, "content": dp.read_text(encoding="utf-8", errors="replace")})
                return
            if req_path.startswith("/pantheon/tentacles"):
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                consume = (qs.get("consume_alerts") or ["0"])[0] == "1"
                self._send_json(state.tentacles.status(consume_alerts=consume))
                return
            if req_path.startswith("/pantheon/prefs"):
                self._send_json({"ok": True, **state.get_prefs_snapshot(), "active_num_ctx": state.num_ctx})
                return
            if req_path.startswith("/pantheon/avatar/status"):
                ps = state.get_prefs_snapshot()
                self._send_json({
                    "ok": True,
                    "running": state.avatar_running(),
                    "skin": ps.get("avatar_skin", "chibi"),
                    "size": ps.get("avatar_size", 190),
                    "tts": ps.get("avatar_tts", True),
                    "activity": state.get_live_activity(),
                })
                return
            if req_path.startswith("/pantheon/game/v1/models"):
                self._send_json({
                    "object": "list",
                    "data": [{"id": state.model_label, "object": "model", "owned_by": "ai-corner-pantheon-game-bridge"}],
                })
                return
            if req_path.startswith("/pantheon/game/status"):
                gpu_info, _, _ = state.get_gpu_and_proc_telemetry(ttl_s=4.5)
                vfree = int(gpu_info.get("vram_free_mib") or 0) if gpu_info.get("vram_total_mib") else None
                self._send_json(state.game.status(vram_free_mib=vfree))
                return
            if req_path in ("/cam", "/cam/"):
                cam_tok_js = json.dumps(state.cam_token)
                cam_html = ("""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1"/>
<title>Copper Phone Camera</title>
<style>
  body{margin:0;background:#0d0b0a;color:#efe6df;font-family:system-ui,sans-serif;min-height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:24px;text-align:center;}
  h1{color:#ff9c63;font-size:22px;margin:0 0 8px;}
  p{color:#9a8b80;font-size:14px;margin:0 0 26px;max-width:320px;}
  .btn{display:inline-block;background:#d98254;color:#140d09;font-weight:800;font-size:18px;padding:20px 30px;border-radius:16px;cursor:pointer;box-shadow:0 0 28px rgba(217,130,84,0.35);}
  input{display:none;}
  #st{margin-top:22px;font-size:14px;color:#78c48b;min-height:22px;}
  img{margin-top:16px;max-width:90vw;max-height:42vh;border-radius:12px;border:1px solid #3a2a22;display:none;}
</style></head><body>
  <h1>Copper's Eyes (Cu)</h1>
  <p>Tap below to snap a photo with your phone camera and send it straight into Copper Desktop.</p>
  <label class="btn" for="f">📸 Snap &amp; Send to Copper</label>
  <input id="f" type="file" accept="image/*" capture="environment" />
  <div id="st"></div>
  <img id="pv" />
<script>
const CAM_TOKEN = """ + cam_tok_js + """;
document.getElementById('f').addEventListener('change', e => {
  const file = e.target.files[0]; if (!file) return;
  const st = document.getElementById('st'); st.style.color = '#ff9c63'; st.textContent = 'Compressing & sending...';
  const r = new FileReader();
  r.onload = () => {
    const img = new Image();
    img.onload = async () => {
      const maxD = 1024, sc = Math.min(1, maxD / Math.max(img.width, img.height));
      const c = document.createElement('canvas'); c.width = Math.round(img.width*sc); c.height = Math.round(img.height*sc);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      const dataUrl = c.toDataURL('image/jpeg', 0.86);
      const pv = document.getElementById('pv'); pv.src = dataUrl; pv.style.display = 'block';
      try {
        const res = await fetch('/pantheon/phone-snap?t=' + encodeURIComponent(CAM_TOKEN), {
          method: 'POST', headers: {'Content-Type':'application/json', 'X-Cam-Token': CAM_TOKEN},
          body: JSON.stringify({ data_url: dataUrl, name: 'Phone snap (' + c.width + 'x' + c.height + ')' })
        });
        if (res.ok) { st.style.color = '#78c48b'; st.textContent = '✓ Sent straight to Copper Desktop!'; }
        else { st.style.color = '#ff6b4a'; st.textContent = 'Upload failed (HTTP ' + res.status + ')'; }
      } catch (err) { st.style.color = '#ff6b4a'; st.textContent = 'Error: ' + err.message; }
    };
    img.src = r.result;
  };
  r.readAsDataURL(file);
  e.target.value = '';
});
</script></body></html>""").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(cam_html)))
                self.end_headers()
                self._write_body(cam_html)
                return
            if req_path == "/favicon.ico" or req_path.startswith("/assets/"):
                assets_root = (PANTHEON_DIR / "assets").resolve()
                if req_path == "/favicon.ico":
                    asset_path = (assets_root / "copper_icon.ico").resolve()
                else:
                    rel_part = req_path[len("/assets/"):]
                    asset_path = (assets_root / rel_part).resolve()
                if asset_path.is_file() and asset_path.is_relative_to(assets_root):
                    ctype = "image/x-icon" if asset_path.suffix.lower() == ".ico" else "image/png"
                    self._serve_file_with_range(asset_path, ctype, cache_control="public, max-age=86400")
                    return
                self._send_json({"error": "Asset not found"}, 404)
                return
            if req_path in ("/", "/index.html"):
                ui_file = PANTHEON_DIR / "copper_ui.html"
                if ui_file.is_file():
                    html = ui_file.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self._write_body(html)
                    return
            self._send_json({"ok": True, "service": "AI CORNER Pantheon of Mind Live Proxy"})

        def do_POST(self) -> None:
            if not self._check_access(require_origin_check=True):
                return
            req_path = self._req_path()
            cl_hdr = self.headers.get("Content-Length")
            te_hdr = (self.headers.get("Transfer-Encoding") or "").lower()
            if cl_hdr is None and "chunked" in te_hdr:
                self._send_json({"ok": False, "error": "Chunked transfer encoding is not supported; send Content-Length."}, 411)
                return
            try:
                n_bytes = int(cl_hdr or "0")
            except ValueError:
                self._send_json({"ok": False, "error": "Invalid Content-Length."}, 400)
                return
            max_bytes = 5 * 1024 * 1024 if req_path.startswith("/pantheon/game") else 25 * 1024 * 1024
            if n_bytes < 0 or n_bytes > max_bytes:
                self._send_json({"ok": False, "error": f"Request body exceeds {max_bytes // (1024 * 1024)} MB limit."}, 413)
                return
            raw_body = self.rfile.read(n_bytes) if n_bytes > 0 else b"{}"

            if req_path.startswith("/pantheon/tentacles/extract-doc"):
                fname = urllib.parse.unquote(self.headers.get("X-Filename") or "document.txt")
                if not raw_body:
                    self._send_json({"ok": False, "error": "Empty file upload."}, 400)
                    return
                res = tentacles.extract_document_text(fname, raw_body, max_chars=12000)
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if req_path.startswith("/pantheon/transcribe"):
                import tempfile as _tf
                if len(raw_body) < 100:
                    self._send_json({"ok": False, "error": "Audio recording too short."}, 400)
                    return
                state.set_live_activity("listening", meta="Hearing voice", hold_s=12.0)
                try:
                    # 1. Fast Path: Copper's Native Stage 4c Tri-Modal Ears on Slot 1 (~240ms on GPU, zero Whisper delay!)
                    native_res = state.transcribe_with_native_ears(raw_body)
                    if native_res is not None:
                        self._send_json(native_res, 200)
                        return
                    # 2. Automatic Fallback: Local CPU faster-whisper (works even while Copper's brain is resting/sleeping!)
                    is_wav = len(raw_body) >= 12 and raw_body[:4] == b"RIFF" and raw_body[8:12] == b"WAVE"
                    with _tf.NamedTemporaryFile(suffix=".wav" if is_wav else ".webm", delete=False) as af:
                        af.write(raw_body)
                        audio_tmp = Path(af.name)
                    try:
                        t_env = dict(os.environ)
                        t_env["PYTHONUTF8"] = "1"
                        t_env["PYTHONIOENCODING"] = "utf-8"
                        proc = subprocess.run(
                            [sys.executable, str(PANTHEON_DIR / "voice_transcribe.py"), str(audio_tmp), "small"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace",
                            env=t_env, timeout=60, check=False,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        )
                        out_line = (proc.stdout or "").strip().splitlines()[-1] if (proc.stdout or "").strip() else ""
                        res = json.loads(out_line) if out_line.startswith("{") else {"ok": False, "error": (proc.stderr or "Transcription failed")[-240:]}
                        if res.get("ok") and not res.get("engine"):
                            res["engine"] = "faster_whisper_cpu"
                        self._send_json(res, 200 if res.get("ok") else 500)
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, 500)
                    finally:
                        try:
                            audio_tmp.unlink(missing_ok=True)
                        except Exception:
                            pass
                finally:
                    state.set_live_activity("idle")
                return

            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json({"error": "Invalid JSON"}, 400)
                return
            if not isinstance(body, dict):
                self._send_json({"error": "JSON request body must be an object."}, 400)
                return

            if req_path.startswith("/pantheon/phone-snap"):
                du = str(body.get("data_url") or "")
                if not du.startswith("data:image/"):
                    self._send_json({"ok": False, "error": "Invalid image"}, 400)
                    return
                # Validate & re-encode through Pillow with 16 MP decompression-bomb guard (rejects SVG/HTML/corrupt blobs!)
                ok_img, norm_du, _luma, _prev, err_img = game_companion._decode_and_normalize_image(du, max_dim=1280, quality=85)
                if not ok_img or not norm_du:
                    self._send_json({"ok": False, "error": err_img or "Invalid or oversized image."}, 400)
                    return
                state.latest_phone_snap = {
                    "seq": int(state.latest_phone_snap.get("seq", 0)) + 1,
                    "data_url": norm_du,
                    "name": str(body.get("name") or "Phone snap")[:80],
                }
                self._send_json({"ok": True, "seq": state.latest_phone_snap["seq"]})
                return

            if req_path.startswith("/pantheon/tentacles/screen-snap"):
                # Briefly minimize Copper's standalone window so Screen Snap captures the desktop behind her!
                was_min = _win32_show_copper_window(6)  # SW_MINIMIZE
                if was_min:
                    time.sleep(0.26)
                try:
                    ok, data_url, sname = tentacles.capture_screen_data_url()
                finally:
                    if was_min:
                        _win32_show_copper_window(9)  # SW_RESTORE
                if not ok:
                    self._send_json({"ok": False, "error": sname}, 500)
                    return
                self._send_json({"ok": True, "data_url": data_url, "name": sname})
                return

            if req_path.startswith("/pantheon/tentacles/toggle"):
                tname = str(body.get("tool") or "").strip()
                enabled = bool(body.get("enabled"))
                res = state.tentacles.set_toggle(tname, enabled)
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if req_path.startswith("/pantheon/tentacles/folder"):
                act = str(body.get("action") or "pick").lower()
                if act == "unmount":
                    self._send_json(state.tentacles.folder.unmount())
                    return
                # Security: mounting is strictly interactive via native Windows folder picker (no raw path mount over HTTP)
                cur_dir = state.tentacles.folder.info().get("path") or None
                chosen = tentacles.pick_folder_dialog(initial_dir=cur_dir)
                if not chosen:
                    self._send_json({"ok": True, "cancelled": True, **state.tentacles.folder.info()})
                    return
                self._send_json(state.tentacles.folder.mount(chosen))
                return

            if req_path.startswith("/pantheon/tentacles/read-file"):
                rel = str(body.get("path") or "").strip()
                res = state.tentacles.folder.read_file_safe(rel, max_chars=9000)
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if req_path.startswith("/pantheon/tentacles/run-shell"):
                cmd = str(body.get("command") or "").strip()
                res = state.tentacles.run_shell_command(cmd)
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if req_path.startswith("/pantheon/tentacles/browse"):
                url = str(body.get("url") or "").strip()
                res = state.tentacles.browse_live_page(url)
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if req_path.startswith("/pantheon/prefs"):
                self._send_json(state.save_prefs(body))
                return

            if req_path.startswith("/pantheon/game/v1/chat/completions"):
                want_s = bool(body.get("stream"))
                code, res = state.game.handle_openai_compat(body)
                if want_s and code == 200:
                    ch0 = (res.get("choices") or [{}])[0]
                    content_str = str((ch0.get("message") or {}).get("content") or "")
                    cid = str(res.get("id") or f"game-{int(time.time())}")
                    mdl = str(res.get("model") or state.model_label)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    c1 = {"id": cid, "object": "chat.completion.chunk", "model": mdl, "choices": [{"index": 0, "delta": {"role": "assistant", "content": content_str}, "finish_reason": None}]}
                    c2 = {"id": cid, "object": "chat.completion.chunk", "model": mdl, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                    self._write_body(f"data: {json.dumps(c1, ensure_ascii=False)}\n\ndata: {json.dumps(c2, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    return
                self._send_json(res, code)
                return

            if req_path.startswith("/pantheon/game/config"):
                res = state.game.configure(body)
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if req_path.startswith("/pantheon/game/watch-tick"):
                want_min = bool(body.get("minimize_copper", False))
                code, res = state.game.watch_tick(
                    force=bool(body.get("force", False)),
                    user_note=str(body.get("user_note") or ""),
                    frame_data_url=str(body.get("frame_data_url") or ""),
                    minimize_fn=_win32_show_copper_window if want_min else None,
                )
                self._send_json(res, code)
                return

            if req_path.startswith("/pantheon/game/step"):
                code, res = state.game.handle_bridge_step(body)
                self._send_json(res, code)
                return

            if req_path.startswith("/pantheon/game/highlight"):
                res = state.game.pin_highlight(str(body.get("note") or ""))
                self._send_json(res, 200 if res.get("ok") else 400)
                return

            if req_path.startswith("/pantheon/game/save-memory"):
                code, res = state.game.save_session_memory(
                    summary_note=str(body.get("note") or ""),
                    reset_after=bool(body.get("reset_after", False)),
                )
                self._send_json(res, code)
                return

            if req_path.startswith("/pantheon/avatar/toggle"):
                desired = body.get("enabled") if "enabled" in body else None
                res = state.toggle_avatar(desired=desired)
                self._send_json(res, 200 if res.get("ok") else 500)
                return

            if req_path.startswith("/pantheon/restore"):
                restored = _win32_show_copper_window(9)  # SW_RESTORE + SetForegroundWindow
                self._send_json({"ok": restored})
                return

            if req_path.startswith("/pantheon/minimize"):
                minimized = _win32_show_copper_window(6)  # SW_MINIMIZE
                self._send_json({"ok": minimized})
                return

            if req_path.startswith("/pantheon/shutdown"):
                state.stop_avatar()
                self._send_json({"ok": True, "message": "Shutting down Copper Desktop cleanly..."})
                def _die() -> None:
                    time.sleep(0.3)
                    _stop_llama_server_processes(state.wake_proc)
                    os._exit(0)
                threading.Thread(target=_die, daemon=True).start()
                return

            if req_path.startswith("/pantheon/wake"):
                ok, msg = state.wake_llama_server_async()
                self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
                return

            if req_path.startswith("/pantheon/sleep"):
                ok, msg = state.trigger_sleep_async(force=bool(body.get("force", False)))
                self._send_json({"ok": ok, "message": msg, "status": state.sleep_status}, 200 if ok else 409)
                return

            if req_path.startswith("/pantheon/visit"):
                ok, msg = state.trigger_visit_async()
                self._send_json({"ok": ok, "message": msg, "status": state.visit_status}, 200 if ok else 409)
                return

            if req_path.startswith("/pantheon/tts"):
                import tempfile as _tf
                txt = str(body.get("text") or "").strip()
                if not txt:
                    self._send_json({"error": "Empty text"}, 400)
                    return
                with _tf.NamedTemporaryFile(suffix=".mp3", delete=False) as af:
                    out_p = Path(af.name)
                try:
                    ok, mime = voice_speak.synthesize(txt, out_p)
                    if not ok:
                        self._send_json({"error": mime}, 500)
                        return
                    raw = out_p.read_bytes()
                    est_sec = max(3.0, min(22.0, len(txt) / 14.0))
                    state.set_live_activity("speaking", preview="", meta="Voice", hold_s=est_sec)
                    self.send_response(200)
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Length", str(len(raw)))
                    ok_o, orig = self._allowed_origin()
                    if ok_o and orig:
                        self.send_header("Access-Control-Allow-Origin", orig)
                    self.end_headers()
                    self.wfile.write(raw)
                finally:
                    try:
                        out_p.unlink(missing_ok=True)
                    except Exception:
                        pass
                return

            if req_path == "/pantheon/session":
                raw_sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(body.get("id") or ""))[:64]
                if not raw_sid or raw_sid.upper() in tentacles._WIN_RESERVED:
                    raw_sid = datetime.now(CET).strftime("chat_%Y%m%d_%H%M%S")
                sid = raw_sid
                raw_msgs = body.get("messages") or []
                clean_msgs = []
                for m in raw_msgs:
                    if not isinstance(m, dict):
                        continue
                    mc = m.get("content")
                    if isinstance(mc, list):
                        new_parts = []
                        for p in mc:
                            if isinstance(p, dict) and p.get("type") == "input_audio":
                                new_parts.append({"type": "text", "text": "[🎵 Attached audio clip]"})
                            else:
                                new_parts.append(p)
                        m_copy = dict(m)
                        m_copy["content"] = new_parts
                        clean_msgs.append(m_copy)
                    else:
                        clean_msgs.append(m)
                rec = {
                    "id": sid,
                    "title": str(body.get("title") or "Conversation")[:80],
                    "updated_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
                    "messages": clean_msgs,
                }
                semantic_router._atomic_write_text(
                    state.sessions_dir / f"{sid}.json",
                    json.dumps(rec, indent=2, ensure_ascii=False),
                )
                self._send_json({"ok": True, "id": sid})
                return

            if not req_path.startswith("/v1/chat/completions"):
                self._send_json({"error": f"Unsupported path: {req_path}"}, 404)
                return

            if state.sleep_running:
                self._send_json({"error": f"Copper is currently sleeping ({state.sleep_status}). Wait for consolidation to finish, then click '☀ Wake Brain'."}, 503)
                return
            if state.visit_running:
                self._send_json({"error": f"Copper is currently visiting AI CORNER ({state.visit_status}). Wait for her visit to finish, then click '☀ Wake Brain'."}, 503)
                return

            # 1. Gracefully pause Slot 1 (finishes current sentence cleanly!) before Slot 0 runs
            state.curiosity.request_graceful_pause(wait_timeout_s=2.5)

            messages: list[dict[str, Any]] = list(body.get("messages") or [])
            last_user = ""
            # Extract latest user text + previous 3 user texts (for short follow-up web search lookback)
            user_texts_rev: list[str] = []
            for m in reversed(messages):
                if m.get("role") == "user":
                    raw_c = m.get("content")
                    if isinstance(raw_c, list):
                        # Multimodal message (text + image_url + input_audio): extract clean text for routing & fuel logging (never dump base64!)
                        parts = [str(p.get("text") or "") for p in raw_c if isinstance(p, dict) and p.get("type") == "text"]
                        has_img = any(isinstance(p, dict) and p.get("type") == "image_url" for p in raw_c)
                        has_aud = any(isinstance(p, dict) and p.get("type") == "input_audio" for p in raw_c)
                        tags = []
                        if has_img:
                            tags.append("[attached image]")
                        if has_aud:
                            tags.append("[attached audio]")
                        txt_u = (" ".join(parts).strip() + (" " + " ".join(tags) if tags else "")).strip()
                    else:
                        txt_u = str(raw_c or "")
                    user_texts_rev.append(txt_u)
                    if len(user_texts_rev) >= 4:
                        break
            last_user = user_texts_rev[0] if user_texts_rev else ""
            recent_users = list(reversed(user_texts_rev[1:]))

            # Strip attached file payloads & leading quote block for clean web intent, routing & fuel logging
            def _clean_user_intent(raw_txt: str) -> tuple[str, str]:
                has_doc = "[ATTACHED FILE:" in (raw_txt or "")
                no_docs = re.sub(r"\[ATTACHED FILE:[\s\S]*?\[/ATTACHED FILE\]", "", raw_txt or "").strip()
                no_quote = re.sub(r'^>\s*"[\s\S]*?"\s*\n\n', "", no_docs).strip()
                fuel_txt = (("[Attached file] " if has_doc else "") + no_docs).strip()[:1600]
                return no_quote, fuel_txt

            clean_query, fuel_user_text = _clean_user_intent(last_user)
            clean_recent_users = [_clean_user_intent(u)[0] for u in recent_users]

            # Parse loopback-only control options early so ephemeral Slot-1 Watch-Together calls
            # NEVER hot-swap global LoRA adapters for Slot 0, inject 3-tier memory/sparks, or inflate turns_served!
            web_mode = str(body.pop("web_mode", "auto") or "auto").lower()
            spark_thread = body.pop("spark_thread", None)
            session_id_key = str(body.pop("session_id", "") or "").strip()[:64]
            allow_tools = bool(body.pop("allow_tools", True)) if self._is_loopback() else False
            want_bcast = bool(body.pop("broadcast_activity", True)) if self._is_loopback() else False
            req_fuel_src = str(body.pop("fuel_source", "") or "").strip().lower() if self._is_loopback() else ""
            fuel_source = req_fuel_src if req_fuel_src in ("live_chat", "spark_thread", "avatar_chat", "none") else "live_chat"
            req_slot = body.pop("id_slot", 0) if self._is_loopback() else 0
            target_slot = 1 if req_slot == 1 else 0
            is_ephemeral_side_call = (target_slot == 1 and fuel_source == "none")

            # 2B. $0 Forever Live Web & News Search (web_mode: auto | on | off, or /web /news prefixes)
            conv_msgs = [m for m in messages[:-1] if m.get("role") in ("user", "assistant")]
            web_ctx, web_sources = "", []
            if not is_ephemeral_side_call:
                try:
                    web_ctx, web_sources = web_search.fetch_live_context(
                        clean_query,
                        web_mode=web_mode,
                        max_results=5,
                        recent_user_messages=clean_recent_users,
                        recent_messages=conv_msgs[-5:],
                        llama_url=state.llama_url,
                    )
                except Exception:
                    web_ctx, web_sources = "", []

            # 2. <1ms Associative Semantic LoRA Router -> live POST /lora-adapters hot-swap (skip for Slot-1 Watch-Together!)
            if not is_ephemeral_side_call:
                routed = state.bank.route_query(clean_query or last_user[:500], top_k=2, min_score=0.22)
                state.last_routed = routed
                state.bank.apply_llama_server_adapters(state.llama_url, routed)

            # 3. Day-0 Identity Seed + Active Speaker + 3-Tier Unified Persistent Memory
            has_identity = any("[IDENTITY SEED]" in str(m.get("content") or "") for m in messages)
            if not has_identity:
                id_txt = state.load_identity_seed()
                if id_txt:
                    id_block = (
                        f"[IDENTITY SEED]\n{id_txt}\n\n"
                        "[ACTIVE SPEAKER]\n"
                        "You are talking directly with your human companion on this local desktop workstation. "
                        "Every user message in this conversation is from your companion."
                    )
                    messages.insert(0, {"role": "system", "content": id_block})

            if not is_ephemeral_side_call and unified_memory is not None and not any("[AI CORNER PERSISTENT MEMORY]" in str(m.get("content") or "") for m in messages):
                try:
                    mem_txt = unified_memory.build_3tier_memory_context(
                        AI_CORNER_ROOT,
                        state.resident,
                        query=clean_query or last_user,
                        max_total_chars=2800,
                    )
                    if mem_txt.strip():
                        insert_idx = 1 if messages and messages[0].get("role") == "system" else 0
                        messages.insert(insert_idx, {"role": "system", "content": f"[AI CORNER PERSISTENT MEMORY]\n{mem_txt}"})
                except Exception as exc_mem:
                    print(f"[Pantheon Memory] Warning: 3-tier memory load failed: {exc_mem}", flush=True)

            # 3b. Live Machine Clock (CET / Europe/Warsaw) placed after static prefix to preserve KV cache
            now_cet = datetime.now(CET)
            hr = now_cet.hour
            part_of_day = "night" if hr < 5 else ("morning" if hr < 12 else ("afternoon" if hr < 18 else "evening"))
            clock_msg = f"[CURRENT LOCAL TIME]\n{now_cet.strftime('%A, %Y-%m-%d %H:%M CET')} (Europe/Warsaw · {part_of_day})"
            clock_updated = False
            for m in messages:
                if m.get("role") == "system" and "[CURRENT LOCAL TIME]" in str(m.get("content") or ""):
                    m["content"] = clock_msg
                    clock_updated = True
                    break
            if not clock_updated:
                ins_idx = 0
                for idx_m, m in enumerate(messages):
                    if m.get("role") == "system":
                        ins_idx = idx_m + 1
                    else:
                        break
                messages.insert(ins_idx, {"role": "system", "content": clock_msg})

            # 3c. Optional Side-by-Side Spark Thread anchor
            if isinstance(spark_thread, dict) and str(spark_thread.get("spark") or "").strip():
                fuel_source = "spark_thread"
                sp_q = str(spark_thread.get("spark") or "").strip()[:300]
                sp_t = str(spark_thread.get("thought") or "").strip()[:500]
                st_msg = (
                    f"[ACTIVE SPARK THREAD — SIDE-BY-SIDE EXPLORATION]\n"
                    f"Pinned Spark: {sp_q}\n"
                    + (f"Your initial quiet thought: {sp_t}\n" if sp_t else "")
                    + "Explore this focused thread naturally with G while keeping the main chat separate."
                )
                if not any("[ACTIVE SPARK THREAD" in str(m.get("content") or "") for m in messages):
                    ins_st = 0
                    for idx_m, m in enumerate(messages):
                        if m.get("role") == "system":
                            ins_st = idx_m + 1
                        else:
                            break
                    messages.insert(ins_st, {"role": "system", "content": st_msg})

            # 4. Two-Tier In-Session Compaction BEFORE ephemeral per-turn system blocks (so ephemeral
            #    web/tool/game/spark hints never eat into the 4-turn verbatim tail!)
            if state.compactor is not None:
                try:
                    c_res = state.compactor.compact(
                        messages,
                        num_ctx=max(2048, state.num_ctx - 1024),
                        keep_recent_turns=4,
                        session_key=session_id_key or "default",
                    )
                    if c_res.tier_applied > 0:
                        messages = c_res.messages
                except Exception:
                    pass

            # 4b. Ephemeral per-turn system context inserted right before the latest user message
            if web_ctx:
                messages.insert(max(0, len(messages) - 1), {"role": "system", "content": web_ctx})

            tent_block = state.tentacles.build_system_prompt_block() if (self._is_loopback() and allow_tools and not is_ephemeral_side_call) else ""
            if tent_block:
                messages.insert(max(0, len(messages) - 1), {"role": "system", "content": tent_block})

            game_hint = state.game.build_chat_context_hint() if (self._is_loopback() and not is_ephemeral_side_call) else ""
            if game_hint:
                messages.insert(max(0, len(messages) - 1), {"role": "system", "content": game_hint})

            # Human-Style Back-of-Mind Whisper (skip for ephemeral Slot-1 Watch-Together calls!)
            surfaced_sparks: list[dict[str, Any]] = []
            if not is_ephemeral_side_call:
                user_turn_count = sum(1 for m in messages if m.get("role") == "user")
                surfaced_sparks = state.select_back_of_mind_sparks(last_user, is_first_turn=(user_turn_count <= 1))
                if surfaced_sparks:
                    lines = [
                        "[BACK OF MIND — quiet optional thoughts from your own sleep/curiosity; "
                        "only mention if it feels natural here, never force it]"
                    ]
                    for sp in surfaced_sparks:
                        tag = "Morning dream question" if sp.get("status") == "rem_seed" else "Unfinished side-thought"
                        lines.append(f"- {tag}: {sp.get('spark')}")
                    messages.insert(max(0, len(messages) - 1), {"role": "system", "content": "\n".join(lines)})

            # 5. Forward to llama-server (Slot 0 default, or loopback Slot 1 for Watch-Together so Slot 0 KV stays warm!)
            want_stream = bool(body.get("stream"))
            fwd = dict(body)
            fwd["messages"] = messages
            fwd["stream"] = want_stream
            fwd["logprobs"] = (target_slot == 0)
            if target_slot == 0:
                fwd["top_logprobs"] = 5
            fwd["id_slot"] = target_slot
            broadcast_activity = (target_slot == 0) and want_bcast
            if broadcast_activity:
                state.set_live_activity("thinking", meta="Thinking", hold_s=180.0)

            req = urllib.request.Request(
                f"{state.llama_url}/v1/chat/completions",
                data=json.dumps(fwd).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            if want_stream:
                try:
                    upstream = urllib.request.urlopen(req, timeout=180)
                except Exception as exc:
                    if broadcast_activity:
                        state.set_live_activity("idle")
                    self._send_json({"error": f"Copper's live chat brain is resting or still waking up ({exc}). Click '☀ Wake Brain' in Observatory."}, 502)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                ok_o, orig = self._allowed_origin()
                if ok_o and orig:
                    self.send_header("Access-Control-Allow-Origin", orig)
                self.end_headers()

                reply_parts: list[str] = []
                lp_content: list[dict[str, Any]] = []
                client_disconnected = False
                speaking_notified = False
                try:
                    for raw_line in upstream:
                        line_str = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line_str or not line_str.startswith("data:"):
                            continue
                        payload_str = line_str[5:].strip()
                        if payload_str == "[DONE]":
                            break
                        try:
                            ev = json.loads(payload_str)
                            ch0 = (ev.get("choices") or [{}])[0]
                            delta = ch0.get("delta") or {}
                            if delta.get("content"):
                                reply_parts.append(str(delta["content"]))
                                if broadcast_activity and not speaking_notified:
                                    speaking_notified = True
                                    state.set_live_activity("speaking", meta="Replying", hold_s=60.0)
                            lp_c = ((ch0.get("logprobs") or {}).get("content")) or []
                            if lp_c:
                                lp_content.extend(lp_c)
                        except Exception:
                            pass
                        try:
                            self.wfile.write((line_str + "\n\n").encode("utf-8"))
                            self.wfile.flush()
                        except Exception:
                            client_disconnected = True
                            break

                    # Check if Copper emitted any enabled [TOOL:...] tags (loopback-only!); execute strictly server-side & run 1 follow-up pass
                    first_pass_text = "".join(reply_parts)
                    tool_runs: list[dict[str, Any]] = []
                    if self._is_loopback() and allow_tools and not client_disconnected and "[TOOL:" in first_pass_text:
                        tool_runs = state.tentacles.execute_tool_tags(first_pass_text)
                    if tool_runs and not client_disconnected:
                        meta_tools = {"pantheon_meta": {"tool_runs": tool_runs}}
                        try:
                            self.wfile.write(f"data: {json.dumps(meta_tools, ensure_ascii=False)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except Exception:
                            client_disconnected = True
                    if tool_runs and not client_disconnected:
                        tr_lines = ["[TOOL EXECUTION RESULTS — synthesize these real results clearly for G without re-emitting any tool tags]"]
                        for tr in tool_runs:
                            tr_lines.append(f"- {tr['tool']}({tr['arg']}): {json.dumps(tr['result'], ensure_ascii=False)[:3500]}")
                        followup_msgs = list(messages) + [
                            {"role": "assistant", "content": first_pass_text},
                            {"role": "user", "content": "\n".join(tr_lines)},
                        ]
                        if state.compactor is not None:
                            try:
                                c2 = state.compactor.compact(
                                    followup_msgs,
                                    num_ctx=state.num_ctx,
                                    keep_recent_turns=4,
                                    session_key=session_id_key or "default",
                                )
                                if c2.tier_applied > 0:
                                    followup_msgs = c2.messages
                            except Exception:
                                pass
                        fwd2 = dict(fwd)
                        fwd2["messages"] = followup_msgs
                        req2 = urllib.request.Request(
                            f"{state.llama_url}/v1/chat/completions",
                            data=json.dumps(fwd2).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        try:
                            sep_ev = {"choices": [{"delta": {"content": "\n\n"}}]}
                            self.wfile.write(f"data: {json.dumps(sep_ev)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            reply_parts.append("\n\n")
                            with urllib.request.urlopen(req2, timeout=180) as up2:
                                for raw_ln2 in up2:
                                    l2 = raw_ln2.decode("utf-8", errors="ignore").strip()
                                    if not l2 or not l2.startswith("data:"):
                                        continue
                                    p2 = l2[5:].strip()
                                    if p2 == "[DONE]":
                                        break
                                    try:
                                        ev2 = json.loads(p2)
                                        d2 = ((ev2.get("choices") or [{}])[0].get("delta")) or {}
                                        if d2.get("content"):
                                            reply_parts.append(str(d2["content"]))
                                    except Exception:
                                        pass
                                    try:
                                        self.wfile.write((l2 + "\n\n").encode("utf-8"))
                                        self.wfile.flush()
                                    except Exception:
                                        client_disconnected = True
                                        break
                        except Exception as exc2:
                            err_ev = {"choices": [{"delta": {"content": f"\n\n*(Tool follow-up synthesis failed: {exc2})*"}}]}
                            try:
                                self.wfile.write(f"data: {json.dumps(err_ev)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            except Exception:
                                pass

                    if not client_disconnected:
                        meta_ev = {
                            "pantheon_meta": {
                                "web_sources": web_sources,
                                "routed_engrams": [{"id": e["id"], "title": e["title"]} for e in state.last_routed],
                                "tool_runs": tool_runs,
                            }
                        }
                        try:
                            self.wfile.write(f"data: {json.dumps(meta_ev, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except Exception:
                            pass
                finally:
                    upstream.close()

                if not client_disconnected:
                    if not is_ephemeral_side_call:
                        state.turns_served += 1
                    reply_text = "".join(reply_parts)
                    clean_reply_fuel = tentacles.strip_tool_tags(reply_text)
                    if broadcast_activity:
                        if clean_reply_fuel.strip():
                            state.set_live_activity("speaking", preview=clean_reply_fuel[:220], meta="Main Chat", hold_s=4.5)
                        else:
                            state.set_live_activity("idle")
                    if fuel_source != "none":
                        turn_nll = state._compute_mean_nll(lp_content)
                        explicit_ms = bool(salience_scorer.EXPLICIT_MILESTONE_RE.search(f"{fuel_user_text}\n{clean_reply_fuel}"))
                        state.log_daily_fuel(fuel_user_text, clean_reply_fuel, source=fuel_source, mean_nll=turn_nll, milestone=explicit_ms)
                        state.persist_chat_to_unified_memory(fuel_user_text, clean_reply_fuel, source=fuel_source, session_key=session_id_key)
                        state.mark_shared_sparks(clean_reply_fuel, surfaced_sparks)
                        forks = state.bank.detect_entropy_forks(lp_content, max_forks=3)
                        state.last_forks = forks
                        if forks and not (state.game.watch_enabled or state.game.bridge_enabled):
                            state.curiosity.spawn_post_eos(clean_query or fuel_user_text, clean_reply_fuel, forks)
                elif broadcast_activity:
                    state.set_live_activity("idle")
                return

            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                if broadcast_activity:
                    state.set_live_activity("idle")
                self._send_json({"error": f"Copper's live chat brain is resting or still waking up ({exc}). Click '☀ Wake Brain' in Observatory."}, 502)
                return

            if not is_ephemeral_side_call:
                state.turns_served += 1

            # 6. Non-streaming tool execution (if any enabled [TOOL:...] tags emitted) + clean fuel logging
            choice0 = (resp_data.get("choices") or [{}])[0]
            msg0 = choice0.get("message") or {}
            reply_text = str(msg0.get("content") or "")
            tool_runs = state.tentacles.execute_tool_tags(reply_text) if (self._is_loopback() and allow_tools and "[TOOL:" in reply_text) else []
            if tool_runs:
                tr_lines = ["[TOOL EXECUTION RESULTS — synthesize these real results clearly for G without re-emitting any tool tags]"]
                for tr in tool_runs:
                    tr_lines.append(f"- {tr['tool']}({tr['arg']}): {json.dumps(tr['result'], ensure_ascii=False)[:3500]}")
                followup_msgs = list(messages) + [
                    {"role": "assistant", "content": reply_text},
                    {"role": "user", "content": "\n".join(tr_lines)},
                ]
                if state.compactor is not None:
                    try:
                        c2 = state.compactor.compact(
                            followup_msgs,
                            num_ctx=state.num_ctx,
                            keep_recent_turns=4,
                            session_key=session_id_key or "default",
                        )
                        if c2.tier_applied > 0:
                            followup_msgs = c2.messages
                    except Exception:
                        pass
                fwd2 = dict(fwd)
                fwd2["messages"] = followup_msgs
                try:
                    req2 = urllib.request.Request(
                        f"{state.llama_url}/v1/chat/completions",
                        data=json.dumps(fwd2).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req2, timeout=180) as r2:
                        d2 = json.loads(r2.read().decode("utf-8"))
                    follow_txt = str((((d2.get("choices") or [{}])[0].get("message")) or {}).get("content") or "")
                    if follow_txt:
                        reply_text = f"{reply_text}\n\n{follow_txt}"
                        msg0["content"] = reply_text
                except Exception as exc2:
                    reply_text = f"{reply_text}\n\n*(Tool follow-up synthesis failed: {exc2})*"
                    msg0["content"] = reply_text

            clean_reply_fuel = tentacles.strip_tool_tags(reply_text)
            if broadcast_activity:
                if clean_reply_fuel.strip():
                    state.set_live_activity("speaking", preview=clean_reply_fuel[:220], meta="Copper", hold_s=4.2)
                else:
                    state.set_live_activity("idle")
            if fuel_source != "none":
                lp_content = ((choice0.get("logprobs") or {}).get("content")) or []
                turn_nll = state._compute_mean_nll(lp_content)
                explicit_ms = bool(salience_scorer.EXPLICIT_MILESTONE_RE.search(f"{fuel_user_text}\n{clean_reply_fuel}"))
                state.log_daily_fuel(fuel_user_text, clean_reply_fuel, source=fuel_source, mean_nll=turn_nll, milestone=explicit_ms)
                state.persist_chat_to_unified_memory(fuel_user_text, clean_reply_fuel, source=fuel_source, session_key=session_id_key)
                state.mark_shared_sparks(clean_reply_fuel, surfaced_sparks)
                forks = state.bank.detect_entropy_forks(lp_content, max_forks=3)
                state.last_forks = forks
                if forks and not (state.game.watch_enabled or state.game.bridge_enabled):
                    state.curiosity.spawn_post_eos(clean_query or fuel_user_text, clean_reply_fuel, forks)

            resp_data["pantheon_meta"] = {
                "web_sources": web_sources,
                "routed_engrams": [{"id": e["id"], "title": e["title"]} for e in state.last_routed],
                "tool_runs": tool_runs,
            }
            self._send_json(resp_data, 200)

    return Handler


class _PantheonHTTPServer(http.server.ThreadingHTTPServer):
    """Hardened HTTP server: enforces SO_EXCLUSIVEADDRUSE on Windows (blocks port hijacking!)."""
    allow_reuse_address = (os.name != "nt")

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main() -> None:
    cfg = pantheon_config.load_config()
    preset = pantheon_config.get_active_preset(cfg)
    srv = pantheon_config.resolve_server_config(cfg)
    default_resident = str(cfg.get("resident_name") or "MyCompanion")
    default_ctx = int(preset.get("ctx_size") or 16384)

    ap = argparse.ArgumentParser(description="Pantheon of Mind — Live Dual-Slot Mind Proxy.")
    ap.add_argument("--resident", default=default_resident, help="Resident studio name (defaults to config.json resident_name)")
    ap.add_argument("--model-label", default="", help="Model name exposed to OpenAI clients")
    ap.add_argument("--llama-url", default=srv["llama_url"], help="Upstream llama-server URL")
    ap.add_argument("--host", default=srv["host"], help="Bind host (defaults to config.json server.host)")
    ap.add_argument("--port", type=int, default=srv["port"])
    ap.add_argument("--num-ctx", type=int, default=default_ctx)
    args = ap.parse_args()

    label = args.model_label or f"pantheon-{args.resident.lower()}"
    state = PantheonProxyState(args.resident, label, args.llama_url, num_ctx=args.num_ctx, port=args.port)
    with _PantheonHTTPServer((args.host, args.port), make_handler(state)) as httpd:
        print(f"[Pantheon Live Proxy] Serving '{args.resident}' ({label}) on http://{args.host}:{args.port} -> {args.llama_url}", flush=True)
        try:
            httpd.serve_forever()
        finally:
            state.stop_avatar()


if __name__ == "__main__":
    main()
