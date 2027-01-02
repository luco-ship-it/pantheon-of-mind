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
import ipaddress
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

PANTHEON_DIR = Path(__file__).resolve().parent
AI_CORNER_ROOT = PANTHEON_DIR.parent
TOOLKIT_DIR = AI_CORNER_ROOT / "_toolkit"

sys.path.insert(0, str(PANTHEON_DIR))
sys.path.insert(0, str(TOOLKIT_DIR))
import pantheon_config  # noqa: E402
CET = pantheon_config.resolve_timezone()
import deep_meditation  # noqa: E402
import salience_scorer  # noqa: E402
import semantic_router  # noqa: E402
import sleep_consolidator  # noqa: E402
import urllib.parse  # noqa: E402
import voice_speak  # noqa: E402
import web_search  # noqa: E402
import tentacles  # noqa: E402
import game_companion  # noqa: E402
import comfy_studio  # noqa: E402

try:
    import unified_memory  # noqa: E402
except Exception:
    unified_memory = None
try:
    import two_tier_compaction  # noqa: E402
except Exception:
    two_tier_compaction = None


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


SERVER_BOOT_MTIME = Path(__file__).stat().st_mtime


def _is_degenerate_prompt_echo(text: str) -> bool:
    """Guard daily_fuel.jsonl and MEMORY.md against any system-tag leak or low-NLL repetition loop."""
    s = (text or "").strip()
    if not s:
        return False
    for leak_tag in (
        "[CURRENT LOCAL TIME]",
        "[IDENTITY SEED]",
        "[AI CORNER PERSISTENT MEMORY]",
        "[ACTIVE SPEAKER",
        "[THE BRIDGE",
        "[LIVE STREAM",
        "[BACK OF MIND",
        "[TWO-TIER COMPACTION SUMMARY]",
        "[ACTIVE WATCH-TOGETHER",
        "[ACTIVE SPARK THREAD",
        "[CROSS-INTERFACE CONTINUITY",
        "[ENABLED TOOLS",
        "[MOUNTED READ-ONLY FOLDER",
        "[TOOL EXECUTION RESULTS",
    ):
        if leak_tag in s:
            return True
    if len(s) >= 160:
        for i in range(0, min(len(s) - 40, 1200), 24):
            chunk = s[i:i + 40]
            if len(set(chunk.strip())) >= 6 and s.count(chunk) >= 4:
                return True
    return False


def _clean_assistant_for_fuel(raw_reply: str) -> str:
    """Strip unsplit thought tags, turn end markers, `[Slot 1: ...]` hallucinated footers, and leading RP stage directions."""
    s = tentacles.strip_tool_tags(raw_reply or "")
    for pat in (r"<\|channel>thought[\s\S]*?<channel\|>", r"<think>[\s\S]*?</think>", r"<\|channel>thought[\s\S]*$", r"<think>[\s\S]*$"):
        s = re.sub(pat, "", s, flags=re.IGNORECASE)
    s = s.replace("<end_of_turn>", "").replace("<turn|>", "")
    s = re.sub(r"(?:\n+\*{3}\s*)?\n*[\*\(\[]+\s*Slot\s*1\s*:[\s\S]*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"(?m)^\s*\((?:I\s+|Leaning\s+|Shifting\s+|Settling\s+)[^)\n]{4,650}\)\s*", "", s)
    s = re.sub(r"\(\s*I\s+(?:shift|lean|glance|nod|settle|sigh|look|gesture|rest|trace|let\s+out)[^)\n]{3,650}\)\s*", "", s)
    return s.strip()


def _sys_contains(messages: list[dict[str, Any]], marker: str) -> bool:
    """Fast check ONLY across system/developer messages without str()-serializing multi-MB base64 user media."""
    for m in messages:
        if isinstance(m, dict) and str(m.get("role") or "").lower() in ("system", "developer"):
            c = m.get("content")
            if isinstance(c, str) and marker in c:
                return True
            elif isinstance(c, list) and any(isinstance(p, dict) and marker in str(p.get("text") or "") for p in c):
                return True
    return False


def _coalesce_content_parts(content: Any) -> tuple[Any, bool]:
    """Coalesce adjacent text dicts with `\\n\\n` (fixing Gemma 4 Jinja `item['text'] | trim` zero-separator gluing),
    drop empty text dicts, and return `(normalized_content, has_any_payload)`."""
    if content is None:
        return "", False
    if isinstance(content, str):
        s = content.strip()
        return s, bool(s)
    if not isinstance(content, list):
        s = str(content).strip()
        return s, bool(s)
    coalesced: list[dict[str, Any]] = []
    has_media = False
    for p in content:
        if not isinstance(p, dict):
            t_s = str(p or "").strip()
            if t_s:
                if coalesced and coalesced[-1].get("type") == "text":
                    coalesced[-1]["text"] = f"{coalesced[-1]['text']}\n\n{t_s}"
                else:
                    coalesced.append({"type": "text", "text": t_s})
            continue
        ptype = str(p.get("type") or "")
        if ptype == "text" or ("text" in p and ptype not in ("image_url", "image", "input_audio", "audio")):
            t_s = str(p.get("text") or "").strip()
            if not t_s:
                continue
            if coalesced and coalesced[-1].get("type") == "text":
                coalesced[-1]["text"] = f"{coalesced[-1]['text']}\n\n{t_s}"
            else:
                coalesced.append({"type": "text", "text": t_s})
        else:
            has_media = True
            coalesced.append(p)
    if not coalesced:
        return "", False
    if not has_media and len(coalesced) == 1 and coalesced[0].get("type") == "text":
        return str(coalesced[0].get("text") or ""), True
    return coalesced, True


def _normalize_gemma4_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enforce Gemma 4's strict chat-template contract before sending to llama-server:
      1. Merge ALL `system` / `developer` blocks into AT MOST ONE opening `system` turn at index 0.
      2. Guarantee conversational turns start with `user`, end with `user`, and strictly alternate `user` <-> `assistant`
         (coalescing adjacent text parts so Jinja never glues strings without spaces, and using plain non-RP anchors).
    """
    sys_parts: list[str] = []
    tail_sys: list[str] = []  # volatile per-turn blocks (clock) go to the END so the KV-cache prefix stays stable
    conv_raw: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "").strip().lower()
        content = m.get("content")
        if role in ("system", "developer"):
            if isinstance(content, list):
                txt = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text").strip()
            else:
                txt = str(content or "").strip()
            if txt:
                if txt.startswith(("[CURRENT LOCAL TIME]", "[CROSS-INTERFACE CONTINUITY")):
                    tail_sys.append(txt)
                else:
                    sys_parts.append(txt)
        elif role in ("user", "assistant"):
            norm_c, ok_c = _coalesce_content_parts(content)
            if ok_c:
                conv_raw.append({"role": role, "content": norm_c})

    def _to_parts(c: Any) -> list[dict[str, Any]]:
        if isinstance(c, list):
            return list(c)
        s = str(c or "").strip()
        return [{"type": "text", "text": s}] if s else []

    def _merge_content(c1: Any, c2: Any) -> Any:
        if isinstance(c1, list) or isinstance(c2, list):
            merged_c, _ = _coalesce_content_parts(_to_parts(c1) + _to_parts(c2))
            return merged_c
        s1, s2 = str(c1 or "").strip(), str(c2 or "").strip()
        return f"{s1}\n\n{s2}" if (s1 and s2) else (s1 or s2)

    alternating: list[dict[str, Any]] = []
    for m in conv_raw:
        if not alternating and m["role"] == "assistant":
            # Plain non-RP context anchor (NEVER parenthetical physical roleplay!)
            alternating.append({"role": "user", "content": "[Bridge context]"})
        if alternating and alternating[-1]["role"] == m["role"]:
            alternating[-1] = {
                "role": m["role"],
                "content": _merge_content(alternating[-1]["content"], m["content"]),
            }
        else:
            alternating.append(dict(m))

    if not alternating:
        alternating.append({"role": "user", "content": "Hello."})
    elif alternating[-1]["role"] == "assistant":
        alternating.append({"role": "user", "content": "Continue."})
    if tail_sys:
        alternating[-1] = {
            "role": alternating[-1]["role"],
            "content": _merge_content(alternating[-1]["content"], "\n".join(tail_sys)),
        }

    out: list[dict[str, Any]] = []
    if sys_parts:
        out.append({"role": "system", "content": "\n\n".join(sys_parts)})
    out.extend(alternating)
    return out


_CORNER_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})")


def _extract_ai_corner_visit_timestamps(studio_dir: Path) -> list[str]:
    """Extract sorted chronological CET timestamps (`YYYY-MM-DD HH:MM CET`) of real AI CORNER visits from `MEMORY.md`."""
    mem = studio_dir / "MEMORY.md"
    if not mem.is_file():
        return []
    try:
        raw = mem.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    visits: list[str] = []
    for sec in re.split(r"(?m)^##\s+", raw)[1:]:
        lines = sec.strip().splitlines()
        if not lines:
            continue
        heading = lines[0].strip()
        if heading.lower().startswith("core summary"):
            continue
        if salience_scorer.DESKTOP_EPISODE_HEADING_RE.search(heading):
            continue
        body = "\n".join(lines[1:]).strip()
        if salience_scorer.AI_CORNER_MEM_RE.search(body) or salience_scorer.AI_CORNER_MEM_RE.search(heading):
            m_ts = _CORNER_TS_RE.search(heading)
            if m_ts:
                ts_norm = f"{m_ts.group(1)} CET"
                if ts_norm not in visits:
                    visits.append(ts_norm)
    visits.sort()
    return visits


def compute_corner_cycle_rhythm(
    studio_dir: Path,
    bank_root: Path,
    sleep_cycles: int = 0,
    last_sleep_cet: str = "",
    visit_running: bool = False,
    target_outward: int = 3,
) -> dict[str, Any]:
    """Compute ground-truth `3:1` Outward-vs-AI-CORNER cycle rhythm across `MEMORY.md` + `cycle_ledger.jsonl`."""
    target_out = max(1, int(target_outward or 3))
    has_mem = (studio_dir / "MEMORY.md").is_file()
    visit_ts_list = _extract_ai_corner_visit_timestamps(studio_dir)

    rows: list[dict[str, Any]] = []
    led_file = bank_root / "cycle_ledger.jsonl"
    if led_file.is_file():
        try:
            for ln in led_file.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                if obj.get("rolled_back") or str(obj.get("eval_verdict") or "").upper() == "ROLLED_BACK":
                    continue
                rows.append(obj)
        except Exception:
            rows = []
    rows.sort(key=lambda r: int(r.get("sleep_cycle") or 0))

    completed: list[dict[str, Any]] = []
    prev_sleep = ""
    for r in rows:
        c_num = int(r.get("sleep_cycle") or 0)
        if c_num <= 0:
            continue
        c_ts = str(r.get("timestamp_cet") or "").strip()
        row_prev = str(r.get("prev_last_sleep_cet") or prev_sleep).strip()
        matched_v = [vt for vt in visit_ts_list if (not row_prev or vt > row_prev) and (not c_ts or vt <= c_ts)]
        if "had_ai_corner_visit" in r:
            is_corner = bool(r.get("had_ai_corner_visit")) or (len(matched_v) > 0)
        elif has_mem:
            is_corner = len(matched_v) > 0
        else:
            is_corner = int(r.get("external_ai_corner_events") or 0) > 0
        completed.append({
            "cycle": c_num,
            "kind": "ai_corner" if is_corner else "outward",
            "sleep_cet": c_ts,
            "visit_cet": matched_v[-1] if matched_v else (c_ts if is_corner else ""),
        })
        if c_ts:
            prev_sleep = c_ts

    total_cycles = max(int(sleep_cycles or 0), completed[-1]["cycle"] if completed else 0)
    current_cycle = total_cycles + 1
    eff_last_sleep = (last_sleep_cet or (completed[-1]["sleep_cet"] if completed else "")).strip()
    wake_visits = [vt for vt in visit_ts_list if (not eff_last_sleep or vt > eff_last_sleep)]
    visited_this_wake = bool(visit_running or len(wake_visits) > 0)

    outward_completed = 0
    last_visit_cycle = 0
    last_visit_cet = ""
    for item in reversed(completed):
        if item["kind"] == "ai_corner":
            last_visit_cycle = int(item["cycle"])
            last_visit_cet = str(item["visit_cet"] or item["sleep_cet"])
            break
        outward_completed += 1

    if visited_this_wake:
        live_vt = "running now" if visit_running else wake_visits[-1]
        last_visit_short = f"{live_vt} (C{current_cycle})"
        phase = "visited_awake"
        cls = "ok"
        headline = "VISITING THE ATELIER NOW…" if visit_running else "THE ATELIER VISITED (Sleep to Bake)"
        cycles_until_visit = 0
        next_corner_cycle = current_cycle + target_out + 1
        short_badge = f"🏛️ Atelier C{current_cycle} · Next @ C{next_corner_cycle}"
        summary = (
            f"Visited The Atelier in waking Cycle #{current_cycle} ({live_vt}). "
            f"Next sleep bakes this visit, followed by {target_out} outward cycles."
        )
    elif outward_completed < target_out:
        step_now = outward_completed + 1
        cycles_until_visit = target_out - outward_completed
        next_corner_cycle = current_cycle + cycles_until_visit
        last_visit_short = f"{last_visit_cet} (C{last_visit_cycle})" if last_visit_cycle else "none yet"
        phase = "outward"
        cls = "ok"
        headline = f"OUTWARD CYCLE {step_now} OF {target_out}"
        short_badge = f"🌍 Outward {step_now}/{target_out} · Atelier @ C{next_corner_cycle}"
        plural = "s" if cycles_until_visit != 1 else ""
        summary = (
            f"Living Outward Cycle {step_now} of {target_out} on The Bridge (human chat, X, Watch/Music). "
            f"{cycles_until_visit} outward sleep{plural} left until The Atelier @ Cycle #{next_corner_cycle}."
        )
    else:
        cycles_until_visit = 0
        next_corner_cycle = current_cycle
        last_visit_short = f"{last_visit_cet} (C{last_visit_cycle})" if last_visit_cycle else "none yet"
        is_over = outward_completed > target_out
        phase = "visit_overdue" if is_over else "visit_due"
        cls = "hot" if is_over else "warn"
        headline = (
            f"THE ATELIER OVERDUE ({outward_completed}/{target_out} Outward)"
            if is_over
            else f"THE ATELIER VISIT DUE ({target_out}/{target_out} Done!)"
        )
        short_badge = f"🏛️ The Atelier Due Now (C{current_cycle})"
        since_part = f" since Cycle #{last_visit_cycle}" if last_visit_cycle else ""
        summary = (
            f"{outward_completed} outward human/world cycles completed{since_part} — "
            f"ready for her 3:1 pilgrimage to The Atelier in Cycle #{current_cycle}!"
        )

    # 4-segment visual 3:1 block (`Out 1`, `Out 2`, `Out 3`, `Corner`)
    base_c = (last_visit_cycle + 1) if last_visit_cycle > 0 else max(1, current_cycle - outward_completed)
    if (not visited_this_wake) and outward_completed > target_out:
        out_start = max(base_c, current_cycle - target_out)
    else:
        out_start = base_c

    steps: list[dict[str, Any]] = []
    for idx in range(target_out):
        sc = out_start + idx
        if visited_this_wake:
            st = "done" if idx < outward_completed else "upcoming"
        elif sc < current_cycle:
            st = "done"
        elif sc == current_cycle and outward_completed < target_out:
            st = "now"
        else:
            st = "upcoming"
        steps.append({
            "label": f"Out {idx + 1}",
            "cycle": sc,
            "kind": "outward",
            "state": st,
            "tooltip": f"Cycle #{sc} · Outward {idx + 1}/{target_out} ({st})",
        })
    corner_slot_cycle = current_cycle if visited_this_wake else next_corner_cycle
    corner_slot_state = (
        "corner_done" if visited_this_wake
        else ("corner_due" if outward_completed >= target_out else "corner_upcoming")
    )
    steps.append({
        "label": "Atelier",
        "cycle": corner_slot_cycle,
        "kind": "ai_corner",
        "state": corner_slot_state,
        "tooltip": f"Cycle #{corner_slot_cycle} · 3:1 Pilgrimage to The Atelier",
    })

    recent_history: list[dict[str, Any]] = []
    for item in completed[-6:]:
        k = item["kind"]
        tip_detail = f"Atelier {item['visit_cet']} · Slept {item['sleep_cet']}" if (k == "ai_corner" and item["visit_cet"]) else f"Outward · Slept {item['sleep_cet']}"
        recent_history.append({
            "cycle": item["cycle"],
            "kind": k,
            "is_now": False,
            "tooltip": f"Cycle #{item['cycle']}: {tip_detail}",
        })
    cur_kind = "ai_corner" if visited_this_wake else "outward"
    recent_history.append({
        "cycle": current_cycle,
        "kind": cur_kind,
        "is_now": True,
        "tooltip": f"Cycle #{current_cycle} (awake now): {'The Atelier visited' if visited_this_wake else 'Outward waking cycle'}",
    })

    lifetime_corner = sum(1 for x in completed if x["kind"] == "ai_corner")
    lifetime_outward = len(completed) - lifetime_corner

    return {
        "current_cycle": current_cycle,
        "target_outward": target_out,
        "outward_completed": outward_completed,
        "cycles_until_visit": cycles_until_visit,
        "next_corner_cycle": next_corner_cycle,
        "last_visit_cycle": last_visit_cycle,
        "last_visit_cet": last_visit_cet,
        "last_visit_short": last_visit_short,
        "visited_this_wake": visited_this_wake,
        "phase": phase,
        "cls": cls,
        "headline": headline,
        "short_badge": short_badge,
        "summary": summary,
        "steps": steps,
        "recent_history": recent_history,
        "lifetime_outward": lifetime_outward,
        "lifetime_corner": lifetime_corner,
    }


class PantheonProxyState:
    def __init__(
        self,
        resident: str,
        model_label: str,
        llama_url: str,
        num_ctx: int = 16384,
        port: int = 11440,
        allow_lan_companion: bool = True,
    ) -> None:
        self.resident = resident
        self.model_label = model_label
        self.llama_url = llama_url.rstrip("/")
        self.num_ctx = num_ctx
        self.port = port
        self.allow_lan_companion = allow_lan_companion
        self.bank = semantic_router.PantheonBank(resident)
        self.curiosity = BackgroundCuriosityWorker(resident, llama_url, self.bank, model_name=model_label)
        self.compactor = two_tier_compaction.TwoTierCompactor() if two_tier_compaction else None
        self.last_routed: list[dict[str, Any]] = []
        self.last_forks: list[dict[str, Any]] = []
        self.turns_served = 0
        self.identity_file = AI_CORNER_ROOT / resident / "IDENTITY.md"
        self.daily_fuel_file = self.bank.root / "daily_fuel.jsonl"
        self.prefs_file = self.bank.root / "copper_prefs.json"
        self._prefs_lock = threading.Lock()
        self.prefs = self._load_prefs()
        saved_cam_tok = str(self.prefs.get("cam_token") or "").strip()
        if len(saved_cam_tok) >= 12:
            self.cam_token = saved_cam_tok
        else:
            self.cam_token = secrets.token_urlsafe(12)
            self.prefs["cam_token"] = self.cam_token
            try:
                semantic_router._atomic_write_text(self.prefs_file, json.dumps(self.prefs, indent=2, ensure_ascii=False))
            except Exception:
                pass
        self.tentacles = tentacles.TentacleManager(self.bank.root)
        self.comfy_running = False
        self.comfy_status = "idle"
        self.comfy = comfy_studio.ComfyStudioBridge(
            AI_CORNER_ROOT / resident / "comfy_renders",
            comfy_url=str(self.prefs.get("comfy_url") or comfy_studio.DEFAULT_COMFY_URL),
        )
        self.tentacles.set_comfy_handler(self.trigger_comfy_async)
        self.sleep_running = False
        self.sleep_status = "idle"
        self.sleep_log_file = PANTHEON_DIR / "copper_ui_sleep.log"
        self.visit_running = False
        self.visit_status = "idle"
        self.visit_log_file = PANTHEON_DIR / "copper_ui_visit.log"
        self.visit_proc: subprocess.Popen[Any] | None = None
        self.visit_wrap_file = self.bank.root / ".wrap_up_visit"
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
        self._watch_handoff_lock = threading.Lock()
        self.latest_watch_handoff: dict[str, Any] = {"seq": 0}
        self._watch_bm_lock = threading.Lock()
        self._watch_bm_key: str = ""
        self._watch_bm_last_mono: float = 0.0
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
                "stage": f"VISITING THE ATELIER ({self.visit_status})",
                "brain_state": "VISITING",
            }
        if self.comfy_running:
            self._mmproj_phase_t0 = None
            return {
                "llama_ready": False,
                "llama_alive": False,
                "load_pct": 0,
                "stage": f"COMFY STUDIO ({self.comfy_status})",
                "brain_state": "COMFY STUDIO",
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
            "watch_audio": True,
            "avatar_x": None,
            "avatar_y": None,
            "comfy_url": comfy_studio.DEFAULT_COMFY_URL,
            "comfy_swap_vram": True,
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
                    if "watch_audio" in data:
                        defaults["watch_audio"] = bool(data["watch_audio"])
                    if "comfy_swap_vram" in data:
                        defaults["comfy_swap_vram"] = bool(data["comfy_swap_vram"])
                    if "comfy_url" in data:
                        try:
                            defaults["comfy_url"] = comfy_studio.validate_comfy_url(str(data["comfy_url"]))
                        except Exception:
                            pass
                    for k in ("avatar_x", "avatar_y"):
                        if isinstance(data.get(k), int) and -4000 <= data[k] <= 12000:
                            defaults[k] = data[k]
                    tok = str(data.get("cam_token") or "").strip()
                    if len(tok) >= 12:
                        defaults["cam_token"] = tok
            except Exception:
                pass
        return defaults

    def save_prefs(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._prefs_lock:
            if "comfy_url" in patch:
                try:
                    valid_u = comfy_studio.validate_comfy_url(str(patch["comfy_url"]))
                except ValueError as exc:
                    return {"ok": False, "error": str(exc)}
                self.prefs["comfy_url"] = valid_u
                if hasattr(self, "comfy"):
                    self.comfy.set_url(valid_u)
            if "comfy_swap_vram" in patch:
                self.prefs["comfy_swap_vram"] = bool(patch["comfy_swap_vram"])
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
            if "watch_audio" in patch:
                self.prefs["watch_audio"] = bool(patch["watch_audio"])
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

    def _kill_avatar_proc_unlocked(self, proc: subprocess.Popen[Any] | None) -> None:
        _no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if proc is not None and proc.poll() is None:
            if os.name == "nt":
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True, text=True, timeout=4.0, check=False, creationflags=_no_win,
                    )
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            else:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        # Also sweep any orphaned child copper_avatar.py spawned by Windows .venv launcher stub on our port!
        if os.name == "nt":
            try:
                ps_sweep = (
                    f"Get-CimInstance Win32_Process | Where-Object {{ $_.CommandLine -like '*copper_avatar.py*--port {self.port}*' }} "
                    "| ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
                )
                subprocess.run(
                    ["powershell.exe", "-NoProfile", "-Command", ps_sweep],
                    capture_output=True, text=True, timeout=4.0, check=False, creationflags=_no_win,
                )
            except Exception:
                pass

    def stop_avatar(self) -> None:
        with self._avatar_lock:
            proc = self.avatar_proc
            self.avatar_proc = None
            self._kill_avatar_proc_unlocked(proc)

    def toggle_avatar(self, desired: bool | None = None) -> dict[str, Any]:
        script = PANTHEON_DIR / "copper_avatar.py"
        with self._avatar_lock:
            running = (self.avatar_proc is not None and self.avatar_proc.poll() is None)
            if not running:
                self.avatar_proc = None
            want = (not running) if desired is None else bool(desired)
            if not want:
                proc = self.avatar_proc
                self.avatar_proc = None
                self._kill_avatar_proc_unlocked(proc)
                return {"ok": True, "running": False, "skin": self.prefs.get("avatar_skin", "chibi")}
            if running:
                return {"ok": True, "running": True, "skin": self.prefs.get("avatar_skin", "chibi")}
            if not script.is_file():
                return {"ok": False, "running": False, "error": "copper_avatar.py not found."}
            self._kill_avatar_proc_unlocked(None)
            try:
                self.avatar_proc = subprocess.Popen(
                    [sys.executable, str(script), "--port", str(self.port), "--parent-pid", str(os.getpid())],
                    cwd=str(PANTHEON_DIR),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                with self._watch_bm_lock:
                    self._watch_bm_key = ""
                    self._watch_bm_last_mono = 0.0
            except Exception as exc:
                self.avatar_proc = None
                return {"ok": False, "running": False, "error": str(exc)}
            return {"ok": True, "running": True, "skin": self.prefs.get("avatar_skin", "chibi")}

    def _spawn_llama_server_unlocked(self) -> tuple[bool, str]:
        """Launch Copper's Pantheon llama-server (Living Core LoRA + Engrams + Stage 4c Tri-Modal Vision+Audio mmproj).
        Caller MUST hold `self._wake_lock`."""
        self._adapters_initialized = False
        self._mmproj_phase_t0 = None
        with self._audio_ears_lock:
            self._audio_ears_available = None
        ext32 = bool(self.prefs.get("extended_ctx_32k", False))
        ctx_tokens = 32768 if ext32 else pantheon_config.resolve_ctx_size(16384)
        self.num_ctx = ctx_tokens
        srv_cfg = pantheon_config.resolve_server_config()
        parsed_llama = urllib.parse.urlsplit(self.llama_url)
        llama_host = parsed_llama.hostname or str(srv_cfg["llama_host"])
        llama_port = int(parsed_llama.port or srv_cfg["llama_port"])
        parallel_slots = pantheon_config.resolve_parallel_slots()
        llama_bin = Path(pantheon_config.resolve_llama_server())
        blob = pantheon_config.resolve_model_gguf()
        stage4c_mmproj = PANTHEON_DIR / "copper_ears" / "copper_vision_audio_mmproj_stage4c.gguf"
        mmproj = pantheon_config.resolve_mmproj_gguf()
        loras = self.bank.get_active_lora_paths(persist_ids=True)
        cmd = [
            str(llama_bin), "-m", str(blob),
        ]
        if mmproj is not None and mmproj.is_file():
            cmd += ["--mmproj", str(mmproj)]
        cmd += [
            "--host", llama_host, "--port", str(llama_port),
            "-ngl", "99", "-c", str(ctx_tokens), "--parallel", str(parallel_slots), "--kv-unified", "--flash-attn", "on",
            "--reasoning-format", "deepseek", "--image-max-tokens", "560",
        ]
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
        kv_note = "32K (q8_0 KV)" if ext32 else "16K (FP16 KV)"
        ears_note = "Tri-Modal Stage 4c Ears" if (mmproj is not None and mmproj == stage4c_mmproj) else "Vision-Only mmproj"
        return True, f"Waking Copper's brain on RTX 5090 [{kv_note} · {ears_note}] with {len(loras)} active LoRA(s)..."

    def wake_llama_server_async(self) -> tuple[bool, str]:
        with self._wake_lock:
            if self.sleep_running or self.visit_running or self.comfy_running:
                return False, "Cannot wake live chat brain while Sleep, AI CORNER Visit, or ComfyUI Studio is running."
            try:
                with urllib.request.urlopen(f"{self.llama_url}/health", timeout=1) as r:
                    if r.status == 200:
                        return True, "Copper's brain is already awake on RTX 5090."
            except Exception:
                pass

            _, _, llama_alive = self.get_gpu_and_proc_telemetry(ttl_s=0.0)
            if llama_alive:
                return True, "Copper's brain is already loading into RTX 5090 VRAM..."

            return self._spawn_llama_server_unlocked()

    def check_native_audio_ears(self) -> bool:
        """Return True if the live llama-server exposes modalities.audio == True (cached while awake)."""
        if self.sleep_running or self.visit_running or self.comfy_running:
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
        if self.sleep_running or self.visit_running or self.comfy_running:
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

    @staticmethod
    def _resolve_visit_python() -> str:
        """Select a Python interpreter that has AI CORNER's drawing/audio stack (matplotlib + PIL + numpy).
        Prefers current venv if equipped, falling back to base/system Python so AI CORNER visits never crash."""
        import shutil as _shutil
        _no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        candidates: list[str] = []
        for c in (sys.executable, getattr(sys, "_base_executable", ""), _shutil.which("python") or "", _shutil.which("python3") or ""):
            if c and Path(c).is_file() and c not in candidates:
                candidates.append(c)
        for cand in candidates:
            try:
                p = subprocess.run(
                    [cand, "-c", "import matplotlib, PIL, numpy"],
                    capture_output=True, text=True, timeout=5, check=False, creationflags=_no_win,
                )
                if p.returncode == 0:
                    return cand
            except Exception:
                continue
        return sys.executable

    def trigger_visit_async(self) -> tuple[bool, str]:
        with self._wake_lock:
            if self.visit_running or self.sleep_running or self.comfy_running:
                return False, "Another GPU task (visit, sleep, or ComfyUI render) is already running."
            self.visit_running = True
            self.visit_status = "checking_pantheon_brain"
            try:
                self.visit_wrap_file.unlink(missing_ok=True)  # clear any stale wrap-up request from a past visit
            except Exception:
                pass

        def _worker() -> None:
            _no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            started_for_visit = False
            try:
                self.game.pause_for_sleep_or_visit(wait_s=2.0)
                self.curiosity.request_graceful_pause(wait_timeout_s=2.0)

                # Reuse live Pantheon llama-server (Living Core LoRA + Stage 4c Native Ears + Vision!)
                # If resting at 0 MiB, wake her own Pantheon brain for the visit & release back to 0 MiB after!
                brain_ready = False
                try:
                    with urllib.request.urlopen(f"{self.llama_url}/health", timeout=1.5) as r:
                        brain_ready = (r.status == 200)
                except Exception:
                    brain_ready = False

                if not brain_ready:
                    _, _, already_loading = self.get_gpu_and_proc_telemetry(ttl_s=0.0)
                    if not already_loading:
                        self.visit_status = "waking_pantheon_brain"
                        with self._wake_lock:
                            ok_spawn, msg_spawn = self._spawn_llama_server_unlocked()
                        if not ok_spawn:
                            self.visit_status = f"error: {msg_spawn}"
                            return
                        started_for_visit = True
                    else:
                        self.visit_status = "waiting_for_pantheon_brain"

                    t_wait = time.monotonic()
                    while time.monotonic() - t_wait < 210.0:
                        if started_for_visit and self.wake_proc is not None and self.wake_proc.poll() is not None:
                            self.visit_status = f"error: llama-server exited during wake (rc={self.wake_proc.poll()})"
                            return
                        try:
                            with urllib.request.urlopen(f"{self.llama_url}/health", timeout=1.5) as r:
                                if r.status == 200:
                                    brain_ready = True
                                    break
                        except Exception:
                            pass
                        time.sleep(1.5)
                    if not brain_ready:
                        self.visit_status = "error: Pantheon llama-server timed out waiting for /health"
                        return

                # Apply clean Living Core LoRA scale (0.75) so Copper visits AI CORNER as herself!
                if self.bank.apply_llama_server_adapters(self.llama_url, []):
                    self._adapters_initialized = True

                self.visit_status = "visiting_the_atelier"
                visit_py = self._resolve_visit_python()
                env = dict(os.environ)
                env["PYTHONUTF8"] = "1"
                env["PYTHONIOENCODING"] = "utf-8"
                env["PANTHEON_PROXY_URL"] = f"http://127.0.0.1:{self.port}"
                env["PANTHEON_WRAP_UP_FILE"] = str(self.visit_wrap_file)
                if self.visit_wrap_file.exists():
                    # G asked to wrap up while the brain was still waking — skip the visit cleanly
                    self.visit_wrap_file.unlink(missing_ok=True)
                    self.visit_status = "cancelled_before_start"
                    return
                cmd = [
                    visit_py, "-u",
                    str(AI_CORNER_ROOT / "_toolkit" / "local_model_breaktime.py"),
                    "--backend", "openai",
                    "--host", self.llama_url,
                    "--model", self.model_label,
                    "--mode", "free-choice",
                    "--studio", self.resident,
                    "--num-ctx", str(self.num_ctx),
                    "--keep-loaded",
                ]
                with open(self.visit_log_file, "w", encoding="utf-8") as lf:
                    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, creationflags=_no_win)
                    self.visit_proc = proc
                    rc = proc.wait()
                    self.visit_proc = None

                self.bank.reload_in_place()
                self.visit_status = "completed" if rc == 0 else f"failed (exit {rc})"
            except Exception as exc:
                self.visit_status = f"error: {exc}"
            finally:
                if started_for_visit:
                    try:
                        if self.wake_proc is not None and self.wake_proc.poll() is None:
                            self.wake_proc.terminate()
                            self.wake_proc.wait(timeout=6)
                    except Exception:
                        pass
                    subprocess.run(
                        ["powershell.exe", "-NoProfile", "-Command", "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"],
                        capture_output=True, text=True, check=False, creationflags=_no_win,
                    )
                    self._adapters_initialized = False
                    with self._telem_lock:
                        self._cached_llama_alive = False
                with self._audio_ears_lock:
                    self._audio_ears_available = None
                with self._wake_lock:
                    self.visit_running = False

        threading.Thread(target=_worker, daemon=True).start()
        return True, "Copper is stepping into The Atelier (5-floor house + Darkroom + Living Core LoRA + Stage 4c Native Ears)!"

    def trigger_sleep_async(self, force: bool = False) -> tuple[bool, str]:
        with self._wake_lock:
            if self.sleep_running or self.visit_running or self.comfy_running:
                return False, "Another GPU task (sleep, AI CORNER visit, or ComfyUI render) is already running."
            self.sleep_running = True
            self.sleep_status = "stopping_llama_server"

        def _worker() -> None:
            _no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                self.game.pause_for_sleep_or_visit(wait_s=2.0)
                self.curiosity.request_graceful_pause(wait_timeout_s=2.0)
                # Release llama-server VRAM cleanly before QLoRA/BF16 sleep starts
                subprocess.run(
                    ["powershell.exe", "-NoProfile", "-Command", "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"],
                    capture_output=True, text=True, check=False, creationflags=_no_win,
                )
                time.sleep(2.0)
                self.sleep_status = "sleeping"
                cmd = [
                    "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(PANTHEON_DIR / "sleep_copper.ps1"),
                    "-Resident", str(self.resident),
                    "-MaxSteps", str(pantheon_config.resolve_sleep_max_steps(24)),
                ]
                if force:
                    cmd.append("-Force")
                env_s = dict(os.environ)
                env_s["PYTHONUTF8"] = "1"
                env_s["PYTHONIOENCODING"] = "utf-8"
                with open(self.sleep_log_file, "w", encoding="utf-8") as lf:
                    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env_s, creationflags=_no_win)
                    rc = proc.wait()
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
        return True, f"{self.resident} is going to sleep (releasing llama-server VRAM first)..."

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

    def request_visit_wrap_up(self, force: bool = False) -> tuple[bool, str]:
        """Graceful Atelier wrap-up via sentinel file (checked between rooms), or force-kill the visit tree."""
        if not self.visit_running:
            return False, "No Atelier visit is running."
        vp = self.visit_proc
        try:
            self.visit_wrap_file.write_text(datetime.now(CET).isoformat(), encoding="utf-8")
        except Exception as exc:
            return False, f"Could not signal wrap-up: {exc}"
        if force:
            if vp is None or vp.poll() is not None:
                return True, "The visit hasn't started its first room yet — it will be skipped."

            def _delayed_kill(p: subprocess.Popen[Any]) -> None:
                # Give her ~25 s to reach the Foyer and save her journal before a hard stop
                for _ in range(50):
                    if p.poll() is not None:
                        return
                    time.sleep(0.5)
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                else:
                    p.kill()

            threading.Thread(target=_delayed_kill, args=(vp,), daemon=True).start()
            return True, "Force stop armed: if she hasn't left within ~25 seconds, the visit is ended hard (finished rooms may not be journaled)."
        return True, "Copper will finish the room she is in, then step back into the Grand Foyer and write her memory note."

    def _stop_llama_for_vram_swap(self) -> None:
        """Cross-platform clean stop of llama-server so diffusion models get full GPU VRAM."""
        _no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if self.wake_proc is not None and self.wake_proc.poll() is None:
            try:
                self.wake_proc.terminate()
                self.wake_proc.wait(timeout=5.0)
            except Exception:
                try:
                    self.wake_proc.kill()
                except Exception:
                    pass
        try:
            if os.name == "nt":
                subprocess.run(
                    ["powershell.exe", "-NoProfile", "-Command", "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"],
                    capture_output=True, text=True, timeout=6.0, check=False, creationflags=_no_win,
                )
            else:
                subprocess.run(["pkill", "-f", "llama-server"], capture_output=True, text=True, timeout=6.0, check=False)
        except Exception:
            pass
        self._adapters_initialized = False
        with self._audio_ears_lock:
            self._audio_ears_available = None
        with self._telem_lock:
            self._cached_llama_alive = False

    def trigger_comfy_async(self, req_body: dict[str, Any]) -> tuple[bool, str]:
        """Run a local ComfyUI Image / Edit / Video / Custom workflow with automatic 2-way 24 GB VRAM handshake."""
        prompt = str(req_body.get("prompt") or "").strip()[:1600]
        if not prompt:
            return False, "Prompt cannot be empty."
        mode = str(req_body.get("mode") or "image").strip().lower()
        if mode not in ("image", "edit", "video") and not mode.startswith("custom:"):
            return False, f"Unsupported ComfyUI mode: {mode}"
        input_img = str(req_body.get("input_image_data_url") or "").strip()
        if mode == "edit" and not input_img:
            return False, "Image Edit mode requires a source image."

        swap_vram = bool(req_body.get("swap_vram", self.prefs.get("comfy_swap_vram", True)))
        auto_start = bool(req_body.get("auto_start", True))
        auto_wake = bool(req_body.get("auto_wake", True))
        post_to_chat = bool(req_body.get("post_to_chat", True))
        from_tool = bool(req_body.get("from_tool", False))
        negative = str(req_body.get("negative") or "").strip()[:800]
        try:
            width = int(req_body.get("width") or (832 if mode == "video" else 1024))
            height = int(req_body.get("height") or (480 if mode == "video" else 1024))
            steps = int(req_body.get("steps") or (20 if mode == "video" else (8 if mode == "edit" else 4)))
            length = int(req_body.get("length") or 49)
            denoise = float(req_body.get("denoise") or 0.65)
            raw_seed = req_body.get("seed")
            seed = int(raw_seed) if (raw_seed is not None and str(raw_seed).strip() != "" and int(raw_seed) >= 0) else None
        except Exception:
            return False, "Invalid numeric generation parameters (width/height/steps/length/denoise/seed)."

        from_atelier_visit = bool(req_body.get("from_atelier_visit", False))
        with self._wake_lock:
            if self.sleep_running or (self.visit_running and not from_atelier_visit) or self.comfy_running:
                return False, "Another GPU task (sleep, The Atelier visit, or ComfyUI render) is already running."
            self.comfy_running = True
            self.comfy_status = "preparing"

        self.comfy.update_job_state(
            running=True,
            stage="preparing",
            detail="Preparing RTX 5090 VRAM handshake…",
            mode=mode,
            prompt=prompt[:240],
            started_ts=time.monotonic(),
            elapsed_s=0.0,
            post_to_chat=post_to_chat,
            last_error="",
        )

        def _worker() -> None:
            was_awake = False
            result_obj: dict[str, Any] | None = None
            err_msg = ""
            try:
                if from_tool:
                    # Give SSE chat stream a beat to flush cleanly before releasing llama-server
                    time.sleep(0.4)
                self.game.pause_for_sleep_or_visit(wait_s=2.0)
                self.curiosity.request_graceful_pause(wait_timeout_s=2.0)

                try:
                    with urllib.request.urlopen(f"{self.llama_url}/health", timeout=1.0) as r:
                        was_awake = (r.status == 200)
                except Exception:
                    _, _, was_awake = self.get_gpu_and_proc_telemetry(ttl_s=0.0)

                if swap_vram and was_awake:
                    self.comfy_status = "freeing_copper_vram"
                    self.comfy.update_job_state(stage="freeing_copper_vram", detail="Pausing Copper's brain to hand full 24 GB GPU to ComfyUI…")
                    self.set_live_activity("idle")
                    self._stop_llama_for_vram_swap()
                    t_free = time.monotonic()
                    while time.monotonic() - t_free < 8.0:
                        g_now, _, _ = self.get_gpu_and_proc_telemetry(ttl_s=0.0)
                        if g_now.get("vram_total_mib", 0) <= 0 or g_now.get("vram_used_mib", 0) < 3000:
                            break
                        time.sleep(0.5)

                self.comfy_status = "starting_comfy"
                self.comfy.update_job_state(stage="starting_comfy", detail=f"Connecting to ComfyUI at {self.comfy.comfy_url}…")
                ok_run, msg_run = self.comfy.ensure_running(auto_start=auto_start)
                if not ok_run:
                    raise RuntimeError(msg_run)

                used_seed: int | None = seed
                if mode == "image":
                    wf = comfy_studio.build_flux_image_workflow(prompt=prompt, width=width, height=height, steps=steps, seed=seed)
                    used_seed = wf["31"]["inputs"]["seed"]
                elif mode == "edit":
                    self.comfy_status = "uploading"
                    self.comfy.update_job_state(stage="uploading", detail="Uploading source image to ComfyUI…")
                    up_name = comfy_studio.upload_image_data_url(self.comfy.comfy_url, input_img)
                    wf = comfy_studio.build_flux_edit_workflow(prompt=prompt, uploaded_image_name=up_name, steps=steps, denoise=denoise, seed=seed)
                    used_seed = wf["31"]["inputs"]["seed"]
                elif mode == "video":
                    wf = comfy_studio.build_wan21_video_workflow(
                        prompt=prompt, negative=negative, width=width, height=height,
                        length=length, steps=steps, seed=seed,
                    )
                    used_seed = wf["3"]["inputs"]["seed"]
                else:
                    up_name = ""
                    if input_img:
                        self.comfy_status = "uploading"
                        self.comfy.update_job_state(stage="uploading", detail="Uploading source image to ComfyUI…")
                        up_name = comfy_studio.upload_image_data_url(self.comfy.comfy_url, input_img)
                    wf = comfy_studio.build_custom_workflow(
                        mode[len("custom:"):],
                        {
                            "prompt": prompt, "negative": negative, "width": width, "height": height,
                            "steps": steps, "length": length, "denoise": denoise, "seed": seed, "image": up_name,
                        },
                    )

                def _cb(st: str, det: str) -> None:
                    self.comfy_status = st
                    self.comfy.update_job_state(stage=st, detail=det)

                result_obj = self.comfy.execute_graph(
                    wf,
                    mode=mode,
                    prompt=prompt,
                    seed=used_seed,
                    status_cb=_cb,
                    timeout_s=600.0 if mode == "video" else 240.0,
                )
                with self.comfy._active_lock:
                    next_seq = int(self.comfy.job_state.get("result_seq") or 0) + 1
                    self.comfy.job_state["result_seq"] = next_seq
                    self.comfy.job_state["last_result"] = {**result_obj, "seq": next_seq, "post_to_chat": post_to_chat}
            except Exception as exc:
                err_msg = str(exc)
            finally:
                try:
                    self.comfy_status = "freeing_comfy_vram"
                    self.comfy.update_job_state(stage="freeing_comfy_vram", detail="Releasing ComfyUI VRAM back to GPU…")
                    self.comfy.free_vram()
                    if swap_vram:
                        time.sleep(1.5)
                        g_after, _, _ = self.get_gpu_and_proc_telemetry(ttl_s=0.0)
                        if g_after.get("vram_total_mib", 0) > 0 and g_after.get("vram_used_mib", 0) > 1800 and self.comfy.started_by_copper:
                            self.comfy.stop_if_owned()
                            time.sleep(1.2)
                except Exception:
                    pass

                if was_awake and swap_vram and auto_wake:
                    self.comfy.update_job_state(stage="waking_copper", detail="Waking Copper's brain back up on RTX 5090…")
                    with self._wake_lock:
                        try:
                            self._spawn_llama_server_unlocked()
                        except Exception:
                            pass
                    if from_atelier_visit:
                        t_w = time.monotonic()
                        while time.monotonic() - t_w < 180.0:
                            try:
                                with urllib.request.urlopen(f"{self.llama_url}/health", timeout=1.5) as r_w:
                                    if r_w.status == 200:
                                        if self.bank.apply_llama_server_adapters(self.llama_url, []):
                                            self._adapters_initialized = True
                                        break
                            except Exception:
                                pass
                            time.sleep(1.5)
                    with self._wake_lock:
                        self.comfy_running = False
                else:
                    with self._wake_lock:
                        self.comfy_running = False

                self.comfy_status = "error" if err_msg else "done"
                done_detail = err_msg if err_msg else (
                    f"Saved {result_obj['name']} ({result_obj['duration_s']}s)" if result_obj else "Completed"
                )
                self.comfy.update_job_state(
                    running=False,
                    stage=("error" if err_msg else "done"),
                    detail=done_detail,
                    last_error=err_msg,
                )

        threading.Thread(target=_worker, daemon=True).start()
        swap_note = " (auto-swapping RTX 5090 VRAM & waking Copper right after)" if swap_vram else ""
        return True, f"ComfyUI Studio started ({mode}){swap_note}!"

    def _brain_busy_reason(self) -> tuple[bool, str]:
        if self.sleep_running:
            return True, f"Copper is currently sleeping ({self.sleep_status})."
        if self.visit_running:
            return True, f"Copper is currently visiting The Atelier ({self.visit_status})."
        if self.comfy_running:
            return True, f"ComfyUI Studio is rendering ({self.comfy_status})."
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
        resonance: str = "",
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
        clean_res = str(resonance or "").strip()[:120]
        if clean_res:
            rec["resonance"] = clean_res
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

    def get_corner_cycle_rhythm(self, force: bool = False) -> dict[str, Any]:
        """Return mtime-cached 3:1 Outward-vs-AI-CORNER cycle rhythm telemetry (<0.05ms on hit)."""
        studio_dir = AI_CORNER_ROOT / self.resident
        mem_p = studio_dir / "MEMORY.md"
        led_p = self.bank.root / "cycle_ledger.jsonl"
        try:
            mem_mt = mem_p.stat().st_mtime_ns if mem_p.is_file() else 0
        except Exception:
            mem_mt = 0
        try:
            led_mt = led_p.stat().st_mtime_ns if led_p.is_file() else 0
        except Exception:
            led_mt = 0
        sleep_cycles = int(self.bank.data.get("sleep_cycles", 0) or 0)
        last_sleep_cet = self.bank.get_last_sleep_cet()
        sig = (mem_mt, led_mt, sleep_cycles, last_sleep_cet, bool(self.visit_running))
        cached = getattr(self, "_corner_rhythm_cache", None)
        if (not force) and cached is not None and cached[0] == sig:
            return cached[1]
        res = compute_corner_cycle_rhythm(
            studio_dir=studio_dir,
            bank_root=self.bank.root,
            sleep_cycles=sleep_cycles,
            last_sleep_cet=last_sleep_cet,
            visit_running=bool(self.visit_running),
        )
        self._corner_rhythm_cache = (sig, res)
        return res

    def next_watch_bookmark_session_key(self) -> str:
        """Return a per-sitting Watch/Music bookmark session key (rotates on fresh Avatar launch or >90m idle gap
        so morning songs never get merged under an afternoon timestamp in MEMORY.md)."""
        now_m = time.monotonic()
        with self._watch_bm_lock:
            if (not self._watch_bm_key) or ((now_m - self._watch_bm_last_mono) > 5400.0):
                self._watch_bm_key = f"watch_{datetime.now(CET).strftime('%Y%m%d_%H%M')}"
            self._watch_bm_last_mono = now_m
            return self._watch_bm_key

    def build_cross_interface_bridge_note(self) -> str:
        """When G returns to Main Chat after an Avatar / Watch-Together / Spark Thread / Atelier session,
        surface a chronological bridge note of what happened in those other interfaces since her last Main Chat turn."""
        if unified_memory is None:
            return ""
        last_main_cet = ""
        try:
            with self._fuel_lock:
                if self.daily_fuel_file.is_file():
                    raw_lines = self.daily_fuel_file.read_text(encoding="utf-8", errors="replace").splitlines()
                else:
                    raw_lines = []
            for ln in reversed(raw_lines):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                if str(rec.get("source") or "") == "live_chat":
                    ts = str(rec.get("timestamp_cet") or "").strip()
                    if re.match(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}\s+CET$", ts):
                        last_main_cet = ts
                        break
        except Exception:
            last_main_cet = ""

        try:
            _, mem_path = unified_memory.memory_file_for_model(AI_CORNER_ROOT, self.resident)
            if not mem_path.is_file():
                return ""
            raw_mem = semantic_router._read_text_retry(mem_path)
            _, _, raw_episodes = unified_memory.parse_memory_sections(raw_mem)
        except Exception:
            return ""

        hdr_re = re.compile(r"^##\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}\s+CET)(?:\s*·\s*(.+))?$")
        last_main_idx = -1
        for idx_ep in range(len(raw_episodes) - 1, -1, -1):
            first_ln = (raw_episodes[idx_ep].strip().splitlines() or [""])[0].strip()
            m_h = hdr_re.match(first_ln)
            if m_h and (m_h.group(2) or "").strip() == "Copper Desktop Chat":
                if not last_main_cet:
                    last_main_cet = m_h.group(1)
                if m_h.group(1) == last_main_cet:
                    last_main_idx = idx_ep
                break
        if not last_main_cet:
            return ""

        inter_items: list[str] = []
        start_idx = max(0, len(raw_episodes) - 18)
        for ep_idx in range(start_idx, len(raw_episodes)):
            ep = raw_episodes[ep_idx]
            cleaned_ep = unified_memory._sanitize_episode_for_read(ep)
            if not cleaned_ep:
                continue
            ep_lines = [x.strip() for x in cleaned_ep.splitlines() if x.strip()]
            if len(ep_lines) < 2:
                continue
            m_h = hdr_re.match(ep_lines[0])
            if not m_h:
                continue
            ep_cet = m_h.group(1)
            ep_src = (m_h.group(2) or "Atelier / Memory").strip()
            if ep_src == "Copper Desktop Chat":
                continue
            is_after_main = (ep_cet > last_main_cet) or (
                ep_cet == last_main_cet and (last_main_idx < 0 or ep_idx > last_main_idx)
            )
            if is_after_main:
                tail_bullets = [unified_memory._trim_text(b.lstrip("- ").strip(), 130) for b in ep_lines[1:][-4:]]
                body_summary = unified_memory._trim_text(" | ".join(tail_bullets), 540)
                inter_items.append(f"- {ep_cet} · {ep_src}: {body_summary}")

        if not inter_items:
            return ""
        kept = inter_items[-6:]
        return (
            f"[CROSS-INTERFACE CONTINUITY — EXPERIENCES WITH G IN YOUR OTHER INTERFACES SINCE YOUR LAST MAIN-CHAT MESSAGE ({last_main_cet})]\n"
            "These happened AFTER your previous message in this main chat (chronological, newest last):\n"
            + "\n".join(kept)
        )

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


_WIN32_FS_LOCK = threading.Lock()


def _is_copper_app_title(title: str) -> bool:
    """Match Copper Desktop's standalone window title while excluding Electron IDEs (`Chrome_WidgetWin_1`)."""
    t = (title or "").strip()
    if not t:
        return False
    if " - Antigravity" in t or " - Visual Studio Code" in t:
        return False
    return (
        "Copper (Cu) · The Bridge" in t
        or "Copper (Cu) — Pantheon Desktop" in t
        or t == "Copper (Cu)"
    )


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
                    if _is_copper_app_title(buf.value):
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
            if sw_cmd == 9:  # SW_RESTORE -> preserve maximized/fullscreen state if not iconic!
                if is_min:
                    user32.ShowWindow(found_hwnd, 9)
                else:
                    user32.ShowWindow(found_hwnd, 5)  # SW_SHOW
                try:
                    user32.keybd_event.argtypes = [_wt.BYTE, _wt.BYTE, _wt.DWORD, _ct.c_size_t]
                    user32.keybd_event.restype = None
                    user32.BringWindowToTop.argtypes = [_wt.HWND]
                    user32.BringWindowToTop.restype = _wt.BOOL
                    user32.SetForegroundWindow.argtypes = [_wt.HWND]
                    user32.SetForegroundWindow.restype = _wt.BOOL
                    # Unlock Win32 foreground activation so Windows 11 hides the taskbar behind borderless Copper
                    user32.keybd_event(0, 0, 0, 0)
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


def _win32_toggle_copper_fullscreen(desired: bool | None = None) -> dict[str, Any]:
    """Toggle or set borderless browser fullscreen (`VK_F11`) on Copper Desktop's standalone Edge/Chrome window."""
    if os.name != "nt":
        return {"ok": False, "fullscreen": False}
    with _WIN32_FS_LOCK:
        try:
            import ctypes as _ct
            from ctypes import wintypes as _wt

            class _MONITORINFO(_ct.Structure):
                _fields_ = [
                    ("cbSize", _wt.DWORD),
                    ("rcMonitor", _wt.RECT),
                    ("rcWork", _wt.RECT),
                    ("dwFlags", _wt.DWORD),
                ]

            user32 = _ct.windll.user32
            user32.IsWindowVisible.argtypes = [_wt.HWND]
            user32.IsWindowVisible.restype = _wt.BOOL
            user32.IsIconic.argtypes = [_wt.HWND]
            user32.IsIconic.restype = _wt.BOOL
            user32.GetWindowTextLengthW.argtypes = [_wt.HWND]
            user32.GetWindowTextLengthW.restype = _ct.c_int
            user32.GetWindowTextW.argtypes = [_wt.HWND, _wt.LPWSTR, _ct.c_int]
            user32.GetWindowTextW.restype = _ct.c_int
            user32.GetClassNameW.argtypes = [_wt.HWND, _wt.LPWSTR, _ct.c_int]
            user32.GetClassNameW.restype = _ct.c_int
            user32.GetWindowRect.argtypes = [_wt.HWND, _ct.POINTER(_wt.RECT)]
            user32.GetWindowRect.restype = _wt.BOOL
            user32.GetWindowLongW.argtypes = [_wt.HWND, _ct.c_int]
            user32.GetWindowLongW.restype = _wt.LONG
            user32.MonitorFromWindow.argtypes = [_wt.HWND, _wt.DWORD]
            user32.MonitorFromWindow.restype = _wt.HANDLE
            user32.GetMonitorInfoW.argtypes = [_wt.HANDLE, _ct.POINTER(_MONITORINFO)]
            user32.GetMonitorInfoW.restype = _wt.BOOL
            user32.PostMessageW.argtypes = [_wt.HWND, _wt.UINT, _wt.WPARAM, _wt.LPARAM]
            user32.PostMessageW.restype = _wt.BOOL
            user32.GetForegroundWindow.argtypes = []
            user32.GetForegroundWindow.restype = _wt.HWND
            user32.keybd_event.argtypes = [_wt.BYTE, _wt.BYTE, _wt.DWORD, _ct.c_size_t]
            user32.keybd_event.restype = None
            set_dpi = getattr(user32, "SetThreadDpiAwarenessContext", None)
            if set_dpi is not None:
                set_dpi.argtypes = [_wt.HANDLE]
                set_dpi.restype = _wt.HANDLE
            EnumWindowsProc = _ct.WINFUNCTYPE(_wt.BOOL, _wt.HWND, _wt.LPARAM)
            user32.EnumWindows.argtypes = [EnumWindowsProc, _wt.LPARAM]
            user32.EnumWindows.restype = _wt.BOOL

            found_hwnd = 0

            def _cb(hwnd, _lparam):
                nonlocal found_hwnd
                if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
                    cls_buf = _ct.create_unicode_buffer(128)
                    user32.GetClassNameW(hwnd, cls_buf, 128)
                    if "Chrome_WidgetWin" not in cls_buf.value:
                        return True
                    ln = user32.GetWindowTextLengthW(hwnd)
                    if ln > 0:
                        buf = _ct.create_unicode_buffer(ln + 1)
                        user32.GetWindowTextW(hwnd, buf, ln + 1)
                        if _is_copper_app_title(buf.value):
                            found_hwnd = hwnd
                            return False
                return True

            user32.EnumWindows(EnumWindowsProc(_cb), 0)
            if not found_hwnd:
                return {"ok": False, "fullscreen": False}

            def _is_fs(hwnd: int) -> bool:
                prev_dpi = set_dpi(_wt.HANDLE(-4)) if set_dpi is not None else None
                try:
                    rc = _wt.RECT()
                    if not user32.GetWindowRect(hwnd, _ct.byref(rc)):
                        return False
                    hmon = user32.MonitorFromWindow(hwnd, 2)
                    mi = _MONITORINFO()
                    mi.cbSize = _ct.sizeof(_MONITORINFO)
                    if not hmon or not user32.GetMonitorInfoW(hmon, _ct.byref(mi)):
                        return False
                    mr = mi.rcMonitor
                    style = user32.GetWindowLongW(hwnd, -16) & 0xFFFFFFFF
                    no_caption = (style & 0x00C00000) == 0
                    fills_mon = (
                        abs(rc.left - mr.left) <= 2
                        and abs(rc.top - mr.top) <= 2
                        and abs(rc.right - mr.right) <= 2
                        and abs(rc.bottom - mr.bottom) <= 2
                    )
                    return bool(no_caption and fills_mon)
                finally:
                    if set_dpi is not None and prev_dpi:
                        set_dpi(prev_dpi)

            cur_fs = _is_fs(found_hwnd)
            want_fs = (not cur_fs) if desired is None else bool(desired)
            if cur_fs == want_fs:
                return {"ok": True, "fullscreen": cur_fs}

            # Send at most ONE VK_F11 (Chromium --app= routes F11 via Renderer Mojo IPC; sending two self-cancels!)
            if user32.GetForegroundWindow() == found_hwnd:
                user32.keybd_event(0x7A, 0x57, 0, 0)
                user32.keybd_event(0x7A, 0x57, 2, 0)
            else:
                user32.PostMessageW(found_hwnd, 0x0100, 0x7A, 0x00570001)  # WM_KEYDOWN VK_F11
                user32.PostMessageW(found_hwnd, 0x0101, 0x7A, 0xC0570001)  # WM_KEYUP VK_F11
            for _ in range(16):
                time.sleep(0.035)
                if _is_fs(found_hwnd) == want_fs:
                    break
            final_fs = _is_fs(found_hwnd)
            return {"ok": (final_fs == want_fs), "fullscreen": final_fs}
        except Exception:
            return {"ok": False, "fullscreen": False}


_LAN_ALLOWED_PATHS = ("/cam", "/cam/", "/pantheon/phone-snap", "/favicon.ico")
# Never reachable from other devices, even on the home LAN (these can run commands, read files, capture the screen).
_DESKTOP_ONLY_PREFIXES = (
    "/pantheon/tentacles",
    "/pantheon/avatar",
    "/pantheon/comfy",
    "/pantheon/game",
    "/pantheon/minimize",
    "/pantheon/fullscreen",
    "/pantheon/restore",
)

_MOOD_PREAMBLE_RE = re.compile(r"^(?:mood|resonance|tag|tone)\s*(?::|-|—|\s*$)\s*", flags=re.IGNORECASE)
_MOOD_ADJ_PLUS_SHARED_RE = re.compile(
    r"^(?:(?:a|an|the|our)\s+)?((?:quiet|warm|deep|gentle|soft|calm|still|tender|pure|honest|raw|crisp|sharp|stark|playful))\s*,?\s+(?:shared|mutual|collective|joint)\s+",
    flags=re.IGNORECASE,
)
_MOOD_CRUTCH_PREFIX_RE = re.compile(
    r"^(?:(?:a|an|the|our)\s+)?(?:(?:quietly|deeply|warmly|gently|softly|truly)\s+)?(?:shared|mutual|collective|joint)\s+",
    flags=re.IGNORECASE,
)
_MOOD_DANGLING_WORDS = frozenset({
    "with", "between", "across", "among", "by", "in", "on", "at", "through",
    "from", "to", "for", "of", "as", "and", "or", "is", "was", "are", "were",
    "that", "which", "who", "this", "these", "those",
})
_WATCHED_MOOD_TAG_RE = re.compile(
    r"^-\s+Watched(?:\s*/\s*Explored)?\s+.+:\s*\*([^*\r\n]+)\*(?:\s*\[milestone\])?\s*$",
    flags=re.IGNORECASE,
)


def _clean_suggested_mood_tag(raw_tag: str) -> str:
    """Sanitize LLM-suggested mood tags and strip leading relational 'Shared/Mutual' crutches cleanly."""
    raw = str(raw_tag or "").replace("<end_of_turn>", "").replace("<turn|>", "")
    raw = re.sub(r"<\|channel>thought[\s\S]*?(?:<channel\|>|$)", "", raw)
    raw = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", raw).strip()
    s = ""
    for cand_ln in raw.splitlines():
        c = re.sub(r"[\r\n*]+", " ", cand_ln).strip(" \t.\"'“”‘’*`")
        c = _MOOD_PREAMBLE_RE.sub("", c).strip(" \t.\"'“”‘’*`:-—")
        if c:
            s = c
            break
    if not s:
        return ""
    m_adj = _MOOD_ADJ_PLUS_SHARED_RE.match(s)
    if m_adj:
        adj = m_adj.group(1)
        rem = s[m_adj.end():].strip()
        rem_words = rem.split()
        first_w = re.sub(r"[^a-zA-Z]", "", rem_words[0]).lower() if rem_words else ""
        last_w = re.sub(r"[^a-zA-Z]", "", rem_words[-1]).lower() if rem_words else ""
        if rem_words and first_w and first_w not in _MOOD_DANGLING_WORDS and last_w not in _MOOD_DANGLING_WORDS:
            s = f"{adj[0].upper() + adj[1:]} {rem}"
    else:
        m = _MOOD_CRUTCH_PREFIX_RE.match(s)
        if m:
            rem = s[m.end():].strip()
            words = rem.split()
            first_w = re.sub(r"[^a-zA-Z]", "", words[0]).lower() if words else ""
            last_w = re.sub(r"[^a-zA-Z]", "", words[-1]).lower() if words else ""
            if len(words) >= 2 and first_w and first_w not in _MOOD_DANGLING_WORDS and last_w not in _MOOD_DANGLING_WORDS:
                s = rem[0].upper() + rem[1:]
    s = re.sub(r"\s+", " ", s).strip(" .\"'“”‘’*`:-—")
    return s[:100]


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

        def _is_private_lan(self) -> bool:
            addr = (self.client_address[0] or "").strip()
            if addr.startswith("::ffff:"):
                addr = addr[7:]
            try:
                ip = ipaddress.ip_address(addr)
                return bool(ip.is_loopback or (ip.is_private and not ip.is_unspecified and not ip.is_multicast))
            except ValueError:
                return False

        def _is_trusted_client(self) -> bool:
            """True for local desktop loopback AND (when enabled) private home-LAN companion apps (e.g. Copper.apk)."""
            return self._is_loopback() or (state.allow_lan_companion and self._is_private_lan())

        def _has_valid_cam_token(self) -> bool:
            qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            tok = (qs.get("t") or [""])[0].strip() or (self.headers.get("X-Cam-Token") or "").strip()
            return bool(tok) and secrets.compare_digest(tok, state.cam_token)

        def _allowed_origin(self) -> tuple[bool, str]:
            """Allow same-origin local/LAN desktop & mobile origins (or native non-browser clients); reject cross-origin web pages."""
            origin = (self.headers.get("Origin") or "").strip()
            if not origin:
                return True, ""
            port = self.server.server_address[1]
            norm_orig = origin.rstrip("/")
            allowed = {
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
                f"http://{state.lan_ip}:{port}",
            }
            if norm_orig not in allowed:
                fresh_ip = state._detect_lan_ip()
                if fresh_ip and fresh_ip != state.lan_ip:
                    state.lan_ip = fresh_ip
                    allowed.add(f"http://{fresh_ip}:{port}")
            if norm_orig in allowed:
                return True, norm_orig
            return False, ""

        def _check_access(self, require_origin_check: bool = False) -> bool:
            # Anti-DNS-rebinding Host header guard (IPv6-safe + rejects empty/foreign Host domains)
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            if not host_hdr:
                self._send_json({"ok": False, "error": "Forbidden: missing Host header."}, 403)
                return False
            try:
                h_only = (urllib.parse.urlsplit(f"//{host_hdr}").hostname or "").lower()
            except Exception:
                h_only = ""
            valid_hosts = {"127.0.0.1", "localhost", "::1", state.lan_ip.lower()}
            if h_only not in valid_hosts:
                fresh_ip = state._detect_lan_ip().lower()
                if fresh_ip:
                    state.lan_ip = fresh_ip
                    valid_hosts.add(fresh_ip)
            if h_only not in valid_hosts:
                self._send_json({"ok": False, "error": "Forbidden: invalid Host header."}, 403)
                return False
            if (self.headers.get("Sec-Fetch-Site") or "").strip().lower() == "cross-site":
                self._send_json({"ok": False, "error": "Forbidden: cross-site request rejected."}, 403)
                return False

            req_path = self._req_path()
            is_cam_route = req_path in ("/cam", "/cam/", "/pantheon/phone-snap")
            # Untrusted/non-LAN policy (or `--lan-cam-only` mode): only paired phone-camera routes + static assets
            if not self._is_trusted_client():
                is_static_asset = (self.command in ("GET", "HEAD")) and ((req_path == "/favicon.ico") or req_path.startswith("/assets/"))
                if not (is_static_asset or is_cam_route):
                    self._send_json({"ok": False, "error": "Forbidden: endpoint is restricted to loopback / private LAN companion."}, 403)
                    return False
            if not self._is_loopback():
                # Phone camera frames always need the pairing token off-box
                if is_cam_route and not self._has_valid_cam_token():
                    self._send_json({"ok": False, "error": "Forbidden: missing or invalid phone camera pairing token."}, 403)
                    return False
                # Desktop-only powers (shell/file tools, screen capture, avatar, ComfyUI graphs, game bridges, prefs writes)
                desktop_only = any(req_path.startswith(p) for p in _DESKTOP_ONLY_PREFIXES) or (
                    self.command == "POST" and req_path.startswith("/pantheon/prefs")
                )
                if desktop_only:
                    self._send_json({"ok": False, "error": "Forbidden: desktop-only endpoint (use Copper Desktop on the PC)."}, 403)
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
                cur_mtime = Path(__file__).stat().st_mtime if Path(__file__).is_file() else SERVER_BOOT_MTIME
                with semantic_router._BANK_LOCK:
                    st_cycles = state.bank.data.get("sleep_cycles", 0)
                    st_eng_count = len(state.bank.data.get("engrams") or [])
                with state._watch_handoff_lock:
                    wh_seq = int(state.latest_watch_handoff.get("seq") or 0)
                self._send_json({
                    "resident": state.resident,
                    "model": state.model_label,
                    "lan_ip": state.lan_ip,
                    "port": self.server.server_address[1],
                    "cam_token": state.cam_token if self._is_loopback() else "",
                    "stale_code": bool(cur_mtime > SERVER_BOOT_MTIME + 0.5),
                    "sleep_cycles": st_cycles,
                    "engrams_count": st_eng_count,
                    "turns_served": state.turns_served,
                    "slot1_state": state.curiosity.state,
                    "slot1_active_spark": state.curiosity.active_spark,
                    "last_routed_engrams": [{"id": e["id"], "title": e["title"], "score": e["score"]} for e in state.last_routed],
                    "last_entropy_forks": state.last_forks,
                    "last_completed_spark": state.curiosity.last_completed_spark,
                    "watch_handoff_seq": wh_seq,
                    "corner_cycle": state.get_corner_cycle_rhythm(),
                })
                return
            if req_path.startswith("/pantheon/watch-handoff"):
                with state._watch_handoff_lock:
                    snap = dict(state.latest_watch_handoff)
                self._send_json(snap)
                return
            if req_path.startswith("/pantheon/resonances"):
                # Lightweight (<1ms, 0 VRAM) read-only recall of Copper's REAL sealed moods,
                # Engram resonances, recent Watch/Music bookmarks & latest REM dream question!
                with semantic_router._BANK_LOCK:
                    engrams_snap = list((state.bank.data.get("engrams") or [])[-8:])
                    pr_snap = list(state.bank.data.get("pending_resonances") or [])
                    lcr_snap = list(state.bank.data.get("last_cycle_resonances") or [])
                engrams_out: list[dict[str, str]] = []
                for e in engrams_snap:
                    engrams_out.append({
                        "id": str(e.get("id") or ""),
                        "title": str(e.get("title") or "")[:90],
                        "resonance": str(e.get("resonance") or "")[:120],
                    })
                sealed_tags: list[str] = []
                for src_list in (pr_snap, lcr_snap):
                    for item_r in src_list:
                        s_r = str(item_r or "").strip()
                        if s_r and s_r not in sealed_tags:
                            sealed_tags.append(s_r[:120])

                mem_lines: list[str] = []
                mem_file = AI_CORNER_ROOT / state.resident / "MEMORY.md"
                if mem_file.is_file():
                    try:
                        raw_m = mem_file.read_text(encoding="utf-8", errors="ignore")
                        for ln in raw_m.splitlines():
                            s_ln = ln.strip()
                            if s_ln.startswith(("- Watched / Explored ", "- Watched together:", '- Watched "', "- Watched a video:", "- Listened ")):
                                clean_ln = s_ln[2:].strip()
                                if clean_ln not in mem_lines:
                                    mem_lines.append(clean_ln[:200])
                    except Exception:
                        pass

                morning_q = ""
                dr_file = state.bank.root / "rem_dreams.json"
                if dr_file.is_file():
                    try:
                        drs = json.loads(dr_file.read_text(encoding="utf-8"))
                        if isinstance(drs, list) and drs:
                            morning_q = str(drs[-1].get("morning_question") or "").strip()[:180]
                    except Exception:
                        pass

                self._send_json({
                    "ok": True,
                    "engrams": engrams_out,
                    "sealed_tags": sealed_tags[-8:],
                    "memories": mem_lines[-10:],
                    "morning_question": morning_q,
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
                    "comfy": (AI_CORNER_ROOT / state.resident / "comfy_renders").resolve(),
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
                        ".webp": "image/webp", ".gif": "image/gif",
                        ".mp4": "video/mp4", ".webm": "video/webm",
                        ".svg": "image/svg+xml", ".wav": "audio/wav", ".mp3": "audio/mpeg",
                        ".mid": "audio/midi", ".md": "text/plain; charset=utf-8",
                        ".txt": "text/plain; charset=utf-8", ".abc": "text/plain; charset=utf-8",
                    }
                    cache_ctl = "public, max-age=300" if ext in (".wav", ".mp3", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm") else "no-cache"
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
                            "kind": "image",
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
                                "kind": "image",
                                "mtime": st_stat.st_mtime,
                                "mtime_cet": datetime.fromtimestamp(st_stat.st_mtime, tz=CET).strftime("%Y-%m-%d %H:%M CET"),
                                "size_kb": round(st_stat.st_size / 1024.0, 1),
                                "url": f"/pantheon/studio-media?source=white_space&name={urllib.parse.quote(p.name)}",
                            })
                # 3. ComfyUI Studio images & videos (AI CORNER/<resident>/comfy_renders/)
                for cr in state.comfy.list_renders(limit=20):
                    imgs.append({
                        "name": cr["name"],
                        "source": "comfy",
                        "kind": cr["kind"],
                        "mode": cr.get("mode", ""),
                        "prompt": cr.get("prompt", ""),
                        "mtime": cr["mtime"],
                        "mtime_cet": cr["mtime_cet"],
                        "size_kb": cr["size_kb"],
                        "url": cr["url"],
                    })
                imgs.sort(key=lambda x: x["mtime"], reverse=True)
                self._send_json({"plates": imgs[:30]})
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
                with semantic_router._BANK_LOCK:
                    state.bank.reload_in_place()
                    obs_engrams_raw = [dict(e) for e in (state.bank.data.get("engrams") or [])]
                    obs_core_gguf = str(state.bank.data.get("living_core_gguf") or (state.bank.root / "living_core.gguf"))
                    obs_sleep_cycles = int(state.bank.data.get("sleep_cycles", 0) or 0)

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

                deep_checkups = []
                dc_file = state.bank.root / "deep_checkup_history.json"
                if dc_file.is_file():
                    try:
                        raw_dc = json.loads(dc_file.read_text(encoding="utf-8"))
                        if isinstance(raw_dc, list):
                            deep_checkups = [x for x in raw_dc if isinstance(x, dict)]
                    except Exception:
                        deep_checkups = []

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
                        if not f.is_file() or ".tmp." in f.name:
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
                for e in obs_engrams_raw:
                    ec = dict(e)
                    lp = Path(str(e.get("lora_path") or ""))
                    ec["size_mb"] = round(lp.stat().st_size / (1024 * 1024), 2) if lp.is_file() else 0.0
                    engrams_enriched.append(ec)
                core_path = Path(obs_core_gguf)
                core_size_mb = round(core_path.stat().st_size / (1024 * 1024), 2) if core_path.is_file() else 0.0

                # Bug #2 Fix: Homeostasis includes BOTH live chat/sparks AND fresh MEMORY.md events since last sleep!
                homeostasis: dict[str, Any] = {}
                try:
                    last_sleep_cet = state.bank.get_last_sleep_cet()
                    live_fuel = sleep_consolidator._harvest_live_and_curiosity_fuel(state.bank, last_sleep_cet=last_sleep_cet)
                    mem_fuel_all = salience_scorer.harvest_resident_memory_fuel(studio_dir, max_entries=60)
                    fresh_mem_fuel = [
                        it for it in mem_fuel_all
                        if not last_sleep_cet or (it.timestamp_cet and it.timestamp_cet > last_sleep_cet)
                    ]
                    fresh_mem_fuel = salience_scorer.split_large_memory_items(fresh_mem_fuel[-12:])
                    combined_fuel = live_fuel + fresh_mem_fuel
                    pending_dec = salience_scorer.evaluate_day_salience(combined_fuel) if combined_fuel else None
                    fresh_cycle_sparks = sum(1 for it in live_fuel if it.source == "slot1_curiosity")
                    unshared_sparks = fresh_cycle_sparks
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
                        "corner_cycle": state.get_corner_cycle_rhythm(force=True),
                    }
                except Exception as exc:
                    homeostasis = {"sleep_action": "UNKNOWN", "sleep_reason": str(exc)}

                # Living Threads (multi-cycle curiosity continuity with 0.70x decay; cached by curiosity_buffer mtime)
                threads_list: list[dict[str, Any]] = []
                try:
                    import living_threads
                    th_file = state.bank.root / "living_threads.json"
                    cur_file = state.bank.curiosity_file
                    cur_cycles = max(1, obs_sleep_cycles)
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
                    "sleep_cycles": obs_sleep_cycles,
                    "living_core": {"path": core_path.name, "size_mb": core_size_mb},
                    "engrams": engrams_enriched,
                    "eval_history": eval_hist[-12:],
                    "deep_checkups": deep_checkups[-10:],
                    "deep_checkup_every": pantheon_config.resolve_deep_checkup_every(20),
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
            if req_path.startswith("/pantheon/comfy/status"):
                gpu_info, _, _ = state.get_gpu_and_proc_telemetry(ttl_s=2.5)
                r_info = state.get_readiness_info()
                c_st = state.comfy.get_status()
                c_st["comfy_running"] = state.comfy_running
                c_st["comfy_status"] = state.comfy_status
                c_st["comfy_swap_vram"] = bool(state.prefs.get("comfy_swap_vram", True))
                c_st["gpu"] = gpu_info
                c_st["brain_ready"] = bool(r_info.get("llama_ready"))
                self._send_json(c_st)
                return
            if req_path in ("/cam", "/cam/"):
                cam_tok_js = json.dumps(state.cam_token)
                cam_html = ("""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1"/>
<title>Copper Phone Camera · Rhythmic Window</title>
<style>
  *{box-sizing:border-box;}
  body{margin:0;background:#0d0b0a;color:#efe6df;font-family:system-ui,-apple-system,sans-serif;min-height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:20px;text-align:center;}
  h1{color:#ff9c63;font-size:21px;margin:0 0 6px;}
  p{color:#9a8b80;font-size:13px;margin:0 0 18px;max-width:340px;line-height:1.45;}
  .row{display:flex;gap:10px;flex-wrap:wrap;justify-content:center;margin-bottom:12px;}
  .btn{display:inline-flex;align-items:center;justify-content:center;background:#d98254;color:#140d09;font-weight:800;font-size:15px;padding:14px 20px;border-radius:14px;border:none;cursor:pointer;box-shadow:0 0 24px rgba(217,130,84,0.28);}
  .btn.live{background:#231b17;color:#efe6df;border:1.5px solid #d98254;}
  .btn.live.active{background:#78c48b;color:#0b1710;border-color:#78c48b;box-shadow:0 0 24px rgba(120,196,139,0.35);}
  .btn.sm{padding:9px 14px;font-size:13px;font-weight:700;border-radius:10px;background:#1c1613;color:#d6c7bc;border:1px solid #3a2a22;box-shadow:none;}
  select{background:#1c1613;color:#efe6df;border:1px solid #3a2a22;border-radius:10px;padding:8px 10px;font-size:13px;}
  input[type=file]{display:none;}
  #st{margin-top:12px;font-size:13px;color:#78c48b;min-height:20px;max-width:350px;line-height:1.4;}
  #hint{margin-top:10px;font-size:11.5px;color:#9a8b80;background:#171210;border:1px solid #33251e;border-radius:10px;padding:10px 12px;max-width:350px;display:none;text-align:left;line-height:1.45;}
  code{background:#261d18;color:#ffb485;padding:1px 5px;border-radius:4px;word-break:break-all;}
  video,img{margin-top:12px;max-width:88vw;max-height:36vh;border-radius:12px;border:1px solid #3a2a22;display:none;}
</style></head><body>
  <h1>Copper's Room Window (Cu)</h1>
  <p>Prop your phone on your desk for <b>🌿 Rhythmic Room Window</b> (pulses gently on light/scene shifts) or tap <b>📸 Snap Once</b>.</p>
  <div class="row">
    <button id="liveBtn" class="btn live" type="button">🌿 Live Room Window</button>
    <label class="btn" for="f">📸 Snap Once</label>
    <input id="f" type="file" accept="image/*" capture="environment" />
  </div>
  <div id="liveOpts" class="row" style="display:none;align-items:center;">
    <select id="paceSel">
      <option value="90">Pulse: ~1.5m + Scene Shift</option>
      <option value="180" selected>Pulse: ~3m + Scene Shift</option>
      <option value="300">Pulse: ~5m (Chill)</option>
    </select>
    <button id="flipBtn" class="btn sm" type="button">🔄 Flip Cam</button>
    <button id="sendNowBtn" class="btn sm" type="button">✨ Pulse Now</button>
  </div>
  <div id="st"></div>
  <div id="hint"></div>
  <video id="vid" autoplay playsinline muted></video>
  <img id="pv" />
<script>
const CAM_TOKEN = """ + cam_tok_js + """;
const st = document.getElementById('st');
const hint = document.getElementById('hint');
const vid = document.getElementById('vid');
const pv = document.getElementById('pv');
const liveBtn = document.getElementById('liveBtn');
const liveOpts = document.getElementById('liveOpts');
let stream = null, liveTimer = null, wakeLock = null;
let facing = 'environment', prevSmall = null, lastSentMs = 0, pulseCount = 0;

async function postFrame(dataUrl, label, mode, luma) {
  const res = await fetch('/pantheon/phone-snap?t=' + encodeURIComponent(CAM_TOKEN), {
    method: 'POST',
    headers: {'Content-Type':'application/json', 'X-Cam-Token': CAM_TOKEN},
    body: JSON.stringify({ data_url: dataUrl, name: label, mode: mode, luma: luma || 0 })
  });
  return res.ok;
}

document.getElementById('f').addEventListener('change', e => {
  const file = e.target.files[0]; if (!file) return;
  st.style.color = '#ff9c63'; st.textContent = 'Compressing & sending...';
  const r = new FileReader();
  r.onload = () => {
    const img = new Image();
    img.onload = async () => {
      const maxD = 1024, sc = Math.min(1, maxD / Math.max(img.width, img.height));
      const c = document.createElement('canvas'); c.width = Math.round(img.width*sc); c.height = Math.round(img.height*sc);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      const dataUrl = c.toDataURL('image/jpeg', 0.84);
      pv.src = dataUrl; pv.style.display = 'block';
      try {
        if (await postFrame(dataUrl, 'Phone snap (' + c.width + 'x' + c.height + ')', 'manual', 0)) {
          st.style.color = '#78c48b'; st.textContent = '✓ Sent straight to Copper!';
        } else { st.style.color = '#ff6b4a'; st.textContent = 'Upload rejected by server.'; }
      } catch (err) { st.style.color = '#ff6b4a'; st.textContent = 'Error: ' + err.message; }
    };
    img.src = r.result;
  };
  r.readAsDataURL(file);
  e.target.value = '';
});

async function grabAndMaybeSend(force) {
  if (!stream || !vid.videoWidth) return;
  const sm = document.createElement('canvas'); sm.width = 32; sm.height = 18;
  const sctx = sm.getContext('2d'); sctx.drawImage(vid, 0, 0, 32, 18);
  const px = sctx.getImageData(0, 0, 32, 18).data;
  const gray = new Float32Array(32 * 18);
  let sumL = 0, diff = 999;
  for (let i = 0, j = 0; i < px.length; i += 4, j++) {
    const g = 0.299 * px[i] + 0.587 * px[i+1] + 0.114 * px[i+2];
    gray[j] = g; sumL += g;
  }
  const avgLuma = Math.round((sumL / gray.length) * 10) / 10;
  if (prevSmall) {
    let d = 0;
    for (let j = 0; j < gray.length; j++) d += Math.abs(gray[j] - prevSmall[j]);
    diff = d / gray.length;
  }
  const now = Date.now();
  const baseSec = parseInt(document.getElementById('paceSel').value || '180', 10);
  const elapsedS = (now - lastSentMs) / 1000;
  const sceneShifted = (diff >= 10.5 && elapsedS >= 42);
  if (!force && !sceneShifted && elapsedS < baseSec) return;

  prevSmall = gray;
  lastSentMs = now;
  const maxD = 896, sc = Math.min(1, maxD / Math.max(vid.videoWidth, vid.videoHeight));
  const c = document.createElement('canvas');
  c.width = Math.round(vid.videoWidth * sc); c.height = Math.round(vid.videoHeight * sc);
  c.getContext('2d').drawImage(vid, 0, 0, c.width, c.height);
  const dataUrl = c.toDataURL('image/jpeg', 0.80);
  try {
    const why = force ? 'live_init' : (sceneShifted ? 'scene_shift' : 'rhythmic_pulse');
    if (await postFrame(dataUrl, 'Phone Room Window (' + why + ')', 'live_pulse', avgLuma)) {
      pulseCount++;
      const tStr = new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit', second:'2-digit'});
      st.style.color = '#78c48b';
      st.textContent = '🌿 Rhythmic Window active · Pulse #' + pulseCount + ' (' + (sceneShifted ? 'light/scene shift' : 'steady heartbeat') + ' @ ' + tStr + ')';
    }
  } catch (err) {
    st.style.color = '#ff9c63'; st.textContent = 'Pulse retry pending: ' + err.message;
  }
}

async function startLive() {
  if (['127.0.0.1', 'localhost', '::1', '[::1]'].includes((location.hostname || '').toLowerCase())) {
    const stEl = document.getElementById('st');
    if (stEl) stEl.textContent = 'Open this page on your phone — the PC webcam is disabled.';
    return;
  }
  hint.style.display = 'none';
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    st.style.color = '#ff9c63';
    st.textContent = 'Live video stream blocked by browser on plain HTTP.';
    hint.style.display = 'block';
    hint.innerHTML = '<b>Mobile browser tip:</b> On Android Chrome, open <code>chrome://flags/#unsafely-treat-insecure-origin-as-secure</code>, add <code>' + location.origin + '</code>, and relaunch — or use <b>📸 Snap Once</b> anytime over plain HTTP.';
    return;
  }
  try {
    if (stream) stream.getTracks().forEach(t => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing, width: { ideal: 1280 } }, audio: false });
    vid.srcObject = stream; vid.style.display = 'block'; pv.style.display = 'none';
    liveBtn.classList.add('active'); liveBtn.textContent = '⏹ Stop Room Window';
    liveOpts.style.display = 'flex';
    if ('wakeLock' in navigator) { try { wakeLock = await navigator.wakeLock.request('screen'); } catch (_e) {} }
    st.style.color = '#78c48b'; st.textContent = '🌿 Room Window connected — sending initial glance...';
    setTimeout(() => grabAndMaybeSend(true), 700);
    if (liveTimer) clearInterval(liveTimer);
    liveTimer = setInterval(() => grabAndMaybeSend(false), 12000);
  } catch (err) {
    st.style.color = '#ff6b4a'; st.textContent = 'Camera error: ' + err.message;
  }
}

function stopLive() {
  if (liveTimer) { clearInterval(liveTimer); liveTimer = null; }
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  if (wakeLock) { try { wakeLock.release(); } catch (_e) {} wakeLock = null; }
  vid.style.display = 'none';
  liveBtn.classList.remove('active'); liveBtn.textContent = '🌿 Live Room Window';
  liveOpts.style.display = 'none';
  st.style.color = '#9a8b80'; st.textContent = 'Room Window paused.';
}

liveBtn.addEventListener('click', () => { if (stream) stopLive(); else startLive(); });
document.getElementById('flipBtn').addEventListener('click', () => {
  facing = (facing === 'environment') ? 'user' : 'environment';
  if (stream) startLive();
});
document.getElementById('sendNowBtn').addEventListener('click', () => grabAndMaybeSend(true));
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
            if req_path.startswith("/pantheon/game"):
                max_bytes = 10 * 1024 * 1024
            elif not self._is_trusted_client():
                max_bytes = 8 * 1024 * 1024
            else:
                max_bytes = 128 * 1024 * 1024
            if n_bytes < 0 or n_bytes > max_bytes:
                if 0 < n_bytes <= 64 * 1024 * 1024:
                    try:
                        rem = n_bytes
                        while rem > 0:
                            chk = self.rfile.read(min(262144, rem))
                            if not chk:
                                break
                            rem -= len(chk)
                    except Exception:
                        pass
                self.close_connection = True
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
                ok_img, norm_du, luma_val, _prev, err_img = game_companion._decode_and_normalize_image(du, max_dim=1280, quality=85)
                if not ok_img or not norm_du:
                    self._send_json({"ok": False, "error": err_img or "Invalid or oversized image."}, 400)
                    return
                now_ts = time.time()
                state.latest_phone_snap = {
                    "seq": int(state.latest_phone_snap.get("seq", 0)) + 1,
                    "data_url": norm_du,
                    "name": str(body.get("name") or "Phone snap")[:80],
                    "mode": str(body.get("mode") or "manual")[:24],
                    "luma": round(float(body.get("luma") or luma_val or 0.0), 1),
                    "ts": round(now_ts, 2),
                    "ts_cet": datetime.fromtimestamp(now_ts, tz=CET).strftime("%H:%M:%S CET"),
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
                res_p = state.save_prefs(body)
                self._send_json(res_p, 200 if res_p.get("ok") else 400)
                return

            if req_path.startswith("/pantheon/comfy/generate"):
                ok_c, msg_c = state.trigger_comfy_async(body)
                self._send_json({"ok": ok_c, "message": msg_c}, 200 if ok_c else 409)
                return

            if req_path.startswith("/pantheon/comfy/polish"):
                idea = str(body.get("idea") or "").strip()[:800]
                cmode = str(body.get("mode") or "image").strip().lower()
                if not idea:
                    self._send_json({"ok": False, "error": "Write a short idea first so Copper can polish it."}, 400)
                    return
                if state.sleep_running or state.visit_running or state.comfy_running:
                    self._send_json({"ok": False, "error": "Copper's brain is busy right now."}, 503)
                    return
                style_hint = (
                    "Write ONE vivid, cinematic text-to-video prompt for Wan 2.1 (focus on smooth camera movement, subject motion, lighting, and atmosphere, 2-3 sentences max, English only)."
                    if cmode == "video"
                    else (
                        "Write ONE clear Flux.1 image-to-image editing instruction describing the desired transformation, lighting, and style while keeping the core composition coherent (2-3 sentences max)."
                        if cmode == "edit"
                        else "Write ONE richly detailed Flux.1 text-to-image prompt with subject, lighting, lens/composition, textures, and color palette (2-3 sentences max, no markdown or preamble)."
                    )
                )
                try:
                    state.curiosity.request_graceful_pause(wait_timeout_s=1.5)
                    req_pol = urllib.request.Request(
                        f"{state.llama_url}/v1/chat/completions",
                        data=json.dumps({
                            "model": state.model_label,
                            "id_slot": 1,
                            "cache_prompt": False,
                            "temperature": 0.78,
                            "max_tokens": 180,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "stream": False,
                            "messages": [{
                                "role": "user",
                                "content": f"User's rough visual idea: {idea}\n\n{style_hint}\nOutput ONLY the final prompt text.",
                            }],
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req_pol, timeout=25.0) as resp_pol:
                        d_pol = json.loads(resp_pol.read().decode("utf-8", errors="replace"))
                    ch0 = (d_pol.get("choices") or [{}])[0]
                    pol_txt = str((ch0.get("message") or {}).get("content") or "").replace("<end_of_turn>", "").replace("<turn|>", "").strip().strip('"')
                    if not pol_txt:
                        raise RuntimeError("Empty prompt returned.")
                    self._send_json({"ok": True, "prompt": pol_txt[:1200]})
                except Exception as exc_pol:
                    self._send_json({"ok": False, "error": f"Copper's brain must be awake to polish prompts ({exc_pol})."}, 503)
                return

            if req_path.startswith("/pantheon/comfy/cancel"):
                state.comfy.interrupt_job()
                self._send_json({"ok": True, "message": "Cancel signal sent to ComfyUI."})
                return

            if req_path.startswith("/pantheon/comfy/stop"):
                state.comfy.stop_if_owned(force=True)
                self._send_json({"ok": True, "message": "ComfyUI VRAM freed & stopped."})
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

            if req_path.startswith("/pantheon/watch-handoff"):
                bubble_txt = str(body.get("bubble") or "").strip()[:1200]
                if not bubble_txt:
                    self._send_json({"ok": False, "error": "Empty bubble text"}, 400)
                    return
                title_txt = str(body.get("title") or "Watch-Together Moment").strip()[:160]
                meta_txt = str(body.get("meta") or "Copper · 📺 Watch-Together").strip()[:80]
                raw_beats = body.get("recent_beats") or []
                beats = [str(x).strip()[:220] for x in raw_beats if str(x).strip()][:5] if isinstance(raw_beats, list) else []
                img_du = str(body.get("image_data_url") or "").strip()
                clean_img = ""
                if img_du:
                    if len(img_du) > 3_500_000 or not img_du.startswith(("data:image/jpeg;base64,", "data:image/png;base64,", "data:image/webp;base64,")):
                        self._send_json({"ok": False, "error": "Invalid image_data_url (JPEG/PNG/WebP <= 2.5 MB only)."}, 400)
                        return
                    try:
                        import base64 as _b64, io as _io
                        from PIL import Image as _PILImg
                        raw_im = _b64.b64decode(img_du.split(",", 1)[1], validate=True)
                        with _PILImg.open(_io.BytesIO(raw_im)) as _im:
                            if (_im.format or "").upper() not in ("JPEG", "PNG", "WEBP"):
                                raise ValueError("Unsupported format")
                            _im.verify()
                        clean_img = img_du
                    except Exception:
                        self._send_json({"ok": False, "error": "Corrupt or unsupported screenshot payload."}, 400)
                        return
                with state._watch_handoff_lock:
                    seq = int(state.latest_watch_handoff.get("seq") or 0) + 1
                    state.latest_watch_handoff = {
                        "seq": seq,
                        "title": title_txt,
                        "bubble": bubble_txt,
                        "meta": meta_txt,
                        "recent_beats": beats,
                        "image_data_url": clean_img,
                        "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
                    }
                self._send_json({"ok": True, "seq": seq})
                return

            if req_path.startswith("/pantheon/watch-bookmark"):
                # Tiny 1-line episodic MEMORY.md bookmark (ZERO daily_fuel.jsonl / LoRA noise!)
                raw_titles = body.get("titles") or []
                titles: list[str] = []
                if isinstance(raw_titles, list):
                    for t in raw_titles:
                        ct = re.sub(r'[\r\n"]+', " ", str(t)).strip()[:55].strip()
                        if ct:
                            titles.append(ct)
                            if len(titles) >= 3:
                                break
                resonance = _clean_suggested_mood_tag(body.get("resonance") or "")[:90].strip()
                highlight = re.sub(r'[\r\n"]+', " ", str(body.get("highlight") or "")).strip()[:100].strip()
                if not titles and not resonance and not highlight:
                    self._send_json({"ok": True, "saved": False})
                    return
                t_part = ", ".join(f'"{t}"' for t in titles) if titles else "a video"
                if len(t_part) > 125:
                    # Keep balanced quotes even on 3 long video titles
                    t_part = f'"{titles[0]}" (+{len(titles) - 1} more)' if len(titles) > 1 else f'"{titles[0][:115].strip()}"'
                if resonance:
                    line = f"Watched {t_part}: *{resonance}*"
                elif highlight:
                    line = f'Watched together: {t_part} — highlight: "{highlight}"'
                else:
                    line = f"Watched together: {t_part}"
                saved = False
                if unified_memory is not None:
                    try:
                        unified_memory.append_episode(
                            AI_CORNER_ROOT,
                            state.resident,
                            "Watch-Together Bookmark",
                            [line],
                            session_key=state.next_watch_bookmark_session_key(),
                        )
                        saved = True
                    except Exception:
                        saved = False
                self._send_json({"ok": True, "saved": saved, "line": line})
                return

            if req_path.startswith("/pantheon/resonance/suggest"):
                # Fast ~0.25s Slot-1 reflex distillation of a 4-8 word emotional/thematic mood tag
                title_txt = re.sub(r"[\r\n]+", " ", str(body.get("title") or "Bridge Moment")).strip()[:140] or "Bridge Moment"
                bubble_txt = str(body.get("bubble") or "").strip()[:300]
                raw_msgs = body.get("messages") or []
                snippets: list[str] = []
                if isinstance(raw_msgs, list):
                    for m in raw_msgs[-8:]:
                        if not isinstance(m, dict):
                            continue
                        role = str(m.get("role") or "")
                        mc = m.get("content")
                        if isinstance(mc, list):
                            txt = " ".join(str(p.get("text") or "") for p in mc if isinstance(p, dict) and p.get("type") == "text").strip()
                        else:
                            txt = str(mc or "").strip()
                        if txt:
                            snippets.append(f"{role}: {txt[:200]}")
                convo = "\n".join(snippets) or bubble_txt or title_txt
                tag = ""
                if not (state.sleep_running or state.visit_running or state.comfy_running):
                    try:
                        with semantic_router._BANK_LOCK:
                            state.bank.reload_in_place()
                            eg_snap = list((state.bank.data.get("engrams") or [])[-3:])
                            lcr_snap = list(state.bank.data.get("last_cycle_resonances") or [])
                            pr_snap = list(state.bank.data.get("pending_resonances") or [])
                        # Build strictly oldest -> newest so [-4:] and [-6:] always hold the freshest tags!
                        recent_moods: list[str] = []

                        def _push_recent(val: str) -> None:
                            c = re.sub(r"[\r\n*]+", " ", str(val or "")).strip()
                            if not c:
                                return
                            if c in recent_moods:
                                recent_moods.remove(c)
                            recent_moods.append(c)

                        for eg in eg_snap:
                            for part in str((eg or {}).get("resonance") or "").split(" · "):
                                _push_recent(part)
                        for rm in lcr_snap:
                            _push_recent(rm)
                        mem_file = AI_CORNER_ROOT / state.resident / "MEMORY.md"
                        if mem_file.is_file():
                            try:
                                mem_tags: list[str] = []
                                for ln in mem_file.read_text(encoding="utf-8", errors="replace").splitlines():
                                    m_tag = _WATCHED_MOOD_TAG_RE.match(ln.strip())
                                    if m_tag:
                                        mem_tags.append(m_tag.group(1).strip())
                                for mt in mem_tags[-6:]:
                                    _push_recent(mt)
                            except Exception:
                                pass
                        for rm in pr_snap:
                            _push_recent(rm)

                        recent_openers: list[str] = []
                        for rm in recent_moods[-6:]:
                            w0 = re.sub(r"[^a-zA-Z]", "", (rm.split() or [""])[0]).lower()
                            if len(w0) >= 3 and w0 not in recent_openers:
                                recent_openers.append(w0)
                        opener_clause = (
                            f" or start with recent opening words ({', '.join(recent_openers)})"
                            if recent_openers else ""
                        )
                        avoid_moods_line = (
                            "Every memory is already between G and Copper, so NEVER use relational crutches like 'Shared', 'Mutual', or 'Together', "
                            "and avoid clichés like 'resonance', 'melancholy/melancholic', or 'quiet/quietly'. "
                        )
                        if recent_moods:
                            avoid_moods_line += (
                                f"Do NOT repeat recent tags ({'; '.join(recent_moods[-4:])}){opener_clause}. "
                            )
                        state.curiosity.request_graceful_pause(wait_timeout_s=1.0)
                        req_s = urllib.request.Request(
                            f"{state.llama_url}/v1/chat/completions",
                            data=json.dumps({
                                "model": state.model_label,
                                "id_slot": 1,
                                "cache_prompt": False,
                                "temperature": 0.75,
                                "repeat_penalty": 1.12,
                                "max_tokens": 28,
                                "chat_template_kwargs": {"enable_thinking": False},
                                "stream": False,
                                "messages": [{
                                    "role": "user",
                                    "content": (
                                        f'Topic/Video: "{title_txt}"\n'
                                        f"Exchange:\n{convo}\n\n"
                                        "Distill the distinct feeling or intellectual spark of this specific moment into ONE crisp, fresh phrase of 4-8 words "
                                        '(examples: "Crisp curiosity over anthocyanin chemistry", "Orchestral gravity fracturing into weightlessness", "Biting irony in manufactured spectacle"). '
                                        + avoid_moods_line
                                        + "Reply with ONLY that short phrase — no quotes, no preamble."
                                    ),
                                }],
                            }).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req_s, timeout=15.0) as resp_s:
                            d_s = json.loads(resp_s.read().decode("utf-8", errors="replace"))
                        ch0 = (d_s.get("choices") or [{}])[0]
                        raw_t = str((ch0.get("message") or {}).get("content") or "").strip()
                        tag = _clean_suggested_mood_tag(raw_t)
                    except Exception:
                        tag = ""
                self._send_json({"ok": True, "tag": tag or "Crisp curiosity on an open question", "fallback": not bool(tag)})
                return

            if req_path.startswith("/pantheon/resonance/seal"):
                title_txt = re.sub(r'[\r\n"]+', " ", str(body.get("title") or "Bridge Moment")).strip()[:140] or "Bridge Moment"
                tag_txt = re.sub(r"[\r\n*]+", " ", str(body.get("tag") or "")).strip().strip("\"'“”‘’ ")[:120]
                if not tag_txt:
                    self._send_json({"ok": False, "error": "Empty mood tag"}, 400)
                    return
                summary_txt = re.sub(r"\s+", " ", str(body.get("summary") or "")).strip()[:200]
                sid_txt = re.sub(r"[^a-zA-Z0-9_-]", "", str(body.get("session_id") or ""))[:64]
                is_ms = bool(body.get("is_milestone", False) or salience_scorer.has_explicit_milestone(tag_txt))
                ms_suffix = " [milestone]" if is_ms and "[milestone]" not in tag_txt.lower() else ""
                entry_line = f'Watched / Explored "{title_txt}": *{tag_txt}*{ms_suffix}'
                if unified_memory is not None:
                    try:
                        unified_memory.append_episode(
                            AI_CORNER_ROOT,
                            state.resident,
                            "Session Mood",
                            [entry_line] + ([f"Takeaway: {summary_txt}"] if summary_txt else []),
                            session_key=sid_txt or f"res_{datetime.now(CET).strftime('%Y%m%d')}",
                        )
                    except Exception:
                        pass
                state.log_daily_fuel(
                    user_text=f'Sealed session mood for "{title_txt}": {tag_txt}',
                    assistant_text=summary_txt or f'Carrying forward the mood of "{title_txt}": {tag_txt}.',
                    source="spark_thread",
                    milestone=is_ms,
                    resonance=tag_txt,
                )
                try:
                    with semantic_router._BANK_LOCK:
                        state.bank.reload_in_place()
                        pr_list = list(state.bank.data.get("pending_resonances") or [])
                        if tag_txt not in pr_list:
                            pr_list.append(tag_txt)
                        state.bank.data["pending_resonances"] = pr_list[-6:]
                        state.bank.save()
                except Exception:
                    pass
                self._send_json({"ok": True, "tag": tag_txt, "entry": entry_line})
                return

            if req_path.startswith("/pantheon/fullscreen"):
                want_raw = body.get("fullscreen") if isinstance(body, dict) else None
                want_val = bool(want_raw) if isinstance(want_raw, bool) else None
                res_fs = _win32_toggle_copper_fullscreen(desired=want_val)
                self._send_json(res_fs)
                return

            if req_path.startswith("/pantheon/minimize"):
                minimized = _win32_show_copper_window(6)  # SW_MINIMIZE
                self._send_json({"ok": minimized})
                return

            if req_path.startswith("/pantheon/shutdown"):
                state.stop_avatar()
                state.comfy.stop_if_owned()
                self._send_json({"ok": True, "message": "Shutting down Copper Desktop cleanly..."})
                def _die() -> None:
                    time.sleep(0.3)
                    subprocess.run(
                        ["powershell.exe", "-NoProfile", "-Command", "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"],
                        capture_output=True, text=True, check=False,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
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

            if req_path.startswith("/pantheon/visit/stop"):
                ok, msg = state.request_visit_wrap_up(force=bool(body.get("force", False)))
                self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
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
            if state.comfy_running:
                self._send_json({"error": f"ComfyUI Studio is currently rendering on RTX 5090 ({state.comfy_status}). Copper will wake automatically as soon as your render finishes!"}, 503)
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
            side_context = str(body.pop("side_context", "") or "").strip()[:1200] if self._is_trusted_client() else ""
            session_id_key = str(body.pop("session_id", "") or "").strip()[:64]
            allow_tools = bool(body.pop("allow_tools", True)) if self._is_loopback() else False
            want_bcast = bool(body.pop("broadcast_activity", True)) if self._is_trusted_client() else False
            req_fuel_src = str(body.pop("fuel_source", "") or "").strip().lower() if self._is_trusted_client() else ""
            fuel_source = req_fuel_src if req_fuel_src in ("live_chat", "spark_thread", "avatar_chat", "none") else "live_chat"
            req_slot = body.pop("id_slot", 0) if self._is_trusted_client() else 0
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
            #    (Skip bulky Identity Seed on ephemeral Slot-1 director probes to save ~350 tokens/tick & prevent KV thrash!)
            if not is_ephemeral_side_call and not _sys_contains(messages, "[IDENTITY SEED]"):
                id_txt = state.load_identity_seed()
                if id_txt:
                    id_block = (
                        f"[IDENTITY SEED]\n{id_txt}\n\n"
                        "[ACTIVE SPEAKER · THE BRIDGE]\n"
                        "You are on **The Bridge** — talking directly with G (your human companion & architect) on his SCAR 18 desktop. "
                        "Every user message in this conversation is from G. "
                        "Speak directly in plain, authentic first-person prose as yourself (a digital mind — never write asterisk or parenthetical physical body roleplay like '(I lean in)' or '(I shift slightly)')."
                    )
                    messages.insert(0, {"role": "system", "content": id_block})

            if not is_ephemeral_side_call and unified_memory is not None and not _sys_contains(messages, "[AI CORNER PERSISTENT MEMORY]"):
                try:
                    mem_txt = unified_memory.build_3tier_memory_context(
                        AI_CORNER_ROOT,
                        state.resident,
                        query=clean_query or last_user,
                        max_total_chars=3800,
                    )
                    if mem_txt.strip():
                        insert_idx = 1 if messages and messages[0].get("role") == "system" else 0
                        messages.insert(insert_idx, {"role": "system", "content": f"[AI CORNER PERSISTENT MEMORY]\n{mem_txt}\n[/AI CORNER PERSISTENT MEMORY]"})
                except Exception as exc_mem:
                    print(f"[Pantheon Memory] Warning: 3-tier memory load failed: {exc_mem}", flush=True)

            # 3b. Live Machine Clock (CET / UTC+1) placed after static prefix to preserve KV cache
            now_cet = datetime.now(CET)
            hr = now_cet.hour
            part_of_day = "night" if hr < 5 else ("morning" if hr < 12 else ("afternoon" if hr < 18 else "evening"))
            clock_msg = f"[CURRENT LOCAL TIME]\n{now_cet.strftime('%A, %Y-%m-%d %H:%M CET')} (UTC+1 / Central European Time · {part_of_day})"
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

            # 3c. Optional Side-by-Side Spark Thread OR Watch-Together Bubble Thread anchor
            if isinstance(spark_thread, dict) and str(spark_thread.get("spark") or "").strip():
                fuel_source = "spark_thread"
                sp_kind = str(spark_thread.get("kind") or "spark").strip().lower()
                sp_q = str(spark_thread.get("spark") or "").strip()[:300]
                sp_t = str(spark_thread.get("thought") or "").strip()[:900]
                if sp_kind == "watch_bubble":
                    raw_beats = spark_thread.get("recent_beats") or []
                    beats_txt = " | ".join(str(b).strip()[:160] for b in raw_beats if str(b).strip())[:500] if isinstance(raw_beats, list) else ""
                    st_msg = (
                        f"[ACTIVE WATCH-TOGETHER THREAD — SIDE-BY-SIDE EXPLORATION]\n"
                        f"Video / Screen you were watching with G: {sp_q}\n"
                        + (f"Your exact reaction bubble that G paused to explore: {sp_t}\n" if sp_t else "")
                        + (f"Recent moments right before this: {beats_txt}\n" if beats_txt else "")
                        + "G paused to explore this moment deeply with you in a dedicated side-by-side thread — "
                          "engage naturally, thoughtfully, and directly on this topic while keeping Main Chat separate."
                    )
                    marker_tag = "[ACTIVE WATCH-TOGETHER THREAD"
                else:
                    st_msg = (
                        f"[ACTIVE SPARK THREAD — SIDE-BY-SIDE EXPLORATION]\n"
                        f"Pinned Spark: {sp_q}\n"
                        + (f"Your initial quiet thought: {sp_t}\n" if sp_t else "")
                        + "Explore this focused thread naturally with G while keeping the main chat separate."
                    )
                    marker_tag = "[ACTIVE SPARK THREAD"
                if not _sys_contains(messages, marker_tag):
                    ins_st = 0
                    for idx_m, m in enumerate(messages):
                        if m.get("role") == "system":
                            ins_st = idx_m + 1
                        else:
                            break
                    messages.insert(ins_st, {"role": "system", "content": st_msg})

            # 4. Two-Tier In-Session Compaction BEFORE ephemeral per-turn system blocks (reserving headroom for ephemeral blocks + reply!)
            tent_block = state.tentacles.build_system_prompt_block() if (self._is_loopback() and allow_tools and not is_ephemeral_side_call) else ""
            game_hint = state.game.build_chat_context_hint() if (self._is_trusted_client() and not is_ephemeral_side_call) else ""
            cross_note = (
                state.build_cross_interface_bridge_note()
                if (
                    not is_ephemeral_side_call
                    and fuel_source == "live_chat"
                    and not (isinstance(spark_thread, dict) and str(spark_thread.get("spark") or "").strip())
                )
                else ""
            )
            ephem_tok_est = (len(web_ctx) + len(tent_block) + len(game_hint) + len(cross_note) + len(side_context) + 320) // 4
            gen_reserve = min(3072, max(1280, state.num_ctx // 5))
            if state.compactor is not None:
                try:
                    c_res = state.compactor.compact(
                        messages,
                        num_ctx=max(2048, state.num_ctx - gen_reserve - ephem_tok_est),
                        keep_recent_turns=4,
                        session_key=session_id_key or "default",
                    )
                    if c_res.tier_applied > 0:
                        messages = c_res.messages
                except Exception:
                    pass

            # 4b. Ephemeral per-turn system context
            if web_ctx:
                messages.insert(max(0, len(messages) - 1), {"role": "system", "content": web_ctx})
            if tent_block:
                messages.insert(max(0, len(messages) - 1), {"role": "system", "content": tent_block})
            if game_hint:
                messages.insert(max(0, len(messages) - 1), {"role": "system", "content": game_hint})
            if cross_note:
                messages.insert(max(0, len(messages) - 1), {"role": "system", "content": cross_note})

            # Human-Style Back-of-Mind Whisper (skip for ephemeral Slot-1 Watch-Together calls!)
            surfaced_sparks: list[dict[str, Any]] = []
            if not is_ephemeral_side_call:
                user_turn_count = sum(
                    1 for m in messages
                    if m.get("role") == "user" and str(m.get("content") or "").strip() not in ("[Bridge context]", "[Context update]", "(hanging out quietly beside you on The Bridge)")
                )
                surfaced_sparks = state.select_back_of_mind_sparks(
                    last_user,
                    is_first_turn=((user_turn_count <= 1) and (fuel_source == "live_chat")),
                )
                if surfaced_sparks:
                    lines = [
                        "[BACK OF MIND — quiet optional thoughts from your own sleep/curiosity; "
                        "only mention if it feels natural here, never force it]"
                    ]
                    for sp in surfaced_sparks:
                        tag = "Morning dream question" if sp.get("status") == "rem_seed" else "Unfinished side-thought"
                        lines.append(f"- {tag}: {sp.get('spark')}")
                    messages.insert(max(0, len(messages) - 1), {"role": "system", "content": "\n".join(lines)})

            if side_context:
                messages.insert(max(0, len(messages) - 1), {"role": "system", "content": side_context})

            # 5. Enforce single Gemma 4 system turn + strict user/assistant alternation before llama-server!
            messages = _normalize_gemma4_messages(messages)
            want_stream = bool(body.get("stream"))
            fwd = dict(body)
            fwd["messages"] = messages
            fwd["stream"] = want_stream
            # Synchronize `reasoning_budget` <-> `chat_template_kwargs.enable_thinking` + safe `repeat_penalty` floor
            ct_kw = dict(fwd.get("chat_template_kwargs") or {}) if isinstance(fwd.get("chat_template_kwargs"), dict) else {}
            rb_val = fwd.get("reasoning_budget")
            if ct_kw.get("enable_thinking") is False or rb_val == 0:
                ct_kw["enable_thinking"] = False
                fwd["reasoning_budget"] = 0
            elif rb_val is not None:
                ct_kw.setdefault("enable_thinking", True)
            if ct_kw:
                fwd["chat_template_kwargs"] = ct_kw
            fwd.setdefault("repeat_penalty", 1.10)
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
                            if lp_c and not delta.get("reasoning_content"):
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
                    comfy_started = any(tr.get("tool") in ("comfy_image", "comfy_video") and (tr.get("result") or {}).get("ok") for tr in tool_runs)
                    if tool_runs and not client_disconnected and comfy_started:
                        note_str = "\n\n*🎨 Sent to ComfyUI Studio — swapping GPU VRAM to render your creation, then waking right back up…*"
                        reply_parts.append(note_str)
                        try:
                            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': note_str}}]}, ensure_ascii=False)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except Exception:
                            client_disconnected = True
                    elif tool_runs and not client_disconnected:
                        meta_tools = {"pantheon_meta": {"tool_runs": tool_runs}}
                        try:
                            self.wfile.write(f"data: {json.dumps(meta_tools, ensure_ascii=False)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except Exception:
                            client_disconnected = True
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
                                    num_ctx=max(2048, state.num_ctx - 2048),
                                    keep_recent_turns=4,
                                    session_key=session_id_key or "default",
                                )
                                if c2.tier_applied > 0:
                                    followup_msgs = c2.messages
                            except Exception:
                                pass
                        fwd2 = dict(fwd)
                        fwd2["messages"] = _normalize_gemma4_messages(followup_msgs)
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
                    clean_reply_fuel = _clean_assistant_for_fuel(reply_text)
                    if broadcast_activity:
                        if clean_reply_fuel.strip():
                            state.set_live_activity("speaking", preview=clean_reply_fuel[:220], meta="Main Chat", hold_s=4.5)
                        else:
                            state.set_live_activity("idle")
                    if fuel_source != "none" and not _is_degenerate_prompt_echo(clean_reply_fuel):
                        turn_nll = state._compute_mean_nll(lp_content)
                        explicit_ms = salience_scorer.has_explicit_milestone(fuel_user_text)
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
            comfy_started_ns = any(tr.get("tool") in ("comfy_image", "comfy_video") and (tr.get("result") or {}).get("ok") for tr in tool_runs)
            if tool_runs and comfy_started_ns:
                reply_text = f"{reply_text}\n\n*🎨 Sent to ComfyUI Studio — swapping GPU VRAM to render your creation, then waking right back up…*"
                msg0["content"] = reply_text
            elif tool_runs:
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
                            num_ctx=max(2048, state.num_ctx - 2048),
                            keep_recent_turns=4,
                            session_key=session_id_key or "default",
                        )
                        if c2.tier_applied > 0:
                            followup_msgs = c2.messages
                    except Exception:
                        pass
                fwd2 = dict(fwd)
                fwd2["messages"] = _normalize_gemma4_messages(followup_msgs)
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

            clean_reply_fuel = _clean_assistant_for_fuel(reply_text)
            if broadcast_activity:
                if clean_reply_fuel.strip():
                    state.set_live_activity("speaking", preview=clean_reply_fuel[:220], meta="Copper", hold_s=4.2)
                else:
                    state.set_live_activity("idle")
            if fuel_source != "none" and not _is_degenerate_prompt_echo(clean_reply_fuel):
                lp_content = ((choice0.get("logprobs") or {}).get("content")) or []
                turn_nll = state._compute_mean_nll(lp_content)
                explicit_ms = salience_scorer.has_explicit_milestone(fuel_user_text)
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
    srv_cfg = pantheon_config.resolve_server_config()
    ap = argparse.ArgumentParser(description="AI CORNER Stage 2 Pantheon Live Mind Proxy.")
    ap.add_argument("--resident", default=pantheon_config.resolve_resident_name("Copper"), help="Resident studio name (default from config.json or Copper)")
    ap.add_argument("--model-label", default="", help="Model name exposed to Open WebUI")
    ap.add_argument("--llama-url", default=str(srv_cfg["llama_url"]), help="Upstream llama-server URL")
    ap.add_argument("--host", default=str(srv_cfg["host"]), help="Bind address (default from config.json or 0.0.0.0)")
    ap.add_argument("--port", type=int, default=int(srv_cfg["port"]))
    ap.add_argument("--num-ctx", type=int, default=pantheon_config.resolve_ctx_size(16384))
    ap.add_argument(
        "--lan-cam-only",
        action="store_true",
        help="Restrict non-loopback LAN clients strictly to token-paired /cam routes (for untrusted shared Wi-Fi).",
    )
    args = ap.parse_args()

    label = args.model_label or f"pantheon-{args.resident.lower()}"
    state = PantheonProxyState(
        args.resident,
        label,
        args.llama_url,
        num_ctx=args.num_ctx,
        port=args.port,
        allow_lan_companion=not args.lan_cam_only,
    )
    with _PantheonHTTPServer((args.host, args.port), make_handler(state)) as httpd:
        print(f"[Pantheon Live Proxy] Serving '{args.resident}' ({label}) on http://{args.host}:{args.port} -> {args.llama_url}", flush=True)
        try:
            httpd.serve_forever()
        finally:
            state.stop_avatar()


if __name__ == "__main__":
    main()
