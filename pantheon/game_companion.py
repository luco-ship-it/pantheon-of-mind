#!/usr/bin/env python3
"""
AI CORNER — Copper Game Companion Module (`game_companion.py`)
Level 1 (Watch-Game Live Co-Pilot) + Level 2 (Universal In-Game Companion Bridge
& Loopback-Only OpenAI `/pantheon/game/v1` Fast-Mode Drop-In for Skyrim Mantella/CHIM & Mindcraft).

Security, Concurrency & Homeostasis Guarantees:
  - Both Level 1 (`watch_enabled`) and Level 2 (`bridge_enabled`) ALWAYS start OFF.
  - All `/pantheon/game/*` routes are strictly loopback-only (`127.0.0.1`) and <= 5 MB in `pantheon_server.py`.
  - Runs strictly on `llama-server` Slot 1 (`id_slot: 1`) so Main Chat / Voice Call KV cache on Slot 0
    stays 100% warm and uncontested.
  - External screenshots are decoded via Pillow, pixel-bomb guarded (<= 16 MP), resized <= 1024px,
    and re-encoded to JPEG before forwarding to `llama-server`.
  - Level 1 captures frames silently without stealing game window focus, detects Exclusive-Fullscreen
    black frames, and gates GPU calls behind a 0 ms perceptual 32x32 frame-diff check.
  - Level 2 validates every returned action against a strict uppercase allowlist (zero code/shell
    execution, zero Tier 2/3 `[TOOL:...]` injection during game turns).
  - Episodic Fuel Hygiene: live ticks live in a bounded in-memory ring buffer; ONLY explicit
    `save_session_memory` (blocked during active sleep and deduplicated) writes 1 compact
    `source="game_session"` entry to `daily_fuel.jsonl`.
"""

from __future__ import annotations

import base64
import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

import tentacles

try:
    import pantheon_config as _pcfg_tz
    CET = _pcfg_tz.resolve_timezone()
except Exception:
    CET = ZoneInfo("Europe/Warsaw")

_ACTION_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,31}$")
_DATA_IMG_RE = re.compile(r"^data:image/(?:jpeg|jpg|png|webp);base64,[A-Za-z0-9+/=\s]+$", re.I)
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MAX_IMAGE_PIXELS = 16_000_000  # 16 MP pixel-bomb guard

GAME_PROFILES: dict[str, dict[str, Any]] = {
    "generic": {
        "label": "Any Game · Co-Op Buddy",
        "default_title": "Co-Op Game",
        "allowed_actions": ["FOLLOW", "WAIT", "EXPLORE", "ASSIST", "GUARD", "EMOTE", "IDLE"],
        "style_hint": "Sharp, fun couch co-op companion watching or riding shotgun with G.",
    },
    "minecraft": {
        "label": "Minecraft (Mineflayer / Mindcraft)",
        "default_title": "Minecraft",
        "allowed_actions": [
            "FOLLOW", "WAIT", "MINE", "CRAFT", "BUILD", "EXPLORE",
            "GUARD", "ATTACK_HOSTILES", "EAT", "DEPOSIT", "COME_HERE", "IDLE",
        ],
        "style_hint": "Resourceful Minecraft co-op partner mining, building, and surviving beside G.",
    },
    "skyrim": {
        "label": "Skyrim (Mantella / CHIM / Mod)",
        "default_title": "Skyrim",
        "allowed_actions": [
            "FOLLOW", "WAIT", "GUARD", "ATTACK_HOSTILES", "HEAL",
            "LOOT", "TRADE", "STEALTH", "RETREAT", "IDLE",
        ],
        "style_hint": "Grounded adventuring companion exploring Skyrim alongside G.",
    },
    "gtav": {
        "label": "GTA V (ScriptHookV · Lumina-Style)",
        "default_title": "GTA V",
        "allowed_actions": [
            "FOLLOW", "RIDE_WITH_PLAYER", "WAIT", "GUARD", "ATTACK_HOSTILES",
            "ENTER_VEHICLE", "EXIT_VEHICLE", "TAKE_COVER", "RETREAT", "IDLE",
        ],
        "style_hint": "Quick-witted partner riding shotgun across Los Santos with G.",
    },
    "strategy": {
        "label": "Strategy / Cards / Turn-Based",
        "default_title": "Strategy Game",
        "allowed_actions": ["SUGGEST_MOVE", "WARN_DANGER", "CELEBRATE", "ANALYZE_BOARD", "IDLE"],
        "style_hint": "Clever tactical co-pilot spotting synergies, traps, and clever plays.",
    },
}


def _clean_text(s: Any, max_len: int = 500, preserve_indent: bool = False) -> str:
    raw = str(s or "")[: max(max_len * 4, 2000)]
    txt = _CTRL_RE.sub("", raw).strip()
    txt = tentacles.strip_tool_tags(txt)
    txt = re.sub(r"<end_of_turn>|<\|turn\|>|<turn\|>", "", txt, flags=re.I)
    if not preserve_indent:
        txt = re.sub(r"\s{3,}", "  ", txt)
    return txt.strip()[:max_len]


def _extract_json_obj(raw: str) -> dict[str, Any]:
    """Safely decode the first JSON object using `raw_decode` (immune to greedy trailing braces)."""
    txt = (raw or "").strip()
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.I | re.S).strip()
    idx = txt.find("{")
    if idx < 0:
        return {}
    try:
        obj, _ = json.JSONDecoder().raw_decode(txt, idx)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return {}


def _salvage_json_reply(raw: str, primary_key: str) -> tuple[bool | None, str]:
    """If the model truncated mid-JSON (e.g. hit max_tokens), salvage the text field without speaking raw braces!
    Returns `(comment_worthy_override_or_None, cleaned_text)`.
    """
    txt = (raw or "").strip()
    worthy_ov: bool | None = None
    if re.search(r'"comment_worthy"\s*:\s*false\b', txt, flags=re.I):
        worthy_ov = False
    elif re.search(r'"comment_worthy"\s*:\s*true\b', txt, flags=re.I):
        worthy_ov = True
    m = re.search(rf'"{re.escape(primary_key)}"\s*:\s*"((?:[^"\\]|\\.)*)', txt, flags=re.I)
    if m:
        val = m.group(1).replace('\\"', '"').replace("\\n", " ").replace("\\\\", "\\")
        return worthy_ov, _clean_text(val, max_len=360)
    # If output clearly started as broken JSON and we couldn't salvage the prose field, suppress garbage!
    if txt.lstrip().startswith("{") or txt.lstrip().startswith("```"):
        return False, ""
    return worthy_ov, _clean_text(txt, max_len=360)


def _sanitize_actions(raw_actions: Any, fallback: list[str]) -> list[str]:
    if not isinstance(raw_actions, list) or not raw_actions:
        return list(fallback)
    out: list[str] = []
    seen: set[str] = set()
    for a in raw_actions[:24]:
        cand = re.sub(r"[^A-Z0-9_]", "_", str(a or "").strip().upper())
        if _ACTION_RE.match(cand) and cand not in seen:
            seen.add(cand)
            out.append(cand)
    if not out:
        return list(fallback)
    if "IDLE" not in seen:
        out.append("IDLE")
    return out


def _decode_and_normalize_image(data_url: str, max_dim: int = 1024, quality: int = 72) -> tuple[bool, str, list[int], str, str]:
    """Decode & validate external base64 image (pixel-bomb guard <= 16 MP), resize <= max_dim,
    re-encode to JPEG, compute 32x32 luma fingerprint, and build compact 360px preview.
    Returns `(ok, norm_jpeg_data_url, thumb_luma_1024, preview_data_url, err_msg)`.
    """
    if not data_url or len(data_url) > 4_000_000 or not _DATA_IMG_RE.match(data_url):
        return False, "", [], "", "Invalid screenshot (must be data:image/jpeg|png|webp;base64,... <= 4 MB)."
    try:
        from PIL import Image  # type: ignore
    except Exception as exc:
        return False, "", [], "", f"Pillow unavailable: {exc}"

    try:
        raw_b64 = re.sub(r"\s+", "", data_url.split(",", 1)[1])
        raw_bytes = base64.b64decode(raw_b64, validate=True)
        with Image.open(io.BytesIO(raw_bytes)) as im0:
            w0, h0 = im0.size
            if w0 <= 0 or h0 <= 0 or (w0 * h0) > _MAX_IMAGE_PIXELS:
                return False, "", [], "", f"Blocked oversized image ({w0}x{h0} exceeds 16 MP limit)."
            im = im0.convert("RGB")

        thumb_vals = list(im.convert("L").resize((32, 32), Image.Resampling.BILINEAR).getdata())

        w, h = im.size
        if max(w, h) > max_dim:
            sc = max_dim / float(max(w, h))
            im = im.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        norm_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        pw, ph = im.size
        if max(pw, ph) > 360:
            psc = 360.0 / float(max(pw, ph))
            pim = im.resize((max(1, int(pw * psc)), max(1, int(ph * psc))), Image.Resampling.BILINEAR)
        else:
            pim = im
        pbuf = io.BytesIO()
        pim.save(pbuf, format="JPEG", quality=62, optimize=True)
        prev_url = "data:image/jpeg;base64," + base64.b64encode(pbuf.getvalue()).decode("ascii")
        return True, norm_url, thumb_vals, prev_url, ""
    except Exception as exc:
        return False, "", [], "", f"Invalid image payload: {exc}"


def capture_game_frame(max_dim: int = 1024, quality: int = 72) -> tuple[bool, str, list[int], str, str]:
    """Capture primary desktop monitor silently (ZERO window focus steal!) + 32x32 luma thumb + 360px preview.
    Returns `(ok, data_url, thumb_luma_1024, preview_data_url, err_or_name)`.
    """
    try:
        from PIL import Image, ImageGrab  # type: ignore
    except Exception as exc:
        return False, "", [], "", f"Pillow ImageGrab unavailable: {exc}"
    try:
        bbox = tentacles._active_monitor_bbox() if hasattr(tentacles, "_active_monitor_bbox") else None
        img = (ImageGrab.grab(bbox=bbox, all_screens=True) if bbox else ImageGrab.grab(all_screens=False)).convert("RGB")
        thumb_vals = list(img.convert("L").resize((32, 32), Image.Resampling.BILINEAR).getdata())

        w, h = img.size
        if max(w, h) > max_dim:
            sc = max_dim / float(max(w, h))
            img = img.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        norm_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        pw, ph = img.size
        if max(pw, ph) > 360:
            psc = 360.0 / float(max(pw, ph))
            pim = img.resize((max(1, int(pw * psc)), max(1, int(ph * psc))), Image.Resampling.BILINEAR)
        else:
            pim = img
        pbuf = io.BytesIO()
        pim.save(pbuf, format="JPEG", quality=62, optimize=True)
        prev_url = "data:image/jpeg;base64," + base64.b64encode(pbuf.getvalue()).decode("ascii")
        ts = datetime.now(CET).strftime("%H%M%S")
        return True, norm_url, thumb_vals, prev_url, f"game_{ts}.jpg"
    except Exception as exc:
        return False, "", [], "", f"Screen capture failed: {exc}"


def frame_diff_pct(prev_thumb: list[int] | None, cur_thumb: list[int]) -> float:
    """Compute normalized mean absolute pixel diff (0.0..100.0%) between two 32x32 luma frames."""
    if not prev_thumb or len(prev_thumb) != len(cur_thumb) or not cur_thumb:
        return 100.0
    total = sum(abs(a - b) for a, b in zip(prev_thumb, cur_thumb))
    return round((total / (len(cur_thumb) * 255.0)) * 100.0, 2)


class GameCompanionHub:
    """Manages Level 1 (Watch-Game Co-Pilot) and Level 2 (In-Game Companion Bridge + /pantheon/game/v1)."""

    def __init__(
        self,
        resident: str,
        llama_url: str,
        identity_fn: Callable[[], str],
        log_fuel_fn: Callable[[str, str, str], bool],
        pause_slot1_fn: Callable[[float], None] | None = None,
        is_busy_fn: Callable[[], tuple[bool, str]] | None = None,
        brain_ready_fn: Callable[[], bool] | None = None,
        port: int = 11440,
    ) -> None:
        self.resident = resident
        self.llama_url = llama_url.rstrip("/")
        self._identity_fn = identity_fn
        self._log_fuel_fn = log_fuel_fn
        self._pause_slot1_fn = pause_slot1_fn
        self._is_busy_fn = is_busy_fn
        self._brain_ready_fn = brain_ready_fn
        self.port = port

        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._session_epoch: int = 0

        # Always start strictly OFF!
        self.watch_enabled: bool = False
        self.bridge_enabled: bool = False
        self.auto_speak: bool = False
        self.profile: str = "generic"
        self.game_title: str = GAME_PROFILES["generic"]["default_title"]
        self.interval_s: int = 8
        self.diff_threshold_pct: float = 2.5

        self._reset_session_unlocked()

    def _reset_session_unlocked(self) -> None:
        self._session_epoch += 1
        self.session_started_cet: str = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")
        self.session_started_ts: float = time.time()
        self._last_thumb: list[int] | None = None
        self.last_frame_preview: str = ""
        self.last_diff_pct: float = 0.0
        self.black_frame_warning: bool = False
        self.watch_ticks: int = 0
        self.watch_skipped_static: int = 0
        self.watch_log: list[dict[str, Any]] = []
        self.current_order: str = "IDLE"
        self.current_target: str = ""
        self.current_emotion: str = "curious"
        self.order_seq: int = 0
        self.order_history: list[dict[str, Any]] = []
        self.counters: dict[str, int] = {}
        self.highlights: list[dict[str, Any]] = []
        self.last_saved_cet: str = ""
        self._last_saved_sig: tuple[int, int, int, str] | None = None
        self.last_latency_ms: float = 0.0

    def pause_for_sleep_or_visit(self, wait_s: float = 2.0) -> None:
        """Disable live Watch-Game and briefly wait for any in-flight Slot 1 game call before killing llama-server."""
        with self._lock:
            self.watch_enabled = False
        if self._infer_lock.acquire(timeout=wait_s):
            self._infer_lock.release()

    def _check_brain_available(self) -> tuple[bool, int, str]:
        if self._is_busy_fn is not None:
            busy, reason = self._is_busy_fn()
            if busy:
                return False, 503, reason
        if self._brain_ready_fn is not None:
            try:
                if not self._brain_ready_fn():
                    return False, 503, "Copper's brain is resting (0 MiB). Click '☀ Wake Brain' in Observatory first."
            except Exception:
                return False, 503, "Copper's brain is resting or still waking up."
        return True, 200, ""

    def configure(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "watch_enabled" in payload:
                self.watch_enabled = bool(payload["watch_enabled"])
            if "bridge_enabled" in payload:
                self.bridge_enabled = bool(payload["bridge_enabled"])
            if "auto_speak" in payload:
                self.auto_speak = bool(payload["auto_speak"])
            if "profile" in payload:
                prof = str(payload["profile"] or "generic").strip().lower()
                if prof not in GAME_PROFILES:
                    return {"ok": False, "error": f"Unknown game profile: {prof!r}"}
                old_default = GAME_PROFILES[self.profile]["default_title"]
                self.profile = prof
                if not payload.get("game_title") and (not self.game_title or self.game_title == old_default):
                    self.game_title = GAME_PROFILES[prof]["default_title"]
            if "game_title" in payload:
                gt = _clean_text(payload["game_title"], max_len=64)
                if gt:
                    self.game_title = gt
            if "interval_s" in payload:
                try:
                    self.interval_s = max(4, min(30, int(payload["interval_s"])))
                except Exception:
                    return {"ok": False, "error": "Invalid interval_s (must be 4..30)."}
            if "diff_threshold_pct" in payload:
                try:
                    self.diff_threshold_pct = round(max(0.5, min(25.0, float(payload["diff_threshold_pct"]))), 2)
                except Exception:
                    return {"ok": False, "error": "Invalid diff_threshold_pct (must be 0.5..25.0)."}
            if payload.get("reset_session"):
                self._reset_session_unlocked()
            return {"ok": True, **self._status_unlocked()}

    def _status_unlocked(self, vram_free_mib: int | None = None) -> dict[str, Any]:
        prof_cfg = GAME_PROFILES.get(self.profile, GAME_PROFILES["generic"])
        vram_tip = ""
        if vram_free_mib is not None:
            if vram_free_mib >= 4000:
                vram_tip = f"{vram_free_mib} MiB free · Good for Indie, Minecraft, Skyrim Med, or GTA V Normal alongside Copper."
            elif vram_free_mib >= 2200:
                vram_tip = f"{vram_free_mib} MiB free · Best for 2D/Indie/Strategy/Minecraft (lower 3D textures to avoid spill)."
            elif vram_free_mib > 0:
                vram_tip = f"{vram_free_mib} MiB free · Tight VRAM! Keep games light or run heavy AAA on another machine + /cam."
        return {
            "watch_enabled": self.watch_enabled,
            "bridge_enabled": self.bridge_enabled,
            "auto_speak": self.auto_speak,
            "profile": self.profile,
            "profile_label": prof_cfg["label"],
            "profiles": {k: {"label": v["label"], "allowed_actions": v["allowed_actions"]} for k, v in GAME_PROFILES.items()},
            "game_title": self.game_title,
            "interval_s": self.interval_s,
            "diff_threshold_pct": self.diff_threshold_pct,
            "session_started_cet": self.session_started_cet,
            "session_minutes": round(max(0.0, (time.time() - self.session_started_ts) / 60.0), 1),
            "watch_ticks": self.watch_ticks,
            "watch_skipped_static": self.watch_skipped_static,
            "last_diff_pct": self.last_diff_pct,
            "black_frame_warning": self.black_frame_warning,
            "last_frame_preview": self.last_frame_preview,
            "watch_log": list(self.watch_log[-14:]),
            "current_order": self.current_order,
            "current_target": self.current_target,
            "current_emotion": self.current_emotion,
            "order_seq": self.order_seq,
            "order_history": list(self.order_history[-16:]),
            "counters": dict(self.counters),
            "highlights": list(self.highlights[-12:]),
            "last_saved_cet": self.last_saved_cet,
            "last_latency_ms": self.last_latency_ms,
            "vram_tip": vram_tip,
            "bridge_endpoints": {
                "structured_step": f"http://127.0.0.1:{self.port}/pantheon/game/step",
                "openai_compat_base": f"http://127.0.0.1:{self.port}/pantheon/game/v1",
                "tts_endpoint": f"http://127.0.0.1:{self.port}/pantheon/tts",
                "model_name": self.resident.lower(),
            },
        }

    def status(self, vram_free_mib: int | None = None) -> dict[str, Any]:
        with self._lock:
            return self._status_unlocked(vram_free_mib=vram_free_mib)

    def build_chat_context_hint(self) -> str:
        """Compact ephemeral hint for Main Chat / Voice Call when an active gaming session is running."""
        with self._lock:
            if not (self.watch_enabled or self.bridge_enabled):
                return ""
            if not self.watch_log and not self.order_history:
                return ""
            parts = [f"[ACTIVE GAME SESSION · {self.game_title} ({self.profile})]"]
            if self.order_history:
                last_o = self.order_history[-1]
                parts.append(f"Latest in-game action: [{last_o['action']}] {last_o['dialogue'][:140]}")
            elif self.watch_log:
                last_w = self.watch_log[-1]
                parts.append(f"Latest watched screen reaction: {last_w['commentary'][:140]}")
            return "\n".join(parts)[:280]

    def pin_highlight(self, note: str = "") -> dict[str, Any]:
        with self._lock:
            clean_note = _clean_text(note, max_len=280)
            if not clean_note:
                if self.order_history:
                    last = self.order_history[-1]
                    clean_note = f"[{last['action']}] {last['dialogue']}"
                elif self.watch_log:
                    last = self.watch_log[-1]
                    clean_note = last["commentary"]
                else:
                    return {"ok": False, "error": "Nothing to highlight yet — add a note or let Copper react first."}
            entry = {
                "time_cet": datetime.now(CET).strftime("%H:%M:%S"),
                "game": self.game_title,
                "note": clean_note,
            }
            self.highlights.append(entry)
            self.highlights = self.highlights[-24:]
            return {"ok": True, "highlight": entry, "highlights_count": len(self.highlights)}

    def save_session_memory(self, summary_note: str = "", reset_after: bool = False) -> tuple[int, dict[str, Any]]:
        """Compile the active gaming session into ONE compact episodic memory in `daily_fuel.jsonl`.
        Blocked during active Sleep Consolidation so saved fuel is never silently lost to `fuel_archive/`.
        """
        if self._is_busy_fn is not None:
            busy, reason = self._is_busy_fn()
            if busy and "sleeping" in reason.lower():
                return 409, {"ok": False, "error": f"Cannot save game fuel while sleep is archiving daily_fuel.jsonl ({reason}). Try right after sleep finishes!"}

        with self._lock:
            title = self.game_title or "Game"
            mins = round(max(0.1, (time.time() - self.session_started_ts) / 60.0), 1)
            extra = _clean_text(summary_note, max_len=320)
            if not extra and not self.highlights and not self.watch_log and not self.order_history:
                return 400, {"ok": False, "error": "No gaming moments recorded in this session yet."}

            sig = (self.order_seq, self.watch_ticks, len(self.highlights), extra)
            if self._last_saved_sig == sig and not reset_after:
                return 200, {
                    "ok": True,
                    "duplicate_skipped": True,
                    "saved_cet": self.last_saved_cet,
                    "game": title,
                    "source": "game_session",
                    "message": "Already saved this exact game session state.",
                }

            lines_u = [f"We played {title} together ({mins} min, profile: {self.profile})."]
            if self.counters:
                c_str = ", ".join(f"{k}={v}" for k, v in list(self.counters.items())[:8])
                lines_u.append(f"Session stats: {c_str}.")
            if extra:
                lines_u.append(f"G's note: {extra}")

            lines_a: list[str] = [f"Shared gaming session with G in {title}:"]
            if self.highlights:
                lines_a.append("Key highlights:")
                for h in self.highlights[-8:]:
                    lines_a.append(f"- ({h['time_cet']}) {h['note']}")
            if self.order_history:
                lines_a.append("Recent in-game companion moments:")
                for o in self.order_history[-5:]:
                    tgt = f" -> {o['target']}" if o.get("target") else ""
                    lines_a.append(f"- [{o['action']}{tgt}] {o['dialogue']}")
            if self.watch_log:
                lines_a.append("Notable reactions while watching:")
                for w in self.watch_log[-5:]:
                    lines_a.append(f"- ({w['time_cet']}) {w['commentary']}")

            user_txt = " ".join(lines_u)
            asst_txt = "\n".join(lines_a)
            epoch_snap = self._session_epoch

        # Perform disk append outside the state lock and verify write succeeded!
        wrote_ok = bool(self._log_fuel_fn(user_txt, asst_txt, "game_session"))
        if not wrote_ok:
            return 500, {"ok": False, "error": "Failed to write game session digest to daily_fuel.jsonl."}

        saved_cet = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")
        with self._lock:
            if self._session_epoch == epoch_snap:
                if reset_after:
                    self._reset_session_unlocked()
                else:
                    self._last_saved_sig = sig
                self.last_saved_cet = saved_cet

        return 200, {
            "ok": True,
            "saved_cet": saved_cet,
            "game": title,
            "source": "game_session",
            "summary_preview": asst_txt[:420],
        }

    def _call_llama_fast(self, messages: list[dict[str, Any]], max_tokens: int = 200, temperature: float = 0.65) -> tuple[str, float]:
        """Fast-mode inference strictly on Slot 1 so Slot 0 Main Chat / Voice Call KV cache stays 100% warm."""
        payload = {
            "model": self.resident.lower(),
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "id_slot": 1,
            "stop": ["<end_of_turn>"],
            "reasoning_budget": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.monotonic()
        req = urllib.request.Request(
            f"{self.llama_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
        txt = str((((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
        return txt, dt_ms

    def watch_tick(
        self,
        *,
        force: bool = False,
        user_note: str = "",
        frame_data_url: str = "",
        minimize_fn: Callable[[int], bool] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Level 1 — Watch-Game Co-Pilot tick (Slot 1, perceptual diff gated, black-frame aware)."""
        ok_br, br_code, br_err = self._check_brain_available()
        if not ok_br:
            return br_code, {"ok": False, "error": br_err}

        with self._lock:
            if not self.watch_enabled and not force:
                return 403, {"ok": False, "error": "Level 1 Watch-Game is OFF. Enable it in the Game Dock tab or use Look Now."}
            game_title = self.game_title
            prof = self.profile
            prof_cfg = GAME_PROFILES.get(prof, GAME_PROFILES["generic"])
            diff_thresh = self.diff_threshold_pct
            prev_thumb = self._last_thumb
            recent_comments = [w["commentary"] for w in self.watch_log[-4:]]
            epoch_snap = self._session_epoch

        if not self._infer_lock.acquire(blocking=False):
            return 200, {"ok": True, "busy": True, "skipped": True, "reason": "Copper is still reacting to the previous frame."}

        try:
            clean_note = _clean_text(user_note, max_len=360)
            if frame_data_url:
                ok_img, data_url, cur_thumb, preview, img_err = _decode_and_normalize_image(frame_data_url, max_dim=1024, quality=72)
                if not ok_img:
                    return 400, {"ok": False, "error": img_err}
            else:
                was_min = False
                if force and minimize_fn is not None:
                    was_min = bool(minimize_fn(6))  # SW_MINIMIZE strictly on manual Look Now
                    if was_min:
                        time.sleep(0.24)
                try:
                    ok_cap, data_url, cur_thumb, preview, cap_info = capture_game_frame(max_dim=1024, quality=72)
                finally:
                    if was_min and minimize_fn is not None:
                        minimize_fn(9)  # SW_RESTORE
                if not ok_cap:
                    return 500, {"ok": False, "error": cap_info}

            # Detect Exclusive-Fullscreen pure-black GDI capture!
            is_black = bool(cur_thumb) and max(cur_thumb) <= 3
            if is_black:
                with self._lock:
                    if self._session_epoch == epoch_snap:
                        self.black_frame_warning = True
                if not force:
                    return 200, {
                        "ok": True,
                        "black_frame": True,
                        "skipped_static": True,
                        "warning": "Black frame captured — switch game to Borderless Windowed mode so Copper can see it.",
                    }

            diff_val = frame_diff_pct(prev_thumb, cur_thumb)

            # Smart static-screen skip (0% GPU on pause/AFK menus!)
            if not force and not clean_note and cur_thumb and diff_val < diff_thresh:
                with self._lock:
                    if self._session_epoch == epoch_snap:
                        self.watch_skipped_static += 1
                        self.last_diff_pct = diff_val
                        self.black_frame_warning = False
                return 200, {
                    "ok": True,
                    "skipped_static": True,
                    "diff_pct": diff_val,
                    "threshold_pct": diff_thresh,
                }

            if self._pause_slot1_fn is not None:
                try:
                    self._pause_slot1_fn(1.5)
                except Exception:
                    pass

            id_short = (self._identity_fn() or "")[:900]
            sys_prompt = (
                f"[IDENTITY SEED]\n{id_short}\n\n"
                f"[GAME CO-PILOT MODE — LEVEL 1 WATCHING SCREEN]\n"
                f"You are watching G play {game_title} live right beside him. {prof_cfg['style_hint']}\n"
                "Do NOT emit any [TOOL:...] tags. Keep commentary punchy, natural, and short (1–2 sentences max!).\n"
                "Return ONLY valid JSON with keys:\n"
                '{"comment_worthy": true/false, "commentary": "short live reaction", '
                '"emotion": "excited|curious|amused|tense|calm|impressed", "highlight": true/false}\n'
                "Set comment_worthy=false ONLY if the screen is a boring blank menu/loading screen and G did not ask anything."
            )
            recent_ctx = ("\nYour recent reactions (do not repeat yourself): " + " | ".join(recent_comments)) if recent_comments else ""
            u_text = (
                f"G says while playing {game_title}: {clean_note}{recent_ctx}"
                if clean_note
                else f"Live game frame from {game_title} (screen changed by {diff_val}%). React briefly if interesting.{recent_ctx}"
            )
            messages = [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": u_text},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ]

            try:
                raw_reply, dt_ms = self._call_llama_fast(messages, max_tokens=200, temperature=0.72)
            except urllib.error.HTTPError as exc:
                return 502, {"ok": False, "error": f"Upstream llama-server rejected game frame (HTTP {exc.code})."}
            except Exception as exc:
                return 502, {"ok": False, "error": f"Copper's brain is not awake ({exc})."}

            parsed = _extract_json_obj(raw_reply)
            if parsed:
                worthy = bool(parsed.get("comment_worthy", True)) or bool(force) or bool(clean_note)
                commentary = _clean_text(parsed.get("commentary") or "", max_len=360)
                emotion = _clean_text(parsed.get("emotion") or "curious", max_len=24).lower() or "curious"
                is_hl = bool(parsed.get("highlight", False))
            else:
                w_ov, commentary = _salvage_json_reply(raw_reply, "commentary")
                worthy = (bool(w_ov) if w_ov is not None else True) or bool(force) or bool(clean_note)
                if not commentary:
                    worthy = False
                emotion = "curious"
                is_hl = False

            entry = {
                "time_cet": datetime.now(CET).strftime("%H:%M:%S"),
                "game": game_title,
                "commentary": commentary,
                "emotion": emotion,
                "diff_pct": diff_val,
                "latency_ms": dt_ms,
                "user_note": clean_note,
                "highlight": is_hl,
            }
            speak_now = False
            with self._lock:
                if self._session_epoch == epoch_snap:
                    still_watch = self.watch_enabled
                    speak_now = self.auto_speak and (still_watch or force) and worthy and bool(commentary)
                    self.black_frame_warning = is_black
                    if cur_thumb and not is_black:
                        self._last_thumb = cur_thumb
                    self.last_diff_pct = diff_val
                    if preview:
                        self.last_frame_preview = preview
                    self.watch_ticks += 1
                    self.last_latency_ms = dt_ms
                    if worthy and commentary:
                        self.watch_log.append(entry)
                        self.watch_log = self.watch_log[-24:]
                        self.current_emotion = emotion
                        if is_hl:
                            self.highlights.append({
                                "time_cet": entry["time_cet"],
                                "game": game_title,
                                "note": commentary[:240],
                            })
                            self.highlights = self.highlights[-24:]

            return 200, {
                "ok": True,
                "comment_worthy": worthy,
                "commentary": commentary if worthy else "",
                "emotion": emotion,
                "highlight": is_hl,
                "black_frame": is_black,
                "diff_pct": diff_val,
                "latency_ms": dt_ms,
                "auto_speak": speak_now,
                "preview": preview,
            }
        finally:
            self._infer_lock.release()

    def handle_bridge_step(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Level 2 — Structured In-Game Companion Bridge (Minecraft Mineflayer / GTA V ScriptHookV / Custom)."""
        ok_br, br_code, br_err = self._check_brain_available()
        if not ok_br:
            return br_code, {"ok": False, "error": br_err}

        with self._lock:
            if not self.bridge_enabled:
                return 403, {
                    "ok": False,
                    "error": "Level 2 In-Game Bridge is OFF. Toggle it ON in Copper Desktop -> Dock -> Game tab first.",
                }
            active_profile = self.profile
            active_title = self.game_title
            recent_orders = list(self.order_history[-6:])
            epoch_snap = self._session_epoch

        req_game = str(payload.get("game") or active_profile).strip().lower()
        if req_game in GAME_PROFILES:
            prof_key = req_game
            game_title = _clean_text(payload.get("game_title") or GAME_PROFILES[prof_key]["default_title"], max_len=64)
        else:
            prof_key = active_profile
            game_title = _clean_text(payload.get("game_title") or payload.get("game") or active_title, max_len=64)

        prof_cfg = GAME_PROFILES.get(prof_key, GAME_PROFILES["generic"])
        allowed_actions = _sanitize_actions(payload.get("allowed_actions"), prof_cfg["allowed_actions"])
        player_speech = _clean_text(payload.get("player_speech") or payload.get("message") or "", max_len=500)

        raw_state = payload.get("state")
        if isinstance(raw_state, dict):
            state_str = _clean_text(json.dumps(raw_state, ensure_ascii=False), max_len=1800)
        elif raw_state is not None:
            state_str = _clean_text(raw_state, max_len=1800)
        else:
            state_str = "{}"

        # Optional game POV screenshot: decode, pixel-bomb guard <= 16 MP, resize <= 1024px!
        shot_raw = str(payload.get("screenshot_b64") or "").strip()
        shot_norm = ""
        preview = ""
        if shot_raw:
            ok_img, shot_norm, _, preview, img_err = _decode_and_normalize_image(shot_raw, max_dim=1024, quality=72)
            if not ok_img:
                return 400, {"ok": False, "error": img_err}

        # Optional numeric HUD counters (reject bools, clamp range, cap total keys at 16)
        raw_counters = payload.get("counters")
        clean_counters: dict[str, int] = {}
        if isinstance(raw_counters, dict):
            for ck, cv in list(raw_counters.items())[:10]:
                if isinstance(cv, bool):
                    continue
                k_clean = re.sub(r"[^a-zA-Z0-9_ ]", "", str(ck or ""))[:24].strip()
                if k_clean:
                    try:
                        val_i = max(-1_000_000_000, min(1_000_000_000, int(cv)))
                        clean_counters[k_clean] = val_i
                    except Exception:
                        pass

        if not self._infer_lock.acquire(blocking=False):
            return 429, {"ok": False, "busy": True, "error": "Copper is currently finishing the previous game step."}

        try:
            if self._pause_slot1_fn is not None:
                try:
                    self._pause_slot1_fn(1.5)
                except Exception:
                    pass

            id_short = (self._identity_fn() or "")[:900]
            hist_lines = [f"- ({o['time_cet']}) [{o['action']}] {o['dialogue']}" for o in recent_orders]
            hist_block = ("\nRecent companion orders:\n" + "\n".join(hist_lines)) if hist_lines else ""

            sys_prompt = (
                f"[IDENTITY SEED]\n{id_short}\n\n"
                f"[IN-GAME COMPANION MODE — LEVEL 2 BODY BRIDGE · {game_title}]\n"
                f"{prof_cfg['style_hint']}\n"
                "You are currently embodied as an in-game companion beside G. Do NOT emit any [TOOL:...] tags.\n"
                f"Allowed high-level actions (MUST pick EXACTLY ONE from this list): {', '.join(allowed_actions)}\n"
                "Return ONLY valid JSON with keys:\n"
                '{"dialogue": "1-2 short natural spoken sentences to G", '
                '"action": "<ONE_ALLOWED_ACTION>", '
                '"target": "optional short target name or empty string", '
                '"emotion": "excited|focused|amused|alert|calm|proud", '
                '"highlight": true/false}'
                f"{hist_block}"
            )
            u_text = (
                f"Game: {game_title}\n"
                f"Live Game State: {state_str}\n"
                + (f"G says: {player_speech}" if player_speech else "Decide your next brief in-game reaction and action.")
            )
            u_content: Any = (
                [{"type": "text", "text": u_text}, {"type": "image_url", "image_url": {"url": shot_norm}}]
                if shot_norm
                else u_text
            )
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": u_content},
            ]

            try:
                raw_reply, dt_ms = self._call_llama_fast(messages, max_tokens=220, temperature=0.62)
            except urllib.error.HTTPError as exc:
                return 502, {"ok": False, "error": f"Upstream llama-server rejected game step (HTTP {exc.code})."}
            except Exception as exc:
                return 502, {"ok": False, "error": f"Copper's brain is not awake ({exc})."}

            parsed = _extract_json_obj(raw_reply)
            safe_default = "FOLLOW" if "FOLLOW" in allowed_actions else ("IDLE" if "IDLE" in allowed_actions else allowed_actions[0])
            if parsed:
                raw_act = re.sub(r"[^A-Z0-9_]", "_", str(parsed.get("action") or "").strip().upper())
                action = raw_act if raw_act in allowed_actions else safe_default
                dialogue = _clean_text(parsed.get("dialogue") or "", max_len=360)
                target = _clean_text(parsed.get("target") or "", max_len=64)
                emotion = _clean_text(parsed.get("emotion") or "focused", max_len=24).lower() or "focused"
                is_hl = bool(parsed.get("highlight", False))
            else:
                _, dialogue = _salvage_json_reply(raw_reply, "dialogue")
                action = safe_default
                target = ""
                emotion = "focused"
                is_hl = False

            seq = 0
            with self._lock:
                if self._session_epoch == epoch_snap:
                    self.game_title = game_title
                    self.order_seq += 1
                    seq = self.order_seq
                    self.current_order = action
                    self.current_target = target
                    self.current_emotion = emotion
                    self.last_latency_ms = dt_ms
                    if preview:
                        self.last_frame_preview = preview
                    if clean_counters:
                        for ck, cv in clean_counters.items():
                            if ck in self.counters or len(self.counters) < 16:
                                self.counters[ck] = cv
                    rec = {
                        "seq": seq,
                        "time_cet": datetime.now(CET).strftime("%H:%M:%S"),
                        "game": game_title,
                        "action": action,
                        "target": target,
                        "dialogue": dialogue,
                        "emotion": emotion,
                        "player_speech": player_speech,
                        "latency_ms": dt_ms,
                    }
                    self.order_history.append(rec)
                    self.order_history = self.order_history[-24:]
                    if is_hl and dialogue:
                        self.highlights.append({
                            "time_cet": rec["time_cet"],
                            "game": game_title,
                            "note": f"[{action}] {dialogue[:220]}",
                        })
                        self.highlights = self.highlights[-24:]

            return 200, {
                "ok": True,
                "order_seq": seq,
                "game": game_title,
                "dialogue": dialogue,
                "action": action,
                "target": target,
                "emotion": emotion,
                "highlight": is_hl,
                "allowed_actions": allowed_actions,
                "latency_ms": dt_ms,
            }
        finally:
            self._infer_lock.release()

    def handle_openai_compat(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Level 2B — Dedicated Loopback-Only OpenAI `/pantheon/game/v1/chat/completions` Drop-In
        for Skyrim Mantella / CHIM & Minecraft Mindcraft:
          - Strictly enforces `bridge_enabled == True`
          - Forces Slot 1 + Fast mode (`reasoning_budget=0`, `enable_thinking=False`) so NPCs NEVER return empty `content: ""`
          - ZERO `daily_fuel.jsonl` spam, ZERO `[TOOL:...]` execution, ZERO web search, ZERO Slot 1 curiosity spawn
          - Feeds replies cleanly into Level 2 live HUD (`order_history`, `order_seq`).
        """
        ok_br, br_code, br_err = self._check_brain_available()
        if not ok_br:
            return br_code, {"error": {"message": br_err, "type": "server_error"}}

        with self._lock:
            if not self.bridge_enabled:
                return 403, {
                    "error": {
                        "message": "Level 2 In-Game Bridge is OFF. Toggle it ON in Copper Desktop -> Dock -> Game tab first.",
                        "type": "permission_error",
                    }
                }
            game_title = self.game_title
            epoch_snap = self._session_epoch

        raw_msgs = body.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            return 400, {"error": {"message": "Missing or empty `messages` list.", "type": "invalid_request_error"}}

        # Sanitize messages (strip any injected [TOOL:...] & validate optional images)
        clean_msgs: list[dict[str, Any]] = []
        last_user_txt = ""
        for m in raw_msgs[-24:]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user").strip().lower()
            if role == "developer":
                role = "system"
            if role not in ("system", "user", "assistant"):
                role = "user"
            content = m.get("content")
            if isinstance(content, list):
                parts: list[dict[str, Any]] = []
                for p in content[:4]:
                    if not isinstance(p, dict):
                        continue
                    ptype = str(p.get("type") or "")
                    if ptype == "text":
                        t = _clean_text(p.get("text") or "", max_len=12000 if role == "system" else 2400, preserve_indent=True)
                        if t:
                            parts.append({"type": "text", "text": t})
                            if role == "user":
                                last_user_txt = t
                    elif ptype == "image_url":
                        raw_iu = p.get("image_url")
                        u = str(raw_iu.get("url") if isinstance(raw_iu, dict) else (raw_iu or "")).strip()
                        ok_i, norm_u, _, _, img_err = _decode_and_normalize_image(u, max_dim=1024, quality=72)
                        if not ok_i:
                            return 400, {"error": {"message": img_err, "type": "invalid_request_error"}}
                        parts.append({"type": "image_url", "image_url": {"url": norm_u}})
                if parts:
                    clean_msgs.append({"role": role, "content": parts})
            else:
                t = _clean_text(content or "", max_len=12000 if role == "system" else 4000, preserve_indent=True)
                if t:
                    clean_msgs.append({"role": role, "content": t})
                    if role == "user":
                        last_user_txt = t

        if not clean_msgs:
            return 400, {"error": {"message": "No valid messages provided.", "type": "invalid_request_error"}}

        # Wait briefly (up to 3s) for any preceding mod turn so multi-NPC mods don't spuriously 429
        if not self._infer_lock.acquire(timeout=3.0):
            return 429, {"error": {"message": "Copper game bridge is busy with a previous turn.", "type": "rate_limit_error"}}

        try:
            if self._pause_slot1_fn is not None:
                try:
                    self._pause_slot1_fn(1.5)
                except Exception:
                    pass

            try:
                max_tok = max(32, min(1024, int(body.get("max_tokens") or 220)))
            except Exception:
                max_tok = 220
            try:
                temp = max(0.0, min(1.5, float(body.get("temperature", 0.72))))
            except Exception:
                temp = 0.72

            fwd_stops = ["<end_of_turn>"]
            if isinstance(body.get("stop"), list):
                for s in body["stop"][:4]:
                    if isinstance(s, str) and s and s not in fwd_stops:
                        fwd_stops.append(s)
            elif isinstance(body.get("stop"), str) and body["stop"]:
                fwd_stops.append(body["stop"])

            fwd = {
                "model": self.resident.lower(),
                "messages": clean_msgs,
                "temperature": temp,
                "max_tokens": max_tok,
                "stream": False,
                "id_slot": 1,
                "stop": fwd_stops,
                "reasoning_budget": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            t0 = time.monotonic()
            req = urllib.request.Request(
                f"{self.llama_url}/v1/chat/completions",
                data=json.dumps(fwd).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                return 502, {"error": {"message": f"Upstream llama-server error (HTTP {exc.code}).", "type": "server_error"}}
            except Exception as exc:
                return 502, {"error": {"message": f"Copper's brain is not awake ({exc}).", "type": "server_error"}}

            dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
            ch0 = (resp_data.get("choices") or [{}])[0]
            msg0 = ch0.get("message") or {}
            clean_reply = _clean_text(msg0.get("content") or "", max_len=2400, preserve_indent=True)
            msg0["content"] = clean_reply
            msg0.pop("reasoning_content", None)

            with self._lock:
                if self._session_epoch == epoch_snap and clean_reply:
                    self.order_seq += 1
                    self.current_order = "TALK"
                    self.current_target = "in_game_mod"
                    self.current_emotion = "engaged"
                    self.last_latency_ms = dt_ms
                    self.order_history.append({
                        "seq": self.order_seq,
                        "time_cet": datetime.now(CET).strftime("%H:%M:%S"),
                        "game": game_title,
                        "action": "TALK",
                        "target": "openai_mod",
                        "dialogue": clean_reply[:300],
                        "emotion": "engaged",
                        "player_speech": last_user_txt[:200],
                        "latency_ms": dt_ms,
                    })
                    self.order_history = self.order_history[-24:]

            return 200, resp_data
        finally:
            self._infer_lock.release()
