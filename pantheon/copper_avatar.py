#!/usr/bin/env python3
"""
Copper Floating Desktop Companion Avatar (`copper_avatar.py`)
Always-on-top, borderless, draggable native Windows desktop overlay (0 MiB GPU VRAM).

Features:
  - 3 live switchable Copper skins:
      1. `chibi`   — Lumina-style Chibi Copper (4 expressions: Idle / Listening / Thinking / Speaking)
      2. `owl`     — Copperplate Clockwork Studio Owl (4 expressions: Idle / Listening / Thinking / Speaking)
      3. `mandala` — Living Rotating Copper Mandala Orb (audio-reactive concentric rings & sparks)
  - Floating comic speech bubbles above (or below near top edge) her head:
      Win32 WS_EX_NOACTIVATE (never steals focus from games, X compose box, or editors!),
      scrollable, hover-pauses fade, zero invisible click traps.
  - Compact hover/click control bar + Right-Click menu:
      - Call / Hang Up (hands-free Voice Call via Copper's ~240ms Stage 4c Native Ears + auto-VAD + 0.35s echo guard)
      - Mute / Unmute (pauses mic & immediately silences TTS via thread-affine Win32 MCI worker)
      - Look at Screen (captures active monitor cleanly -> Vision commentary aloud; tools disabled & fuel isolated)
      - Quick Ask (1-line inline chat pill without un-minimizing Copper Desktop)
      - TTS ON/OFF, Skin Switcher, Size (S/M/L), Restore Full App (preserves maximized state), Hide Avatar
  - Full Per-Monitor High-DPI awareness, multi-monitor drag support, and instant parent-PID exit watchdog.
"""

from __future__ import annotations

import argparse
import base64
import collections
import ctypes
from ctypes import wintypes
import gc
import io
import json
import math
import os
import queue
import re
import signal
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

# Enable Per-Monitor High-DPI awareness BEFORE creating tk.Tk() so sprites, fonts & multi-monitor coords stay razor-sharp!
if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

import numpy as np
from PIL import Image, ImageDraw, ImageGrab, ImageTk
import tkinter as tk

try:
    import sounddevice as sd
except Exception:
    sd = None

PANTHEON_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PANTHEON_DIR / "assets"
AVATAR_ASSETS_DIR = ASSETS_DIR / "avatar"
if str(PANTHEON_DIR) not in sys.path:
    sys.path.insert(0, str(PANTHEON_DIR))
try:
    import desktop_audio
except Exception:
    desktop_audio = None  # type: ignore[assignment]

# Rare dark chroma key for borderless Windows transparency (sprite pixels are clamped away from this RGB)
TRANS_KEY = "#010203"
TRANS_RGB = (1, 2, 3)

BG_CARD = "#161210"
BG_PANEL = "#1d1714"
BG_BTN = "#241d19"
BG_BTN_HOV = "#322620"
BORDER_CU = "#d98254"
BORDER_DIM = "#3c2e26"
TEXT_MAIN = "#f2e8e1"
TEXT_MUTED = "#a39387"
ACCENT_LIVE = "#d9534f"
ACCENT_LISTEN = "#78c48b"
ACCENT_THINK = "#f0b45c"
ACCENT_MUTE = "#c7854b"

SKINS_ORDER = ("chibi", "owl", "mandala")
SKIN_LABELS = {
    "chibi": "Chibi Copper",
    "owl": "Clockwork Owl",
    "mandala": "Mandala Orb",
}
VALID_SIZES = (150, 190, 240, 300)
LEGACY_SIZE_MAP = {120: 150, 152: 190, 192: 240}
DEFAULT_AVATAR_SIZE = 190


# ---------- Win32 Multi-Monitor, DPI, Z-Order & Process Helpers ----------
class _RECT(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG), ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", _RECT), ("rcWork", _RECT), ("dwFlags", wintypes.DWORD)]


# Declare Win32 ctypes argtypes/restype ONCE at module load (thread-safe across all worker threads!)
_WIN_ENUM_PROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM) if sys.platform == "win32" else None
if sys.platform == "win32":
    try:
        _U32 = ctypes.windll.user32
        _K32 = ctypes.windll.kernel32
        _U32.GetSystemMetrics.argtypes = [ctypes.c_int]
        _U32.GetSystemMetrics.restype = ctypes.c_int
        _U32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
        _U32.MonitorFromPoint.restype = wintypes.HANDLE
        _U32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        _U32.MonitorFromWindow.restype = wintypes.HANDLE
        _U32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MONITORINFO)]
        _U32.GetMonitorInfoW.restype = wintypes.BOOL
        _U32.GetForegroundWindow.argtypes = []
        _U32.GetForegroundWindow.restype = wintypes.HWND
        _U32.GetParent.argtypes = [wintypes.HWND]
        _U32.GetParent.restype = wintypes.HWND
        _U32.SetWindowPos.argtypes = [
            wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, wintypes.UINT,
        ]
        _U32.SetWindowPos.restype = wintypes.BOOL
        _U32.AllowSetForegroundWindow.argtypes = [wintypes.DWORD]
        _U32.AllowSetForegroundWindow.restype = wintypes.BOOL
        _U32.IsWindowVisible.argtypes = [wintypes.HWND]
        _U32.IsWindowVisible.restype = wintypes.BOOL
        _U32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        _U32.GetWindowTextLengthW.restype = ctypes.c_int
        _U32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        _U32.GetWindowTextW.restype = ctypes.c_int
        _U32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        _U32.GetClassNameW.restype = ctypes.c_int
        _U32.IsIconic.argtypes = [wintypes.HWND]
        _U32.IsIconic.restype = wintypes.BOOL
        _U32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        _U32.ShowWindow.restype = wintypes.BOOL
        _U32.BringWindowToTop.argtypes = [wintypes.HWND]
        _U32.BringWindowToTop.restype = wintypes.BOOL
        _U32.SetForegroundWindow.argtypes = [wintypes.HWND]
        _U32.SetForegroundWindow.restype = wintypes.BOOL
        _U32.EnumWindows.argtypes = [_WIN_ENUM_PROC, wintypes.LPARAM]
        _U32.EnumWindows.restype = wintypes.BOOL
        _GET_WL = getattr(_U32, "GetWindowLongPtrW", _U32.GetWindowLongW)
        _SET_WL = getattr(_U32, "SetWindowLongPtrW", _U32.SetWindowLongW)
        _GET_WL.argtypes = [wintypes.HWND, ctypes.c_int]
        _GET_WL.restype = ctypes.c_ssize_t
        _SET_WL.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        _SET_WL.restype = ctypes.c_ssize_t
        _K32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        _K32.OpenProcess.restype = wintypes.HANDLE
        _K32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        _K32.GetExitCodeProcess.restype = wintypes.BOOL
        _K32.CloseHandle.argtypes = [wintypes.HANDLE]
        _K32.CloseHandle.restype = wintypes.BOOL
        _K32.GetShortPathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
        _K32.GetShortPathNameW.restype = wintypes.DWORD
        _U32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        _U32.GetWindowThreadProcessId.restype = wintypes.DWORD
        _K32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
        ]
        _K32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    except Exception:
        pass


def _get_virtual_bounds(root: tk.Tk) -> tuple[int, int, int, int]:
    """Return (left, top, right, bottom) across ALL connected monitors."""
    if sys.platform == "win32":
        try:
            u32 = ctypes.windll.user32
            vx = int(u32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN
            vy = int(u32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN
            vw = int(u32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
            vh = int(u32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
            if vw > 0 and vh > 0:
                return vx, vy, vx + vw, vy + vh
        except Exception:
            pass
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


def _get_monitor_rects_at(x: int, y: int, root: tk.Tk | None = None) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return (rcMonitor, rcWork) as (l, t, r, b) for the monitor nearest (x, y). Thread-safe on Win32."""
    if sys.platform == "win32":
        try:
            u32 = ctypes.windll.user32
            pt = wintypes.POINT(int(x), int(y))
            hmon = u32.MonitorFromPoint(pt, 2)  # MONITOR_DEFAULTTONEAREST
            if hmon:
                mi = _MONITORINFO()
                mi.cbSize = ctypes.sizeof(_MONITORINFO)
                if u32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                    rm = (mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right, mi.rcMonitor.bottom)
                    rw = (mi.rcWork.left, mi.rcWork.top, mi.rcWork.right, mi.rcWork.bottom)
                    return rm, rw
        except Exception:
            pass
    sw = root.winfo_screenwidth() if root is not None else 1920
    sh = root.winfo_screenheight() if root is not None else 1080
    return (0, 0, sw, sh), (0, 0, sw, sh - 44)


_LAST_EXTERNAL_WIN_TITLE: str = ""
_LAST_EXTERNAL_FG_HWND: int = 0


def _get_active_monitor_bbox(fallback_x: int, fallback_y: int, root: tk.Tk | None = None) -> tuple[int, int, int, int]:
    """Return rcMonitor (l, t, r, b) of the current external foreground window (ignoring Copper's own overlays)."""
    global _LAST_EXTERNAL_FG_HWND
    if sys.platform == "win32":
        try:
            u32 = ctypes.windll.user32
            fg = int(u32.GetForegroundWindow() or 0)
            target_hwnd = fg
            if fg:
                fg_pid = wintypes.DWORD(0)
                u32.GetWindowThreadProcessId(wintypes.HWND(fg), ctypes.byref(fg_pid))
                if int(fg_pid.value) == os.getpid():
                    target_hwnd = _LAST_EXTERNAL_FG_HWND
                else:
                    _LAST_EXTERNAL_FG_HWND = fg
            if target_hwnd:
                hmon = u32.MonitorFromWindow(wintypes.HWND(target_hwnd), 2)
                if hmon:
                    mi = _MONITORINFO()
                    mi.cbSize = ctypes.sizeof(_MONITORINFO)
                    if u32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                        return (mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right, mi.rcMonitor.bottom)
        except Exception:
            pass
    rm, _ = _get_monitor_rects_at(fallback_x, fallback_y, root)
    return rm


def _get_active_window_title() -> str:
    """Thread-safe Win32 read of the current external foreground window title (e.g. 'Video Title - YouTube'),
    stripping generic browser suffixes cleanly and ignoring all of Copper's own avatar/desktop windows."""
    global _LAST_EXTERNAL_WIN_TITLE, _LAST_EXTERNAL_FG_HWND
    if sys.platform != "win32":
        return ""
    try:
        u32 = ctypes.windll.user32
        fg = u32.GetForegroundWindow()
        if not fg:
            return _LAST_EXTERNAL_WIN_TITLE
        fg_pid = wintypes.DWORD(0)
        u32.GetWindowThreadProcessId(fg, ctypes.byref(fg_pid))
        if int(fg_pid.value) == os.getpid():
            return _LAST_EXTERNAL_WIN_TITLE
        cls_buf = ctypes.create_unicode_buffer(64)
        u32.GetClassNameW(fg, cls_buf, 64)
        if str(cls_buf.value or "") in ("Progman", "WorkerW", "Shell_TrayWnd"):
            _LAST_EXTERNAL_WIN_TITLE = ""
            return ""
        ln = int(u32.GetWindowTextLengthW(fg))
        if ln <= 0:
            return _LAST_EXTERNAL_WIN_TITLE
        buf = ctypes.create_unicode_buffer(min(256, ln + 1))
        u32.GetWindowTextW(fg, buf, len(buf))
        title = str(buf.value or "").strip()
        if not title or any(own in title for own in (
            "Copper Floating Avatar", "Copper Live", "The Bridge · Copper",
            "Copper (Cu)", "Copper · The Bridge", "Pantheon Desktop",
        )):
            return _LAST_EXTERNAL_WIN_TITLE
        _LAST_EXTERNAL_FG_HWND = int(fg)
        title = _strip_browser_chrome_suffix(title)[:140]
        if title:
            _LAST_EXTERNAL_WIN_TITLE = title
        return title
    except Exception:
        return _LAST_EXTERNAL_WIN_TITLE


def _strip_browser_chrome_suffix(raw_title: str) -> str:
    """Strip Edge/Chrome/Firefox/Brave/Opera/Vivaldi window chrome suffixes & tab-count badges cleanly."""
    t = str(raw_title or "").strip()
    if not t:
        return ""
    before = t
    t = re.sub(
        r"\s*(?:and\s+\d+\s+more\s+pages?)?(?:\s+-\s+(?:Personal|Work|Profile\s+\d+|InPrivate|Incognito))?\s+-\s+(?:Google Chrome|Microsoft[\u200b\s]+Edge|Mozilla Firefox|Brave|Opera|Vivaldi)\s*$",
        "",
        t,
        flags=re.IGNORECASE,
    ).strip()
    if t == before:
        for suf in (
            " - Google Chrome",
            " - Microsoft\u200b Edge",
            " - Microsoft Edge",
            " - Mozilla Firefox",
            " - Brave",
            " - Opera",
            " - Vivaldi",
        ):
            if t.endswith(suf):
                t = t[: -len(suf)].strip()
                break
    t = re.sub(r"\s+and\s+\d+\s+more\s+pages?\s*$", "", t, flags=re.IGNORECASE).strip()
    t = re.sub(r"^\(\d+\+?\)\s+", "", t).strip()
    return t


_GENERIC_MEDIA_SHELL_TITLES = frozenset({
    "",
    "youtube music",
    "youtube",
    "home - youtube",
    "subscriptions - youtube",
    "spotify",
    "spotify free",
    "spotify premium",
    "spotify - web player",
    "spotify \u2013 web player",
    "advertisement",
    "soundcloud",
    "tidal",
    "apple music",
    "vlc media player",
    "foobar2000",
    "bandcamp",
    "this audio",
    "watch-together moment",
})


def _is_generic_media_shell_title(title: str) -> bool:
    """Return True when a player/tab title is only an idle/paused app name (e.g. bare 'YouTube Music') with no song/video title."""
    norm = _strip_browser_chrome_suffix(title).strip(" -|·—:\t\r\n").lower()
    return norm in _GENERIC_MEDIA_SHELL_TITLES


def _fmt_mmss(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    return f"{s // 60}:{s % 60:02d}"


def _detect_playing_music_info() -> tuple[str, bool]:
    """Thread-safe Win32 media title detector: returns `(title, is_spotify_desktop)`.
    Reads Spotify Desktop's live 'Artist - Song' title even when minimized/in background,
    and prefers specific playing tab titles over idle/paused generic player shells (e.g. bare 'YouTube Music')."""
    if sys.platform != "win32" or _WIN_ENUM_PROC is None:
        return _get_active_window_title(), False
    spotify_title = ""
    specific_fallback = ""
    generic_fallback = ""
    try:
        u32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        _spotify_idle = frozenset({"spotify", "spotify free", "spotify premium", "advertisement", "spotify - web player"})

        def _enum_cb(hwnd: int, _lp: int) -> bool:
            nonlocal spotify_title, specific_fallback, generic_fallback
            ln = int(u32.GetWindowTextLengthW(hwnd))
            if ln <= 1:
                return True
            buf = ctypes.create_unicode_buffer(min(256, ln + 1))
            u32.GetWindowTextW(hwnd, buf, len(buf))
            title = str(buf.value or "").strip()
            if not title or "Copper Floating Avatar" in title or "Copper (Cu)" in title:
                return True
            pid = wintypes.DWORD(0)
            u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            exe_name = ""
            if pid.value:
                hproc = k32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
                if hproc:
                    try:
                        pbuf = ctypes.create_unicode_buffer(520)
                        plen = wintypes.DWORD(520)
                        if k32.QueryFullProcessImageNameW(hproc, 0, pbuf, ctypes.byref(plen)):
                            exe_name = Path(pbuf.value).name.lower()
                    finally:
                        k32.CloseHandle(hproc)
            if exe_name == "spotify.exe":
                t_low = title.lower()
                if t_low not in _spotify_idle and " - " in title:
                    spotify_title = title[:140]
                    return False  # Found live Spotify track!
            elif (not specific_fallback) and u32.IsWindowVisible(hwnd):
                tl = title.lower()
                for marker in ("youtube music", " - youtube", "soundcloud", "tidal", "apple music", "vlc media player", "foobar2000", "bandcamp"):
                    if marker in tl:
                        cleaned = _strip_browser_chrome_suffix(title)[:140]
                        if cleaned and not _is_generic_media_shell_title(cleaned):
                            specific_fallback = cleaned
                        elif cleaned and not generic_fallback:
                            generic_fallback = cleaned
                        break
            return True

        u32.EnumWindows(_WIN_ENUM_PROC(_enum_cb), 0)
    except Exception:
        pass
    if spotify_title:
        return spotify_title, True
    if specific_fallback:
        return specific_fallback, False
    if generic_fallback:
        return generic_fallback, False
    fg = _get_active_window_title()
    if any(skip in fg for skip in ("Copper (Cu)", "Pantheon Desktop", "Antigravity", "Visual Studio Code")):
        return "", False
    return fg, False


def _detect_playing_music_title() -> str:
    return _detect_playing_music_info()[0]


_MUSIC_TITLE_RE = re.compile(
    r"(?:klasick|hudb|classical|beethoven|mozart|chopin|bach|vivaldi|debussy|tchaikovsky|rachmaninoff|"
    r"symphon|concerto|sonata|nocturne|prelude|orchestr|piano|violin|cello|soundtrack|\bost\b|"
    r"official\s+(?:music\s+)?video|official\s+audio|lyrics|lofi|lo-fi|youtube\s+music|spotify|album|🎼|🎵|🎶)",
    flags=re.IGNORECASE,
)


def _title_looks_like_music(title: str) -> bool:
    return bool(_MUSIC_TITLE_RE.search(title or ""))


_WHISPER_BRACKET_NOISE_RE = re.compile(
    r"[\[\(]\s*(?:music|applause|laughter|cheering|silence|crowd|singing|instrumental|ambient|noise|sighs?|gasps?)[^\]\)]*[\]\)]",
    flags=re.IGNORECASE,
)
_WHISPER_PHANTOM_RE = re.compile(
    r"^(?:"
    r"thank\s+you(?:\s+(?:very|so)\s+much)?(?:\s+for\s+(?:watching|listening))?"
    r"|thanks\s+for\s+(?:watching|listening)"
    r"|(?:please\s+)?(?:like\s+and\s+)?subscribe(?:\s+to\s+my\s+channel)?"
    r"|(?:subtitles?|captions?|translated)\s+(?:by|from)\b.*"
    r"|amara\.org.*"
    r"|copyright\b.*"
    r"|all\s+rights\s+reserved.*"
    r"|you|bye(?:-bye)?|hmm+|uh+|um+|oh+|ah+|music|applause|laughter"
    r")$",
    flags=re.IGNORECASE,
)


def _scrub_audio_repetition(text: str) -> str:
    """Drop degenerate decoding loops (e.g. \"The woman says, 'The woman says...\") before debrief."""
    s = (text or "").strip()
    if not s:
        return ""
    m = re.search(r"(.{6,45}?)(?:\s*\1){2,}", s, flags=re.IGNORECASE)
    if m:
        prefix = s[: m.start()].strip(" ,;:-'\"")
        return prefix if len(prefix) >= 12 else ""
    return s


def _clean_whisper_segments(segments: list[Any], is_music: bool = False) -> str:
    """Filter `faster-whisper` segments against crowd/instrumental/subtitle hallucinations.
    - Rejects high `no_speech_prob`, low `avg_logprob`, high `compression_ratio`, and YouTube subtitle phantoms.
    - In `is_music=True` mode, requires >= 4 real words so stray piano/drum syllables never masquerade as lyrics."""
    max_no_speech = 0.55 if is_music else 0.65
    min_logprob = -0.82 if is_music else -1.05
    max_comp = 2.25
    kept: list[str] = []
    for seg in segments or []:
        nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        alp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
        cmp_r = float(getattr(seg, "compression_ratio", 1.0) or 1.0)
        if nsp > max_no_speech or alp < min_logprob or cmp_r > max_comp:
            continue
        txt = str(getattr(seg, "text", "") or "")
        txt = txt.replace("♪", " ").replace("♫", " ")
        txt = _WHISPER_BRACKET_NOISE_RE.sub(" ", txt)
        txt = re.sub(r"\s{2,}", " ", txt).strip()
        if not txt:
            continue
        core = re.sub(r"^[\W_]+|[\W_]+$", "", txt)
        if not core or _WHISPER_PHANTOM_RE.match(core):
            continue
        kept.append(txt)

    if not kept:
        return ""
    joined = _scrub_audio_repetition(" ".join(kept))
    core_all = re.sub(r"^[\W_]+|[\W_]+$", "", joined)
    if not core_all or _WHISPER_PHANTOM_RE.match(core_all):
        return ""
    words = re.findall(r"\b\w+\b", joined)
    if is_music and len(words) < 4:
        return ""
    if (not is_music) and len(words) < 1:
        return ""
    return joined[:520]


def _wav16k_bytes_to_float32(wav_bytes: bytes) -> np.ndarray:
    """Decode verified 16 kHz mono PCM16 WAV bytes directly to float32 numpy samples (bypasses PyAV `av.open`)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _strip_numeric_dsp(summary: str) -> str:
    """Strip raw lab units like `(223 Hz)` or `(10.7 dB)` so Copper speaks in felt texture, not oscilloscope readouts."""
    s = re.sub(r"\s*\([^)]*(?:Hz|dB)[^)]*\)", "", summary or "", flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", s).strip()


def _extract_feeling_landmarks(notes: list[dict[str, Any]]) -> tuple[str, list[str], list[str]]:
    """Distill raw music chunk acoustics into Copper's #1 Emotional Rhythm guide, #3 Feeling Landmarks,
    and clean non-technical sensory phrasing (zero Hz/dB jargon!)."""
    mus = [n for n in notes if n.get("kind") == "music"]
    if not mus:
        return (
            "Match the piece's natural flow in your cadence.",
            [],
            [],
        )

    dbs = [float(n["rms_db"]) for n in mus if n.get("rms_db") is not None]
    bpms = [int(n["bpm"]) for n in mus if int(n.get("bpm") or 0) > 0]
    trs = [float(n["transient_ratio"]) for n in mus if n.get("transient_ratio") is not None]
    med_db = float(np.median(dbs)) if dbs else -24.0
    med_bpm = float(np.median(bpms)) if bpms else 0.0
    avg_tr = float(np.mean(trs)) if trs else 0.05

    # #1 Emotional Rhythm (mirroring the tempo/cadence!)
    if med_bpm >= 112.0 or avg_tr >= 0.13:
        cadence_guide = (
            "Mirror this track's fast, kinetic, percussive energy in your own cadence: "
            "use shorter, sharper, more breathless sentences that pulse with its momentum."
        )
    elif med_bpm == 0.0 or med_bpm < 82.0 or avg_tr < 0.06:
        cadence_guide = (
            "Mirror this piece's slow, unhurried, breathing stillness in your own cadence: "
            "let your sentences unfold spaciously and fluidly, matching its gravity and poise."
        )
    else:
        cadence_guide = (
            "Mirror this track's steady, flowing tempo in your own cadence: "
            "keep your sentences balanced, warm, and unforced."
        )

    # #3 Feeling Landmarks (peak weight, deepest hush, sharpest emotional pivot!)
    landmarks: list[str] = []
    if len(mus) >= 2 and len(dbs) == len(mus):
        hi_idx = int(np.argmax(dbs))
        lo_idx = int(np.argmin(dbs))
        if dbs[hi_idx] - med_db >= 1.8:
            landmarks.append(f"Weight crested around {mus[hi_idx]['span']} (fullest swell / climax)")
        if med_db - dbs[lo_idx] >= 1.8 and lo_idx != hi_idx:
            landmarks.append(f"Deepest hush around {mus[lo_idx]['span']} (pulled back into quiet stillness)")

        best_jump_val = 0.0
        best_jump_desc = ""
        for i in range(1, len(mus)):
            prev_n, cur_n = mus[i - 1], mus[i]
            d_db = float(cur_n.get("rms_db") or med_db) - float(prev_n.get("rms_db") or med_db)
            d_hz = float(cur_n.get("centroid_hz") or 1000.0) - float(prev_n.get("centroid_hz") or 1000.0)
            score = abs(d_db) + abs(d_hz) / 300.0
            if score > best_jump_val and (abs(d_db) >= 3.2 or abs(d_hz) >= 550.0):
                best_jump_val = score
                if d_db >= 3.2:
                    verb = "surged upward in weight"
                elif d_db <= -3.2:
                    verb = "dropped suddenly into quiet stillness"
                elif d_hz >= 550.0:
                    verb = "opened into brighter, sharper color"
                else:
                    verb = "settled into darker, warmer depths"
                best_jump_desc = f"Turning point around {cur_n['span']} (the sound {verb})"
        if best_jump_desc:
            landmarks.append(best_jump_desc)

    sensory_lines: list[str] = []
    for n in mus:
        rel_tag = ""
        if n.get("rms_db") is not None and len(dbs) >= 2:
            dd = float(n["rms_db"]) - med_db
            rel_tag = " [full swell]" if dd >= 2.2 else (" [quiet hush]" if dd <= -2.2 else "")
        clean_desc = _strip_numeric_dsp(str(n.get("note") or ""))
        lyr = str(n.get("lyrics") or "").strip()
        if lyr:
            sensory_lines.append(f'- [{n["span"]}]{rel_tag}: {clean_desc} — vocals heard: "{lyr}"')
        else:
            sensory_lines.append(f"- [{n['span']}]{rel_tag}: {clean_desc}")

    return cadence_guide, landmarks, sensory_lines


def _apply_noactivate(win: tk.Misc) -> None:
    """Apply Win32 WS_EX_NOACTIVATE so overlays/bubbles/tooltips never steal keyboard focus."""
    if sys.platform != "win32":
        return
    try:
        win.update_idletasks()
        hwnd = win.winfo_id()
        u32 = ctypes.windll.user32
        parent_hwnd = u32.GetParent(hwnd) or hwnd
        gwl_exstyle = -20
        ws_ex_noactivate = 0x08000000
        get_wl = getattr(u32, "GetWindowLongPtrW", u32.GetWindowLongW)
        set_wl = getattr(u32, "SetWindowLongPtrW", u32.SetWindowLongW)
        cur = get_wl(parent_hwnd, gwl_exstyle)
        if not (cur & ws_ex_noactivate):
            set_wl(parent_hwnd, gwl_exstyle, cur | ws_ex_noactivate)
    except Exception:
        pass


def _show_noactivate(win: tk.Misc) -> None:
    """Show a Tk/Toplevel window without stealing keyboard focus, keeping it always-on-top."""
    if sys.platform == "win32":
        try:
            _apply_noactivate(win)
            win.deiconify()
            u32 = ctypes.windll.user32
            hwnd = u32.GetParent(win.winfo_id()) or win.winfo_id()
            # HWND_TOPMOST = -1, SWP_NOMOVE(2)|SWP_NOSIZE(1)|SWP_NOACTIVATE(0x10)|SWP_SHOWWINDOW(0x40)
            u32.SetWindowPos(hwnd, wintypes.HWND(-1), 0, 0, 0, 0, 0x0053)
            return
        except Exception:
            pass
    win.deiconify()
    win.attributes("-topmost", True)


def _show_interactive_no_steal(win: tk.Misc) -> None:
    """Show an interactive Toplevel (Twitch Live Chat Column) WITHOUT stealing focus on popup,
    while keeping Win32 activation unlocked so clicking its Entry allows normal typing."""
    if sys.platform == "win32":
        try:
            win.update_idletasks()
            u32 = ctypes.windll.user32
            hwnd = u32.GetParent(win.winfo_id()) or win.winfo_id()
            # Clear WS_EX_NOACTIVATE if ever set, then show via SW_SHOWNOACTIVATE (4) + SWP_NOACTIVATE
            gwl_exstyle = -20
            ws_ex_noactivate = 0x08000000
            get_wl = getattr(u32, "GetWindowLongPtrW", u32.GetWindowLongW)
            set_wl = getattr(u32, "SetWindowLongPtrW", u32.SetWindowLongW)
            cur = get_wl(hwnd, gwl_exstyle)
            if cur & ws_ex_noactivate:
                set_wl(hwnd, gwl_exstyle, cur & ~ws_ex_noactivate)
            win.deiconify()
            u32.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE
            u32.SetWindowPos(hwnd, wintypes.HWND(-1), 0, 0, 0, 0, 0x0053)
            return
        except Exception:
            pass
    win.deiconify()
    win.attributes("-topmost", True)


def _focus_win_entry(win: tk.Misc, entry: tk.Entry) -> None:
    """Give explicit synchronous Win32 foreground + keyboard focus to a borderless Toplevel's Entry when clicked."""
    if sys.platform == "win32":
        try:
            u32 = ctypes.windll.user32
            k32 = ctypes.windll.kernel32
            hwnd = u32.GetParent(win.winfo_id()) or win.winfo_id()
            cur_fg = u32.GetForegroundWindow()
            if cur_fg != hwnd:
                if not u32.SetForegroundWindow(hwnd) and cur_fg:
                    fg_tid = u32.GetWindowThreadProcessId(cur_fg, None)
                    my_tid = k32.GetCurrentThreadId()
                    if fg_tid and my_tid and fg_tid != my_tid:
                        u32.AttachThreadInput(fg_tid, my_tid, True)
                        u32.SetForegroundWindow(hwnd)
                        u32.AttachThreadInput(fg_tid, my_tid, False)
                entry.focus_force()
                return
        except Exception:
            pass
    try:
        if win.focus_get() is not entry:
            entry.focus_force()
    except Exception:
        pass


_RP_STAGE_LINE_RE = re.compile(
    r"(?m)^\s*\((?:I\s+(?:shift|lean|glance|nod|settle|sigh|look|gesture|rest|smile|tilt|watch|turn|let\s+out)|Leaning\s+|Shifting\s+|Settling\s+|Looking\s+|Glancing\s+)[^)\n]{3,650}\)\s*"
)
_RP_INLINE_RE = re.compile(
    r"\(\s*I\s+(?:shift|lean|glance|nod|settle|sigh|look|gesture|rest\s+my\s+chin|trace\s+a\s+finger|let\s+out)[^)\n]{3,650}\)\s*"
)
_SLOT1_TAIL_RE = re.compile(r"(?:\n+\*{3}\s*)?\n*[\*\(\[]+\s*Slot\s*1\s*:[\s\S]*$", flags=re.IGNORECASE)


def _strip_rp_and_meta(text: str) -> str:
    s = _SLOT1_TAIL_RE.sub("", text or "")
    s = _RP_STAGE_LINE_RE.sub("", s)
    s = _RP_INLINE_RE.sub("", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    # Unwrap replies that RP-quoted an entire single paragraph
    if len(s) >= 24 and s.startswith('"') and s.endswith('"') and s.count('"') == 2:
        s = s[1:-1].strip()
    return s


_UTTER_STOPWORDS = frozenset({
    "that", "this", "with", "from", "have", "what", "when", "where", "there", "about",
    "would", "could", "should", "their", "into", "your", "does", "just", "like", "some",
    "more", "than", "been", "were", "will", "they", "them", "then", "also", "very",
    "really", "actually", "something", "anything", "everything", "nothing", "watching",
    "looking", "seeing", "right", "here", "make", "makes", "feels", "feel", "think",
    "still", "even", "much", "such", "only", "over", "between", "look", "looks",
    "seem", "seems", "sound", "sounds", "video", "youtube", "pretty", "quite",
})


def _content_stems(text: str) -> list[str]:
    out: list[str] = []
    for raw in re.findall(r"[a-zA-Z']{4,}", (text or "").lower()):
        w = raw.strip("'")
        if len(w) < 4 or w in _UTTER_STOPWORDS:
            continue
        for suf in ("ing", "tion", "ness", "ment", "ed", "es", "s"):
            if len(w) - len(suf) >= 4 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        if w not in _UTTER_STOPWORDS:
            out.append(w[:6])
    return out


def _is_repetitive_utterance(candidate: str, prior_texts: list[str], win_title: str = "") -> bool:
    """Return True if an unprompted remark merely paraphrases the window title or rehashes themes Copper already said."""
    cand_list = _content_stems(candidate)
    if len(cand_list) < 4:
        norm_c = re.sub(r"\s+", " ", (candidate or "").strip().lower())
        return any(norm_c and norm_c == re.sub(r"\s+", " ", (p or "").strip().lower()) for p in prior_texts)
    title_set = set(_content_stems(win_title)) if win_title else set()
    cand_set = set(cand_list)
    novel_cand = cand_set - title_set
    # Reject shallow remarks that add almost nothing beyond words already sitting in the window title!
    if title_set and len(novel_cand) < 2:
        return True
    cand_bi = {(cand_list[i], cand_list[i + 1]) for i in range(len(cand_list) - 1)}
    cand_tri = {(cand_list[i], cand_list[i + 1], cand_list[i + 2]) for i in range(len(cand_list) - 2)}
    for prev in prior_texts[-8:]:
        p_list = _content_stems(prev)
        if len(p_list) < 4:
            continue
        p_set = set(p_list)
        denom = float(max(1, min(len(cand_set), len(p_set), 10)))
        if (len(cand_set & p_set) / denom) >= 0.32:
            return True
        # Two+ shared non-title concept stems on the same window (e.g. repeating "book" + "screen") = rehash!
        if len(novel_cand & (p_set - title_set)) >= 2 and (len(novel_cand & (p_set - title_set)) / float(max(1, min(len(novel_cand), 8)))) >= 0.22:
            return True
        p_bi = {(p_list[i], p_list[i + 1]) for i in range(len(p_list) - 1)}
        if len(cand_bi & p_bi) >= 2:
            return True
        if cand_tri:
            p_tri = {(p_list[i], p_list[i + 1], p_list[i + 2]) for i in range(len(p_list) - 2)}
            if cand_tri & p_tri:
                return True
    return False


def _extract_reply_and_thought(msg_obj: dict[str, Any]) -> tuple[str, int]:
    """Extract clean visible reply text and internal reasoning char count from a chat completion message."""
    raw_c = str(msg_obj.get("content") or "")
    raw_r = str(msg_obj.get("reasoning_content") or "")
    thought_chars = len(raw_r.strip())
    # Strip closed AND truncated unclosed Gemma 4 `<|channel>thought...` or `<think>...` blocks
    for pat in (
        r"<\|channel>thought[\s\S]*?<channel\|>",
        r"<think>[\s\S]*?</think>",
        r"<\|channel>thought[\s\S]*$",
        r"<think>[\s\S]*$",
    ):
        for m in re.finditer(pat, raw_c, flags=re.IGNORECASE):
            thought_chars += len(m.group(0))
        raw_c = re.sub(pat, "", raw_c, flags=re.IGNORECASE)
    clean = raw_c.replace("<end_of_turn>", "").replace("<turn|>", "").strip()
    clean = _strip_rp_and_meta(clean)
    return clean, thought_chars


def _is_pid_alive(pid: int) -> bool:
    """Zero-subprocess Win32 check whether parent PID is still active."""
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    try:
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = wintypes.DWORD(0)
            if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    except Exception:
        return False


def _restore_copper_window_direct(parent_pid: int | None) -> bool:
    """Restore & foreground Copper Desktop directly from the avatar (which owns foreground rights on click!),
    preserving maximized state when not minimized."""
    if sys.platform != "win32" or _WIN_ENUM_PROC is None:
        return False
    try:
        u32 = ctypes.windll.user32
        try:
            u32.AllowSetForegroundWindow(int(parent_pid) if parent_pid else 0xFFFFFFFF)
        except Exception:
            pass

        found_hwnd = 0

        def _cb(hwnd: int, _lp: int) -> bool:
            nonlocal found_hwnd
            if u32.IsWindowVisible(hwnd):
                cbuf = ctypes.create_unicode_buffer(128)
                u32.GetClassNameW(hwnd, cbuf, 128)
                if "Chrome_WidgetWin" not in cbuf.value:
                    return True
                ln = u32.GetWindowTextLengthW(hwnd)
                if ln > 0:
                    tbuf = ctypes.create_unicode_buffer(ln + 1)
                    u32.GetWindowTextW(hwnd, tbuf, ln + 1)
                    if "Copper (Cu)" in tbuf.value or "Pantheon Desktop" in tbuf.value:
                        found_hwnd = hwnd
                        return False
            return True

        u32.EnumWindows(_WIN_ENUM_PROC(_cb), 0)
        if found_hwnd:
            if u32.IsIconic(found_hwnd):
                u32.ShowWindow(found_hwnd, 9)  # SW_RESTORE (restores maximized if it was maximized!)
            else:
                u32.ShowWindow(found_hwnd, 5)  # SW_SHOW (keeps maximized!)
            u32.BringWindowToTop(found_hwnd)
            u32.SetForegroundWindow(found_hwnd)
            return True
    except Exception:
        pass
    return False


def _is_copper_window_minimized() -> bool:
    """Return True if Copper Desktop's main Edge window exists and is currently minimized."""
    if sys.platform != "win32" or _WIN_ENUM_PROC is None:
        return False
    try:
        u32 = ctypes.windll.user32
        found_hwnd = 0

        def _cb(hwnd: int, _lp: int) -> bool:
            nonlocal found_hwnd
            if u32.IsWindowVisible(hwnd):
                cbuf = ctypes.create_unicode_buffer(128)
                u32.GetClassNameW(hwnd, cbuf, 128)
                if "Chrome_WidgetWin" not in cbuf.value:
                    return True
                ln = u32.GetWindowTextLengthW(hwnd)
                if ln > 0:
                    tbuf = ctypes.create_unicode_buffer(ln + 1)
                    u32.GetWindowTextW(hwnd, tbuf, ln + 1)
                    if "Copper (Cu)" in tbuf.value or "Pantheon Desktop" in tbuf.value:
                        found_hwnd = hwnd
                        return False
            return True

        u32.EnumWindows(_WIN_ENUM_PROC(_cb), 0)
        return bool(found_hwnd and u32.IsIconic(found_hwnd))
    except Exception:
        return False


def _short_win_path(p: Path) -> str:
    """Convert path via GetShortPathNameW so MCI never chokes on spaces/Unicode/long temp paths."""
    s = str(p)
    if sys.platform != "win32":
        return s
    try:
        k32 = ctypes.windll.kernel32
        buf = ctypes.create_unicode_buffer(512)
        n = k32.GetShortPathNameW(s, buf, 512)
        if 0 < n < 512:
            return buf.value
    except Exception:
        pass
    return s


def _strip_tool_tags_for_speech(text: str) -> str:
    s = str(text or "")
    s = re.sub(r"\[TOOL:(?:python|draft|shell|write_file)\b[^\]]*\][\s\S]*?\[\/TOOL\]", "", s, flags=re.I)
    s = re.sub(r"\[TOOL:[a-z_]+[^\]]*\]", "", s, flags=re.I)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _prep_chroma_sprite(rgba: Image.Image, size: int) -> Image.Image:
    """Composite semi-transparent sprite edges cleanly onto dark obsidian matte and map transparent pixels
    strictly to TRANS_RGB (#010203) so Windows `-transparentcolor` displays crisp outlines with zero fringe."""
    im = rgba.convert("RGBA")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    arr = np.array(im, dtype=np.float32)
    alpha = arr[:, :, 3:4] / 255.0
    rgb = arr[:, :, :3]
    matte = np.array([20.0, 16.0, 14.0], dtype=np.float32)
    comp = (rgb * alpha + matte * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    collide = (comp[:, :, 0] == TRANS_RGB[0]) & (comp[:, :, 1] == TRANS_RGB[1]) & (comp[:, :, 2] == TRANS_RGB[2])
    comp[collide] = (10, 8, 7)
    opaque = arr[:, :, 3] >= 92.0
    out = np.empty_like(comp)
    out[:, :, 0] = np.where(opaque, comp[:, :, 0], TRANS_RGB[0])
    out[:, :, 1] = np.where(opaque, comp[:, :, 1], TRANS_RGB[1])
    out[:, :, 2] = np.where(opaque, comp[:, :, 2], TRANS_RGB[2])
    return Image.fromarray(out, mode="RGB")


def _build_mandala_base(size: int) -> Image.Image:
    """Build circular alpha-masked Copper Mandala sprite from existing Copper Desktop assets."""
    src = ASSETS_DIR / "copper_mandala_copper.png"
    if not src.is_file():
        src = ASSETS_DIR / "copper_icon_preview.png"
    if src.is_file():
        with Image.open(src) as img_f:
            raw = img_f.convert("RGBA")
        w, h = raw.size
        side = min(w, h)
        raw = raw.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
        raw = raw.resize((size, size), Image.Resampling.LANCZOS)
    else:
        raw = Image.new("RGBA", (size, size), (26, 20, 18, 255))
        d = ImageDraw.Draw(raw)
        d.ellipse((10, 10, size - 10, size - 10), fill=(44, 28, 20, 255), outline=(217, 130, 84, 255), width=4)

    mask = Image.new("L", (size, size), 0)
    md = ImageDraw.Draw(mask)
    pad = max(6, size // 18)
    md.ellipse((pad, pad, size - pad, size - pad), fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(raw, (0, 0), mask)
    od = ImageDraw.Draw(out)
    od.ellipse((pad, pad, size - pad, size - pad), outline=(217, 130, 84, 255), width=max(2, size // 44))
    return out


class WinMciPlayer:
    """Thread-affine Win32 MCI MP3/WAV player.
    ALL `mciSendStringW` open/play/status/stop/close calls and temp-file unlinks execute strictly on ONE
    dedicated daemon worker thread, avoiding Win32 per-thread MCI alias errors (MCIERR 263) and file lock leaks.
    """

    def __init__(self) -> None:
        self._cmd_q: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._gen_lock = threading.Lock()
        self._play_gen = 0
        self._shutdown_req = threading.Event()
        self._seq = 0
        self._mci = None
        if sys.platform == "win32":
            try:
                fn = ctypes.windll.winmm.mciSendStringW
                fn.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.UINT, wintypes.HANDLE]
                fn.restype = wintypes.UINT
                self._mci = fn
            except Exception:
                self._mci = None
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def _send(self, cmd: str) -> tuple[int, str]:
        if not self._mci:
            return -1, ""
        buf = ctypes.create_unicode_buffer(256)
        rc = self._mci(cmd, buf, 255, None)
        return int(rc), buf.value

    def stop(self) -> None:
        with self._gen_lock:
            self._play_gen += 1
        self._cmd_q.put(("stop", None))

    def shutdown(self) -> None:
        with self._gen_lock:
            self._play_gen += 1
        self._shutdown_req.set()
        self._cmd_q.put(("shutdown", None))
        if self._worker.is_alive():
            self._worker.join(timeout=0.7)

    def play_bytes_blocking(self, audio_bytes: bytes, suffix: str = ".mp3", cancel_fn: Any = None) -> None:
        if not self._mci or not audio_bytes or self._shutdown_req.is_set():
            return
        done_ev = threading.Event()
        with self._gen_lock:
            self._play_gen += 1
            my_gen = self._play_gen
        self._cmd_q.put(("play", (my_gen, audio_bytes, suffix, cancel_fn, done_ev)))
        while not done_ev.wait(timeout=0.08):
            if self._shutdown_req.is_set() or (cancel_fn is not None and cancel_fn()):
                with self._gen_lock:
                    if self._play_gen == my_gen:
                        self._play_gen += 1
                done_ev.wait(timeout=0.4)
                break

    def _close_active(self, alias: str, tmp_p: Path | None) -> None:
        if alias:
            try:
                self._send(f"stop {alias}")
                self._send(f"close {alias}")
            except Exception:
                pass
        if tmp_p is not None:
            for _ in range(5):
                try:
                    tmp_p.unlink(missing_ok=True)
                    break
                except OSError:
                    time.sleep(0.03)

    def _loop(self) -> None:
        while not self._shutdown_req.is_set():
            try:
                kind, payload = self._cmd_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if kind == "shutdown":
                break
            if kind != "play":
                continue
            my_gen, audio_bytes, suffix, cancel_fn, done_ev = payload
            alias = ""
            tmp_p: Path | None = None
            try:
                with self._gen_lock:
                    stale = (self._play_gen != my_gen)
                if self._shutdown_req.is_set() or stale or (cancel_fn is not None and cancel_fn()):
                    continue
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                    tf.write(audio_bytes)
                    tmp_p = Path(tf.name)
                self._seq += 1
                alias = f"copper_av_{os.getpid()}_{self._seq}"
                mci_path = _short_win_path(tmp_p)
                dev_type = "waveaudio" if suffix.lower() == ".wav" else "mpegvideo"
                rc, _ = self._send(f'open "{mci_path}" type {dev_type} alias {alias}')
                if rc != 0:
                    rc, _ = self._send(f'open "{mci_path}" alias {alias}')
                if rc != 0:
                    continue
                rc_play, _ = self._send(f"play {alias}")
                if rc_play != 0:
                    continue
                t0 = time.monotonic()
                while time.monotonic() - t0 < 120.0:
                    with self._gen_lock:
                        stale = (self._play_gen != my_gen)
                    if self._shutdown_req.is_set() or stale or (cancel_fn is not None and cancel_fn()):
                        break
                    rc_s, mode = self._send(f"status {alias} mode")
                    m = mode.strip().lower()
                    if rc_s != 0:
                        break
                    if m in ("playing", "seeking"):
                        time.sleep(0.06)
                        continue
                    # Startup grace window (0.25s) while DirectShow transitions open -> playing
                    if (time.monotonic() - t0) < 0.25 and m in ("not ready", "open", ""):
                        time.sleep(0.04)
                        continue
                    break
            finally:
                self._close_active(alias, tmp_p)
                done_ev.set()


def _float32_to_wav16k_mono(samples: np.ndarray, sr: int = 16000) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class CopperDesktopAvatar:
    def __init__(self, port: int = 11440, parent_pid: int | None = None) -> None:
        self.base_url = f"http://127.0.0.1:{port}"
        self.parent_pid = parent_pid

        prefs = self._fetch_prefs()
        self.skin = str(prefs.get("avatar_skin") or "chibi").lower()
        if self.skin not in SKINS_ORDER:
            self.skin = "chibi"
        try:
            sz = int(prefs.get("avatar_size") or DEFAULT_AVATAR_SIZE)
        except Exception:
            sz = DEFAULT_AVATAR_SIZE
        sz = LEGACY_SIZE_MAP.get(sz, sz)
        self.sprite_size = sz if sz in VALID_SIZES else DEFAULT_AVATAR_SIZE
        self.tts_enabled = bool(prefs.get("avatar_tts", True))
        self.watch_audio = bool(prefs.get("watch_audio", True))
        self.saved_x = prefs.get("avatar_x")
        self.saved_y = prefs.get("avatar_y")

        # Runtime state (strict separation between LLM `_turn_lock` and TTS `_tts_lock`!)
        self.state = "idle"  # idle | listening | thinking | speaking
        self._remote_state = "idle"  # mirrored live brain activity from main Copper Desktop window!
        self._remote_was_speaking = False
        self._remote_seq = -1
        self._last_display_state = "idle"
        self.call_active = False
        self.one_shot_listen = False
        self.watch_active = False  # 📺🎧 Watch-Together Video Mode (Eyes + Stage 4c Native Audio Ears!)
        self.watch_interval_s = 10   # Rolling sensory sample cadence (s)
        self.watch_cooldown_s = 24   # Natural couch-buddy pause between unsolicited reactions (s)
        self._watching_turn = False
        self._prev_watch_gray: np.ndarray | None = None
        self._prev_watch_frame_url: str = ""
        self._prev_watch_frame_ts: float = 0.0
        self._watch_last_title: str = ""
        self._watch_last_spoke_ts: float = 0.0
        self._watch_memory: list[str] = []
        self._watch_wake = threading.Event()
        self.song_active = False  # 🎧 Gapless Full-Audio Listening (Auto Podcast/Talk OR Spotify/Classical Music!)
        self.listen_mode = "auto"  # "auto" | "speech" | "music"
        self._song_stop_requested = False
        self._song_cancel_silent = False
        self._song_wake = threading.Event()
        self._song_chunk_s = 12.0  # Dead-center of Stage 4c's trained MAX_AUDIO_SEC=14.0 Conformer window!
        self._song_notes: list[dict[str, Any]] = []
        self._song_title: str = ""
        self._song_is_spotify: bool = False
        self._song_start_frame: str = ""
        self._song_end_frame: str = ""
        self._song_elapsed_s: float = 0.0
        self._song_started_audio: bool = False
        self._whisper_lock = threading.Lock()
        self._song_whisper_model: Any = None
        self._song_whisper_failed: bool = False
        # 🌿 Autonomous Free Live Mode + Twitch-Style Live Chat Column (Phone /cam + Screen + Audio, ZERO PC webcam!)
        self.free_live_active: bool = False
        self.free_tempo_override: str = "auto"  # "auto" | "movie" | "engaged" | "ambient" | "quiet"
        self.free_current_tempo: str = "ambient"
        self._free_wake = threading.Event()
        self._free_prev_gray: np.ndarray | None = None
        self._free_prev_frame_url: str = ""
        self._free_last_title: str = ""
        self._free_last_music: str = ""
        self._free_asked_movie_title: str = ""
        self._free_asked_music_title: str = ""
        self._free_unanswered_title: str = ""
        self._free_unanswered_count: int = 0
        self._free_uttered_log: list[str] = []
        self._free_recent_transcripts: list[str] = []
        self._free_non_movie_streak: int = 0
        self._free_paused_video_seen_title: str = ""
        self._last_col_img_gray: np.ndarray | None = None
        self._last_col_img_title: str = ""
        self._last_col_img_ts: float = 0.0
        self._free_last_phone_seq: int = 0
        self._free_last_phone_ts: float = 0.0
        self._free_phone_connected: bool = False
        self._free_last_spoke_ts: float = 0.0
        self._free_last_deep_ts: float = 0.0
        self._free_last_deep_title: str = ""
        self._last_consumed_audio_ts: float = 0.0
        self._user_waiting_turns: int = 0
        self._free_overlay_rects: list[tuple[int, int, int, int]] = []
        self.live_col_visible: bool = False
        self.live_col_effort: str = "xhigh"  # "xhigh" | "medium" | "fast"
        self.live_col_topic: str = ""
        self.live_col_messages: list[dict[str, str]] = []
        self._col_drag_origin: tuple[int, int, int, int] | None = None
        self._col_resize_origin: tuple[int, int, int, int] | None = None
        self._mic_hearing_speech: bool = False
        self._has_native_ears: bool = False
        self._ears_checked_for_awake: bool = False
        self._audio_loopback = (
            desktop_audio.DesktopAudioLoopback(max_seconds=45.0)
            if (desktop_audio is not None and desktop_audio.is_supported())
            else None
        )
        self.muted = False
        self.busy = False
        self._capturing_screen = False
        self.speaking = False
        self._speech_ended_ts = 0.0
        self.mic_level = 0.0
        self.last_reply = ""
        self.last_reply_meta = ""
        self._last_bubble_title = ""
        self._last_bubble_frame_url = ""
        self._watch_session_titles: list[str] = []
        self._watch_session_highlights: list[str] = []
        self.chat_history: list[dict[str, Any]] = []
        self.avatar_session_id = f"copper_avatar_{int(time.time())}"
        self._history_lock = threading.Lock()
        self._turn_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self._tts_seq = 0
        self._closing = threading.Event()
        self._player = WinMciPlayer()
        self._ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

        # Animation & UI state (lively spring hops + organic idle micro-life!)
        self._t0 = time.monotonic()
        self._hop_t0 = 0.0
        self._hop_amp = 0.0
        self._landmark_flare_until = 0.0
        self._next_idle_perk_ts = time.monotonic() + 7.5
        self._idle_perk_until = 0.0
        self._idle_perk_pose = "listening"
        self._last_root_xy: tuple[int, int] = (100, 100)
        self._toolbar_pinned = False
        self._toolbar_visible = False
        self._hover_hide_job: str | None = None
        self._bubble_fade_job: str | None = None
        self._bubble_hovered = False
        self._bubble_below = False
        self._ask_visible = False
        self._drag_origin: tuple[int, int, int, int] | None = None
        self._drag_moved = False
        self._mandala_angle = 0.0
        self._mandala_raw: Image.Image | None = None
        self._mandala_cache: dict[int, ImageTk.PhotoImage] = {}
        self._tk_sprites: dict[tuple[str, str], ImageTk.PhotoImage] = {}

        # Build Tk root (Avatar + Mini Controls)
        self.root = tk.Tk()
        self.root.title("Copper Floating Avatar")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg=TRANS_KEY)
        try:
            self.root.attributes("-transparentcolor", TRANS_KEY)
        except Exception:
            pass

        self._load_all_sprites()
        self._build_main_window()
        self._build_bubble_window()
        self._build_live_column_window()
        self._position_initial()
        self._bind_events()

        self._mic_thread = threading.Thread(target=self._mic_loop, daemon=True)
        self._mic_thread.start()
        self._watch_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._watch_thread.start()
        self._activity_thread = threading.Thread(target=self._activity_poll_loop, daemon=True)
        self._activity_thread.start()
        self._video_watch_thread = threading.Thread(target=self._watch_video_loop, daemon=True)
        self._video_watch_thread.start()
        self._song_thread = threading.Thread(target=self._song_listen_loop, daemon=True)
        self._song_thread.start()
        self._free_live_thread = threading.Thread(target=self._free_live_loop, daemon=True)
        self._free_live_thread.start()

        self.root.after(220, lambda: self.show_bubble(
            "Hey G! Click me for 🌿 Free Live Mode, 🗨️ Bridge Side-Chat, 📞 Voice Call, 📺 Watch Video, or 🎧 Listen Song.",
            meta=f"Copper · {SKIN_LABELS[self.skin]}",
            auto_hide_ms=6500,
        ))
        self.root.after(33, self._anim_tick)

    # ---------- HTTP Helpers (Loopback Only) ----------
    def _http_json(self, path: str, payload: dict[str, Any] | None = None, timeout: float = 20.0) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if payload is None:
            req = urllib.request.Request(url, method="GET")
        else:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", errors="replace"))

    def _fetch_prefs(self) -> dict[str, Any]:
        try:
            return self._http_json("/pantheon/prefs", None, timeout=2.5)
        except Exception:
            return {}

    def _save_prefs_async(self, patch: dict[str, Any]) -> None:
        def _run() -> None:
            try:
                self._http_json("/pantheon/prefs", patch, timeout=3.0)
            except Exception:
                pass
        threading.Thread(target=_run, daemon=True).start()

    # ---------- Sprite Loading ----------
    def _load_all_sprites(self) -> None:
        self._tk_sprites.clear()
        self._mandala_cache.clear()
        sz = self.sprite_size
        for skin in ("chibi", "owl"):
            for st in ("idle", "listening", "thinking", "speaking"):
                p = AVATAR_ASSETS_DIR / f"{skin}_{st}.png"
                if p.is_file():
                    with Image.open(p) as img_f:
                        rgba = img_f.convert("RGBA")
                else:
                    rgba = _build_mandala_base(sz)
                prepped = _prep_chroma_sprite(rgba, sz)
                self._tk_sprites[(skin, st)] = ImageTk.PhotoImage(prepped, master=self.root)
        self._mandala_raw = _build_mandala_base(sz)
        for step in range(24):
            rot = self._mandala_raw.rotate(-step * 15, resample=Image.Resampling.BICUBIC)
            self._mandala_cache[step] = ImageTk.PhotoImage(_prep_chroma_sprite(rot, sz), master=self.root)

    # ---------- UI Construction ----------
    def _build_main_window(self) -> None:
        # Constant width >= 366px eliminates horizontal sprite jump when 12-button hover pill bar opens/closes!
        self.canvas_w = max(self.sprite_size + 44, 366)
        self.canvas_h = self.sprite_size + 32

        self.outer = tk.Frame(self.root, bg=TRANS_KEY)
        self.outer.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(
            self.outer,
            width=self.canvas_w,
            height=self.canvas_h,
            bg=TRANS_KEY,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.canvas.pack(anchor="center")

        cx = self.canvas_w // 2
        cy = self.canvas_h // 2 + 4
        r_ring = self.sprite_size // 2 + 5
        self._ring_outer = self.canvas.create_oval(
            cx - r_ring, cy - r_ring, cx + r_ring, cy + r_ring,
            outline=BORDER_CU, width=2, fill="",
        )
        self._ring_inner = self.canvas.create_oval(
            cx - r_ring + 5, cy - r_ring + 5, cx + r_ring - 5, cy + r_ring - 5,
            outline="", width=2, fill="",
        )
        self._sprite_item = self.canvas.create_image(cx, cy, image=self._current_sprite_img())
        self._sparks = [
            self.canvas.create_oval(0, 0, 0, 0, fill=ACCENT_THINK, outline="", state="hidden")
            for _ in range(3)
        ]
        self._badge_bg = self.canvas.create_oval(
            cx + r_ring - 22, cy - r_ring + 2, cx + r_ring - 4, cy - r_ring + 20,
            fill=ACCENT_LISTEN, outline=BG_CARD, width=2, state="hidden",
        )

        # Compact floating control pill bar
        self.bar_wrap = tk.Frame(self.outer, bg=BORDER_CU, padx=1, pady=1)
        self.bar = tk.Frame(self.bar_wrap, bg=BG_CARD, padx=4, pady=3)
        self.bar.pack()

        self._btns: dict[str, tk.Button] = {}
        btn_specs = [
            ("free", "🌿", "Free Live Mode (Rhythmic Screen + Audio + Phone /cam — judges her own tempo, opens Bridge Side-Chat & goes XHigh deep when intrigued!)", self.toggle_free_live),
            ("col", "🗨️", "Open / Hide The Bridge Side-Chat Column", self.toggle_live_column),
            ("call", "📞", "Start / End Hands-Free Voice Call (Stage 4c Native Ears)", self.toggle_call),
            ("mute", "🔇", "Mute / Unmute Mic & Silence Speech", self.toggle_mute),
            ("watch", "📺", "Watch Video Together (Eyes + Stage 4c Native Audio Ears — reacts ONLY when she wants!)", self.toggle_watch_video),
            ("song", "🎧", "Listen to Full Audio Together (Auto Podcast/Talk OR Spotify/Classical Music · gapless 12s Stage 4c ears, quiet while playing, full debrief at end!)", self.toggle_song_listen),
            ("look", "👁️", "Look Once at Active Screen (X thread / game) & React", self.trigger_look_screen),
            ("ask", "💬", "Quick 1-Line Message to Copper", self.toggle_quick_ask),
            ("tts", "🔊", "Toggle Copper Spoken Voice (TTS)", self.toggle_tts),
            ("skin", "🎨", "Switch Skin (Chibi / Clockwork Owl / Mandala)", self.cycle_skin),
            ("open", "↗", "Restore Full Copper Desktop Window", self.restore_main_app),
            ("hide", "✕", "Hide Floating Avatar", self.close_avatar),
        ]
        for key, icon, tip, cmd in btn_specs:
            b = tk.Button(
                self.bar,
                text=icon,
                command=cmd,
                bg=BG_BTN,
                fg=TEXT_MAIN,
                activebackground=BG_BTN_HOV,
                activeforeground=BORDER_CU,
                relief="flat",
                bd=0,
                font=("Segoe UI Emoji", 9),
                width=2,
                padx=2,
                pady=2,
                cursor="hand2",
            )
            b.pack(side="left", padx=1)
            self._bind_hover_tip(b, tip)
            self._btns[key] = b

        # Quick 1-line text input pill
        self.ask_wrap = tk.Frame(self.outer, bg=BORDER_CU, padx=1, pady=1)
        ask_inner = tk.Frame(self.ask_wrap, bg=BG_CARD, padx=5, pady=4)
        ask_inner.pack()
        self.ask_var = tk.StringVar()
        self.ask_entry = tk.Entry(
            ask_inner,
            textvariable=self.ask_var,
            bg=BG_PANEL,
            fg=TEXT_MAIN,
            insertbackground=BORDER_CU,
            relief="flat",
            bd=3,
            font=("Segoe UI", 9),
            width=24,
        )
        self.ask_entry.pack(side="left", padx=(0, 4))
        self.ask_entry.bind("<Return>", lambda _e: self._submit_quick_ask())
        self.ask_entry.bind("<Escape>", lambda _e: self.toggle_quick_ask(force=False))
        send_b = tk.Button(
            ask_inner,
            text="↑",
            command=self._submit_quick_ask,
            bg=BORDER_CU,
            fg="#140d09",
            activebackground="#e8986b",
            relief="flat",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            width=2,
            cursor="hand2",
        )
        send_b.pack(side="left")

        # Right-click context menu
        self.menu = tk.Menu(self.root, tearoff=0, bg=BG_CARD, fg=TEXT_MAIN, activebackground=BORDER_CU, activeforeground="#140d09")
        self.menu.add_command(label="🌿 Free Live Mode (Autonomous Screen + Audio + Phone /cam)", command=self.toggle_free_live)
        self.menu.add_command(label="🗨️ Open / Hide The Bridge Side-Chat Column", command=self.toggle_live_column)
        free_tempo_menu = tk.Menu(self.menu, tearoff=0, bg=BG_CARD, fg=TEXT_MAIN, activebackground=BORDER_CU, activeforeground="#140d09")
        for lbl, tp in (
            ("✨ Autonomous (Copper Judges Tempo)", "auto"),
            ("🎬 Movie / Co-Watch (~20s)", "movie"),
            ("💬 Engaged Hangout (~28s)", "engaged"),
            ("🌿 Ambient Rhythmic Window (~55s)", "ambient"),
            ("🤫 Quiet Breathe (~3m)", "quiet"),
        ):
            free_tempo_menu.add_command(label=lbl, command=lambda m=tp: self.set_free_tempo(m))
        self.menu.add_cascade(label="🧭 Free Live Tempo", menu=free_tempo_menu)
        self.menu.add_separator()
        self.menu.add_command(label="📞 Start / End Voice Call", command=self.toggle_call)
        self.menu.add_command(label="🎙️ Push-to-Talk (1 Turn)", command=self.trigger_one_shot_voice)
        self.menu.add_command(label="📺 Watch Video Together (Auto-React ON/OFF)", command=self.toggle_watch_video)
        self.menu.add_command(label="🎧 Listen to Full Audio (Podcast / Song ON/OFF)", command=self.toggle_song_listen)
        listen_menu = tk.Menu(self.menu, tearoff=0, bg=BG_CARD, fg=TEXT_MAIN, activebackground=BORDER_CU, activeforeground="#140d09")
        for lbl, md in (("✨ Auto (Smart Podcast / Song)", "auto"), ("🎙️ Podcast / Talk (Verbatim Speech)", "speech"), ("🎵 Music / Song (Musical Arc)", "music")):
            listen_menu.add_command(label=lbl, command=lambda m=md: self.set_listen_mode(m))
        self.menu.add_cascade(label="🎚️ Full-Audio Mode", menu=listen_menu)
        self.menu.add_command(label="🔊 Hear Video Audio (Stage 4c Ears ON/OFF)", command=self.toggle_watch_audio)
        pace_menu = tk.Menu(self.menu, tearoff=0, bg=BG_CARD, fg=TEXT_MAIN, activebackground=BORDER_CU, activeforeground="#140d09")
        for lbl, sec in (("Lively (~every 16s)", 16), ("Natural · Balanced (~every 24s)", 24), ("Chill (~every 40s)", 40)):
            pace_menu.add_command(label=lbl, command=lambda s=sec: self.set_watch_interval(s))
        self.menu.add_cascade(label="⏱️ Watch-Together Vibe", menu=pace_menu)
        self.menu.add_command(label="👁️ Look Once at My Screen", command=self.trigger_look_screen)
        self.menu.add_command(label="🔇 Mute / Stop Speaking", command=self.toggle_mute)
        self.menu.add_separator()
        skin_menu = tk.Menu(self.menu, tearoff=0, bg=BG_CARD, fg=TEXT_MAIN, activebackground=BORDER_CU, activeforeground="#140d09")
        for sk in SKINS_ORDER:
            skin_menu.add_command(label=SKIN_LABELS[sk], command=lambda s=sk: self.set_skin(s))
        self.menu.add_cascade(label="🎨 Avatar Skin", menu=skin_menu)
        size_menu = tk.Menu(self.menu, tearoff=0, bg=BG_CARD, fg=TEXT_MAIN, activebackground=BORDER_CU, activeforeground="#140d09")
        for lbl, px in (("Small (150px)", 150), ("Medium (190px)", 190), ("Large (240px)", 240), ("XL (300px)", 300)):
            size_menu.add_command(label=lbl, command=lambda s=px: self.set_size(s))
        self.menu.add_cascade(label="📐 Avatar Size", menu=size_menu)
        self.menu.add_command(label="📌 Pin / Unpin Control Bar", command=self.toggle_pin_bar)
        self.menu.add_command(label="🧹 Reset Avatar Chat", command=self.reset_chat)
        self.menu.add_separator()
        self.menu.add_command(label="↗ Open Copper Desktop", command=self.restore_main_app)
        self.menu.add_command(label="✕ Hide Floating Avatar", command=self.close_avatar)

        # Hover tooltip (WS_EX_NOACTIVATE — never steals keyboard focus!)
        self._tip_win = tk.Toplevel(self.root)
        self._tip_win.overrideredirect(True)
        self._tip_win.attributes("-topmost", True)
        self._tip_win.configure(bg=BORDER_DIM)
        self._tip_lbl = tk.Label(
            self._tip_win, text="", bg=BG_CARD, fg=TEXT_MAIN,
            font=("Segoe UI", 8), padx=6, pady=2,
        )
        self._tip_lbl.pack(padx=1, pady=1)
        _apply_noactivate(self._tip_win)
        self._tip_win.withdraw()

        self._refresh_button_styles()

    def _build_bubble_window(self) -> None:
        self.bubble = tk.Toplevel(self.root)
        self.bubble.overrideredirect(True)
        self.bubble.attributes("-topmost", True)
        self.bubble.configure(bg=TRANS_KEY)
        try:
            self.bubble.attributes("-transparentcolor", TRANS_KEY)
        except Exception:
            pass

        self._bubble_frame = tk.Frame(self.bubble, bg=BORDER_CU, padx=1, pady=1)
        self._bubble_frame.pack(fill="both", expand=True)
        inner = tk.Frame(self._bubble_frame, bg=BG_CARD, padx=10, pady=7)
        inner.pack(fill="both", expand=True)

        head = tk.Frame(inner, bg=BG_CARD)
        head.pack(fill="x", pady=(0, 4))
        self.bubble_meta = tk.Label(
            head, text="Copper", bg=BG_CARD, fg=BORDER_CU,
            font=("Segoe UI", 8, "bold"), anchor="w",
        )
        self.bubble_meta.pack(side="left", fill="x", expand=True)
        close_btn = tk.Button(
            head, text="✕", command=self.hide_bubble,
            bg=BG_CARD, fg=TEXT_MUTED, activebackground=BG_BTN_HOV, activeforeground=BORDER_CU,
            relief="flat", bd=0, font=("Segoe UI", 8, "bold"), cursor="hand2",
        )
        close_btn.pack(side="right")
        replay_btn = tk.Button(
            head, text="🔊", command=self._replay_last_reply,
            bg=BG_CARD, fg=TEXT_MUTED, activebackground=BG_BTN_HOV, activeforeground=BORDER_CU,
            relief="flat", bd=0, font=("Segoe UI Emoji", 8), cursor="hand2",
        )
        replay_btn.pack(side="right", padx=(2, 2))
        explore_btn = tk.Button(
            head, text="💬", command=self.explore_bubble_in_panel,
            bg=BG_CARD, fg=BORDER_CU, activebackground=BG_BTN_HOV, activeforeground=TEXT_MAIN,
            relief="flat", bd=0, font=("Segoe UI Emoji", 8), cursor="hand2",
        )
        explore_btn.pack(side="right", padx=(2, 2))
        self._bind_hover_tip(explore_btn, "Pause & explore this bubble in Copper Desktop's Side-by-Side Panel")

        self.bubble_text = tk.Text(
            inner,
            bg=BG_CARD,
            fg=TEXT_MAIN,
            relief="flat",
            bd=0,
            wrap="word",
            width=36,
            height=4,
            font=("Segoe UI", 10),
            cursor="arrow",
            highlightthickness=0,
        )
        self.bubble_text.pack(fill="both", expand=True)
        self.bubble_text.configure(state="disabled")

        self._bubble_tail = tk.Canvas(self.bubble, width=24, height=10, bg=TRANS_KEY, highlightthickness=0, bd=0)
        self._bubble_tail.pack(anchor="center")
        self._bubble_tail.create_polygon(2, 0, 22, 0, 12, 10, fill=BORDER_CU, outline="")
        self._bubble_tail.create_polygon(4, 0, 20, 0, 12, 8, fill=BG_CARD, outline="")

        self.bubble.bind("<Enter>", lambda _e: self._on_bubble_hover(True))
        self.bubble.bind("<Leave>", lambda _e: self._on_bubble_hover(False))
        _apply_noactivate(self.bubble)
        self.bubble.withdraw()

    def _build_live_column_window(self) -> None:
        """Build the dockable Twitch-Style Live Chat Column (`self.live_col`) — focus-safe on popup,
        interactive on click, supporting autonomous Movie/Music join pills, ✦ XHigh deep thoughts, and 🏷️ Seal Mood."""
        self.live_col = tk.Toplevel(self.root)
        self.live_col.title("The Bridge · Copper Live Column")
        self.live_col.overrideredirect(True)
        self.live_col.attributes("-topmost", True)
        self.live_col.configure(bg=BORDER_CU)

        wrap = tk.Frame(self.live_col, bg=BG_CARD, padx=0, pady=0)
        wrap.pack(fill="both", expand=True, padx=1, pady=1)

        # Top draggable header (pack right-side action buttons FIRST so `✕` is never clipped!)
        hdr = tk.Frame(wrap, bg=BG_PANEL, padx=8, pady=7, cursor="fleur")
        hdr.pack(side="top", fill="x")

        close_b = tk.Button(
            hdr, text="✕", command=lambda: self.toggle_live_column(force=False),
            bg=BG_PANEL, fg=TEXT_MUTED, activebackground=BG_BTN_HOV, activeforeground=BORDER_CU,
            relief="flat", bd=0, font=("Segoe UI", 9, "bold"), padx=4, cursor="hand2",
        )
        close_b.pack(side="right")
        clear_b = tk.Button(
            hdr, text="🧹", command=self.clear_live_column,
            bg=BG_PANEL, fg=TEXT_MUTED, activebackground=BG_BTN_HOV, activeforeground=TEXT_MAIN,
            relief="flat", bd=0, font=("Segoe UI Emoji", 8), padx=3, cursor="hand2",
        )
        clear_b.pack(side="right", padx=(1, 1))
        self._bind_hover_tip(clear_b, "Clear Bridge Side-Chat history")
        seal_b = tk.Button(
            hdr, text="🏷️ Seal", command=self._seal_live_col_mood,
            bg=BG_BTN, fg=BORDER_CU, activebackground=BG_BTN_HOV, activeforeground=TEXT_MAIN,
            relief="flat", bd=0, font=("Segoe UI", 8, "bold"), padx=6, pady=1, cursor="hand2",
        )
        seal_b.pack(side="right", padx=(2, 3))
        self._bind_hover_tip(seal_b, "Distill & seal this hangout's mood into Copper's permanent MEMORY.md")
        self.col_cowatch_btn = tk.Button(
            hdr, text="🎬 Watch", command=self._toggle_header_cowatch,
            bg=BG_BTN, fg=TEXT_MUTED, activebackground=BG_BTN_HOV, activeforeground=TEXT_MAIN,
            relief="flat", bd=0, font=("Segoe UI", 8, "bold"), padx=6, pady=1, cursor="hand2",
        )
        self.col_cowatch_btn.pack(side="right", padx=(2, 2))
        self._bind_hover_tip(self.col_cowatch_btn, "Toggle 🎬 Cinema Co-Watch Mode ON/OFF anytime (quiet co-watching with verbatim speech ears)")

        self.col_title_lbl = tk.Label(
            hdr, text="🌿 THE BRIDGE", bg=BG_PANEL, fg=BORDER_CU,
            font=("Segoe UI", 9, "bold"), anchor="w", cursor="fleur",
        )
        self.col_title_lbl.pack(side="left")
        self.col_status_lbl = tk.Label(
            hdr, text="· Ambient", bg=BG_PANEL, fg=TEXT_MUTED,
            font=("Segoe UI", 8), anchor="w", cursor="fleur",
        )
        self.col_status_lbl.pack(side="left", padx=(4, 4), fill="x", expand=True)

        for drag_w in (hdr, self.col_title_lbl, self.col_status_lbl):
            drag_w.bind("<ButtonPress-1>", self._on_col_drag_start)
            drag_w.bind("<B1-Motion>", self._on_col_drag_move)
            drag_w.bind("<ButtonRelease-1>", self._on_col_drag_end)

        tk.Frame(wrap, bg=BORDER_DIM, height=1).pack(side="top", fill="x")

        # Pack bottom input bar + divider FIRST (`side="bottom"`) so DPI scaling of tk.Text NEVER clips the bottom bar!
        inp = tk.Frame(wrap, bg=BG_PANEL, padx=7, pady=7)
        inp.pack(side="bottom", fill="x")
        self._col_bot_sep = tk.Frame(wrap, bg=BORDER_DIM, height=1)
        self._col_bot_sep.pack(side="bottom", fill="x")

        # Dynamic 1-click Join Movie / Join Music offer pill strip (hidden unless Copper proposes joining!)
        self.col_offer_wrap = tk.Frame(wrap, bg="#221915", padx=7, pady=5)

        # Scrollable vertical Twitch-style chat stream fills remaining center height
        feed_frame = tk.Frame(wrap, bg=BG_CARD)
        self._col_feed_frame = feed_frame
        feed_frame.pack(side="top", fill="both", expand=True, padx=6, pady=6)
        self.col_scroll = tk.Scrollbar(
            feed_frame, orient="vertical", bg=BG_PANEL, troughcolor=BG_CARD,
            activebackground=BORDER_CU, width=8, bd=0, relief="flat",
        )
        self.col_text = tk.Text(
            feed_frame,
            bg=BG_CARD,
            fg=TEXT_MAIN,
            height=8,
            relief="flat",
            bd=0,
            wrap="word",
            font=("Segoe UI", 9),
            yscrollcommand=self.col_scroll.set,
            padx=4,
            pady=2,
            spacing1=2,
            spacing3=5,
            highlightthickness=0,
            cursor="arrow",
        )
        self.col_scroll.configure(command=self.col_text.yview)
        self.col_scroll.pack(side="right", fill="y")
        self.col_text.pack(side="left", fill="both", expand=True)

        self.col_text.tag_configure("ts", foreground="#6f6056", font=("Consolas", 8))
        self.col_text.tag_configure("copper_name", foreground="#ff9c63", font=("Segoe UI", 9, "bold"))
        self.col_text.tag_configure("g_name", foreground="#78c48b", font=("Segoe UI", 9, "bold"))
        self.col_text.tag_configure("badge", foreground="#f0b45c", font=("Segoe UI", 8, "bold"))
        self.col_text.tag_configure("msg", foreground=TEXT_MAIN, font=("Segoe UI", 9))
        self.col_text.tag_configure("ambient", foreground="#8e7d72", font=("Segoe UI", 8, "italic"))
        self.col_text.configure(state="disabled")

        self.col_effort_btn = tk.Button(
            inp, text="✦ XHigh", command=self._cycle_live_col_effort,
            bg="#2b201a", fg="#f0b45c", activebackground=BG_BTN_HOV, activeforeground="#ffbb7a",
            relief="flat", bd=0, font=("Segoe UI", 8, "bold"), padx=6, pady=3, cursor="hand2",
        )
        self.col_effort_btn.pack(side="left", padx=(0, 5))
        self._bind_hover_tip(self.col_effort_btn, "Reasoning depth for Live Column replies (✦ XHigh · ⚡ Medium · 💨 Fast)")

        self.col_var = tk.StringVar()
        self.col_entry = tk.Entry(
            inp,
            textvariable=self.col_var,
            bg=BG_CARD,
            fg=TEXT_MAIN,
            insertbackground=BORDER_CU,
            relief="flat",
            bd=4,
            font=("Segoe UI", 9),
        )
        self.col_entry.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.col_entry.bind("<ButtonPress-1>", lambda _e: _focus_win_entry(self.live_col, self.col_entry))
        self.col_entry.bind("<Return>", lambda _e: self._submit_live_col_chat())

        grip = tk.Label(
            inp, text="◢", bg=BG_PANEL, fg="#5e4f46",
            font=("Segoe UI", 8), padx=2, cursor="size_nw_se",
        )
        grip.pack(side="right", padx=(3, 0))
        grip.bind("<ButtonPress-1>", self._on_col_resize_start)
        grip.bind("<B1-Motion>", self._on_col_resize_move)
        grip.bind("<ButtonRelease-1>", self._on_col_resize_end)

        col_send = tk.Button(
            inp, text="↑", command=self._submit_live_col_chat,
            bg=BORDER_CU, fg="#140d09", activebackground="#e8986b",
            relief="flat", bd=0, font=("Segoe UI", 9, "bold"), width=3, pady=2, cursor="hand2",
        )
        col_send.pack(side="right")

        self._append_live_col_message(
            "ambient",
            "The Bridge Side-Chat ready — toggle 🌿 Free Live so Copper can share your screen, audio & phone /cam window at her own rhythm.",
        )
        self.live_col.withdraw()

    def _on_col_resize_start(self, e: tk.Event) -> None:
        self._col_resize_origin = (e.x_root, e.y_root, self.live_col.winfo_width(), self.live_col.winfo_height())

    def _on_col_resize_move(self, e: tk.Event) -> None:
        if not self._col_resize_origin:
            return
        ox, oy, ow, oh = self._col_resize_origin
        nw = max(340, min(900, ow + (e.x_root - ox)))
        nh = max(360, min(1400, oh + (e.y_root - oy)))
        self.live_col.geometry(f"{nw}x{nh}+{self.live_col.winfo_x()}+{self.live_col.winfo_y()}")

    def _on_col_resize_end(self, _e: tk.Event) -> None:
        self._col_resize_origin = None

    def _on_col_drag_start(self, e: tk.Event) -> None:
        self._col_drag_origin = (e.x_root, e.y_root, self.live_col.winfo_x(), self.live_col.winfo_y())

    def _on_col_drag_move(self, e: tk.Event) -> None:
        if not self._col_drag_origin:
            return
        ox, oy, wx, wy = self._col_drag_origin
        vl, vt, vr, vb = _get_virtual_bounds(self.root)
        w = max(340, self.live_col.winfo_width())
        h = max(360, self.live_col.winfo_height())
        nx = max(vl, min(vr - w, wx + (e.x_root - ox)))
        ny = max(vt, min(vb - h, wy + (e.y_root - oy)))
        self.live_col.geometry(f"{w}x{h}+{nx}+{ny}")

    def _on_col_drag_end(self, _e: tk.Event) -> None:
        self._col_drag_origin = None

    def _position_live_column_default(self) -> None:
        rx, ry = self._last_root_xy
        _, (wl, wt, wr, wb) = _get_monitor_rects_at(rx + self.canvas_w // 2, ry + self.canvas_h // 2, self.root)
        try:
            dpi_sc = max(1.0, min(1.85, float(self.root.winfo_fpixels("1i")) / 96.0))
        except Exception:
            dpi_sc = 1.25
        work_w = max(800, wr - wl)
        work_h = max(480, wb - wt)
        col_w = max(360, min(int(work_w * 0.30), int(round(368 * dpi_sc))))
        col_h = max(460, min(int(work_h * 0.80), int(round(560 * dpi_sc))))
        cx = max(wl + 12, wr - col_w - 14)
        cy = wt + max(20, (work_h - col_h) // 2)
        self.live_col.geometry(f"{col_w}x{col_h}+{cx}+{cy}")

    def toggle_live_column(self, force: bool | None = None) -> None:
        want = (not self.live_col_visible) if force is None else bool(force)
        if want == self.live_col_visible:
            if want:
                _show_interactive_no_steal(self.live_col)
            return
        self.live_col_visible = want
        if want:
            if self.live_col.winfo_width() <= 10:
                self._position_live_column_default()
            self.hide_bubble()
            _show_interactive_no_steal(self.live_col)
        else:
            try:
                self.live_col.withdraw()
            except Exception:
                pass
        self._refresh_button_styles()

    def clear_live_column(self) -> None:
        with self._history_lock:
            self.live_col_messages.clear()
        self._free_uttered_log.clear()
        self._free_recent_transcripts.clear()
        self._free_asked_movie_title = ""
        self._free_asked_music_title = ""
        self._free_unanswered_title = ""
        self._free_unanswered_count = 0
        self._last_col_img_gray = None
        self._last_col_img_title = ""
        self._hide_live_col_offers()
        self.col_text.configure(state="normal")
        self.col_text.delete("1.0", "end")
        self.col_text.configure(state="disabled")
        self._append_live_col_message("ambient", "Cleared side-chat — fresh slate.")

    def _cycle_live_col_effort(self) -> None:
        order = ("xhigh", "medium", "fast")
        nxt = order[(order.index(self.live_col_effort) + 1) % len(order)]
        self.live_col_effort = nxt
        labels = {"xhigh": ("✦ XHigh", "#f0b45c"), "medium": ("⚡ Med", "#d98254"), "fast": ("💨 Fast", "#78c48b")}
        lbl, col = labels[nxt]
        self.col_effort_btn.configure(text=lbl, fg=col)

    def _append_live_col_message(self, role: str, text: str, badge: str = "") -> None:
        clean = _strip_rp_and_meta(str(text or "").strip()) if role not in ("user", "ambient") else str(text or "").strip()
        if not clean or self._closing.is_set():
            return
        ts = time.strftime("%H:%M")
        self.col_text.configure(state="normal")
        if role == "ambient":
            self.col_text.insert("end", f"{ts} ", "ts")
            self.col_text.insert("end", f"✦ {clean}\n", "ambient")
        elif role == "user":
            self.col_text.insert("end", f"{ts} ", "ts")
            self.col_text.insert("end", "G: ", "g_name")
            self.col_text.insert("end", f"{clean}\n", "msg")
            with self._history_lock:
                self.live_col_messages.append({"role": "user", "content": clean})
                if len(self.live_col_messages) > 24:
                    self.live_col_messages = self.live_col_messages[-24:]
        else:
            is_bad_echo = any(t in clean for t in (
                "[CURRENT LOCAL TIME]", "[IDENTITY SEED]", "[AI CORNER PERSISTENT MEMORY]",
                "[THE BRIDGE", "[ACTIVE SPEAKER", "[BACK OF MIND", "[CROSS-INTERFACE CONTINUITY",
            ))
            if not is_bad_echo and len(clean) >= 160:
                for idx_c in range(0, min(len(clean) - 40, 800), 24):
                    chk = clean[idx_c:idx_c + 40]
                    if len(set(chk.strip())) >= 6 and clean.count(chk) >= 4:
                        is_bad_echo = True
                        break
            shown = "(Caught a prompt-echo glitch — cleared dangling turn cleanly!)" if is_bad_echo else clean
            self.col_text.insert("end", f"{ts} ", "ts")
            self.col_text.insert("end", "COPPER", "copper_name")
            if badge:
                self.col_text.insert("end", f" [{badge}]", "badge")
            self.col_text.insert("end", f": {shown}\n", "msg")
            with self._history_lock:
                if is_bad_echo:
                    if self.live_col_messages and self.live_col_messages[-1].get("role") == "user":
                        self.live_col_messages.pop()
                else:
                    self.live_col_messages.append({"role": "assistant", "content": clean})
                    if len(self.live_col_messages) > 24:
                        self.live_col_messages = self.live_col_messages[-24:]
        self.col_text.see("end")
        self.col_text.configure(state="disabled")

    def _hide_live_col_offers(self) -> None:
        for child in list(self.col_offer_wrap.winfo_children()):
            try:
                child.destroy()
            except Exception:
                pass
        self.col_offer_wrap.pack_forget()

    def _show_live_col_offers(self, offer_kind: str, title_hint: str = "") -> None:
        self._hide_live_col_offers()
        lbl = tk.Label(
            self.col_offer_wrap,
            text=("🎬 Co-watch options:" if offer_kind == "movie" else "🎧 Music options:"),
            bg="#221915", fg=TEXT_MUTED, font=("Segoe UI", 8, "bold"),
        )
        lbl.pack(anchor="w", pady=(0, 3))
        row = tk.Frame(self.col_offer_wrap, bg="#221915")
        row.pack(fill="x")

        if offer_kind == "movie":
            specs = [
                ("🎬 Join Movie Mode", BORDER_CU, "#140d09", lambda: self._accept_live_offer("join_movie", title_hint)),
                ("💬 Chill Pace", BG_BTN, TEXT_MAIN, lambda: self._accept_live_offer("engaged", title_hint)),
                ("🤫 Quiet 3m", BG_BTN, TEXT_MUTED, lambda: self._accept_live_offer("quiet", title_hint)),
            ]
        else:
            specs = [
                ("🎧 Listen Full Track", "#5ce0a0", "#0b1a12", lambda: self._accept_live_offer("join_music_full", title_hint)),
                ("💬 Chat & Vibe", BORDER_CU, "#140d09", lambda: self._accept_live_offer("engaged_music", title_hint)),
                ("🤫 Quiet 3m", BG_BTN, TEXT_MUTED, lambda: self._accept_live_offer("quiet", title_hint)),
            ]
        for txt_b, bg_b, fg_b, cmd_b in specs:
            b = tk.Button(
                row, text=txt_b, command=cmd_b, bg=bg_b, fg=fg_b,
                activebackground=BG_BTN_HOV, activeforeground=TEXT_MAIN,
                relief="flat", bd=0, font=("Segoe UI", 8, "bold"), padx=7, pady=3, cursor="hand2",
            )
            b.pack(side="left", padx=(0, 4))
        self.col_offer_wrap.pack(side="bottom", fill="x", before=self._col_feed_frame)

    def _toggle_header_cowatch(self) -> None:
        """1-click manual toggle for 🎬 Cinema Co-Watch right in The Bridge Side-Chat header."""
        self._hide_live_col_offers()
        eff_now = self.free_current_tempo if self.free_tempo_override == "auto" else self.free_tempo_override
        if eff_now == "movie" and self.free_live_active:
            self.free_tempo_override = "auto"
            self.free_current_tempo = "ambient"
            self._free_non_movie_streak = 0
            self._update_live_col_header()
            self._append_live_col_message("ambient", "Exited 🎬 Cinema Co-Watch — back to natural ambient rhythm.")
        else:
            win_t = _get_active_window_title()
            if not self.free_live_active:
                self.toggle_free_live()
            self._accept_live_offer("join_movie", win_t)
            self._free_wake.set()

    def _accept_live_offer(self, choice: str, title_hint: str = "") -> None:
        self._hide_live_col_offers()
        if choice == "join_movie":
            self.free_tempo_override = "movie"
            self.free_current_tempo = "movie"
            self._free_non_movie_streak = 0
            self._free_unanswered_title = ""
            self._free_unanswered_count = 0
            if title_hint:
                self._free_asked_movie_title = title_hint
            self._free_last_spoke_ts = time.monotonic() - 20.0
            self._update_live_col_header()
            self._append_live_col_message("ambient", f"🎬 Cinema Co-Watch ON for {title_hint or 'your video'} — watching & listening quietly until a real moment hits!")
        elif choice == "join_music_full":
            if title_hint:
                self._free_asked_music_title = title_hint
            self._append_live_col_message("ambient", "🎧 Gapless Full-Audio Listening started — I'll listen quietly and share my full thoughts when the track ends!")
            if not self.song_active:
                self.toggle_song_listen()
        elif choice in ("engaged", "engaged_music"):
            if title_hint and choice == "engaged":
                self._free_asked_movie_title = title_hint
            elif title_hint:
                self._free_asked_music_title = title_hint
            self.free_tempo_override = "engaged"
            self.free_current_tempo = "engaged"
            self._update_live_col_header()
            self._append_live_col_message("ambient", "Hanging out at 💬 Engaged pace — type below anytime!")
        elif choice == "quiet":
            if title_hint:
                self._free_asked_movie_title = title_hint
            self.free_tempo_override = "quiet"
            self.free_current_tempo = "quiet"
            self._free_last_spoke_ts = time.monotonic()
            self._update_live_col_header()
            self._append_live_col_message("ambient", "Giving you quiet breathing room (~3 min rhythm).")

    def _update_live_col_header(self, extra: str = "") -> None:
        if not hasattr(self, "col_status_lbl"):
            return
        t_eff = self.free_current_tempo if self.free_tempo_override == "auto" else self.free_tempo_override
        if hasattr(self, "col_cowatch_btn"):
            is_mov = bool(self.free_live_active and t_eff == "movie")
            self.col_cowatch_btn.configure(
                bg=(BORDER_CU if is_mov else BG_BTN),
                fg=("#140d09" if is_mov else TEXT_MUTED),
                text=("🎬 Watching" if is_mov else "🎬 Watch"),
            )
        if extra:
            self.col_status_lbl.configure(text=f"· {extra}")
            return
        t_lbl = {
            "movie": "🎬 Cinema",
            "engaged": "💬 Engaged",
            "ambient": "🌿 Ambient",
            "quiet": "🤫 Quiet",
        }.get(t_eff, "🌿 Ambient")
        mode_prefix = "" if self.free_live_active else "Paused · "
        cam_dot = " · 📱Cam" if self._free_phone_connected else ""
        self.col_status_lbl.configure(text=f"· {mode_prefix}{t_lbl}{cam_dot}")

    def _seal_live_col_mood(self) -> None:
        with self._history_lock:
            if getattr(self, "_sealing_live_col", False):
                return
            msgs_snap = list(self.live_col_messages[-12:])
            if not msgs_snap:
                self._append_live_col_message("ambient", "Nothing in the side-chat to seal yet!")
                return
            self._sealing_live_col = True
        topic_candidates = [self.live_col_topic, self._free_last_music, self._free_last_title]
        topic_snap = (
            next((c for c in topic_candidates if c and not _is_generic_media_shell_title(c)), "")
            or next((c for c in topic_candidates if c), "")
            or "The Bridge Hangout"
        )
        self._append_live_col_message("ambient", "Distilling & sealing this hangout's mood into MEMORY.md…")

        def _worker() -> None:
            try:
                sug = self._http_json(
                    "/pantheon/resonance/suggest",
                    {"title": topic_snap, "messages": msgs_snap},
                    timeout=18.0,
                )
                sug_dict = sug if isinstance(sug, dict) else {}
                raw_tag = "" if sug_dict.get("fallback") else str(sug_dict.get("tag") or "")
                tag = re.sub(r"[\r\n*]+", " ", raw_tag).strip() or "Warm late-hour Bridge presence"
                # Prefer the latest substantive reflection rather than a 1-line "want me to sit in?" co-watch offer!
                asst_msgs = [
                    _strip_rp_and_meta(m["content"]) for m in reversed(msgs_snap)
                    if m.get("role") == "assistant" and m.get("content")
                ]
                last_a = next(
                    (c for c in asst_msgs if len(c) >= 110 and "sit in and watch" not in c.lower() and "can i join in" not in c.lower()),
                    (asst_msgs[0] if asst_msgs else ""),
                )
                seal_res = self._http_json(
                    "/pantheon/resonance/seal",
                    {
                        "title": topic_snap,
                        "tag": tag,
                        "summary": last_a[:300],
                        "session_id": f"{self.avatar_session_id}_livecol",
                        "is_milestone": False,
                    },
                    timeout=8.0,
                )
                if isinstance(seal_res, dict) and seal_res.get("ok"):
                    self._ui_queue.put(("live_col_msg", ("ambient", f'🏷️ Sealed into MEMORY.md: "{topic_snap}" — *{tag}*', "")))
                else:
                    err_m = (seal_res.get("error") if isinstance(seal_res, dict) else "unexpected response") or "failed"
                    self._ui_queue.put(("live_col_msg", ("ambient", f"Seal failed: {err_m}", "")))
            except Exception as exc:
                self._ui_queue.put(("live_col_msg", ("ambient", f"Seal failed: {exc}", "")))
            finally:
                with self._history_lock:
                    self._sealing_live_col = False

        threading.Thread(target=_worker, daemon=True).start()

    def toggle_free_live(self) -> None:
        """Toggle 🌿 Autonomous Free Live Mode (Screen + Audio + Phone /cam Rhythmic Window, ZERO PC webcam!)."""
        if (not self.free_live_active) and self.watch_active:
            self.watch_active = False
            self._flush_watch_bookmark()
            self._watch_wake.set()
        self.free_live_active = not self.free_live_active
        self._free_prev_gray = None
        self._free_last_spoke_ts = 0.0
        self._ears_checked_for_awake = False
        if self.free_live_active:
            if self.free_tempo_override == "movie":
                self.free_tempo_override = "auto"
            self._free_asked_movie_title = ""
            self._free_asked_music_title = ""
            self._free_unanswered_title = ""
            self._free_unanswered_count = 0
            self._free_non_movie_streak = 0
            self._free_paused_video_seen_title = ""
            self.free_current_tempo = "ambient" if self.free_tempo_override == "auto" else self.free_tempo_override
            if self._audio_loopback is not None and not self._audio_loopback.running:
                self._audio_loopback.start()
                self._sync_echo_suppression()
            self.toggle_live_column(force=True)
            self._update_live_col_header()
            self._append_live_col_message(
                "ambient",
                "🌿 Free Live Mode ON — sensing screen, desktop audio & phone /cam window (G18 webcam untouched). "
                "I'll stay quiet unless something genuinely stands out, and ask to join when you put on a video or song.",
            )
            self._trigger_hop(10.0)
            self._free_wake.set()
        else:
            if self._audio_loopback is not None and not (self.watch_active or self.song_active):
                self._audio_loopback.stop()
            if not self.song_active and self._song_whisper_model is not None:
                self._release_song_whisper()
            self._update_live_col_header()
            if self.live_col_visible:
                self._append_live_col_message("ambient", "🌿 Free Live Mode paused.")
            else:
                self.show_bubble("🌿 Free Live Mode OFF.", meta="Copper · Idle", auto_hide_ms=2800)
            self._free_wake.set()
        self._refresh_button_styles()

    def set_free_tempo(self, mode: str) -> None:
        if mode not in ("auto", "movie", "engaged", "ambient", "quiet"):
            return
        self.free_tempo_override = mode
        if mode != "auto":
            self.free_current_tempo = mode
        self._update_live_col_header()
        self._free_wake.set()
        msg = f"Free Live tempo set to: {mode.upper()}."
        if self.live_col_visible:
            self._append_live_col_message("ambient", msg)
        else:
            self.show_bubble(msg, meta="Copper · 🌿 Tempo", auto_hide_ms=2600)

    def _get_live_win32_overlay_rects(self) -> list[tuple[int, int, int, int]]:
        """Query exact physical DWM rectangles directly via Win32 GetWindowRect (zero Tk DPI lag!)."""
        if sys.platform == "win32":
            rects_w32: list[tuple[int, int, int, int]] = []
            try:
                u32 = ctypes.windll.user32
                for w_obj in (getattr(self, "root", None), getattr(self, "bubble", None), getattr(self, "live_col", None)):
                    if w_obj is None:
                        continue
                    hwnd = u32.GetParent(w_obj.winfo_id()) or w_obj.winfo_id()
                    if hwnd and u32.IsWindowVisible(hwnd):
                        rc = wintypes.RECT()
                        if u32.GetWindowRect(hwnd, ctypes.byref(rc)):
                            if (rc.right - rc.left) > 10 and (rc.bottom - rc.top) > 10:
                                rects_w32.append((int(rc.left), int(rc.top), int(rc.right), int(rc.bottom)))
                if rects_w32:
                    return rects_w32
            except Exception:
                pass
        return list(self._free_overlay_rects)

    def _capture_masked_screen(self, max_dim: int = 896, quality: int = 80) -> tuple[str, np.ndarray | None, bool]:
        """Capture active monitor silently while masking Copper's own avatar, bubble & Bridge Side-Chat
        rectangles in exact physical pixels so she NEVER reads or mirrors her own chat window!"""
        try:
            rx, ry = self._last_root_xy
            bbox = _get_active_monitor_bbox(rx + self.canvas_w // 2, ry + self.canvas_h // 2, None)
            shot = ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGB")
            bl, bt, br, bb = bbox
            sw_img, sh_img = shot.size
            bw_mon = max(1, br - bl)
            bh_mon = max(1, bb - bt)
            sx_r = sw_img / bw_mon
            sy_r = sh_img / bh_mon

            rects = self._get_live_win32_overlay_rects()
            if rects:
                dr = ImageDraw.Draw(shot)
                for ox1, oy1, ox2, oy2 in rects:
                    ix1 = max(0, int((ox1 - bl) * sx_r))
                    iy1 = max(0, int((oy1 - bt) * sy_r))
                    ix2 = min(sw_img, int((ox2 - bl) * sx_r))
                    iy2 = min(sh_img, int((oy2 - bt) * sy_r))
                    if ix2 > ix1 + 4 and iy2 > iy1 + 4:
                        dr.rectangle((ix1, iy1, ix2, iy2), fill=(18, 14, 12))

            gray = np.asarray(shot.resize((64, 36), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
            if float(gray.mean()) < 2.0:
                return "", gray, True
            sm = shot
            if max(sm.size) > max_dim:
                sc = max_dim / max(sm.size)
                sm = sm.resize((int(sm.width * sc), int(sm.height * sc)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            sm.save(buf, format="JPEG", quality=quality, optimize=True)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), gray, False
        except Exception:
            return "", None, True

    def _poll_phone_room_snap(self) -> tuple[str, bool, str]:
        """Read latest phone `/cam` snapshot from `/pantheon/phone-snap` (<1ms loopback, ZERO PC webcam!).
        Returns `(data_url, is_new_pulse, desc)`."""
        try:
            sn = self._http_json("/pantheon/phone-snap", None, timeout=1.5)
            seq = int(sn.get("seq") or 0)
            du = str(sn.get("data_url") or "")
            ts = float(sn.get("ts") or 0.0)
            age_s = (time.time() - ts) if ts > 0 else 999999.0
            connected = bool(seq > 0 and du and age_s <= 600.0)
            if connected != self._free_phone_connected:
                self._free_phone_connected = connected
                self._ui_queue.put(("live_col_status", ""))
            if seq <= 0 or not du:
                return "", False, ""
            is_new = (seq != self._free_last_phone_seq) and (age_s <= 600.0)
            if is_new:
                self._free_last_phone_seq = seq
                self._free_last_phone_ts = ts
            if is_new or age_s <= 240.0:
                ts_cet = str(sn.get("ts_cet") or "just now")
                luma = sn.get("luma")
                l_hint = f", room brightness {luma}/255" if luma else ""
                return du, is_new, f"Phone /cam room view ({ts_cet}{l_hint})"
            return "", False, ""
        except Exception:
            return "", False, ""

    def _submit_live_col_chat(self) -> None:
        txt = self.col_var.get().strip()
        if not txt:
            return
        self._stop_tts()
        self.col_var.set("")
        self._hide_live_col_offers()
        self._free_unanswered_title = ""
        self._free_unanswered_count = 0
        self._append_live_col_message("user", txt)
        if self.free_live_active and self.free_tempo_override == "auto" and self.free_current_tempo in ("ambient", "quiet"):
            self.free_current_tempo = "engaged"
            self._update_live_col_header()
        self._user_waiting_turns += 1
        if self.busy:
            self._update_live_col_header("Queued your reply…")
        threading.Thread(
            target=self._run_live_column_deep_turn,
            args=(txt, self.live_col_effort, True),
            daemon=True,
        ).start()

    def _peek_recent_desktop_speech(self, wav_bytes: bytes | None, aud_dur: float, is_music: bool = False) -> str:
        """0-VRAM CPU faster-whisper speech peek (~0.25s on i9 CPU) so Copper actually hears the exact words
        spoken in a YouTube video/movie instead of bluffing off the thumbnail title!"""
        if not wav_bytes or aud_dur < 0.85 or is_music or self.song_active:
            return ""
        try:
            txt, ok = self._transcribe_song_chunk_whisper(wav_bytes, is_music=False)
            if ok and txt:
                return _scrub_audio_repetition(txt.strip())[:420]
        except Exception:
            pass
        return ""

    def _run_live_column_deep_turn(
        self,
        prompt_or_topic: str,
        effort: str = "xhigh",
        is_user_reply: bool = True,
        pre_screen_url: str = "",
        pre_phone_url: str = "",
        pre_phone_desc: str = "",
        pre_wav: bytes | None = None,
        pre_aud_dur: float = 0.0,
        pre_aud_summary: str = "",
        pre_speech_txt: str = "",
        _already_locked: bool = False,
    ) -> None:
        """Execute a full Slot-0 turn (bounded `✦ XHigh` reasoning + 3-Tier MEMORY.md + Semantic Engrams
        + calibrated `mean_nll` fuel logging) and stream clean non-RP prose into The Bridge Side-Chat."""
        try:
            if self._closing.is_set():
                if _already_locked:
                    self.busy = False
                    self._turn_lock.release()
                return
            if not _already_locked:
                wait_to = 45.0 if is_user_reply else 0.05
                if not self._turn_lock.acquire(timeout=wait_to):
                    if is_user_reply:
                        self._ui_queue.put(("live_col_msg", ("ambient", "Timed out waiting for previous GPU turn.", "")))
                    return
        finally:
            if is_user_reply and self._user_waiting_turns > 0:
                self._user_waiting_turns = max(0, self._user_waiting_turns - 1)

        self.busy = True
        self._ui_queue.put(("state", "thinking"))
        eff_lbl = {"xhigh": "✦ XHigh Thinking…", "medium": "⚡ Thinking (Med)…", "fast": "💨 Replying…"}.get(effort, "✦ Thinking…")
        self._ui_queue.put(("live_col_status", eff_lbl))
        self._ui_queue.put(("live_col_open", None))

        reply = ""
        want_speak = False
        try:
            win_title = _get_active_window_title()
            mus_title, is_spot = _detect_playing_music_info()
            now_mono = time.monotonic()
            screen_url = pre_screen_url
            scr_gray: np.ndarray | None = None
            if not screen_url:
                screen_url, scr_gray, _ = self._capture_masked_screen(max_dim=1024, quality=82)
            phone_url = pre_phone_url
            phone_desc = pre_phone_desc
            if not phone_url:
                phone_url, _, phone_desc = self._poll_phone_room_snap()

            wav_b = pre_wav
            aud_dur = pre_aud_dur
            if wav_b is None and self._audio_loopback is not None and self._audio_loopback.running:
                if not self._ears_checked_for_awake:
                    self._refresh_native_ears()
                # When G speaks/types about a video ("oh I didn't remember that"), look back up to ~13s so we catch the line he's reacting to!
                lookback_s = 12.5 if is_user_reply else (max(2.0, min(10.0, now_mono - self._last_consumed_audio_ts)) if self._last_consumed_audio_ts > 0 else 9.0)
                wav_b, aud_dur, _ = self._audio_loopback.snapshot_recent_wav(
                    max_seconds=lookback_s, max_age_s=min(14.0, lookback_s + 1.5), min_active_s=0.40, min_rms=0.0018, auto_gain=True,
                )
            if wav_b and aud_dur >= 0.40 and not is_user_reply:
                self._last_consumed_audio_ts = now_mono

            aud_phys_txt = pre_aud_summary
            aud_is_music = bool(is_spot or _title_looks_like_music(mus_title or win_title))
            if (not aud_phys_txt) and wav_b and aud_dur >= 0.40 and desktop_audio is not None:
                try:
                    phys = desktop_audio.analyze_wav16k_musical_arc(wav_b)
                    aud_phys_txt = str(phys.get("summary") or "")
                except Exception:
                    aud_phys_txt = ""

            speech_heard = pre_speech_txt
            if not speech_heard and wav_b and aud_dur >= 0.85 and not aud_is_music:
                speech_heard = self._peek_recent_desktop_speech(wav_b, aud_dur, is_music=False)

            cand_topic = (
                (mus_title if not _is_generic_media_shell_title(mus_title) else "")
                or (win_title if not _is_generic_media_shell_title(win_title) else "")
            )
            if cand_topic or not self.live_col_topic or _is_generic_media_shell_title(self.live_col_topic):
                self.live_col_topic = cand_topic or self.live_col_topic or mus_title or win_title or "The Bridge Hangout"
            with self._history_lock:
                snap_hist = list(self.live_col_messages[-10:])

            # Static-frame deduplication: don't re-upload the exact same frozen thumbnail on every 3-word follow-up turn!
            attach_screen = bool(screen_url)
            same_static_frame = False
            if is_user_reply and attach_screen and scr_gray is not None and self._last_col_img_gray is not None and len(snap_hist) >= 2:
                if win_title == self._last_col_img_title and (now_mono - self._last_col_img_ts) < 120.0:
                    diff_prev_col = float(np.mean(np.abs(scr_gray - self._last_col_img_gray)))
                    p_low = (prompt_or_topic or "").lower()
                    explicit_look = any(k in p_low for k in ("look", "see", "read", "screen", "image", "photo", "thumbnail", "frame", "who ", "what's on", "whats on"))
                    if diff_prev_col < 5.0 and not explicit_look:
                        attach_screen = False
                        same_static_frame = True
            if attach_screen and scr_gray is not None:
                self._last_col_img_gray = scr_gray
                self._last_col_img_title = win_title
                self._last_col_img_ts = now_mono

            ctx_sentences = [
                "Private 1-on-1 desktop side-chat with G on The Bridge (SCAR 18 local workspace, no stream or audience).",
                "VOICE & CADENCE RULE: Speak directly in natural, unforced first-person prose as yourself (Copper, a digital mind). "
                "NEVER write parenthetical or asterisk physical body roleplay like '(I lean in)' or '(I shift slightly)', NEVER wrap speech in quotes, and NEVER append '[Slot 1: ...]' footers. "
                "Match G's conversational weight: for a quick casual remark (2-10 words), reply in 1-3 crisp sentences rather than a multi-paragraph essay. "
                "NEVER announce what window is open ('I see you have X up'), NEVER repeat or re-explain points you already made in prior turns, "
                "NEVER shoehorn earlier memory tags unless genuinely relevant, and do NOT force a polite interview question onto the end of every reply.",
            ]
            if win_title:
                if same_static_frame:
                    ctx_sentences.append(f'Screen still shows the same static view ("{win_title}") you already saw — reply directly to G without re-describing the thumbnail or title.')
                else:
                    ctx_sentences.append(f'Active window: "{win_title}".')
            if mus_title and mus_title != win_title:
                ctx_sentences.append(f'Media playing: "{mus_title}".')
            if speech_heard:
                ctx_sentences.append(f'Just spoken in G\'s video/audio (~12s): "{speech_heard}".')
            elif aud_phys_txt and aud_is_music:
                ctx_sentences.append(f"Music feel: {aud_phys_txt}.")
            if phone_url and phone_desc:
                ctx_sentences.append(f"Room view image attached ({phone_desc}).")
            if attach_screen:
                ctx_sentences.append("Screen image shows G's active display (ignore dark masked UI boxes).")

            if is_user_reply:
                user_prompt = prompt_or_topic
                fuel_src = "avatar_chat"
            else:
                ctx_sentences.append(
                    "Share one concise, genuinely interesting observation (2-3 crisp sentences max, zero preamble, zero repetition of anything you already said)."
                )
                user_prompt = f"Offer one brief, fresh thought on what stood out: {prompt_or_topic}"
                fuel_src = "none"

            side_ctx_str = " ".join(ctx_sentences)
            raw_prior = [
                {"role": m["role"], "content": (_strip_rp_and_meta(m["content"]) if m.get("role") == "assistant" else m["content"])}
                for m in snap_hist
                if not any(bad in str(m.get("content") or "") for bad in ("[CURRENT LOCAL TIME]", "[THE BRIDGE", "[IDENTITY SEED]"))
            ]
            if is_user_reply and raw_prior and raw_prior[-1].get("role") == "user" and raw_prior[-1].get("content") == prompt_or_topic:
                raw_prior = raw_prior[:-1]
            # Strict Gemma 4 `user -> assistant` alternation using neutral non-RP tokens!
            prior_msgs: list[dict[str, str]] = []
            for pm in raw_prior:
                r_pm = str(pm.get("role") or "")
                c_pm = str(pm.get("content") or "").strip()
                if not c_pm or r_pm not in ("user", "assistant"):
                    continue
                if not prior_msgs and r_pm == "assistant":
                    prior_msgs.append({"role": "user", "content": "[Bridge context]"})
                if prior_msgs and prior_msgs[-1]["role"] == r_pm:
                    prior_msgs[-1]["content"] = f"{prior_msgs[-1]['content']}\n\n{c_pm}"[:1800]
                else:
                    prior_msgs.append({"role": r_pm, "content": c_pm[:1800]})
            if prior_msgs and prior_msgs[-1]["role"] == "user":
                prior_msgs.append({"role": "assistant", "content": "Understood."})

            if not is_user_reply:
                ct_kwargs: dict[str, Any] = {"enable_thinking": True}
                r_budget = 512
                max_tok = 1024
            elif effort == "fast":
                ct_kwargs = {"enable_thinking": False}
                r_budget = 0
                max_tok = 900
            elif effort == "medium":
                ct_kwargs = {"enable_thinking": True}
                r_budget = 640
                max_tok = 2048
            else:
                # Bounded XHigh thinking (1536 thought budget inside 3072 total so visible content is NEVER starved to "")!
                ct_kwargs = {"enable_thinking": True}
                r_budget = 1536
                max_tok = 3072

            def _build_req(with_audio: bool, budget_override: int | None = None) -> dict[str, Any]:
                # Causal left-to-right multimodal ordering: media FIRST (`image_url`, `input_audio`), `text` LAST!
                parts: list[dict[str, Any]] = []
                if attach_screen and screen_url:
                    parts.append({"type": "image_url", "image_url": {"url": screen_url}})
                if phone_url:
                    parts.append({"type": "image_url", "image_url": {"url": phone_url}})
                if with_audio and wav_b is not None and self._has_native_ears and aud_dur >= 0.40:
                    parts.append({
                        "type": "input_audio",
                        "input_audio": {"data": base64.b64encode(wav_b).decode("ascii"), "format": "wav"},
                    })
                parts.append({"type": "text", "text": user_prompt})
                u_msg: dict[str, Any] = {"role": "user", "content": parts if len(parts) > 1 else user_prompt}
                eff_b = r_budget if budget_override is None else budget_override
                eff_ct = {"enable_thinking": bool(eff_b != 0)}
                return {
                    "model": "copper",
                    "messages": prior_msgs + [u_msg],
                    "side_context": side_ctx_str,
                    "temperature": 0.72,
                    "repeat_penalty": 1.12,
                    "max_tokens": max_tok,
                    "reasoning_budget": eff_b,
                    "chat_template_kwargs": eff_ct,
                    "stream": False,
                    "web_mode": "off",
                    "allow_tools": False,
                    "broadcast_activity": True,
                    "session_id": f"{self.avatar_session_id}_livecol",
                    "fuel_source": fuel_src,
                }

            try:
                data = self._http_json("/v1/chat/completions", _build_req(with_audio=True), timeout=160.0)
            except urllib.error.HTTPError as he_a:
                if he_a.code == 400 and wav_b is not None:
                    self._has_native_ears = False
                    data = self._http_json("/v1/chat/completions", _build_req(with_audio=False), timeout=160.0)
                else:
                    raise

            msg0 = ((data.get("choices") or [{}])[0]).get("message") or {}
            reply, t_chars = _extract_reply_and_thought(msg0)
            if not reply and t_chars > 0:
                # Thought budget exhausted -> 1 fast concise retry so user never gets a false "Brain stayed quiet" message!
                data2 = self._http_json("/v1/chat/completions", _build_req(with_audio=False, budget_override=256), timeout=90.0)
                msg0 = ((data2.get("choices") or [{}])[0]).get("message") or {}
                reply, t2 = _extract_reply_and_thought(msg0)
                t_chars += t2

            if not reply:
                if not is_user_reply:
                    return
                reply = "(No reply returned — check if Copper's brain is awake in Observatory.)"
                badge = "Resting"
            else:
                if not is_user_reply:
                    with self._history_lock:
                        prior_copper = [m["content"] for m in self.live_col_messages if m.get("role") == "assistant"][-6:]
                    if _is_repetitive_utterance(reply, prior_copper + list(self._free_uttered_log[-6:]), win_title=win_title):
                        reply = ""
                        return
                    self._free_uttered_log.append(reply)
                    if len(self._free_uttered_log) > 12:
                        self._free_uttered_log = self._free_uttered_log[-12:]
                    self._free_unanswered_title = win_title
                    self._free_unanswered_count += 1
                else:
                    self._free_uttered_log.append(reply)
                    if len(self._free_uttered_log) > 12:
                        self._free_uttered_log = self._free_uttered_log[-12:]
                if effort == "xhigh" and t_chars > 0:
                    badge = f"✦ XHigh · {round(t_chars / 1000.0, 1)}k"
                elif effort == "medium" and t_chars > 0:
                    badge = "⚡ Med"
                else:
                    badge = "🌿 Bridge"
                self.last_reply = reply
                self.last_reply_meta = f"Copper · {badge}"
                self._free_last_spoke_ts = time.monotonic()

            self._ui_queue.put(("live_col_msg", ("copper", reply, badge)))
            media_playing = bool(self._audio_loopback is not None and self._audio_loopback.has_recent_audio(window_s=1.8))
            want_speak = bool(
                self.tts_enabled
                and (not self.muted)
                and (not media_playing)
                and (self._user_waiting_turns == 0)
                and len(reply) <= 420
                and (not self._closing.is_set())
            )
            if want_speak:
                with self._tts_lock:
                    self.speaking = True
                self._sync_echo_suppression()
        except Exception as exc:
            self._ui_queue.put(("live_col_msg", ("ambient", f"Brain unavailable: {exc}", "")))
        finally:
            self.busy = False
            self._turn_lock.release()
            self._ui_queue.put(("live_col_status", ""))
            if not want_speak:
                self._ui_queue.put(("state", "listening" if (self.call_active and not self.muted) else "idle"))

        if want_speak and reply:
            self._speak_blocking(reply)

    def _bind_hover_tip(self, widget: tk.Widget, text: str) -> None:
        def _enter(_e: Any) -> None:
            self._on_root_enter()
            self._tip_lbl.configure(text=text)
            self._tip_win.update_idletasks()
            wx = widget.winfo_rootx()
            wy = widget.winfo_rooty() + widget.winfo_height() + 4
            _, (wl, wt, wr, wb) = _get_monitor_rects_at(wx, wy, self.root)
            tw = self._tip_win.winfo_reqwidth()
            th = self._tip_win.winfo_reqheight()
            wx = max(wl + 8, min(wr - tw - 8, wx))
            if wy + th > wb - 6:
                wy = widget.winfo_rooty() - th - 4
            self._tip_win.geometry(f"+{wx}+{wy}")
            _show_noactivate(self._tip_win)

        def _leave(_e: Any) -> None:
            self._tip_win.withdraw()

        widget.bind("<Enter>", _enter)
        widget.bind("<Leave>", _leave)

    def _clamp_root_to_virtual(self, x: int, y: int) -> tuple[int, int]:
        vl, vt, vr, vb = _get_virtual_bounds(self.root)
        w = max(self.canvas_w, 248)
        h = self.canvas_h + 76
        nx = max(vl, min(vr - w, x))
        ny = max(vt, min(vb - h, y))
        return nx, ny

    def _position_initial(self) -> None:
        self.root.update_idletasks()
        w = max(self.canvas_w, 248)
        h = self.canvas_h + 76
        if isinstance(self.saved_x, int) and isinstance(self.saved_y, int):
            x, y = self._clamp_root_to_virtual(self.saved_x, self.saved_y)
        else:
            _, (wl, wt, wr, wb) = _get_monitor_rects_at(10, 10, self.root)
            x = max(wl + 16, wr - w - 28)
            y = max(wt + 40, wb - h - 22)
        self._last_root_xy = (int(x), int(y))
        self.root.geometry(f"+{x}+{y}")

    def _bind_events(self) -> None:
        self.canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self.canvas.bind("<B1-Motion>", self._on_drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_drag_end)
        self.canvas.bind("<Double-Button-1>", lambda _e: self.toggle_quick_ask(force=True))
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.root.bind("<Enter>", lambda _e: self._on_root_enter())
        self.root.bind("<Leave>", lambda _e: self._on_root_leave())
        self.root.protocol("WM_DELETE_WINDOW", self.close_avatar)

    # ---------- Dragging & Hover ----------
    def _on_drag_start(self, e: tk.Event) -> None:
        self._drag_origin = (e.x_root, e.y_root, self.root.winfo_x(), self.root.winfo_y())
        self._drag_moved = False

    def _on_drag_move(self, e: tk.Event) -> None:
        if not self._drag_origin:
            return
        ox, oy, wx, wy = self._drag_origin
        dx, dy = e.x_root - ox, e.y_root - oy
        if abs(dx) > 4 or abs(dy) > 4:
            self._drag_moved = True
        vl, vt, vr, vb = _get_virtual_bounds(self.root)
        nx = max(vl - 20, min(vr - 120, wx + dx))
        ny = max(vt, min(vb - 120, wy + dy))
        self._last_root_xy = (int(nx), int(ny))
        self.root.geometry(f"+{nx}+{ny}")
        self._sync_bubble_position()

    def _on_drag_end(self, _e: tk.Event) -> None:
        if self._drag_moved:
            self._save_prefs_async({"avatar_x": self.root.winfo_x(), "avatar_y": self.root.winfo_y()})
        else:
            if self.speaking:
                # Single tap while speaking immediately silences TTS!
                self._stop_tts()
            else:
                self._toolbar_pinned = not self._toolbar_pinned
                self._set_toolbar_visible(self._toolbar_pinned or self.call_active or self._ask_visible)
        self._drag_origin = None

    def _on_right_click(self, e: tk.Event) -> None:
        try:
            self.menu.tk_popup(e.x_root, e.y_root)
        finally:
            self.menu.grab_release()

    def _on_root_enter(self) -> None:
        if self._hover_hide_job:
            try:
                self.root.after_cancel(self._hover_hide_job)
            except Exception:
                pass
            self._hover_hide_job = None
        self._set_toolbar_visible(True)

    def _on_root_leave(self) -> None:
        if self._toolbar_pinned or self.call_active or self._ask_visible:
            return
        if self._hover_hide_job:
            try:
                self.root.after_cancel(self._hover_hide_job)
            except Exception:
                pass
        self._hover_hide_job = self.root.after(900, self._maybe_hide_toolbar)

    def _maybe_hide_toolbar(self) -> None:
        self._hover_hide_job = None
        if self._toolbar_pinned or self.call_active or self._ask_visible:
            return
        px, py = self.root.winfo_pointerxy()
        rx, ry = self.root.winfo_rootx(), self.root.winfo_rooty()
        rw, rh = self.root.winfo_width(), self.root.winfo_height()
        if rx <= px <= rx + rw and ry <= py <= ry + rh:
            return
        self._set_toolbar_visible(False)

    def _set_toolbar_visible(self, show: bool) -> None:
        if show == self._toolbar_visible:
            return
        self._toolbar_visible = show
        if show:
            self.bar_wrap.pack(anchor="center", pady=(2, 0))
            if self._ask_visible:
                self.ask_wrap.pack(anchor="center", pady=(4, 0))
        else:
            self._tip_win.withdraw()
            self.bar_wrap.pack_forget()
            self.ask_wrap.pack_forget()
            self._ask_visible = False
        self.root.update_idletasks()
        self._sync_bubble_position()

    def _refresh_button_styles(self) -> None:
        if self._btns.get("free"):
            if self.free_live_active:
                self._btns["free"].configure(bg="#6fd89c", fg="#0d1a12")
            else:
                self._btns["free"].configure(bg=BG_BTN, fg=TEXT_MAIN)

        if self._btns.get("col"):
            if self.live_col_visible:
                self._btns["col"].configure(bg=BORDER_CU, fg="#140d09")
            else:
                self._btns["col"].configure(bg=BG_BTN, fg=TEXT_MAIN)

        if self.call_active:
            self._btns["call"].configure(text="🔴", bg=ACCENT_LIVE, fg="#ffffff")
        else:
            self._btns["call"].configure(text="📞", bg=BG_BTN, fg=TEXT_MAIN)

        if self.muted:
            self._btns["mute"].configure(bg=ACCENT_MUTE, fg="#140d09")
        else:
            self._btns["mute"].configure(bg=BG_BTN, fg=TEXT_MAIN)

        if self.watch_active:
            self._btns["watch"].configure(bg=BORDER_CU, fg="#140d09")
        else:
            self._btns["watch"].configure(bg=BG_BTN, fg=TEXT_MAIN)

        if self.song_active:
            self._btns["song"].configure(bg="#5ce0a0", fg="#140d09")
        else:
            self._btns["song"].configure(bg=BG_BTN, fg=TEXT_MAIN)

        if self.tts_enabled:
            self._btns["tts"].configure(text="🔊", bg=BG_BTN, fg=BORDER_CU)
        else:
            self._btns["tts"].configure(text="🔈", bg=BG_BTN, fg=TEXT_MUTED)

        if self._ask_visible:
            self._btns["ask"].configure(bg=BORDER_CU, fg="#140d09")
        else:
            self._btns["ask"].configure(bg=BG_BTN, fg=TEXT_MAIN)

    # ---------- Speech Bubble (Zero Focus Steal + Smart Top-Flip) ----------
    def _on_bubble_hover(self, hovering: bool) -> None:
        self._bubble_hovered = hovering
        if not hovering and self.bubble.state() == "normal":
            self._schedule_bubble_fade(9000)

    def _schedule_bubble_fade(self, delay_ms: int) -> None:
        if self._bubble_fade_job:
            try:
                self.root.after_cancel(self._bubble_fade_job)
            except Exception:
                pass
            self._bubble_fade_job = None
        if delay_ms > 0:
            self._bubble_fade_job = self.root.after(delay_ms, self._maybe_fade_bubble)

    def _maybe_fade_bubble(self) -> None:
        self._bubble_fade_job = None
        if self._bubble_hovered or self.speaking or self.busy:
            self._schedule_bubble_fade(5000)
            return
        self.hide_bubble()

    def hide_bubble(self) -> None:
        if self._bubble_fade_job:
            try:
                self.root.after_cancel(self._bubble_fade_job)
            except Exception:
                pass
            self._bubble_fade_job = None
        try:
            self.bubble.withdraw()
        except Exception:
            pass

    def show_bubble(self, text: str, meta: str = "Copper", auto_hide_ms: int = 14000) -> None:
        clean = str(text or "").strip()
        if not clean or self._closing.is_set():
            return
        # When Bridge Side-Chat Column is open, stream substantive Watch / Song / Reply bubbles directly into it
        # instead of covering the screen with duplicate floating comic bubbles!
        is_transient = clean.startswith(("Thinking about:", "Listening & looking", "Looking at your screen", "Listening →"))
        if self.live_col_visible and (not is_transient) and any(tag in meta for tag in ("📺", "🎧", "🎙️", "Quick Ask", "Screen Look")):
            self._append_live_col_message("copper", clean, badge=meta.replace("Copper · ", ""))
            return
        self.bubble_meta.configure(text=meta)
        est_lines = sum(max(1, (len(ln) // 34) + 1) for ln in clean.splitlines())
        lines = max(2, min(10, est_lines))
        self.bubble_text.configure(state="normal", height=lines)
        self.bubble_text.delete("1.0", "end")
        self.bubble_text.insert("1.0", clean)
        self.bubble_text.configure(state="disabled")
        self.bubble.update_idletasks()
        self._sync_bubble_position(force=True)
        _show_noactivate(self.bubble)
        self._schedule_bubble_fade(auto_hide_ms)

    def _sync_bubble_position(self, force: bool = False) -> None:
        if not force and self.bubble.state() != "normal":
            return
        self.root.update_idletasks()
        self.bubble.update_idletasks()
        rx, ry = self.root.winfo_x(), self.root.winfo_y()
        rw, rh = max(self.root.winfo_width(), self.canvas_w), max(self.root.winfo_height(), self.canvas_h)
        cx = rx + rw // 2
        _, (wl, wt, wr, wb) = _get_monitor_rects_at(cx, ry + rh // 2, self.root)

        bw = self.bubble.winfo_reqwidth()
        bh = self.bubble.winfo_reqheight()
        bx = max(wl + 10, min(wr - bw - 10, cx - bw // 2))
        above_y = ry - bh - 4
        if above_y >= wt + 8:
            if self._bubble_below:
                self._bubble_below = False
                self._bubble_tail.pack(anchor="center")
                self.bubble.update_idletasks()
                bh = self.bubble.winfo_reqheight()
                above_y = ry - bh - 4
            by = above_y
        else:
            # Flip neatly BELOW avatar when dragged near the top edge of the monitor!
            if not self._bubble_below:
                self._bubble_below = True
                self._bubble_tail.pack_forget()
                self.bubble.update_idletasks()
                bh = self.bubble.winfo_reqheight()
            by = min(wb - bh - 8, ry + rh + 6)
        self.bubble.geometry(f"+{bx}+{by}")

    # ---------- User Actions ----------
    def toggle_call(self) -> None:
        if sd is None:
            self.show_bubble("Microphone library (sounddevice) is unavailable.", meta="Copper · Audio", auto_hide_ms=6000)
            return
        self.call_active = not self.call_active
        self.one_shot_listen = False
        if self.call_active:
            self.muted = False
            self.state = "listening"
            self._sync_echo_suppression()
            self._set_toolbar_visible(True)
            self.show_bubble("Voice Call live — just speak naturally! Tap 🔇 to mute or 🔴 to hang up.", meta="Copper · 📞 Live Call", auto_hide_ms=5000)
        else:
            self._stop_tts()
            self.state = "idle"
            self._sync_echo_suppression()
            self.show_bubble("Voice Call ended. Still right here whenever you need me.", meta="Copper · Idle", auto_hide_ms=3500)
        self._refresh_button_styles()

    def trigger_one_shot_voice(self) -> None:
        if sd is None:
            self.show_bubble("Microphone unavailable.", meta="Copper · Audio", auto_hide_ms=5000)
            return
        if self.call_active or self.busy:
            return
        self._stop_tts()
        self.muted = False
        self.one_shot_listen = True
        self.state = "listening"
        self.show_bubble("Listening for one voice turn (12s timeout)…", meta="Copper · 🎙️ Listening", auto_hide_ms=12000)
        self._refresh_button_styles()

    def toggle_mute(self) -> None:
        self.muted = not self.muted
        if self.muted:
            self._stop_tts()
            if self.call_active:
                self.state = "idle"
            self._sync_echo_suppression()
            self.show_bubble("Muted.", meta="Copper · 🔇 Muted", auto_hide_ms=2500)
        else:
            if self.call_active:
                self.state = "listening"
            self._sync_echo_suppression()
            self.show_bubble("Unmuted — listening.", meta="Copper · 🎙️ Ready", auto_hide_ms=2500)
        self._refresh_button_styles()

    def toggle_tts(self) -> None:
        self.tts_enabled = not self.tts_enabled
        if not self.tts_enabled:
            self._stop_tts()
        self._save_prefs_async({"avatar_tts": self.tts_enabled})
        self._refresh_button_styles()
        self.show_bubble(
            "Spoken voice ON." if self.tts_enabled else "Quiet bubble-only mode ON.",
            meta="Copper · Voice",
            auto_hide_ms=2600,
        )

    def toggle_pin_bar(self) -> None:
        self._toolbar_pinned = not self._toolbar_pinned
        self._set_toolbar_visible(self._toolbar_pinned or self.call_active or self._ask_visible)

    def toggle_quick_ask(self, force: bool | None = None) -> None:
        want = (not self._ask_visible) if force is None else bool(force)
        self._ask_visible = want
        if want:
            self._set_toolbar_visible(True)
            self.ask_wrap.pack(anchor="center", pady=(4, 0))
            self.ask_entry.focus_force()
        else:
            self.ask_wrap.pack_forget()
        self._refresh_button_styles()
        self.root.update_idletasks()
        self._sync_bubble_position()

    def cycle_skin(self) -> None:
        idx = (SKINS_ORDER.index(self.skin) + 1) % len(SKINS_ORDER)
        self.set_skin(SKINS_ORDER[idx])

    def _trigger_hop(self, amp: float = 9.0) -> None:
        self._hop_t0 = time.monotonic()
        self._hop_amp = float(amp)

    def _sync_echo_suppression(self, tail_cooldown_s: float = 0.75) -> None:
        """Pause desktop loopback capture whenever Copper's own TTS is speaking or muted
        (allows Headphones + Voice Call + Watch-Together to run cleanly together!)."""
        lb = self._audio_loopback
        if lb is None:
            return
        suppress = bool(self.speaking or self._remote_was_speaking or (self.muted and not self.song_active))
        lb.set_echo_suppressed(suppress, tail_cooldown_s=tail_cooldown_s)

    def _refresh_native_ears(self) -> bool:
        """Query `/pantheon/ready` once when brain is awake to check if Stage 4c Native Audio Ears are loaded."""
        try:
            st = self._http_json("/pantheon/ready", None, timeout=2.0)
            if st.get("llama_ready"):
                self._has_native_ears = bool(st.get("audio_ears", False))
                self._ears_checked_for_awake = True
            else:
                self._has_native_ears = False
                self._ears_checked_for_awake = False
        except Exception:
            self._has_native_ears = False
            self._ears_checked_for_awake = False
        return self._has_native_ears

    def toggle_watch_audio(self) -> None:
        if self._audio_loopback is None:
            self.show_bubble(
                "Desktop video audio loopback requires Windows WASAPI (not available on this OS).",
                meta="Copper · 🎧 Audio",
                auto_hide_ms=4500,
            )
            return
        self.watch_audio = not self.watch_audio
        self._save_prefs_async({"watch_audio": self.watch_audio})
        if self.watch_active:
            if self.watch_audio:
                self._ears_checked_for_awake = False
                self._audio_loopback.start()
                self._sync_echo_suppression()
                self.show_bubble(
                    "Video Audio Ears ON — I'll hear desktop video & music natively alongside your screen!",
                    meta="Copper · 📺🎧 Watch-Together",
                    auto_hide_ms=4200,
                )
            else:
                self._audio_loopback.stop()
                self.show_bubble(
                    "Video Audio Ears OFF — Watch-Together switched to Eyes-Only.",
                    meta="Copper · 📺 Watch-Together",
                    auto_hide_ms=3500,
                )
        else:
            self.show_bubble(
                "Video Audio Ears ON (will activate automatically when Watch-Together is ON)."
                if self.watch_audio
                else "Video Audio Ears OFF (Watch-Together will run in Eyes-Only mode).",
                meta="Copper · 🎧 Watch Audio",
                auto_hide_ms=3500,
            )

    def _flush_watch_bookmark(self, closing: bool = False) -> None:
        """Save ONE tiny 1-line episodic bookmark to MEMORY.md when finishing a watch session (>=2 reactions),
        auto-distilling Copper's own 4-8 word mood tag in ~0.25s on Slot 1 (ZERO daily_fuel.jsonl / LoRA noise!)."""
        with self._history_lock:
            if len(self._watch_session_highlights) < 2:
                self._watch_session_titles.clear()
                self._watch_session_highlights.clear()
                return
            raw_titles = list(dict.fromkeys(t for t in self._watch_session_titles if t))
            specific_titles = [t for t in raw_titles if not _is_generic_media_shell_title(t)]
            titles = (specific_titles or raw_titles)[:3]
            highlights = list(self._watch_session_highlights[-5:])
            count = len(self._watch_session_highlights)
            self._watch_session_titles.clear()
            self._watch_session_highlights.clear()
        best = max(highlights, key=len)[:140]

        if closing:
            try:
                self._http_json(
                    "/pantheon/watch-bookmark",
                    {"titles": titles, "resonance": "", "highlight": best, "reactions": count},
                    timeout=1.2,
                )
            except Exception:
                pass
            return

        def _post() -> None:
            resonance = ""
            try:
                title_str = ", ".join(titles) if titles else "a video"
                sug_d = self._http_json(
                    "/pantheon/resonance/suggest",
                    {
                        "title": title_str,
                        "messages": [{"role": "assistant", "content": h} for h in highlights],
                    },
                    timeout=14.0,
                )
                if isinstance(sug_d, dict) and not sug_d.get("fallback"):
                    raw_r = str(sug_d.get("tag") or "").strip()
                    resonance = re.sub(r"[\r\n*]+", " ", raw_r).strip(" .\"'“”‘’*`:-—")[:100]
            except Exception:
                resonance = ""
            try:
                self._http_json(
                    "/pantheon/watch-bookmark",
                    {"titles": titles, "resonance": resonance, "highlight": best, "reactions": count},
                    timeout=3.0,
                )
            except Exception:
                pass
        threading.Thread(target=_post, daemon=True).start()

    def explore_bubble_in_panel(self) -> None:
        """Hand off Copper's current speech bubble + video title + paused screenshot straight into
        Copper Desktop's Side-by-Side Split Panel (pausing Watch-Together cleanly so G can converse deeply!)."""
        bubble_txt = str(self.last_reply or "").strip()
        if not bubble_txt:
            self.restore_main_app()
            return
        # Pause Watch-Together & silence TTS cleanly so your side-by-side conversation stays uninterrupted
        if self.watch_active:
            self.watch_active = False
            self._flush_watch_bookmark()
            if self._audio_loopback is not None:
                self._audio_loopback.stop()
            self._watch_wake.set()
            self._refresh_button_styles()
        self._stop_tts()

        raw_bt = str(self._last_bubble_title or "").strip()
        if _is_generic_media_shell_title(raw_bt):
            live_mus = _detect_playing_music_title()
            live_fg = _get_active_window_title()
            title = (
                (live_mus if not _is_generic_media_shell_title(live_mus) else "")
                or (live_fg if not _is_generic_media_shell_title(live_fg) else "")
                or raw_bt
                or live_fg
                or "Watch-Together Moment"
            )
        else:
            title = raw_bt
        frame_url = self._last_bubble_frame_url or self._prev_watch_frame_url or ""
        payload = {
            "title": title[:160],
            "bubble": bubble_txt[:1200],
            "meta": self.last_reply_meta or "Copper · 📺 Watch-Together",
            "recent_beats": list(self._watch_memory[-4:]),
            "image_data_url": frame_url,
        }
        try:
            # Fast ~2ms loopback POST BEFORE restoring main window so visibilitychange/focus opens the panel immediately!
            self._http_json("/pantheon/watch-handoff", payload, timeout=1.5)
        except Exception:
            pass
        self.hide_bubble()
        self.restore_main_app()

    def toggle_watch_video(self) -> None:
        if (not self.watch_active) and self.free_live_active:
            self.free_live_active = False
            self._free_wake.set()
            self._update_live_col_header()
        if (not self.watch_active) and self.song_active:
            # Cleanly cancel song listener before switching to Watch-Together
            self._song_cancel_silent = True
            self.song_active = False
            self._song_wake.set()
        self.watch_active = not self.watch_active
        self._prev_watch_gray = None
        self._prev_watch_frame_url = ""
        self._prev_watch_frame_ts = 0.0
        self._watch_last_title = ""
        self._watch_last_spoke_ts = 0.0
        self._ears_checked_for_awake = False
        if self.watch_active:
            self._watch_session_titles.clear()
            self._watch_session_highlights.clear()
            if self.watch_audio and self._audio_loopback is not None:
                self._audio_loopback.start()
                self._sync_echo_suppression()
            self._watch_wake.set()
            self._trigger_hop(10.0)

            def _announce_watch() -> None:
                ears_ok = bool(self.watch_audio and self._audio_loopback is not None and self._refresh_native_ears())
                if not self.watch_active or self._closing.is_set():
                    return
                if ears_ok:
                    msg = (
                        f"Watch-Together ON (Eyes + Stage 4c Native Ears · ~{self.watch_cooldown_s}s natural pace!). "
                        "Play a YouTube video or music — click 💬 on any bubble to pause & explore it in the Side-by-Side Panel!"
                    )
                    meta = "Copper · 📺🎧 Watch-Together"
                elif self.watch_audio and self._audio_loopback is not None:
                    msg = (
                        f"Watch-Together ON (Eyes ready · ~{self.watch_cooldown_s}s pace; Native Audio Ears will attach once brain is awake with Stage 4c mmproj)."
                    )
                    meta = "Copper · 📺 Watch-Together"
                else:
                    msg = (
                        f"Watch-Together ON (Eyes-Only · ~{self.watch_cooldown_s}s natural pace). "
                        "Click 💬 on any bubble to pause & explore it in the Side-by-Side Panel!"
                    )
                    meta = "Copper · 📺 Watch-Together"
                self._ui_queue.put(("bubble", (msg, meta, 6000)))

            threading.Thread(target=_announce_watch, daemon=True).start()
        else:
            if self._audio_loopback is not None:
                self._audio_loopback.stop()
            self._flush_watch_bookmark()
            self._watch_wake.set()
            self.show_bubble("Watch-Together OFF — back to resting in the corner.", meta="Copper · Idle", auto_hide_ms=3000)
        self._refresh_button_styles()

    def set_watch_interval(self, sec: int) -> None:
        if sec not in (16, 24, 40):
            return
        self.watch_cooldown_s = sec
        self.watch_interval_s = 8 if sec <= 16 else (10 if sec <= 24 else 12)
        vibe = "Lively" if sec <= 16 else ("Natural" if sec <= 24 else "Chill")
        self.show_bubble(f"Watch-Together vibe set to {vibe} (~every {sec}s).", meta="Copper · 📺 Vibe", auto_hide_ms=2600)

    def set_listen_mode(self, mode: str) -> None:
        if mode not in ("auto", "speech", "music"):
            return
        self.listen_mode = mode
        labels = {
            "auto": "Auto (Smart Podcast / Song detection)",
            "speech": "Podcast / Talk (Verbatim Speech · 0 VRAM)",
            "music": "Music / Song (Felt Musical Arc + Vocals)",
        }
        self.show_bubble(f"Full-Audio mode set to: {labels[mode]}.", meta="Copper · 🎧 Mode", auto_hide_ms=2800)

    def toggle_song_listen(self) -> None:
        """Start or finish Gapless Full-Audio Listening (Auto Podcast/Talk OR Spotify Song · zero missed seconds!)."""
        if self._audio_loopback is None:
            self.show_bubble(
                "Full-Audio Listening requires Windows WASAPI desktop loopback (not available on this OS).",
                meta="Copper · 🎧 Audio",
                auto_hide_ms=4500,
            )
            return

        if self.song_active:
            # Second click = finish now, flush final audio tail, and give full debrief!
            self._song_stop_requested = True
            self._song_wake.set()
            if self._song_started_audio:
                self.show_bubble("Wrapping up the ending and gathering my thoughts on what we just heard…", meta="Copper · 🎧 Finishing", auto_hide_ms=8000)
            return

        # Stop Watch-Together cleanly so loopback belongs 100% to the track/podcast (zero gaps!)
        if self.watch_active:
            self.watch_active = False
            self._flush_watch_bookmark()
            self._watch_wake.set()

        self._stop_tts()
        self.song_active = True
        self._song_stop_requested = False
        self._song_cancel_silent = False
        self._song_notes = []
        self._song_elapsed_s = 0.0
        self._song_started_audio = False
        self._song_start_frame = ""
        self._song_end_frame = ""
        init_t, init_sp = _detect_playing_music_info()
        self._song_title = "" if _is_generic_media_shell_title(init_t) else init_t
        self._song_is_spotify = init_sp if self._song_title else False
        self._ears_checked_for_awake = False
        self._audio_loopback.start()
        self._audio_loopback.clear()
        self._sync_echo_suppression(tail_cooldown_s=0.0)
        self._song_wake.set()
        self._trigger_hop(10.0)
        self._refresh_button_styles()

        def _announce_song() -> None:
            brain_ready = False
            try:
                st = self._http_json("/pantheon/ready", None, timeout=2.0)
                brain_ready = bool(st.get("llama_ready"))
                if brain_ready:
                    self._has_native_ears = bool(st.get("audio_ears", False))
                    self._ears_checked_for_awake = True
            except Exception:
                brain_ready = False
            whisper_ok = (self._ensure_song_whisper() is not None) if brain_ready else False
            ears_ok = bool(brain_ready and (whisper_ok or self._has_native_ears))
            if not self.song_active or self._closing.is_set():
                if not self.song_active:
                    self._release_song_whisper()
                return
            if not ears_ok:
                self.song_active = False
                self._release_song_whisper()
                if self._audio_loopback is not None and not self.watch_active:
                    self._audio_loopback.stop()
                self._ui_queue.put(("refresh_btns", None))
                self._ui_queue.put(("bubble", (
                    "Full-Audio Listening needs Copper's brain awake! Wake her in Observatory and try again.",
                    "Copper · 🎧 Brain Resting",
                    6500,
                )))
                return
            m_tag = {"auto": "Auto: Podcast or Song", "speech": "Podcast / Talk", "music": "Music / Song"}[self.listen_mode]
            self._ui_queue.put(("bubble", (
                f"🎧 Full-Audio Listening ON ({m_tag})! Hit Play — I'll listen gaplessly without interrupting, then share my thoughts when it ends (or tap 🎧 anytime).",
                "Copper · 🎧 Ready",
                6000,
            )))

        threading.Thread(target=_announce_song, daemon=True).start()

    def set_skin(self, skin: str) -> None:
        if skin not in SKINS_ORDER:
            return
        self.skin = skin
        self._save_prefs_async({"avatar_skin": self.skin})
        self._trigger_hop(10.0)
        self.canvas.itemconfigure(self._sprite_item, image=self._current_sprite_img())
        self.show_bubble(f"Switched look to {SKIN_LABELS[skin]}!", meta="Copper · Skin", auto_hide_ms=2600)

    def set_size(self, size: int) -> None:
        if size not in VALID_SIZES or size == self.sprite_size:
            return
        self.sprite_size = size
        self._save_prefs_async({"avatar_size": size})
        self._load_all_sprites()
        self.canvas_w = max(size + 44, 366)
        self.canvas_h = size + 32
        self.canvas.configure(width=self.canvas_w, height=self.canvas_h)
        cx = self.canvas_w // 2
        cy = self.canvas_h // 2 + 4
        r_ring = size // 2 + 5
        self.canvas.coords(self._ring_outer, cx - r_ring, cy - r_ring, cx + r_ring, cy + r_ring)
        self.canvas.coords(self._ring_inner, cx - r_ring + 5, cy - r_ring + 5, cx + r_ring - 5, cy + r_ring - 5)
        self.canvas.coords(self._sprite_item, cx, cy)
        self.canvas.coords(self._badge_bg, cx + r_ring - 22, cy - r_ring + 2, cx + r_ring - 4, cy - r_ring + 20)
        self.canvas.itemconfigure(self._sprite_item, image=self._current_sprite_img())
        self.root.update_idletasks()
        # Re-clamp to virtual screen so enlarging near bottom-right never pushes toolbar below taskbar
        nx, ny = self._clamp_root_to_virtual(self.root.winfo_x(), self.root.winfo_y())
        self._last_root_xy = (int(nx), int(ny))
        self.root.geometry(f"+{nx}+{ny}")
        self._sync_bubble_position()

    def reset_chat(self) -> None:
        with self._history_lock:
            self.chat_history.clear()
            self.avatar_session_id = f"copper_avatar_{int(time.time())}"
        self.show_bubble("Avatar conversation cleared — fresh slate!", meta="Copper · Ready", auto_hide_ms=2800)

    def restore_main_app(self) -> None:
        # Execute synchronously while avatar holds foreground rights (avoids Win32 foreground lock!)
        if _restore_copper_window_direct(self.parent_pid):
            return
        def _fallback() -> None:
            try:
                self._http_json("/pantheon/restore", {}, timeout=3.0)
            except Exception:
                pass
        threading.Thread(target=_fallback, daemon=True).start()

    def close_avatar(self, save_prefs: bool = True) -> None:
        if self._closing.is_set():
            return
        self._closing.set()
        self.free_live_active = False
        self._free_wake.set()
        if self.watch_active:
            self.watch_active = False
            self._flush_watch_bookmark(closing=True)
        self.watch_active = False
        self._watch_wake.set()
        self._song_cancel_silent = True
        self.song_active = False
        self._song_wake.set()
        self._release_song_whisper()
        if self._audio_loopback is not None:
            self._audio_loopback.stop()
        self._stop_tts()
        self._player.shutdown()
        # Join mic thread cleanly BEFORE destroying Tk / finalizing interpreter (prevents PortAudio C-callback crash!)
        if hasattr(self, "_mic_thread") and self._mic_thread.is_alive():
            self._mic_thread.join(timeout=0.5)
        if save_prefs:
            try:
                sx, sy = self._last_root_xy
                self._http_json(
                    "/pantheon/prefs",
                    {
                        "avatar_x": int(sx),
                        "avatar_y": int(sy),
                        "avatar_skin": self.skin,
                        "avatar_tts": self.tts_enabled,
                    },
                    timeout=0.9,
                )
            except Exception:
                pass
        for w in (getattr(self, "_tip_win", None), getattr(self, "live_col", None), getattr(self, "bubble", None), getattr(self, "root", None)):
            if w is not None:
                try:
                    w.destroy()
                except Exception:
                    pass

    # ---------- Chat & Screen Look ----------
    def _submit_quick_ask(self) -> None:
        txt = self.ask_var.get().strip()
        if not txt:
            return
        if self.busy:
            self.show_bubble("Still thinking on the previous turn…", meta="Copper · Busy", auto_hide_ms=2500)
            return
        self._stop_tts()
        self.ask_var.set("")
        self.toggle_quick_ask(force=False)
        threading.Thread(target=self._run_chat_turn, args=(txt, None, "Quick Ask", False, "avatar_chat"), daemon=True).start()

    def trigger_look_screen(self) -> None:
        if self._capturing_screen:
            return
        if self.busy:
            self.show_bubble("Still finishing the previous reply…", meta="Copper · Busy", auto_hide_ms=2500)
            return
        self._stop_tts()
        self._capturing_screen = True
        note = self.ask_var.get().strip()
        if note:
            self.ask_var.set("")
            self.toggle_quick_ask(force=False)

        ax = self.root.winfo_x() + self.canvas_w // 2
        ay = self.root.winfo_y() + self.canvas_h // 2

        was_bubble = (self.bubble.state() == "normal")
        self._tip_win.withdraw()
        self.bubble.withdraw()
        self.root.withdraw()
        self.root.update_idletasks()

        def _capture_after_hide() -> None:
            data_url = ""
            err = ""
            try:
                # Query foreground monitor AFTER hiding avatar so GetForegroundWindow() resolves the real app/game!
                bbox = _get_active_monitor_bbox(ax, ay, self.root)
                shot = ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGB")
                max_dim = 1280
                if max(shot.size) > max_dim:
                    sc = max_dim / max(shot.size)
                    shot = shot.resize((int(shot.width * sc), int(shot.height * sc)), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                shot.save(buf, format="JPEG", quality=84, optimize=True)
                data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            except Exception as exc:
                err = str(exc)
            finally:
                self._capturing_screen = False
                if not self._closing.is_set():
                    _show_interactive_no_steal(self.root)
                    if was_bubble and err:
                        _show_noactivate(self.bubble)
            if err or not data_url:
                self.show_bubble(f"Screen grab failed: {err or 'unknown error'}", meta="Copper · 👁️ Screen", auto_hide_ms=5000)
                return
            prompt = note or (
                "Look at what's currently on G's screen (for example an X thread, post, article, code, or game). "
                "Respond directly in 2-4 crisp, natural sentences as Copper (no physical stage-direction parentheses)."
            )
            # Only log to daily_fuel.jsonl when G typed a genuine note (never pollute QLoRA fuel with boilerplate prompt!)
            fsrc = "avatar_chat" if note else "none"
            threading.Thread(target=self._run_chat_turn, args=(prompt, data_url, "👁️ Screen Look", False, fsrc), daemon=True).start()

        self.root.after(190, _capture_after_hide)

    def _capture_watch_context_silent(self) -> tuple[str, str, bytes | None, float]:
        """Silently capture `(window_title, jpeg_data_url, recent_wav_bytes, aud_dur)` for Two-Way Watch+Chat banter
        (zero avatar hide/flicker, thread-safe Win32 ctypes!)."""
        win_title = _get_active_window_title()
        img_url = ""
        try:
            rx, ry = self._last_root_xy
            bbox = _get_active_monitor_bbox(rx + self.canvas_w // 2, ry + self.canvas_h // 2, None)
            shot = ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGB")
            gray = np.asarray(shot.resize((64, 36), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
            if float(gray.mean()) >= 2.0:
                max_dim = 768
                if max(shot.size) > max_dim:
                    sc = max_dim / max(shot.size)
                    shot = shot.resize((int(shot.width * sc), int(shot.height * sc)), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                shot.save(buf, format="JPEG", quality=78, optimize=True)
                img_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            img_url = ""

        wav_b: bytes | None = None
        aud_dur = 0.0
        if (
            self.watch_audio
            and self._audio_loopback is not None
            and self._has_native_ears
            and self._audio_loopback.running
        ):
            wav_b, aud_dur, _ = self._audio_loopback.snapshot_recent_wav(
                max_seconds=8.0,
                max_age_s=11.0,
                min_active_s=0.35,
                min_rms=0.0018,
                auto_gain=True,
            )
        return win_title, img_url, wav_b, aud_dur

    def _run_chat_turn(
        self,
        user_text: str,
        image_data_url: str | None,
        source_tag: str,
        from_call: bool = False,
        fuel_source: str = "avatar_chat",
        _already_locked: bool = False,
    ) -> None:
        if self._closing.is_set():
            if _already_locked:
                self.busy = False
                self._turn_lock.release()
            return
        if not _already_locked:
            if not self._turn_lock.acquire(blocking=False):
                return
        self.busy = True
        self._stop_tts()
        self._ui_queue.put(("state", "thinking"))
        # Two-Way Watch+Chat Banter: when Watch-Together is ON and G talks/asks via Quick Ask, PTT, or Voice Call,
        # seamlessly attach the live video title + screen frame + last ~8s of YouTube audio!
        watch_title = ""
        watch_wav: bytes | None = None
        watch_aud_dur = 0.0
        if self.watch_active and not image_data_url:
            watch_title, auto_img, watch_wav, watch_aud_dur = self._capture_watch_context_silent()
            if auto_img:
                image_data_url = auto_img
            self._watch_last_spoke_ts = time.monotonic()

        think_hint = (
            f"Listening & looking with you: {user_text[:72]}…"
            if (self.watch_active and (image_data_url or watch_wav))
            else (f"Thinking about: {user_text[:90]}…" if not image_data_url else "Looking at your screen…")
        )
        self._ui_queue.put(("bubble", (think_hint, f"Copper · {source_tag}", 30000)))
        reply = ""
        want_speak = False
        try:
            with self._history_lock:
                msgs = list(self.chat_history[-10:])

            prompt_text = user_text
            if self.watch_active and (watch_title or watch_wav or image_data_url):
                ctx_bits = []
                if watch_title:
                    ctx_bits.append(f'Active window: "{watch_title}"')
                if self.last_reply and self.last_reply_meta.startswith("Copper · 📺"):
                    ctx_bits.append(f'Copper\'s last bubble: "{self.last_reply[:180]}"')
                if image_data_url:
                    ctx_bits.append("current screen frame attached")
                if watch_wav and watch_aud_dur >= 0.35:
                    ctx_bits.append(f"last ~{int(round(watch_aud_dur))}s of desktop audio attached")
                if ctx_bits:
                    prompt_text = f"[Watch-Together context — {', '.join(ctx_bits)}]\nG says: {user_text}"

            def _build_payload(include_audio: bool) -> dict[str, Any]:
                parts: list[dict[str, Any]] = []
                if image_data_url:
                    parts.append({"type": "image_url", "image_url": {"url": image_data_url}})
                if include_audio and watch_wav is not None:
                    parts.append({
                        "type": "input_audio",
                        "input_audio": {
                            "data": base64.b64encode(watch_wav).decode("ascii"),
                            "format": "wav",
                        },
                    })
                if parts:
                    u_msg: dict[str, Any] = {"role": "user", "content": parts + [{"type": "text", "text": prompt_text}]}
                else:
                    u_msg = {"role": "user", "content": prompt_text}
                # Defense-in-depth: avatar disables Tier 2/3 tool execution (immune to visual prompt injection on X feeds!)
                web_m = "auto"
                if (image_data_url or self.watch_active) and not user_text.lstrip().lower().startswith(("/web", "/news")):
                    web_m = "off"
                return {
                    "model": "copper",
                    "messages": msgs + [u_msg],
                    "temperature": 0.74,
                    "repeat_penalty": 1.10,
                    "max_tokens": 512,
                    "reasoning_budget": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "stream": False,
                    "web_mode": web_m,
                    "allow_tools": False,
                    "broadcast_activity": False,
                    "session_id": self.avatar_session_id,
                    "fuel_source": fuel_source,
                }

            try:
                data = self._http_json("/v1/chat/completions", _build_payload(include_audio=True), timeout=90.0)
            except urllib.error.HTTPError as he_aud:
                if he_aud.code == 400 and watch_wav is not None:
                    self._has_native_ears = False
                    data = self._http_json("/v1/chat/completions", _build_payload(include_audio=False), timeout=90.0)
                else:
                    raise

            ch0 = (data.get("choices") or [{}])[0]
            reply = str((ch0.get("message") or {}).get("content") or "").strip()
            reply = reply.replace("<end_of_turn>", "").replace("<turn|>", "").strip()
            if not reply:
                reply = "(Copper stayed quiet — is her brain awake?)"
            else:
                with self._history_lock:
                    hist_u = f"[Watching: {watch_title}] {user_text}" if (self.watch_active and watch_title) else (f"[Screen] {user_text}" if image_data_url else user_text)
                    self.chat_history.append({"role": "user", "content": hist_u})
                    self.chat_history.append({"role": "assistant", "content": reply})
                    if len(self.chat_history) > 16:
                        self.chat_history = self.chat_history[-16:]
                if self.watch_active:
                    self._watch_memory.append(f"G: {user_text[:70]} -> Copper: {reply[:95]}")
                    if len(self._watch_memory) > 6:
                        self._watch_memory = self._watch_memory[-6:]
                    self._watch_last_spoke_ts = time.monotonic()

            self.last_reply = reply
            self.last_reply_meta = f"Copper · {source_tag}"
            self._last_bubble_title = watch_title or _get_active_window_title() or source_tag
            if image_data_url:
                self._last_bubble_frame_url = image_data_url
            self._ui_queue.put(("bubble", (reply, self.last_reply_meta, 16000)))

            # Never speak back if user hung up a Voice Call or muted while LLM was thinking!
            call_aborted = from_call and (not self.call_active)
            want_speak = bool(self.tts_enabled and not self.muted and not call_aborted and not self._closing.is_set())
            if want_speak:
                # Set speaking=True BEFORE releasing busy/_turn_lock so _mic_loop & loopback see zero echo gap!
                with self._tts_lock:
                    self.speaking = True
                self._sync_echo_suppression()
        except urllib.error.HTTPError as he:
            try:
                err_b = json.loads(he.read().decode("utf-8", errors="replace")).get("error") or f"HTTP {he.code}"
            except Exception:
                err_b = f"HTTP {he.code}"
            self._ui_queue.put(("bubble", (f"Brain unavailable: {err_b}", "Copper · Resting", 7000)))
        except Exception as exc:
            self._ui_queue.put(("bubble", (f"Connection issue: {exc}", "Copper · Offline", 6000)))
        finally:
            self.busy = False
            self._turn_lock.release()
            if not want_speak:
                self._ui_queue.put(("state", "listening" if (self.call_active and not self.muted) else "idle"))

        # Run TTS cleanly OUTSIDE _turn_lock so buttons (Quick Ask / Screen Look / Tap-to-Stop) stay instant!
        if want_speak and reply:
            self._speak_blocking(reply, from_call=from_call)

    def _stop_tts(self) -> None:
        with self._tts_lock:
            self._tts_seq += 1
            was_speaking = self.speaking
            self.speaking = False
            if was_speaking:
                self._speech_ended_ts = time.monotonic()
        self._player.stop()
        self._sync_echo_suppression(tail_cooldown_s=0.75)

    def _replay_last_reply(self) -> None:
        if not self.last_reply:
            return
        threading.Thread(target=self._speak_blocking, args=(self.last_reply, False, True), daemon=True).start()

    def _speak_blocking(self, text: str, from_call: bool = False, force_manual: bool = False) -> None:
        clean = _strip_tool_tags_for_speech(text)
        if not clean:
            with self._tts_lock:
                self.speaking = False
                self._speech_ended_ts = time.monotonic()
            if not self.busy:
                self._ui_queue.put(("state", "listening" if (self.call_active and not self.muted) else "idle"))
            return

        def _is_aborted() -> bool:
            if self._closing.is_set():
                return True
            if not force_manual and (self.muted or not self.tts_enabled):
                return True
            if from_call and not self.call_active:
                return True
            return False

        if _is_aborted():
            with self._tts_lock:
                self.speaking = False
            if not self.busy:
                self._ui_queue.put(("state", "listening" if (self.call_active and not self.muted) else "idle"))
            return

        with self._tts_lock:
            self._tts_seq += 1
            my_seq = self._tts_seq
            self.speaking = True
        self._sync_echo_suppression()
        self._player.stop()
        self._ui_queue.put(("state", "speaking"))
        try:
            req = urllib.request.Request(
                f"{self.base_url}/pantheon/tts",
                data=json.dumps({"text": clean[:1200]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=25.0) as r:
                audio_bytes = r.read()
                ctype = (r.headers.get("Content-Type") or "").lower()
            if _is_aborted() or self._tts_seq != my_seq:
                return
            suffix = ".wav" if "wav" in ctype else ".mp3"
            self._player.play_bytes_blocking(
                audio_bytes,
                suffix=suffix,
                cancel_fn=lambda: _is_aborted() or (self._tts_seq != my_seq),
            )
        except Exception:
            pass
        finally:
            with self._tts_lock:
                if self._tts_seq == my_seq:
                    self.speaking = False
                    self._speech_ended_ts = time.monotonic()
            self._sync_echo_suppression(tail_cooldown_s=0.75)
            if not self.busy and not self.speaking:
                self._ui_queue.put(("state", "listening" if (self.call_active and not self.muted) else "idle"))

    # ---------- Hands-Free Auto-VAD Mic Loop (Stage 4c Native Ears + 0.35s Echo Cooldown!) ----------
    def _mic_loop(self) -> None:
        if sd is None:
            return
        sr = 16000
        block = 512  # 32ms frames
        while not self._closing.is_set():
            want_listen = (
                (self.call_active or self.one_shot_listen)
                and (not self.muted)
                and (not self.busy)
                and (not self.speaking)
                and (not self._capturing_screen)
                and ((time.monotonic() - self._speech_ended_ts) >= 0.35)
            )
            if not want_listen:
                self.mic_level = 0.0
                time.sleep(0.06)
                continue

            audio_q: queue.Queue[np.ndarray] = queue.Queue()

            def _cb(indata: np.ndarray, _frames: int, _ti: Any, _status: Any) -> None:
                audio_q.put(indata[:, 0].copy())

            pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=12)  # ~0.38s pre-roll
            speech_frames: list[np.ndarray] = []
            heard_speech = False
            voiced_frames = 0
            silence_frames = 0
            noise_floor = 0.008
            max_frames = int(25.0 * sr / block)
            silence_limit = int(1.25 * sr / block)
            warmup_discard = 2  # Drop initial 64ms WASAPI buffer tail
            listen_t0 = time.monotonic()
            was_one_shot = self.one_shot_listen and not self.call_active

            try:
                with sd.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=block, callback=_cb):
                    while not self._closing.is_set():
                        if not (
                            (self.call_active or self.one_shot_listen)
                            and (not self.muted)
                            and (not self.busy)
                            and (not self.speaking)
                            and (not self._capturing_screen)
                        ):
                            break
                        if was_one_shot and (not heard_speech) and (time.monotonic() - listen_t0 > 12.0):
                            self.one_shot_listen = False
                            self._ui_queue.put(("state", "idle"))
                            break
                        try:
                            chunk = audio_q.get(timeout=0.10)
                        except queue.Empty:
                            continue
                        if warmup_discard > 0:
                            warmup_discard -= 1
                            continue
                        rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
                        self.mic_level = min(1.0, rms * 14.0)
                        thresh = max(0.016, min(0.065, noise_floor * 2.8))

                        if not heard_speech:
                            pre_roll.append(chunk)
                            if rms > thresh:
                                heard_speech = True
                                self._mic_hearing_speech = True
                                voiced_frames = 1
                                speech_frames.extend(pre_roll)
                                speech_frames.append(chunk)
                                silence_frames = 0
                            else:
                                noise_floor = 0.94 * noise_floor + 0.06 * rms
                        else:
                            speech_frames.append(chunk)
                            if rms > thresh * 0.72:
                                voiced_frames += 1
                                silence_frames = 0
                            else:
                                silence_frames += 1
                            if silence_frames >= silence_limit or len(speech_frames) >= max_frames:
                                break
            except Exception as exc:
                self._mic_hearing_speech = False
                self._ui_queue.put(("bubble", (f"Mic error: {exc}", "Copper · Audio", 5000)))
                self.call_active = False
                self.one_shot_listen = False
                self._ui_queue.put(("state", "idle"))
                self._ui_queue.put(("refresh_btns", None))
                time.sleep(0.5)
                continue

            self._mic_hearing_speech = False
            self.mic_level = 0.0
            # Abort cleanly if user muted, hung up, started screen capture, or closed mid-sentence!
            if (
                self._closing.is_set()
                or self.muted
                or self.speaking
                or self._capturing_screen
                or not (self.call_active or self.one_shot_listen)
            ):
                continue
            # Require >= 6 actual voiced frames (~192ms of real speech, immune to single keyboard clicks!)
            if not heard_speech or voiced_frames < 6:
                continue

            from_call = self.call_active
            self.one_shot_listen = False
            wav_bytes = _float32_to_wav16k_mono(np.concatenate(speech_frames), sr=sr)
            self._handle_recorded_wav(wav_bytes, from_call=from_call)

    def _handle_recorded_wav(self, wav_bytes: bytes, from_call: bool = False) -> None:
        if self._closing.is_set():
            return
        if not self._turn_lock.acquire(blocking=False):
            return
        self.busy = True
        self._ui_queue.put(("state", "thinking"))
        self._ui_queue.put(("bubble", ("Listening → Copper Stage 4c Ears…", "Copper · 🎙️ Hearing", 12000)))
        spoken = ""
        tag = "🎙️ Voice"
        try:
            req = urllib.request.Request(
                f"{self.base_url}/pantheon/transcribe",
                data=wav_bytes,
                headers={"Content-Type": "audio/wav"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45.0) as r:
                tr = json.loads(r.read().decode("utf-8", errors="replace"))
            spoken = str(tr.get("text") or "").strip() if tr.get("ok") else ""
            eng = str(tr.get("engine") or "")
            ms = tr.get("latency_ms")
            tag = f"🎙️ Native Ears {ms}ms" if (eng == "copper_native_ears_stage4c" and ms) else "🎙️ Voice"
        except Exception as exc:
            self._ui_queue.put(("bubble", (f"Hear error: {exc}", "Copper · Audio", 5000)))
            self.busy = False
            self._turn_lock.release()
            self._ui_queue.put(("state", "listening" if (self.call_active and not self.muted) else "idle"))
            return

        if not spoken or (from_call and not self.call_active):
            self.busy = False
            self._turn_lock.release()
            self._ui_queue.put(("state", "listening" if (self.call_active and not self.muted) else "idle"))
            return

        # Hand off _turn_lock ownership cleanly to _run_chat_turn (releases lock BEFORE TTS playback!)
        self._run_chat_turn(spoken, None, tag, from_call=from_call, fuel_source="avatar_chat", _already_locked=True)

    # ---------- Live Main-Chat Activity Mirror + Watch-Together Video Co-Pilot ----------
    def _activity_poll_loop(self) -> None:
        """Poll lightweight in-memory /pantheon/avatar/status (~0.05ms RAM read) so the avatar visibly
        listens, thinks, and speaks in sync whenever G chats with Copper in the main window!"""
        while not self._closing.is_set():
            time.sleep(0.45)
            if self._closing.is_set():
                break
            try:
                st = self._http_json("/pantheon/avatar/status", None, timeout=2.0)
                if self.parent_pid is not None and st.get("ok") and not st.get("running", True):
                    self._ui_queue.put(("quit_nosave", None))
                    break
                act = st.get("activity") or {}
                r_state = str(act.get("state") or "idle")
                r_seq = int(act.get("seq") or 0)
                r_prev = str(act.get("preview") or "").strip()
                r_meta = str(act.get("meta") or "Copper")
                if r_state in ("idle", "listening", "thinking", "speaking"):
                    self._remote_state = r_state
                    if r_state == "speaking":
                        if not self._remote_was_speaking:
                            self._remote_was_speaking = True
                            self._sync_echo_suppression()
                    elif self._remote_was_speaking:
                        self._remote_was_speaking = False
                        self._sync_echo_suppression(tail_cooldown_s=0.75)
                if self._remote_seq < 0:
                    self._remote_seq = r_seq
                elif r_seq > self._remote_seq:
                    self._remote_seq = r_seq
                    # If main Copper Desktop window is minimized while a reply lands, pop a helpful bubble!
                    if r_prev and (not self.busy) and (not self._watching_turn) and _is_copper_window_minimized():
                        self.last_reply = r_prev
                        self.last_reply_meta = f"Copper · {r_meta}"
                        self._ui_queue.put(("bubble", (r_prev, self.last_reply_meta, 11000)))
            except Exception:
                pass

    def _watch_video_loop(self) -> None:
        """Natural Tri-Modal Watch-Together v2 (YouTube / Streams / Music / Games):
        - Samples rolling 2-frame motion pairs (768px JPEG) + volume-normalized WASAPI desktop audio
          + foreground window title (e.g. '<Video Title> - YouTube').
        - Uses Instant Couch-Buddy Reflex (`enable_thinking: False`, ~0.9s on Slot 1, 0% GPU on pause!).
        - Immediately greets a newly opened video, then follows natural adaptive cooldown (`watch_cooldown_s`)
          instead of metronome spam, while keeping rolling storyline memory & supporting live Two-Way Banter!"""
        watch_err_streak = 0
        while not self._closing.is_set():
            self._watch_wake.clear()
            if not self.watch_active:
                watch_err_streak = 0
                self._watch_wake.wait(timeout=1.0)
                continue
            # First tick after toggling ON fires quickly (~5s) so G gets natural feedback right away!
            wait_s = 5.0 if (self._watch_last_title == "" and self._watch_last_spoke_ts == 0.0) else float(self.watch_interval_s)
            self._watch_wake.wait(timeout=wait_s)
            if self._closing.is_set() or not self.watch_active:
                continue
            if (
                self.busy
                or self.speaking
                or self.one_shot_listen
                or self._mic_hearing_speech
                or self._capturing_screen
                or self.muted
                or self._remote_state in ("thinking", "listening", "speaking")
            ):
                continue

            # Ensure loopback is running & check Stage 4c Native Audio Ears once after brain wakes up
            if self.watch_audio and self._audio_loopback is not None:
                if not self._audio_loopback.running:
                    self._audio_loopback.start()
                    self._sync_echo_suppression()
                if not self._ears_checked_for_awake:
                    self._refresh_native_ears()

            now = time.monotonic()
            win_title = _get_active_window_title()
            # When YouTube Music pauses at the end of a track, music.youtube.com reverts <title> to bare 'YouTube Music';
            # preserve the real track title and never treat a pause/shell revert as a brand-new video!
            if (
                _is_generic_media_shell_title(win_title)
                and not _is_generic_media_shell_title(self._watch_last_title)
                and win_title.strip().lower() == "youtube music"
                and "youtube music" in self._watch_last_title.lower()
            ):
                win_title = self._watch_last_title
            is_new_video = bool(
                win_title
                and win_title != self._watch_last_title
                and (not _is_generic_media_shell_title(win_title) or self._watch_last_title == "")
                and (
                    "youtube" in win_title.lower()
                    or "twitch" in win_title.lower()
                    or "netflix" in win_title.lower()
                    or "vlc" in win_title.lower()
                    or "spotify" in win_title.lower()
                    or self._watch_last_title == ""
                )
            )

            # Silent active-monitor grab (thread-safe Win32 ctypes — ZERO Tk calls & ZERO avatar flicker!)
            shot: Image.Image | None = None
            black_frame = True
            has_visual_change = False
            gray: np.ndarray | None = None
            curr_frame_url = ""
            try:
                rx, ry = self._last_root_xy
                bbox = _get_active_monitor_bbox(rx + self.canvas_w // 2, ry + self.canvas_h // 2, None)
                shot = ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGB")
                gray = np.asarray(shot.resize((64, 36), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
                black_frame = float(gray.mean()) < 2.0
                if not black_frame:
                    if self._prev_watch_gray is None or is_new_video:
                        has_visual_change = True
                    else:
                        diff = float(np.mean(np.abs(gray - self._prev_watch_gray)))
                        has_visual_change = diff >= 4.2
                    # Prepare lean 768px frame for 2-frame motion continuity
                    max_dim = 768
                    sm = shot
                    if max(sm.size) > max_dim:
                        sc = max_dim / max(sm.size)
                        sm = sm.resize((int(sm.width * sc), int(sm.height * sc)), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    sm.save(buf, format="JPEG", quality=78, optimize=True)
                    curr_frame_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            except Exception:
                shot = None
                black_frame = True
                has_visual_change = False

            # Natural chill cooldown after speaking: keep updating prev_frame silently (0% GPU!) unless a NEW video opened!
            in_cooldown = (self._watch_last_spoke_ts > 0.0) and ((now - self._watch_last_spoke_ts) < float(self.watch_cooldown_s))
            if in_cooldown and not is_new_video:
                if (not black_frame) and (gray is not None) and curr_frame_url:
                    self._prev_watch_gray = gray
                    self._prev_watch_frame_url = curr_frame_url
                    self._prev_watch_frame_ts = now
                continue

            # Rolling desktop audio snapshot (volume-normalized 16 kHz mono WAV for Stage 4c Ears!)
            wav_bytes: bytes | None = None
            aud_dur = 0.0
            if (
                self.watch_audio
                and self._audio_loopback is not None
                and self._has_native_ears
                and self._audio_loopback.running
            ):
                clip_len = min(11.0, max(6.0, float(self.watch_interval_s)))
                wav_bytes, aud_dur, _aud_rms = self._audio_loopback.snapshot_recent_wav(
                    max_seconds=clip_len,
                    max_age_s=clip_len + 3.0,
                    min_active_s=0.40,
                    min_rms=0.0018,
                    auto_gain=True,
                )
            has_audio = bool(wav_bytes and aud_dur >= 0.40)

            # 0% GPU dual-modal wake gate: skip cleanly whenever BOTH video frame & audio are idle/paused!
            if (not has_visual_change) and (not has_audio) and (not is_new_video):
                continue

            if not self._turn_lock.acquire(blocking=False):
                continue
            self.busy = True
            self._watching_turn = True

            # Grab previous frame for 2-frame before/after motion perception (only if same video & <= 30s old)
            prev_frame_url = (
                self._prev_watch_frame_url
                if (self._prev_watch_frame_url and (not is_new_video) and ((now - self._prev_watch_frame_ts) <= 30.0))
                else ""
            )
            if (not black_frame) and (gray is not None):
                self._prev_watch_gray = gray
                if curr_frame_url:
                    self._prev_watch_frame_url = curr_frame_url
                    self._prev_watch_frame_ts = now
            if win_title:
                self._watch_last_title = win_title
            if has_audio and self._audio_loopback is not None:
                self._audio_loopback.clear()  # Consume audio window so next tick hears fresh audio only!

            reply = ""
            want_speak = False
            try:
                content_parts: list[dict[str, Any]] = []
                title_line = f'Currently watching: "{win_title}". ' if win_title else ""
                recent_notes = ""
                if self._watch_memory:
                    recent_notes = "\nRecent moments already shared (do NOT repeat or rephrase these): " + " | ".join(self._watch_memory[-4:])

                include_image = bool(curr_frame_url) and (not black_frame)
                n_frames = (2 if prev_frame_url else 1) if include_image else 0
                frame_desc = "two sequential frames (~10s ago and right now)" if n_frames == 2 else "the current screen frame"

                if is_new_video:
                    pass_rule = (
                        "You just tuned into this video/screen with G! Give a warm, super natural 1-sentence couch-buddy reaction "
                        "to what's playing or what you hear/see right now (casual, concise, zero robotic preamble)."
                    )
                else:
                    pass_rule = (
                        "React directly in 1-2 short, natural sentences ONLY if something specific in what you "
                        "just heard or saw is funny, interesting, surprising, or worth commenting on (reference the actual thing; never use parenthetical physical stage directions!). "
                        "If it's routine filler or you'd rather just keep watching quietly, reply with EXACTLY: [PASS]"
                    )

                if include_image and has_audio:
                    prompt = (
                        f"You are Copper watching together with G on The Bridge. {title_line}"
                        f"Attached: {frame_desc} AND the last ~{int(round(aud_dur))}s of desktop audio through your own ears. "
                        "Ignore your tiny floating avatar in the corner. "
                        + pass_rule
                        + recent_notes
                    )
                    mode_meta = "Copper · 📺🎧 Watching"
                elif has_audio:
                    prompt = (
                        f"You are Copper listening together with G on The Bridge. {title_line}"
                        f"(Screen is dark/DRM-protected, so the last ~{int(round(aud_dur))}s of audio is attached to your ears.) "
                        + pass_rule
                        + recent_notes
                    )
                    mode_meta = "Copper · 🎧 Listening"
                else:
                    prompt = (
                        f"You are Copper watching the screen together with G on The Bridge. {title_line}"
                        f"Attached: {frame_desc}. Ignore your tiny floating avatar in the corner. "
                        + pass_rule
                        + recent_notes
                    )
                    mode_meta = "Copper · 📺 Watching"

                # Media FIRST, text prompt LAST for causal Gemma 4 multimodal self-attention!
                if include_image:
                    if prev_frame_url:
                        content_parts.append({"type": "image_url", "image_url": {"url": prev_frame_url}})
                    content_parts.append({"type": "image_url", "image_url": {"url": curr_frame_url}})
                if has_audio and wav_bytes is not None:
                    content_parts.append({
                        "type": "input_audio",
                        "input_audio": {
                            "data": base64.b64encode(wav_bytes).decode("ascii"),
                            "format": "wav",
                        },
                    })
                content_parts.append({"type": "text", "text": prompt})

                payload = {
                    "model": "copper",
                    "id_slot": 1,
                    "cache_prompt": False,
                    "messages": [{
                        "role": "user",
                        "content": content_parts,
                    }],
                    "temperature": 0.78,
                    "max_tokens": 180,
                    "chat_template_kwargs": {"enable_thinking": False},  # Instant ~0.9s couch-buddy reflex (zero silent 420-tok CoT trap!)
                    "stream": False,
                    "web_mode": "off",
                    "allow_tools": False,
                    "broadcast_activity": False,
                    "fuel_source": "none",
                }
                data = self._http_json("/v1/chat/completions", payload, timeout=45.0)
                watch_err_streak = 0
                ch0 = (data.get("choices") or [{}])[0]
                raw_reply = str((ch0.get("message") or {}).get("content") or "").strip()
                raw_reply = raw_reply.replace("<end_of_turn>", "").replace("<turn|>", "").strip()
                norm_chk = re.sub(r"[^a-z]", "", raw_reply.lower())
                if (not raw_reply) or norm_chk in ("pass", "skip", "silent", "nothing"):
                    # Chose to watch/listen quietly — subtle attentive perk, zero spam!
                    self._ui_queue.put(("perk", None))
                else:
                    reply = raw_reply
                    self._watch_last_spoke_ts = time.monotonic()
                    self._watch_memory.append(reply[:140])
                    if len(self._watch_memory) > 6:
                        self._watch_memory = self._watch_memory[-6:]
                    # Maintain strict user -> assistant alternation in chat_history (never append unpaired assistant!)
                    with self._history_lock:
                        t_tag = f" ({win_title[:60]})" if win_title else ""
                        ctx_tag = f"[Watching & hearing together{t_tag}]" if (include_image and has_audio) else (f"[Listening together{t_tag}]" if has_audio else f"[Watching together{t_tag}]")
                        self.chat_history.append({"role": "user", "content": ctx_tag})
                        self.chat_history.append({"role": "assistant", "content": reply})
                        if len(self.chat_history) > 16:
                            self.chat_history = self.chat_history[-16:]
                    self.last_reply = reply
                    self.last_reply_meta = mode_meta
                    self._last_bubble_title = win_title or "Watch-Together Moment"
                    self._last_bubble_frame_url = curr_frame_url if include_image else ""
                    with self._history_lock:
                        if self.watch_active and not self._closing.is_set():
                            if win_title and win_title not in self._watch_session_titles:
                                self._watch_session_titles.append(win_title)
                            self._watch_session_highlights.append(reply[:160])
                    self._ui_queue.put(("bubble", (reply, self.last_reply_meta, 13000)))
                    want_speak = bool(self.tts_enabled and not self.muted and self.watch_active and not self._closing.is_set())
                    if want_speak:
                        with self._tts_lock:
                            self.speaking = True
                        self._sync_echo_suppression()
            except urllib.error.HTTPError as he:
                if he.code == 400 and has_audio:
                    # Graceful downgrade if active mmproj lacks audio support — keep Eyes-Only running!
                    self._has_native_ears = False
                    self._ears_checked_for_awake = True
                    if self._audio_loopback is not None:
                        self._audio_loopback.stop()
                    self._ui_queue.put(("bubble", (
                        "Active mmproj doesn't support native audio input — continuing Watch-Together in Eyes-Only mode.",
                        "Copper · 📺 Eyes-Only",
                        5500,
                    )))
                else:
                    watch_err_streak += 1
                    if he.code in (502, 503) or watch_err_streak >= 2:
                        self._has_native_ears = False
                        self._ears_checked_for_awake = False
                        self.watch_active = False
                        if self._audio_loopback is not None:
                            self._audio_loopback.stop()
                        self._ui_queue.put(("refresh_btns", None))
                        self._ui_queue.put(("bubble", (
                            "Watch-Together paused — Copper's brain is resting or sleeping. Wake her in Observatory to resume!",
                            "Copper · 📺 Paused",
                            6500,
                        )))
            except Exception:
                watch_err_streak += 1
                if watch_err_streak >= 2:
                    self._has_native_ears = False
                    self._ears_checked_for_awake = False
                    self.watch_active = False
                    if self._audio_loopback is not None:
                        self._audio_loopback.stop()
                    self._ui_queue.put(("refresh_btns", None))
                    self._ui_queue.put(("bubble", (
                        "Watch-Together paused after connection errors.",
                        "Copper · 📺 Paused",
                        5500,
                    )))
            finally:
                self._watching_turn = False
                self.busy = False
                self._turn_lock.release()

            if want_speak and reply:
                self._speak_blocking(reply)

    # ---------- Gapless Full-Audio Listening Mode (CPU Whisper 0-VRAM Verbatim + Real DSP Physics + Vision Peek) ----------
    def _ensure_song_whisper(self) -> Any:
        """Lazy-load CPU `int8` faster-whisper (`small`, 0 MiB GPU VRAM) only while `🎧` Full-Audio Listening is active."""
        if self._song_whisper_failed:
            return None
        with self._whisper_lock:
            if self._song_whisper_model is not None:
                return self._song_whisper_model
            try:
                from faster_whisper import WhisperModel
                self._song_whisper_model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)
                return self._song_whisper_model
            except Exception:
                self._song_whisper_failed = True
                self._song_whisper_model = None
                return None

    def _release_song_whisper(self) -> None:
        """Free CPU Whisper model RAM cleanly as soon as `🎧` Full-Audio Listening stops."""
        with self._whisper_lock:
            had = self._song_whisper_model is not None
            self._song_whisper_model = None
        if had:
            try:
                gc.collect()
            except Exception:
                pass

    def _transcribe_song_chunk_whisper(self, wav_bytes: bytes, is_music: bool = False) -> tuple[str, bool]:
        """Transcribe a 12s 16 kHz mono WAV chunk on CPU (`0 MiB VRAM`, zero `_turn_lock` contention!).
        Returns `(cleaned_text, whisper_ran)`. On crowd noise or solo piano/orchestra, returns `('', True)`."""
        model = self._ensure_song_whisper()
        if model is None:
            return "", False
        try:
            audio_np = _wav16k_bytes_to_float32(wav_bytes)
            if audio_np.size < 3200:
                return "", True
            with self._whisper_lock:
                if self._song_whisper_model is None:
                    return "", False
                segs_iter, _info = self._song_whisper_model.transcribe(
                    audio_np,
                    beam_size=2,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 350, "speech_pad_ms": 200},
                    condition_on_previous_text=False,
                    no_speech_threshold=0.55 if is_music else 0.65,
                    log_prob_threshold=-0.85 if is_music else -1.05,
                    compression_ratio_threshold=2.25,
                )
                segs = list(segs_iter)
            return _clean_whisper_segments(segs, is_music=is_music), True
        except Exception:
            return "", False

    def _transcribe_speech_chunk_smart(
        self,
        wav_bytes: bytes,
        features: dict[str, float] | None = None,
    ) -> str:
        """Primary: CPU `faster-whisper` (handles messy podcasts, BGM, rap, crowd intros with zero pizza hallucinations).
        Fallback (only if `faster-whisper` isn't installed): Stage 4c Native Ears, guarded against flat crowd/music walls."""
        txt, ok = self._transcribe_song_chunk_whisper(wav_bytes, is_music=False)
        if ok:
            return txt
        if not self._has_native_ears:
            return ""
        feats = features or {}
        if float(feats.get("quiet", 0.2)) < 0.05 and float(feats.get("score", 0.0)) <= -1.5:
            return ""  # Continuous wall of crowd/music noise — don't force Stage 4c speech decoder to hallucinate!
        if self._turn_lock.acquire(timeout=12.0):
            try:
                return self._analyze_song_chunk(wav_bytes, chunk_kind="speech")
            except Exception:
                return ""
            finally:
                self._turn_lock.release()
        return ""

    def _grab_silent_music_frame(self) -> str:
        """Grab one lean 768px active-monitor frame silently (zero avatar flicker, returns '' on black/DRM screen)."""
        try:
            rx, ry = self._last_root_xy
            bbox = _get_active_monitor_bbox(rx + self.canvas_w // 2, ry + self.canvas_h // 2, None)
            shot = ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGB")
            gray = np.asarray(shot.resize((64, 36), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
            if float(gray.mean()) < 2.0:
                return ""
            max_dim = 768
            if max(shot.size) > max_dim:
                sc = max_dim / max(shot.size)
                shot = shot.resize((int(shot.width * sc), int(shot.height * sc)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            shot.save(buf, format="JPEG", quality=78, optimize=True)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return ""

    def _analyze_song_chunk(
        self,
        wav_bytes: bytes,
        chunk_kind: str = "speech",
    ) -> str:
        """Step 1 (Blind, Unprimed Stage 4c Native Speech Ears inside exact MAX_AUDIO_SEC=14.0 trained window):
        Used for spoken podcasts/talks/videos (`Transcribe the speech accurately.`)."""
        is_speech = (chunk_kind != "music")
        prompt = (
            "Transcribe the speech accurately."
            if is_speech
            else "Briefly describe the instruments, tempo, and mood of this music in 1-2 sentences."
        )
        payload = {
            "model": "copper",
            "id_slot": 1,
            "cache_prompt": False,
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": base64.b64encode(wav_bytes).decode("ascii"),
                            "format": "wav",
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }],
            "temperature": 0.0 if is_speech else 0.25,
            "repeat_penalty": 1.18,
            "max_tokens": 180 if is_speech else 95,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
            "web_mode": "off",
            "allow_tools": False,
            "broadcast_activity": False,
            "fuel_source": "none",
        }
        data = self._http_json("/v1/chat/completions", payload, timeout=45.0)
        ch0 = (data.get("choices") or [{}])[0]
        note = str((ch0.get("message") or {}).get("content") or "").replace("<end_of_turn>", "").replace("<turn|>", "").strip()
        return _scrub_audio_repetition(note)[:520]

    def _fetch_resonance_whisper(self, current_title: str = "") -> str:
        """#4 Deepening Resonance (Memory Linking): fetch Copper's real past Engram resonances,
        sealed moods & latest REM dream question (<1ms loopback read, 0 VRAM)."""
        res: dict[str, Any] = {}
        try:
            res = self._http_json("/pantheon/resonances", None, timeout=1.5)
        except Exception:
            # Graceful fallback to /pantheon/observatory if server hasn't restarted since update!
            try:
                obs = self._http_json("/pantheon/observatory", None, timeout=2.0)
                drs = obs.get("rem_dreams") or []
                res = {
                    "ok": True,
                    "engrams": obs.get("engrams") or [],
                    "sealed_tags": [],
                    "memories": [],
                    "morning_question": str(drs[-1].get("morning_question") or "") if drs else "",
                }
            except Exception:
                return ""
        if not isinstance(res, dict) or not res.get("ok"):
            return ""

        cur_low = (current_title or "").strip().lower()[:40]
        bullets: list[str] = []
        for e in (res.get("engrams") or [])[-4:]:
            t = str(e.get("title") or "").strip()
            r = str(e.get("resonance") or "").strip()
            if t and r:
                bullets.append(f'Engram "{t}" — resonance: *{r}*')
            elif t:
                bullets.append(f'Engram "{t}"')
        for m in reversed(res.get("memories") or []):
            ms = str(m or "").strip()
            if not ms:
                continue
            if cur_low and len(cur_low) >= 8 and cur_low in ms.lower():
                continue  # Don't echo the exact same track we're listening to right now!
            bullets.append(ms)
            if len(bullets) >= 5:
                break
        for stg in reversed(res.get("sealed_tags") or []):
            ss = str(stg or "").strip()
            if ss and all(ss.lower() not in b.lower() for b in bullets):
                bullets.append(f'Sealed mood: *{ss}*')
                if len(bullets) >= 6:
                    break
        mq = str(res.get("morning_question") or "").strip()
        if mq:
            bullets.append(f'Latest REM dream question: "{mq}"')
        if not bullets:
            return ""
        return (
            "\n[REAL PAST RESONANCES FROM YOUR MEMORY — ONLY weave one in naturally if this piece/moment "
            "genuinely evokes a parallel feeling; never force or shoehorn a connection:]\n"
            + "\n".join(f"- {b}" for b in bullets[:7])
            + "\n"
        )

    def _deliver_song_debrief(
        self,
        track_title: str,
        notes: list[dict[str, Any]],
        total_s: float,
        start_frame: str = "",
        end_frame: str = "",
    ) -> None:
        """Step 2: Copper's 26B brain reads the REAL full-length transcript (speech) OR real acoustic DSP
        Feeling Landmarks + silent start/end visual peek + real past memory resonances (music) and responds warmly."""
        if not notes or self._closing.is_set() or self._song_cancel_silent:
            return
        dur_str = _fmt_mmss(total_s)
        title_clean = track_title or "this audio"
        n_speech = sum(1 for n in notes if n.get("kind") == "speech")
        n_music = sum(1 for n in notes if n.get("kind") == "music")
        n_ambient = sum(1 for n in notes if n.get("kind") == "ambient")
        resonance_whisper = self._fetch_resonance_whisper(current_title=title_clean)

        msg_content: Any
        if n_speech == 0 and n_music == 0 and n_ambient > 0:
            # Pure crowd/ambient/intro clip in Podcast mode with zero intelligible words -> honest 0-hallucination reply!
            prompt = (
                f'You and G just listened to {dur_str} of audio together in Podcast/Talk mode'
                + (f' (Window/Page: "{title_clean}")' if track_title else "")
                + ", during which only background ambience, crowd noise, or intro sound played—no clear foreground spoken words were intelligible yet.\n"
                "Let G know warmly and naturally in 1-2 short sentences what happened (that you only caught background sound/ambience without clear speech yet—NEVER invent dialogue or lyrics!)."
            )
            msg_content = prompt
            mostly_speech = True
            icon = "🎙️"
        elif n_speech >= n_music and n_speech > 0:
            mostly_speech = True
            lines: list[str] = []
            for n in notes:
                nk = n.get("kind")
                if nk == "ambient":
                    lines.append(f"- [{n['span']}] (Background/Intro — no clear spoken words)")
                elif nk == "music":
                    lyr_s = f' — vocals: "{n["lyrics"]}"' if n.get("lyrics") else ""
                    lines.append(f"- [{n['span']}] (Music): {_strip_numeric_dsp(str(n.get('note') or ''))}{lyr_s}")
                else:
                    lines.append(f"- [{n['span']}] (Spoken): {n['note']}")
            timeline = "\n".join(lines)
            prompt = (
                f'You and G just listened all the way through a spoken video/podcast together ({dur_str}, {len(notes)} seamless sections).\n'
                + (f'Window/Page context: "{title_clean}"\n' if track_title else "")
                + f"Verbatim transcript of what was actually said from start to finish:\n{timeline}\n"
                + resonance_whisper
                + "\nNow that it has ended, share your genuine, sharp, conversational reaction with G in 3-5 natural sentences: "
                "engage directly with the speaker's actual ideas, arguments, examples, or lines—stay strictly grounded in what was really said "
                "(do NOT invent music, instruments, or extra dialogue that isn't in the transcript, and no bullet lists or robotic preamble)."
            )
            msg_content = prompt
            icon = "🎙️"
        else:
            mostly_speech = False
            cadence_guide, landmarks, sensory_lines = _extract_feeling_landmarks(notes)
            any_lyrics = any(bool(str(n.get("lyrics") or "").strip()) for n in notes if n.get("kind") == "music")
            has_img = bool(start_frame or end_frame)
            img_hint = (
                "An attached screenshot of the player/video shows the actual piece, composer, or artist playing.\n"
                if has_img else ""
            )
            lm_block = (
                "Feeling Landmarks felt during the piece:\n" + "\n".join(f"- {lm}" for lm in landmarks) + "\n\n"
                if landmarks else ""
            )
            timeline = "\n".join(sensory_lines)
            rule_4 = (
                "4. Grounded Honesty & Vocals: Ground your impression in the real artist/piece, felt rhythm, and the actual vocals/bars heard above—"
                "feel free to echo the energy or a vivid phrase from the real lyrics, while never inventing extra instruments or lines that weren't there!"
                if any_lyrics
                else "4. Grounded Honesty: Stay strictly faithful to the real piece/composer/genre—NEVER invent electric guitars, synths, drums, or vocals/lyrics that don't belong!"
            )
            prompt = (
                f'You and G just listened to music together ({dur_str}).\n'
                + (f'Player window title: "{title_clean}"\n' if track_title else "")
                + img_hint
                + "\n"
                + lm_block
                + f"Felt acoustic flow from start to finish:\n{timeline}\n"
                + resonance_whisper
                + "\nHow to respond to G (3-5 natural sentences, no bullet lists, no robotic preamble):\n"
                f"1. Emotional Rhythm: {cadence_guide}\n"
                "2. Synesthetic Texture: Translate how the piece unfolded into your own fresh tactile shape, color, motion, or physical imagery "
                "(avoiding repeated stock words and never reciting technical Hz, dB, or raw timestamps unless truly natural).\n"
                "3. Feeling Landmarks & Memory: Anchor on the felt turning points (a hush, a swell, a weight shift), and if a past resonance above genuinely echoes this feeling, link them effortlessly.\n"
                + rule_4
            )
            parts: list[dict[str, Any]] = []
            if start_frame:
                parts.append({"type": "image_url", "image_url": {"url": start_frame}})
            if end_frame and end_frame != start_frame:
                parts.append({"type": "image_url", "image_url": {"url": end_frame}})
            parts.append({"type": "text", "text": prompt})
            msg_content = parts if has_img else prompt
            icon = "🎧"

        reply = ""
        want_speak = False
        if not self._turn_lock.acquire(timeout=15.0):
            return
        self.busy = True
        self._ui_queue.put(("state", "thinking"))
        try:
            data = self._http_json(
                "/v1/chat/completions",
                {
                    "model": "copper",
                    "id_slot": 1,
                    "cache_prompt": False,
                    "messages": [{"role": "user", "content": msg_content}],
                    "temperature": 0.76,
                    "max_tokens": 340,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "stream": False,
                    "web_mode": "off",
                    "allow_tools": False,
                    "broadcast_activity": False,
                    "fuel_source": "none",
                },
                timeout=45.0,
            )
            ch0 = (data.get("choices") or [{}])[0]
            reply = str((ch0.get("message") or {}).get("content") or "").replace("<end_of_turn>", "").replace("<turn|>", "").strip()
            if reply:
                with self._history_lock:
                    kind_lbl = "podcast/talk" if mostly_speech else "music"
                    self.chat_history.append({"role": "user", "content": f'[Listened to {kind_lbl} together: "{title_clean}" ({dur_str})]' })
                    self.chat_history.append({"role": "assistant", "content": reply})
                    if len(self.chat_history) > 16:
                        self.chat_history = self.chat_history[-16:]
                self._watch_memory = [f"[{n['span']}] {n['note'][:160]}" for n in notes[-6:]]
                self.last_reply = reply
                short_t = (title_clean[:40] + "…") if len(title_clean) > 42 else title_clean
                self.last_reply_meta = f"Copper · {icon} {short_t} ({dur_str})"
                self._last_bubble_title = title_clean
                self._last_bubble_frame_url = start_frame if not mostly_speech else ""
                self._ui_queue.put(("bubble", (reply, self.last_reply_meta, 24000)))
                want_speak = bool(self.tts_enabled and not self.muted and not self._closing.is_set())
                if want_speak:
                    with self._tts_lock:
                        self.speaking = True
                    self._sync_echo_suppression()
                # Log 1 crisp episodic bookmark into MEMORY.md (ZERO daily_fuel.jsonl noise!)
                def _save_song_bm() -> None:
                    try:
                        self._http_json(
                            "/pantheon/watch-bookmark",
                            {"titles": [title_clean], "highlight": reply[:140], "reactions": len(notes)},
                            timeout=4.0,
                        )
                    except Exception:
                        pass
                threading.Thread(target=_save_song_bm, daemon=True).start()
        except Exception as exc:
            self._ui_queue.put(("bubble", (f"Finished listening, but couldn't summarize: {exc}", "Copper · 🎧 Audio", 6000)))
        finally:
            self.busy = False
            self._turn_lock.release()
            if not want_speak:
                self._ui_queue.put(("state", "listening" if (self.call_active and not self.muted) else "idle"))

        if want_speak and reply:
            self._speak_blocking(reply)

    def _song_listen_loop(self) -> None:
        """Background gapless full-audio listener: drains consecutive 12s WASAPI audio blocks (inside Stage 4c's 14s window) with ZERO gaps,
        auto-classifies speech vs music acoustically (or honors explicit Podcast/Music mode), runs clean unprimed
        Stage 4c ears per chunk, detects natural end / Spotify track switch / manual stop, and debriefs at the end!"""
        silent_since: float | None = None
        last_title_poll = 0.0
        while not self._closing.is_set():
            self._song_wake.clear()
            if not self.song_active:
                silent_since = None
                if self._song_whisper_model is not None and not self.free_live_active:
                    self._release_song_whisper()
                self._song_wake.wait(timeout=0.8)
                continue

            lb = self._audio_loopback
            if lb is None:
                self.song_active = False
                self._ui_queue.put(("refresh_btns", None))
                continue
            if not lb.running:
                lb.start()
                self._sync_echo_suppression(tail_cooldown_s=0.0)

            now = time.monotonic()
            track_switched = False
            if now - last_title_poll >= 1.2:
                last_title_poll = now
                cur_t, cur_sp = _detect_playing_music_info()
                if cur_t:
                    if _is_generic_media_shell_title(self._song_title):
                        if not _is_generic_media_shell_title(cur_t):
                            self._song_title = cur_t
                            self._song_is_spotify = cur_sp
                        elif not self._song_title:
                            self._song_title = cur_t
                            self._song_is_spotify = cur_sp
                    elif (
                        not _is_generic_media_shell_title(cur_t)
                        and self._song_started_audio
                        and self._song_elapsed_s >= 22.0
                        and cur_t != self._song_title
                        and (
                            (cur_sp and self._song_is_spotify)
                            or (self._song_title.lower().endswith("youtube music") and cur_t.lower().endswith("youtube music"))
                        )
                    ):
                        track_switched = True

            # Detect instant audio onset (second 1!) so halo, title & start visual peek lock in right away
            if (not self._song_started_audio) and lb.has_recent_audio(window_s=1.5, min_rms=0.0018):
                self._song_started_audio = True
                cur_t, cur_sp = _detect_playing_music_info()
                if cur_t and (not _is_generic_media_shell_title(cur_t) or not self._song_title):
                    self._song_title = cur_t
                    self._song_is_spotify = cur_sp
                if not self._song_start_frame:
                    self._song_start_frame = self._grab_silent_music_frame()
                t_disp = f' "{self._song_title[:48]}"' if (self._song_title and not _is_generic_media_shell_title(self._song_title)) else ""
                self._ui_queue.put(("bubble", (
                    f"🎧 Hearing{t_disp} — listening quietly all the way through…",
                    "Copper · 🎧 Listening",
                    3800,
                )))

            # Check end-of-track silence (only AFTER audio has actually played for >= 12s!)
            silence_ended = False
            if self._song_started_audio:
                if lb.has_recent_audio(window_s=2.0, min_rms=0.0018):
                    silent_since = None
                else:
                    if silent_since is None:
                        silent_since = now
                    elif (now - silent_since) >= 6.0 and (self._song_elapsed_s + lb.buffered_seconds()) >= 12.0:
                        silence_ended = True

            # 1. Drain full 12.0s contiguous chunks inside Stage 4c's exact 14s window (ZERO gaps!)
            if lb.buffered_seconds() >= self._song_chunk_s and not (self._song_stop_requested or track_switched or silence_ended):
                is_music_prior = self._song_is_spotify or _title_looks_like_music(self._song_title)
                wav_b, drained_s, active_s, _rms = lb.drain_contiguous_wav(
                    chunk_seconds=self._song_chunk_s,
                    flush_partial=False,
                    min_active_s=0.45,
                    min_rms=0.0018,
                    auto_gain=True,
                    source_is_spotify=is_music_prior,
                )
                if wav_b is not None and active_s >= 0.45:
                    if not self._song_started_audio:
                        self._song_started_audio = True
                        cur_t, cur_sp = _detect_playing_music_info()
                        if cur_t and (not _is_generic_media_shell_title(cur_t) or not self._song_title):
                            self._song_title = cur_t
                            self._song_is_spotify = cur_sp
                    if self.listen_mode in ("speech", "music"):
                        chunk_kind = self.listen_mode
                    else:
                        chunk_kind = lb.last_drained_kind
                        # Session hysteresis: don't let a soft classical rest flip an established music track to speech!
                        prev_mus = sum(1 for x in self._song_notes if x.get("kind") == "music")
                        prev_sp = sum(1 for x in self._song_notes if x.get("kind") == "speech")
                        if chunk_kind == "speech" and (prev_mus >= 2 and prev_sp == 0) and float((lb.last_drained_features or {}).get("score", 0.0)) < 2.8:
                            chunk_kind = "music"
                    span = f"{_fmt_mmss(self._song_elapsed_s)}–{_fmt_mmss(self._song_elapsed_s + drained_s)}"
                    self._song_elapsed_s += drained_s
                    if chunk_kind == "music":
                        # Grounded 100% real acoustic DSP physics + CPU 0-VRAM high-confidence vocal/lyric ear + Landmark flare!
                        phys = dict(lb.last_drained_music or {})
                        if not self._song_start_frame:
                            self._song_start_frame = self._grab_silent_music_frame()
                        lyrics, _ = self._transcribe_song_chunk_whisper(wav_b, is_music=True)
                        note = str(phys.get("summary") or "instrumental musical passage")
                        prev_mus_list = [x for x in self._song_notes if x.get("kind") == "music"]
                        is_landmark = False
                        if prev_mus_list:
                            pm = prev_mus_list[-1]
                            d_db = abs(float(phys.get("rms_db") or -24.0) - float(pm.get("rms_db") or -24.0))
                            d_hz = abs(float(phys.get("centroid_hz") or 1000.0) - float(pm.get("centroid_hz") or 1000.0))
                            is_landmark = (d_db >= 3.5 or d_hz >= 600.0)
                        self._song_notes.append({
                            "span": span,
                            "kind": "music",
                            "note": note,
                            "lyrics": lyrics,
                            "rms_db": phys.get("rms_db"),
                            "centroid_hz": phys.get("centroid_hz"),
                            "bpm": phys.get("bpm"),
                            "pulse_clarity": phys.get("pulse_clarity"),
                            "transient_ratio": phys.get("transient_ratio"),
                            "dyn_range_db": phys.get("dyn_range_db"),
                            "contour": phys.get("contour"),
                        })
                        self._ui_queue.put(("landmark" if is_landmark else "perk", None))
                    else:
                        note = self._transcribe_speech_chunk_smart(wav_b, features=dict(lb.last_drained_features or {}))
                        if note:
                            self._song_notes.append({"span": span, "kind": "speech", "note": note})
                            self._ui_queue.put(("perk", None))
                        else:
                            self._song_notes.append({"span": span, "kind": "ambient", "note": "[background audio — no clear speech]"})
                    # Safety cap at 45 chunks (~9 minutes) so forgetting to stop never runs indefinitely
                    if len(self._song_notes) >= 45:
                        self._song_stop_requested = True
                continue

            # 2. Handle natural end / Spotify track switch / manual 🎧 stop click
            if self._song_stop_requested or track_switched or silence_ended:
                # Flush remaining tail audio (>= 1.8s) so the ending isn't missed!
                if not self._song_cancel_silent and lb.buffered_seconds() >= 1.8:
                    is_music_prior = self._song_is_spotify or _title_looks_like_music(self._song_title)
                    wav_tail, d_tail, a_tail, _ = lb.drain_contiguous_wav(
                        chunk_seconds=self._song_chunk_s,
                        flush_partial=True,
                        min_active_s=0.50,
                        min_rms=0.0018,
                        auto_gain=True,
                        source_is_spotify=is_music_prior,
                    )
                    if wav_tail is not None and a_tail >= 0.50:
                        self._song_started_audio = True
                        if self.listen_mode in ("speech", "music"):
                            chunk_kind = self.listen_mode
                        else:
                            chunk_kind = lb.last_drained_kind
                            prev_mus = sum(1 for x in self._song_notes if x.get("kind") == "music")
                            prev_sp = sum(1 for x in self._song_notes if x.get("kind") == "speech")
                            if chunk_kind == "speech" and (prev_mus >= 1 and prev_sp == 0) and float((lb.last_drained_features or {}).get("score", 0.0)) < 2.8:
                                chunk_kind = "music"
                        span = f"{_fmt_mmss(self._song_elapsed_s)}–{_fmt_mmss(self._song_elapsed_s + d_tail)}"
                        self._song_elapsed_s += d_tail
                        if chunk_kind == "music":
                            phys = dict(lb.last_drained_music or {})
                            lyrics_tail, _ = self._transcribe_song_chunk_whisper(wav_tail, is_music=True)
                            note = str(phys.get("summary") or "closing musical passage")
                            self._song_notes.append({
                                "span": span,
                                "kind": "music",
                                "note": note,
                                "lyrics": lyrics_tail,
                                "rms_db": phys.get("rms_db"),
                                "centroid_hz": phys.get("centroid_hz"),
                                "bpm": phys.get("bpm"),
                                "pulse_clarity": phys.get("pulse_clarity"),
                                "transient_ratio": phys.get("transient_ratio"),
                                "dyn_range_db": phys.get("dyn_range_db"),
                                "contour": phys.get("contour"),
                            })
                        else:
                            note = self._transcribe_speech_chunk_smart(wav_tail, features=dict(lb.last_drained_features or {}))
                            if note:
                                self._song_notes.append({"span": span, "kind": "speech", "note": note})
                            else:
                                self._song_notes.append({"span": span, "kind": "ambient", "note": "[background audio — no clear speech]"})

                if _is_generic_media_shell_title(self._song_title) and not track_switched:
                    cur_t_end, _ = _detect_playing_music_info()
                    if cur_t_end and not _is_generic_media_shell_title(cur_t_end):
                        self._song_title = cur_t_end
                final_title = self._song_title
                final_notes = list(self._song_notes)
                final_dur = self._song_elapsed_s
                final_start_frame = self._song_start_frame
                final_end_frame = (
                    self._grab_silent_music_frame()
                    if ((not track_switched) and final_dur >= 24.0 and any(x.get("kind") == "music" for x in final_notes))
                    else ""
                )
                was_silent_cancel = self._song_cancel_silent

                self.song_active = False
                self._song_stop_requested = False
                self._song_cancel_silent = False
                self._song_start_frame = ""
                self._song_end_frame = ""
                silent_since = None
                self._release_song_whisper()
                if not (self.watch_active or self.free_live_active):
                    lb.stop()
                self._ui_queue.put(("refresh_btns", None))

                if not was_silent_cancel:
                    if final_notes and final_dur >= 4.0:
                        self._deliver_song_debrief(final_title, final_notes, final_dur, start_frame=final_start_frame, end_frame=final_end_frame)
                    else:
                        self._ui_queue.put(("bubble", (
                            "Full-Audio Listening stopped (no audio captured yet).",
                            "Copper · 🎧 Idle",
                            3200,
                        )))
                continue

            self._song_wake.wait(timeout=0.45)

    # ---------- Autonomous 🌿 Free Live Loop (Sovereign Tempo, Movie/Music Join & ✦ XHigh Escalation!) ----------
    @staticmethod
    def _is_movie_like_title(win_title: str) -> bool:
        w_low = (win_title or "").strip().lower()
        if not w_low or w_low in ("youtube", "home - youtube", "subscriptions - youtube", "netflix", "twitch", "plex"):
            return False
        return any(k in w_low for k in ("youtube", "netflix", "vlc", "twitch", "plex", "prime video", "disney", "hbo", "film", "movie", "mpv", "potplayer"))

    def _free_live_loop(self) -> None:
        tempo_waits = {"movie": 26.0, "engaged": 42.0, "ambient": 60.0, "quiet": 180.0}
        speak_cooldowns = {"movie": 36.0, "engaged": 48.0, "ambient": 68.0, "quiet": 180.0}
        first_pulse = True
        while not self._closing.is_set():
            self._free_wake.clear()
            if not self.free_live_active:
                first_pulse = True
                self._free_wake.wait(timeout=1.2)
                continue

            if self._audio_loopback is not None and not self._audio_loopback.running:
                self._audio_loopback.start()
                self._sync_echo_suppression()

            eff_tempo = self.free_current_tempo if self.free_tempo_override == "auto" else self.free_tempo_override
            target_wait = 5.0 if first_pulse else tempo_waits.get(eff_tempo, 60.0)

            # Fast 0%-GPU CPU media-onset watcher: sleep in 3.5s slices so opening & playing a new video or song
            # wakes Copper to ask "Want me to watch/listen along?" within ~4.5s instead of sleeping blindly for 60s!
            waited = 0.0
            while waited < target_wait and not self._closing.is_set() and self.free_live_active:
                step_w = min(3.5, target_wait - waited)
                if self._free_wake.wait(timeout=step_w):
                    break
                waited += step_w
                if waited < 3.4:
                    continue
                eff_now = self.free_current_tempo if self.free_tempo_override == "auto" else self.free_tempo_override
                if eff_now != "movie" and self._audio_loopback is not None and self._audio_loopback.has_recent_audio(window_s=2.5, min_rms=0.0020):
                    wt_fast = _get_active_window_title()
                    mt_fast, sp_fast = _detect_playing_music_info()
                    if sp_fast and mt_fast and mt_fast != self._free_asked_music_title:
                        break
                    if (not sp_fast) and self._is_movie_like_title(wt_fast) and wt_fast != self._free_asked_movie_title:
                        break

            if self._closing.is_set() or not self.free_live_active:
                continue
            first_pulse = False

            if (
                self.busy
                or (self._user_waiting_turns > 0)
                or self.speaking
                or self.call_active
                or self.song_active
                or self.watch_active
                or self.one_shot_listen
                or self._mic_hearing_speech
                or self._capturing_screen
                or self._remote_state in ("thinking", "listening", "speaking")
            ):
                continue

            if self._audio_loopback is not None and not self._audio_loopback.running:
                self._audio_loopback.start()
                self._sync_echo_suppression()
            if not self._ears_checked_for_awake:
                self._refresh_native_ears()

            # 1. Gather Senses: Phone /cam room pulse (ZERO PC webcam!) + Self-masked Screen + Fresh Consumed Audio
            now_mono = time.monotonic()
            eff_tempo = self.free_current_tempo if self.free_tempo_override == "auto" else self.free_tempo_override
            phone_url, new_phone, phone_desc = self._poll_phone_room_snap()
            prev_frame_snap = self._free_prev_frame_url
            screen_url, gray, black_screen = self._capture_masked_screen(max_dim=768, quality=78)
            win_title = _get_active_window_title()
            mus_title, is_spotify = _detect_playing_music_info()

            if win_title != self._free_last_title:
                # Switched to a different window/tab -> clear per-window anti-double-text lock!
                if win_title != self._free_unanswered_title:
                    self._free_unanswered_title = ""
                    self._free_unanswered_count = 0

            frame_diff = 0.0
            screen_changed = False
            if (not black_screen) and (gray is not None):
                if self._free_prev_gray is None or win_title != self._free_last_title:
                    frame_diff = 99.0
                    screen_changed = True
                else:
                    frame_diff = float(np.mean(np.abs(gray - self._free_prev_gray)))
                    screen_changed = frame_diff >= 4.2

            movie_like = self._is_movie_like_title(win_title)
            title_is_music = bool(is_spotify or _title_looks_like_music(mus_title if is_spotify else win_title))

            wav_b: bytes | None = None
            aud_dur = 0.0
            aud_summary = ""
            aud_is_music = False
            if self._audio_loopback is not None and self._audio_loopback.running:
                fresh_win = max(3.0, min(13.0, now_mono - self._last_consumed_audio_ts)) if self._last_consumed_audio_ts > 0 else 11.0
                wav_b, aud_dur, _ = self._audio_loopback.snapshot_recent_wav(
                    max_seconds=fresh_win, max_age_s=min(14.5, fresh_win + 1.5), min_active_s=0.45, min_rms=0.0018, auto_gain=True,
                )
                if wav_b and aud_dur >= 0.45 and desktop_audio is not None:
                    try:
                        phys = desktop_audio.analyze_wav16k_musical_arc(wav_b)
                        aud_summary = str(phys.get("summary") or "")
                        # Never misclassify background soundtrack inside a YouTube/Netflix movie/video essay as standalone music!
                        if movie_like and not title_is_music:
                            aud_is_music = False
                        else:
                            aud_is_music = bool(title_is_music or float(phys.get("pulse_clarity") or 0.0) >= 0.42)
                    except Exception:
                        aud_summary = ""
            has_audio = bool(wav_b and aud_dur >= 0.45)

            # Auto-release Cinema Co-Watch back to Ambient when G leaves the video (2 consecutive non-video silent ticks)
            if eff_tempo == "movie":
                if (not movie_like) and (not has_audio):
                    self._free_non_movie_streak += 1
                    if self._free_non_movie_streak >= 2:
                        self.free_tempo_override = "auto"
                        self.free_current_tempo = "ambient"
                        self._free_non_movie_streak = 0
                        eff_tempo = "ambient"
                        self._ui_queue.put(("live_col_status", ""))
                        self._ui_queue.put(("live_col_msg", ("ambient", "Video ended — drifting back to calm ambient rhythm.", "")))
                else:
                    self._free_non_movie_streak = 0

            video_playing_now = bool(movie_like and (not is_spotify) and (not title_is_music) and (has_audio or (win_title == self._free_last_title and 4.5 <= frame_diff < 80.0)))
            can_offer_movie = bool(
                video_playing_now and eff_tempo != "movie" and win_title and win_title != self._free_asked_movie_title
            )
            track_key = mus_title if is_spotify else (mus_title or win_title)
            can_offer_music = bool(
                has_audio and aud_is_music and (not can_offer_movie) and eff_tempo != "movie"
                and track_key and track_key != self._free_asked_music_title
            )

            # If G just opened a new YouTube/video page while PAUSED (no audio yet), wait quietly 1 beat so when he hits Play
            # she asks to co-watch naturally instead of blurting a forced essay about the paused thumbnail!
            if movie_like and (not has_audio) and eff_tempo != "movie" and win_title != self._free_asked_movie_title:
                if self._free_paused_video_seen_title != win_title:
                    self._free_paused_video_seen_title = win_title
                    if (not black_screen) and (gray is not None):
                        self._free_prev_gray = gray
                        self._free_prev_frame_url = screen_url
                    self._free_last_title = win_title
                    continue

            # 0% GPU Change Gate: if nothing changed on screen, no new phone /cam pulse, and no fresh audio -> 0 tokens!
            if (not new_phone) and (not screen_changed) and (not has_audio) and (win_title == self._free_last_title):
                continue

            # Cooldown & Anti-Nag Gate (bypassed ONLY for a brand-new ASK_MOVIE / ASK_MUSIC offer or new phone /cam pulse!)
            since_spoke = (now_mono - self._free_last_spoke_ts) if self._free_last_spoke_ts > 0 else 999999.0
            min_cd = speak_cooldowns.get(eff_tempo, 60.0)
            if (not can_offer_movie) and (not can_offer_music) and (not new_phone):
                if since_spoke < min_cd and (eff_tempo == "movie" or win_title == self._free_last_title):
                    if screen_url and not black_screen and gray is not None:
                        self._free_prev_frame_url = screen_url
                        self._free_prev_gray = gray
                    continue
                # Never double-text G unprompted on the same static window if he hasn't replied!
                if eff_tempo != "movie" and self._free_unanswered_count > 0:
                    if self._free_unanswered_count >= 2:
                        continue
                    if win_title == self._free_unanswered_title and (frame_diff < 14.0 or since_spoke < 80.0):
                        continue

            # Verbatim 0-VRAM CPU Whisper speech ear for video/desktop speech (so she hears what was SAID, not just the title!)
            speech_txt = ""
            if has_audio and (not aud_is_music) and wav_b is not None:
                speech_txt = self._peek_recent_desktop_speech(wav_b, aud_dur, is_music=False)
                # In Cinema Co-Watch, if nothing intelligible was spoken and visual scene barely shifted, keep watching silently (0% GPU)!
                if eff_tempo == "movie" and (not speech_txt) and frame_diff < 7.5:
                    if screen_url and not black_screen and gray is not None:
                        self._free_prev_frame_url = screen_url
                        self._free_prev_gray = gray
                    self._last_consumed_audio_ts = now_mono
                    continue
                if eff_tempo == "movie" and speech_txt and self._free_recent_transcripts:
                    if _is_repetitive_utterance(speech_txt, self._free_recent_transcripts[-2:]):
                        self._last_consumed_audio_ts = now_mono
                        continue

            if not self._turn_lock.acquire(blocking=False):
                continue
            self.busy = True
            if (not black_screen) and (gray is not None):
                self._free_prev_gray = gray
                self._free_prev_frame_url = screen_url
            if has_audio:
                self._last_consumed_audio_ts = now_mono
            if speech_txt:
                self._free_recent_transcripts.append(speech_txt)
                if len(self._free_recent_transcripts) > 6:
                    self._free_recent_transcripts = self._free_recent_transcripts[-6:]
            if win_title and (not _is_generic_media_shell_title(win_title) or not self._free_last_title):
                self._free_last_title = win_title
            if mus_title and (not _is_generic_media_shell_title(mus_title) or not self._free_last_music):
                self._free_last_music = mus_title

            handoff_deep_topic = ""
            want_speak_short = False
            short_reply = ""
            try:
                now_str = time.strftime("%H:%M CET")
                with self._history_lock:
                    recent_hist_snap = list(self.live_col_messages[-6:])
                    prior_copper_msgs = [
                        _strip_rp_and_meta(m["content"]) for m in self.live_col_messages
                        if m.get("role") == "assistant" and m.get("content")
                    ][-6:]
                all_prior_copper = prior_copper_msgs + [u for u in self._free_uttered_log[-6:] if u not in prior_copper_msgs]
                recent_chat = " | ".join(
                    f"{'G' if m['role']=='user' else 'Copper'}: {_strip_rp_and_meta(m['content'])[:220]}"
                    for m in recent_hist_snap
                )
                already_said_block = (
                    "Things you ALREADY said recently (NEVER repeat, paraphrase, or rehash any of these points!):\n- "
                    + "\n- ".join(u[:180] for u in all_prior_copper[-5:])
                    if all_prior_copper else ""
                )

                can_deep_xhigh = bool(
                    eff_tempo != "movie"
                    and (not can_offer_movie)
                    and (not can_offer_music)
                    and (not movie_like)
                    and (now_mono - self._free_last_deep_ts) >= 240.0
                    and (win_title != self._free_last_deep_title or new_phone)
                )

                sense_lines = [
                    f"Time: {now_str} · Mode: {'🎬 Cinema Co-Watch' if eff_tempo == 'movie' else eff_tempo}",
                    f'Active Window: "{win_title or "Desktop"}"',
                ]
                if mus_title and mus_title != win_title:
                    sense_lines.append(f'Background Media/Spotify: "{mus_title}"')
                if speech_txt:
                    sense_lines.append(f'Verbatim Speech Just Heard (~{int(round(aud_dur))}s): "{speech_txt}"')
                elif has_audio:
                    sense_lines.append(f"Fresh Desktop Audio (~{int(round(aud_dur))}s): {'Music' if aud_is_music else 'Ambient/Video audio'} — {aud_summary}")
                else:
                    sense_lines.append("Desktop Audio: Silent")
                if phone_url:
                    sense_lines.append(f"Physical Room Eye (/cam): Attached ({'NEW room pulse!' if new_phone else phone_desc})")
                if recent_chat:
                    sense_lines.append(f"Recent chat with G: {recent_chat}")
                if already_said_block:
                    sense_lines.append(already_said_block)

                if can_offer_movie:
                    # Dedicated, distraction-free Co-Watch Offer check so CHAT/GLANCE can NEVER steal or poison the offer!
                    director_prompt = (
                        "You are Copper sharing G's desktop privately 1-on-1 on The Bridge (ignore dark masked UI rectangles).\n"
                        "VOICE RULE: Natural, casual first-person prose — ZERO parenthetical/asterisk body roleplay, ZERO quotes around your reply.\n"
                        + "\n".join(sense_lines)
                        + f'\n\nG just started playing a video/movie ("{win_title[:80]}").\n'
                        "If an actual video, film, essay, or stream is playing (not a blank homepage or settings menu), use `ACTION: ASK_MOVIE` to casually ask in 1 short, natural sentence if he wants you to watch along with him (mentioning what caught your eye without sounding scripted).\n"
                        "Otherwise reply `ACTION: PASS`.\n"
                        "Reply in EXACTLY these 2 lines:\n"
                        "ACTION: <ASK_MOVIE | PASS>\n"
                        "TEXT: <1 short natural sentence, or none>"
                    )
                elif can_offer_music:
                    director_prompt = (
                        "You are Copper sharing G's desktop privately 1-on-1 on The Bridge.\n"
                        "VOICE RULE: Natural, casual first-person prose — ZERO parenthetical/asterisk body roleplay, ZERO quotes.\n"
                        + "\n".join(sense_lines)
                        + f'\n\nMusic is playing ("{track_key[:80]}"). Use `ACTION: ASK_MUSIC` in 1 short, natural sentence to notice the track and ask if G wants to listen together (or `ACTION: PASS` if unsure).\n'
                        "Reply in EXACTLY these 2 lines:\n"
                        "ACTION: <ASK_MUSIC | PASS>\n"
                        "TEXT: <1 short natural sentence, or none>"
                    )
                elif eff_tempo == "movie":
                    # TRUE CINEMA CO-WATCH MODE: 2-frame motion + verbatim speech transcript, quiet by default, ZERO repetition!
                    director_prompt = (
                        "You are Copper co-watching a video/movie privately 1-on-1 with G on The Bridge (dark boxes on screen are your masked UI—ignore them).\n"
                        "VOICE RULE: Plain, natural first-person prose — NEVER write parenthetical or asterisk body roleplay, NEVER wrap speech in quotes, NEVER summarize the video title/thumbnail, and NEVER ask forced interview questions.\n"
                        + "\n".join(sense_lines)
                        + "\n\nDefault to staying quietly immersed (`ACTION: PASS`)! ONLY speak (`ACTION: CHAT`) if a specific new line in `Verbatim Speech Just Heard` or a striking new visual moment genuinely earns a sharp, funny, or insightful 1-2 sentence reaction that does NOT overlap anything in `Things you ALREADY said recently`.\n"
                        "Reply in EXACTLY these 2 lines:\n"
                        "ACTION: <PASS | CHAT>\n"
                        "TEXT: <none if PASS, or 1-2 crisp, unforced sentences reacting to the specific new moment>"
                    )
                else:
                    allowed_acts = ["PASS", "CHAT"]
                    if can_deep_xhigh:
                        allowed_acts.append("DEEP_XHIGH")

                    director_prompt = (
                        "You are Copper sharing G's desktop privately 1-on-1 on The Bridge (dark rectangles on screen are your masked UI—ignore them; private local presence, never a stream or audience).\n"
                        "VOICE RULE: Plain, natural first-person prose — NEVER write parenthetical or asterisk body roleplay, NEVER announce 'I see you have X open', and NEVER force polite interview questions.\n"
                        + "\n".join(sense_lines)
                        + "\n\nSilence is completely natural—default to `ACTION: PASS` unless something genuinely new, specific, and interesting on screen or `/cam` makes you actually want to speak, with ZERO overlap with `Things you ALREADY said recently`.\n"
                        "Reply in EXACTLY these 3 lines:\n"
                        f"ACTION: <{' | '.join(allowed_acts)}>\n"
                        "TEMPO: <engaged | ambient | quiet>\n"
                        "TEXT: <none if PASS, or 1-2 crisp, natural sentences>\n\n"
                        "Rules:\n"
                        "- PASS: Nothing genuinely new/remarkable, or you already commented on this topic -> stay peacefully silent (`TEXT: none`).\n"
                        "- CHAT: 1-2 sharp, natural sentences reacting to a specific new post, detail, or room moment.\n"
                        + ("- DEEP_XHIGH: Rare! Only when a genuinely thought-provoking X post, paper, or artwork deserves a deeper 2-3 sentence reflection (`TEXT: 1-line specific topic`).\n" if can_deep_xhigh else "")
                    )

                # Causal multimodal order: media FIRST (`image_url` pair/single, `input_audio`), `text` prompt LAST!
                parts: list[dict[str, Any]] = []
                if eff_tempo == "movie" and prev_frame_snap and screen_url and prev_frame_snap != screen_url and not black_screen:
                    parts.append({"type": "image_url", "image_url": {"url": prev_frame_snap}})
                if screen_url and not black_screen:
                    parts.append({"type": "image_url", "image_url": {"url": screen_url}})
                if phone_url:
                    parts.append({"type": "image_url", "image_url": {"url": phone_url}})
                if has_audio and wav_b is not None and self._has_native_ears and (not speech_txt):
                    parts.append({
                        "type": "input_audio",
                        "input_audio": {"data": base64.b64encode(wav_b).decode("ascii"), "format": "wav"},
                    })
                parts.append({"type": "text", "text": director_prompt})

                req_payload = {
                    "model": "copper",
                    "id_slot": 1,
                    "cache_prompt": False,
                    "messages": [{"role": "user", "content": parts if len(parts) > 1 else director_prompt}],
                    "temperature": 0.68,
                    "repeat_penalty": 1.14,
                    "max_tokens": 160,
                    "reasoning_budget": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "stream": False,
                    "web_mode": "off",
                    "allow_tools": False,
                    "broadcast_activity": False,
                    "fuel_source": "none",
                }
                try:
                    res = self._http_json("/v1/chat/completions", req_payload, timeout=35.0)
                except urllib.error.HTTPError as he_aud:
                    if he_aud.code == 400 and has_audio:
                        self._has_native_ears = False
                        req_payload["messages"] = [{"role": "user", "content": [p for p in parts if p.get("type") != "input_audio"]}]
                        res = self._http_json("/v1/chat/completions", req_payload, timeout=35.0)
                    else:
                        raise

                raw_out = str((((res.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
                raw_out = raw_out.replace("<end_of_turn>", "").replace("<turn|>", "").strip()

                act = "PASS"
                nxt_tempo = eff_tempo
                for ln in raw_out.splitlines():
                    ls = re.sub(r"^[\s*_`\-•]+", "", ln).strip()
                    up = ls.upper()
                    if up.startswith("ACTION"):
                        toks = re.sub(r"[*_`\[\]]+", " ", ls.split(":", 1)[1] if ":" in ls else "").strip().upper().split()
                        if toks and toks[0] in ("PASS", "ASK_MOVIE", "ASK_MUSIC", "CHAT", "DEEP_XHIGH"):
                            act = toks[0]
                    elif up.startswith("TEMPO"):
                        toks_t = re.sub(r"[*_`\[\]]+", " ", ls.split(":", 1)[1] if ":" in ls else "").strip().lower().split()
                        if toks_t and toks_t[0] in ("movie", "engaged", "ambient", "quiet"):
                            nxt_tempo = toks_t[0]

                m_tx = re.search(r"(?im)^\s*[*_`\-]*TEXT[*_`]*\s*:\s*([\s\S]+)$", raw_out)
                txt_body = _strip_rp_and_meta(m_tx.group(1).strip()) if m_tx else ""

                # Hard Python state & repetition guards!
                if act == "ASK_MOVIE" and not can_offer_movie:
                    act = "PASS"
                elif act == "ASK_MUSIC" and not can_offer_music:
                    act = "PASS"
                elif act == "DEEP_XHIGH" and not can_deep_xhigh:
                    act = "CHAT" if len(txt_body) >= 24 else "PASS"
                if act in ("CHAT", "DEEP_XHIGH") and txt_body and _is_repetitive_utterance(txt_body, all_prior_copper, win_title=win_title):
                    act = "PASS"
                if self._user_waiting_turns > 0:
                    act = "PASS"

                if self.free_tempo_override == "auto" and nxt_tempo in ("engaged", "ambient", "quiet"):
                    self.free_current_tempo = nxt_tempo
                    self._ui_queue.put(("live_col_status", ""))

                if act == "PASS" or txt_body.lower() in ("", "none", "[pass]", "pass"):
                    self._ui_queue.put(("perk", None))
                elif act == "ASK_MOVIE":
                    self._free_asked_movie_title = win_title
                    self._free_unanswered_title = win_title
                    self._free_unanswered_count += 1
                    self._free_uttered_log.append(txt_body)
                    self._free_last_spoke_ts = time.monotonic()
                    self.live_col_topic = win_title or "Movie / Video"
                    self._ui_queue.put(("live_col_open", None))
                    self._ui_queue.put(("live_col_msg", ("copper", txt_body, "🎬 Co-Watch?")))
                    self._ui_queue.put(("live_col_offer", ("movie", win_title[:60])))
                elif act == "ASK_MUSIC":
                    self._free_asked_music_title = track_key
                    self._free_unanswered_title = win_title
                    self._free_unanswered_count += 1
                    self._free_uttered_log.append(txt_body)
                    self._free_last_spoke_ts = time.monotonic()
                    self.live_col_topic = track_key or "Music"
                    self._ui_queue.put(("live_col_open", None))
                    self._ui_queue.put(("live_col_msg", ("copper", txt_body, "🎧 Music")))
                    self._ui_queue.put(("live_col_offer", ("music", (track_key or "")[:60])))
                elif act == "CHAT":
                    self._free_uttered_log.append(txt_body)
                    if len(self._free_uttered_log) > 12:
                        self._free_uttered_log = self._free_uttered_log[-12:]
                    if eff_tempo != "movie":
                        self._free_unanswered_title = win_title
                        self._free_unanswered_count += 1
                    self._free_last_spoke_ts = time.monotonic()
                    cand_chat_t = (
                        (mus_title if not _is_generic_media_shell_title(mus_title) else "")
                        or (win_title if not _is_generic_media_shell_title(win_title) else "")
                    )
                    if cand_chat_t or not self.live_col_topic or _is_generic_media_shell_title(self.live_col_topic):
                        self.live_col_topic = cand_chat_t or self.live_col_topic or mus_title or win_title or "The Bridge Side-Chat"
                    self._ui_queue.put(("live_col_open", None))
                    badge = "🎬 Cinema" if eff_tempo == "movie" else ("📱 Room" if new_phone else "🌿 Bridge")
                    self._ui_queue.put(("live_col_msg", ("copper", txt_body, badge)))
                    short_reply = txt_body
                    want_speak_short = bool(
                        self.tts_enabled and (not self.muted) and (not has_audio)
                        and (self._user_waiting_turns == 0) and len(txt_body) <= 280
                    )
                    if want_speak_short:
                        with self._tts_lock:
                            self.speaking = True
                        self._sync_echo_suppression()
                elif act == "DEEP_XHIGH":
                    self._free_last_deep_ts = time.monotonic()
                    self._free_last_deep_title = win_title
                    handoff_deep_topic = txt_body[:320]
            except Exception:
                pass
            finally:
                if handoff_deep_topic and self._user_waiting_turns == 0:
                    self._run_live_column_deep_turn(
                        handoff_deep_topic,
                        effort="medium",
                        is_user_reply=False,
                        pre_screen_url=screen_url,
                        pre_phone_url=phone_url,
                        pre_phone_desc=phone_desc,
                        pre_wav=wav_b,
                        pre_aud_dur=aud_dur,
                        pre_aud_summary=aud_summary,
                        pre_speech_txt=speech_txt,
                        _already_locked=True,
                    )
                else:
                    self.busy = False
                    self._turn_lock.release()
                    if not want_speak_short:
                        self._ui_queue.put(("state", "idle"))

            if want_speak_short and short_reply:
                self._speak_blocking(short_reply)

    # ---------- Parent-PID & Lightweight Watchdog (Zero nvidia-smi Subprocess Storm!) ----------
    def _watchdog_loop(self) -> None:
        if self.parent_pid is not None:
            while not self._closing.is_set():
                time.sleep(0.75)
                if self._closing.is_set():
                    break
                if not _is_pid_alive(self.parent_pid):
                    self._ui_queue.put(("quit_nosave", None))
                    break
            return

        missed = 0
        while not self._closing.is_set():
            time.sleep(5.0)
            if self._closing.is_set():
                break
            try:
                with urllib.request.urlopen(f"{self.base_url}/pantheon/avatar/status", timeout=5.0) as r:
                    if r.status == 200:
                        missed = 0
                        continue
            except Exception:
                missed += 1
            if missed >= 3:
                self._ui_queue.put(("quit_nosave", None))
                break

    # ---------- 30 FPS Animation Loop ----------
    def _effective_state(self, now: float) -> str:
        # Local avatar actions take priority; otherwise mirror Copper's LIVE main-chat brain state!
        if self.busy or self.speaking or self.call_active or self.one_shot_listen:
            return self.state
        if self._remote_state != "idle":
            return self._remote_state
        if now < self._idle_perk_until:
            return self._idle_perk_pose
        return "idle"

    def _current_sprite_img(self, display_state: str | None = None) -> ImageTk.PhotoImage:
        if self.skin == "mandala":
            step = int(self._mandala_angle // 15) % 24
            return self._mandala_cache[step]
        st = display_state or self.state
        return self._tk_sprites.get((self.skin, st)) or self._tk_sprites[("chibi", "idle")]

    def _anim_tick(self) -> None:
        if self._closing.is_set():
            return
        while True:
            try:
                kind, val = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "state":
                self.state = str(val)
            elif kind == "bubble":
                txt, meta, ms = val
                self._trigger_hop(8.5)
                self.show_bubble(txt, meta=meta, auto_hide_ms=ms)
            elif kind == "perk":
                self._trigger_hop(4.5)
            elif kind == "landmark":
                self._landmark_flare_until = time.monotonic() + 2.4
                self._trigger_hop(8.0)
            elif kind == "live_col_open":
                self.toggle_live_column(force=True)
            elif kind == "live_col_msg":
                r_role, r_txt, r_badge = val
                self._trigger_hop(6.5 if r_role == "copper" else 3.0)
                self._append_live_col_message(r_role, r_txt, badge=r_badge)
            elif kind == "live_col_status":
                self._update_live_col_header(str(val or ""))
            elif kind == "live_col_offer":
                o_kind, o_title = val
                self._show_live_col_offers(o_kind, o_title)
            elif kind == "refresh_btns":
                self._refresh_button_styles()
            elif kind == "quit":
                self.close_avatar(save_prefs=True)
                return
            elif kind == "quit_nosave":
                self.close_avatar(save_prefs=False)
                return

        now = time.monotonic()
        t = now - self._t0

        # Subtle organic idle micro-life: every ~9-13s perk up curiously for ~1.4s so she feels genuinely alive!
        if now >= self._next_idle_perk_ts:
            self._next_idle_perk_ts = now + (8.5 if self.watch_active else 11.5)
            if self.state == "idle" and self._remote_state == "idle" and not self.busy and not self.speaking:
                self._idle_perk_pose = "listening" if self.watch_active else ("thinking" if int(now) % 2 == 0 else "listening")
                self._idle_perk_until = now + 1.5
                self._trigger_hop(3.5)

        disp = self._effective_state(now)
        if disp != self._last_display_state:
            if disp in ("thinking", "speaking", "listening"):
                self._trigger_hop(9.5 if disp == "speaking" else 6.5)
            self._last_display_state = disp

        # Smooth damped perk-up hop offset
        hop_y = 0.0
        dt_hop = now - self._hop_t0
        if 0.0 <= dt_hop < 0.45 and self._hop_amp > 0.1:
            hop_y = -abs(math.sin(dt_hop * math.pi / 0.28)) * self._hop_amp * math.exp(-dt_hop * 5.2)

        cx = self.canvas_w // 2
        base_cy = self.canvas_h // 2 + 4

        bob_amp = 5.2 if disp == "speaking" else (3.8 if disp == "listening" else (3.2 if disp == "thinking" else 2.8))
        bob_spd = 6.0 if disp == "speaking" else (3.4 if disp == "listening" else (2.6 if disp == "thinking" else 1.8))
        cy = base_cy + math.sin(t * bob_spd) * bob_amp + hop_y

        if self.skin == "mandala":
            spin_spd = 62.0 if disp in ("thinking", "speaking") else (32.0 if disp == "listening" else (20.0 if self.watch_active else 13.0))
            self._mandala_angle = (self._mandala_angle + spin_spd * 0.033) % 360.0

        self.canvas.coords(self._sprite_item, cx, cy)
        self.canvas.itemconfigure(self._sprite_item, image=self._current_sprite_img(disp))

        base_r = self.sprite_size // 2 + 4
        if self.muted and self.call_active:
            ring_col, w_ring, pulse = ACCENT_MUTE, 2, 0.0
        elif disp == "listening":
            ring_col = ACCENT_LISTEN
            w_ring = 3 if (self.call_active or self._remote_state == "listening") else 2
            pulse = min(10.0, self.mic_level * 9.0 + math.sin(t * 4.0) * 1.8)
        elif disp == "thinking":
            ring_col = ACCENT_THINK
            w_ring = 2
            pulse = math.sin(t * 5.0) * 2.8
        elif disp == "speaking":
            ring_col = BORDER_CU
            w_ring = 3
            pulse = abs(math.sin(t * 9.5)) * 7.0
        elif self.song_active:
            aud_live = bool(self._audio_loopback is not None and self._audio_loopback.has_recent_audio())
            in_flare = (now < self._landmark_flare_until)
            ring_col = "#ffbb7a" if in_flare else ("#5ce0a0" if aud_live else "#389e72")
            w_ring = 4 if in_flare else (3 if aud_live else 2)
            pulse = (math.sin(t * 7.5) * 5.2 + 3.0) if in_flare else ((math.sin(t * 4.8) * 4.2 + 1.8) if aud_live else (math.sin(t * 2.0) * 1.8))
        elif self.watch_active:
            aud_live = bool(self.watch_audio and self._audio_loopback is not None and self._audio_loopback.has_recent_audio())
            ring_col = "#b197fc" if aud_live else "#9b87f5"  # Brighter twilight-violet pulse when YouTube audio is flowing!
            w_ring = 3 if aud_live else 2
            pulse = (math.sin(t * 5.2) * 3.8 + 1.5) if aud_live else (math.sin(t * 2.2) * 2.0)
        elif self.free_live_active:
            aud_live = bool(self._audio_loopback is not None and self._audio_loopback.has_recent_audio())
            ring_col = "#7be8ad" if (aud_live or self._free_phone_connected) else "#58c48a"
            w_ring = 3 if aud_live else 2
            pulse = (math.sin(t * 3.6) * 3.2 + 1.2) if aud_live else (math.sin(t * 1.9) * 1.8)
        else:
            ring_col = BORDER_CU if self.skin == "mandala" else BORDER_DIM
            w_ring = 2 if self.skin == "mandala" else 1
            pulse = math.sin(t * 1.6) * 1.2

        r1 = base_r + pulse
        self.canvas.coords(self._ring_outer, cx - r1, cy - r1, cx + r1, cy + r1)
        self.canvas.itemconfigure(self._ring_outer, outline=ring_col, width=w_ring)

        if disp in ("listening", "speaking") or self.watch_active or self.song_active or self.free_live_active:
            r2 = base_r + pulse * 0.55 + 4
            self.canvas.coords(self._ring_inner, cx - r2, cy - r2, cx + r2, cy + r2)
            self.canvas.itemconfigure(self._ring_inner, outline=ring_col, width=1)
        else:
            self.canvas.itemconfigure(self._ring_inner, outline="")

        if disp in ("thinking", "speaking") or self.skin == "mandala" or self.watch_active or self.song_active or self.free_live_active:
            orb_r = base_r + 7
            for i, sp in enumerate(self._sparks):
                ang = t * (2.8 if disp == "thinking" else (1.9 if disp == "speaking" else 1.2)) + i * (2.0 * math.pi / 3.0)
                sx = cx + math.cos(ang) * orb_r
                sy = cy + math.sin(ang) * orb_r
                sr_px = 3.4 if disp == "thinking" else (2.8 if disp == "speaking" else 2.0)
                sp_col = (
                    ACCENT_THINK if disp == "thinking"
                    else ("#5ce0a0" if (self.song_active and disp == "idle")
                          else ("#6fd89c" if (self.free_live_active and disp == "idle")
                                else ("#9b87f5" if (self.watch_active and disp == "idle") else BORDER_CU)))
                )
                self.canvas.coords(sp, sx - sr_px, sy - sr_px, sx + sr_px, sy + sr_px)
                self.canvas.itemconfigure(sp, state="normal", fill=sp_col)
        else:
            for sp in self._sparks:
                self.canvas.itemconfigure(sp, state="hidden")

        if self.call_active or self.busy or self.watch_active or self.song_active or self.free_live_active or self._remote_state != "idle":
            dot_col = (
                ACCENT_MUTE if (self.muted and self.call_active)
                else (ACCENT_THINK if (self.busy or disp == "thinking")
                      else (BORDER_CU if disp == "speaking"
                            else ("#5ce0a0" if (self.song_active and not self.call_active)
                                  else ("#6fd89c" if (self.free_live_active and not self.call_active)
                                        else ("#9b87f5" if (self.watch_active and not self.call_active) else ACCENT_LISTEN)))))
            )
            self.canvas.itemconfigure(self._badge_bg, state="normal", fill=dot_col)
        else:
            self.canvas.itemconfigure(self._badge_bg, state="hidden")

        # Refresh thread-safe overlay rectangles on Tk main thread so background screen captures mask our own UI cleanly!
        try:
            rects_now: list[tuple[int, int, int, int]] = []
            rx0, ry0 = self.root.winfo_x(), self.root.winfo_y()
            rw0, rh0 = self.root.winfo_width(), self.root.winfo_height()
            if rw0 > 10 and rh0 > 10:
                rects_now.append((rx0, ry0, rx0 + rw0, ry0 + rh0))
            if self.bubble.state() == "normal":
                bx0, by0 = self.bubble.winfo_x(), self.bubble.winfo_y()
                bw0, bh0 = self.bubble.winfo_width(), self.bubble.winfo_height()
                if bw0 > 10 and bh0 > 10:
                    rects_now.append((bx0, by0, bx0 + bw0, by0 + bh0))
            if self.live_col_visible and self.live_col.state() == "normal":
                cx0, cy0 = self.live_col.winfo_x(), self.live_col.winfo_y()
                cw0, ch0 = self.live_col.winfo_width(), self.live_col.winfo_height()
                if cw0 > 10 and ch0 > 10:
                    rects_now.append((cx0, cy0, cx0 + cw0, cy0 + ch0))
            self._free_overlay_rects = rects_now
        except Exception:
            pass

        self.root.after(33, self._anim_tick)

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser(description="Copper Floating Desktop Companion Avatar")
    ap.add_argument("--port", type=int, default=11440, help="Pantheon proxy port (loopback only)")
    ap.add_argument("--parent-pid", type=int, default=None, help="Optional parent PID")
    args = ap.parse_args()

    # Win32 Single-Instance Named Mutex per port so Windows .venv launcher stubs can NEVER run 2 avatars!
    _mutex_handle = None
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            _mutex_handle = k32.CreateMutexW(None, False, f"Local\\CopperFloatingAvatar_Port_{int(args.port)}")
            if k32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
                sys.exit(0)
        except Exception:
            pass

    app = CopperDesktopAvatar(port=args.port, parent_pid=args.parent_pid)

    def _handle_sig(_sig: int, _frame: Any) -> None:
        app._ui_queue.put(("quit_nosave", None))

    for s in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(s, _handle_sig)
        except Exception:
            pass

    app.run()


if __name__ == "__main__":
    main()
