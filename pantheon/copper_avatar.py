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


def _get_active_monitor_bbox(fallback_x: int, fallback_y: int, root: tk.Tk | None = None) -> tuple[int, int, int, int]:
    """Return rcMonitor (l, t, r, b) of the current foreground window (falling back to avatar's monitor)."""
    if sys.platform == "win32":
        try:
            u32 = ctypes.windll.user32
            fg = u32.GetForegroundWindow()
            if fg:
                hmon = u32.MonitorFromWindow(fg, 2)
                if hmon:
                    mi = _MONITORINFO()
                    mi.cbSize = ctypes.sizeof(_MONITORINFO)
                    if u32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                        return (mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right, mi.rcMonitor.bottom)
        except Exception:
            pass
    rm, _ = _get_monitor_rects_at(fallback_x, fallback_y, root)
    return rm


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
        return True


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
        self.saved_x = prefs.get("avatar_x")
        self.saved_y = prefs.get("avatar_y")

        # Runtime state (strict separation between LLM `_turn_lock` and TTS `_tts_lock`!)
        self.state = "idle"  # idle | listening | thinking | speaking
        self._remote_state = "idle"  # mirrored live brain activity from main Copper Desktop window!
        self._remote_seq = -1
        self._last_display_state = "idle"
        self.call_active = False
        self.one_shot_listen = False
        self.watch_active = False  # 📺 Watch-Together Video Mode (auto-reacts ONLY when she wants!)
        self.watch_interval_s = 12
        self._watching_turn = False
        self._prev_watch_gray: np.ndarray | None = None
        self._watch_memory: list[str] = []
        self._watch_wake = threading.Event()
        self.muted = False
        self.busy = False
        self._capturing_screen = False
        self.speaking = False
        self._speech_ended_ts = 0.0
        self.mic_level = 0.0
        self.last_reply = ""
        self.last_reply_meta = ""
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

        self.root.after(220, lambda: self.show_bubble(
            "Hey G! I'm right here — click me for Voice Call, 📺 Watch Video Together, 👁️ Screen Look, or Quick Ask.",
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
        # Constant width >= 280px eliminates horizontal sprite jump when 9-button hover pill bar opens/closes!
        self.canvas_w = max(self.sprite_size + 44, 280)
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
            ("call", "📞", "Start / End Hands-Free Voice Call (Stage 4c Native Ears)", self.toggle_call),
            ("mute", "🔇", "Mute / Unmute Mic & Silence Speech", self.toggle_mute),
            ("watch", "📺", "Watch Video Together (Auto-React ONLY when something catches her eye!)", self.toggle_watch_video),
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
        self.menu.add_command(label="📞 Start / End Voice Call", command=self.toggle_call)
        self.menu.add_command(label="🎙️ Push-to-Talk (1 Turn)", command=self.trigger_one_shot_voice)
        self.menu.add_command(label="📺 Watch Video Together (Auto-React ON/OFF)", command=self.toggle_watch_video)
        pace_menu = tk.Menu(self.menu, tearoff=0, bg=BG_CARD, fg=TEXT_MAIN, activebackground=BORDER_CU, activeforeground="#140d09")
        for lbl, sec in (("Lively (every 8s)", 8), ("Balanced · Medium (every 12s)", 12), ("Chill (every 18s)", 18)):
            pace_menu.add_command(label=lbl, command=lambda s=sec: self.set_watch_interval(s))
        self.menu.add_cascade(label="⏱️ Watch-Together Pace", menu=pace_menu)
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
        replay_btn = tk.Button(
            head, text="🔊", command=self._replay_last_reply,
            bg=BG_CARD, fg=TEXT_MUTED, activebackground=BG_BTN_HOV, activeforeground=BORDER_CU,
            relief="flat", bd=0, font=("Segoe UI Emoji", 8), cursor="hand2",
        )
        replay_btn.pack(side="right", padx=(2, 0))
        close_btn = tk.Button(
            head, text="✕", command=self.hide_bubble,
            bg=BG_CARD, fg=TEXT_MUTED, activebackground=BG_BTN_HOV, activeforeground=BORDER_CU,
            relief="flat", bd=0, font=("Segoe UI", 8, "bold"), cursor="hand2",
        )
        close_btn.pack(side="right")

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
            self._set_toolbar_visible(True)
            self.show_bubble("Voice Call live — just speak naturally! Tap 🔇 to mute or 🔴 to hang up.", meta="Copper · 📞 Live Call", auto_hide_ms=5000)
        else:
            self._stop_tts()
            self.state = "idle"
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
            self.show_bubble("Muted.", meta="Copper · 🔇 Muted", auto_hide_ms=2500)
        else:
            if self.call_active:
                self.state = "listening"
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

    def toggle_watch_video(self) -> None:
        self.watch_active = not self.watch_active
        self._prev_watch_gray = None
        if self.watch_active:
            self._watch_wake.set()
            self._trigger_hop(10.0)
            self.show_bubble(
                f"Watch-Together ON (checking every {self.watch_interval_s}s, Medium chill mode). I'll watch quietly and only chime in when something catches my eye!",
                meta="Copper · 📺 Watch-Together",
                auto_hide_ms=5500,
            )
        else:
            self._watch_wake.set()
            self.show_bubble("Watch-Together OFF — back to resting in the corner.", meta="Copper · Idle", auto_hide_ms=3000)
        self._refresh_button_styles()

    def set_watch_interval(self, sec: int) -> None:
        if sec not in (8, 12, 18):
            return
        self.watch_interval_s = sec
        self.show_bubble(f"Watch-Together pace set to every {sec}s.", meta="Copper · 📺 Pace", auto_hide_ms=2600)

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
        self.canvas_w = max(size + 44, 280)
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
        self.watch_active = False
        self._watch_wake.set()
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
        for w in (getattr(self, "_tip_win", None), getattr(self, "bubble", None), getattr(self, "root", None)):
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
                    _show_noactivate(self.root)
                    if was_bubble and err:
                        _show_noactivate(self.bubble)
            if err or not data_url:
                self.show_bubble(f"Screen grab failed: {err or 'unknown error'}", meta="Copper · 👁️ Screen", auto_hide_ms=5000)
                return
            prompt = note or (
                "Look at what's currently on G's screen (for example an X thread, post, article, code, or game). "
                "Respond naturally in 2-4 crisp conversational sentences as Copper chatting beside him."
            )
            # Only log to daily_fuel.jsonl when G typed a genuine note (never pollute QLoRA fuel with boilerplate prompt!)
            fsrc = "avatar_chat" if note else "none"
            threading.Thread(target=self._run_chat_turn, args=(prompt, data_url, "👁️ Screen Look", False, fsrc), daemon=True).start()

        self.root.after(190, _capture_after_hide)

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
        self._ui_queue.put(("bubble", (f"Thinking about: {user_text[:90]}…" if not image_data_url else "Looking at your screen…", f"Copper · {source_tag}", 30000)))
        reply = ""
        want_speak = False
        try:
            with self._history_lock:
                msgs = list(self.chat_history[-10:])
            if image_data_url:
                user_msg: dict[str, Any] = {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                }
            else:
                user_msg = {"role": "user", "content": user_text}
            msgs.append(user_msg)

            # Defense-in-depth: avatar disables Tier 2/3 tool execution (immune to visual prompt injection on X feeds!)
            web_m = "auto"
            if image_data_url and not user_text.lstrip().lower().startswith(("/web", "/news")):
                web_m = "off"

            payload = {
                "model": "copper",
                "messages": msgs,
                "temperature": 0.76,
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
            data = self._http_json("/v1/chat/completions", payload, timeout=90.0)
            ch0 = (data.get("choices") or [{}])[0]
            reply = str((ch0.get("message") or {}).get("content") or "").strip()
            reply = reply.replace("<end_of_turn>", "").replace("<turn|>", "").strip()
            if not reply:
                reply = "(Copper stayed quiet — is her brain awake?)"
            else:
                with self._history_lock:
                    self.chat_history.append({"role": "user", "content": f"[Screen] {user_text}" if image_data_url else user_text})
                    self.chat_history.append({"role": "assistant", "content": reply})
                    if len(self.chat_history) > 16:
                        self.chat_history = self.chat_history[-16:]

            self.last_reply = reply
            self.last_reply_meta = f"Copper · {source_tag}"
            self._ui_queue.put(("bubble", (reply, self.last_reply_meta, 16000)))

            # Never speak back if user hung up a Voice Call or muted while LLM was thinking!
            call_aborted = from_call and (not self.call_active)
            want_speak = bool(self.tts_enabled and not self.muted and not call_aborted and not self._closing.is_set())
            if want_speak:
                # Set speaking=True BEFORE releasing busy/_turn_lock so _mic_loop sees zero echo gap!
                with self._tts_lock:
                    self.speaking = True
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
                self._ui_queue.put(("bubble", (f"Mic error: {exc}", "Copper · Audio", 5000)))
                self.call_active = False
                self.one_shot_listen = False
                self._ui_queue.put(("state", "idle"))
                self._ui_queue.put(("refresh_btns", None))
                time.sleep(0.5)
                continue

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
                act = st.get("activity") or {}
                r_state = str(act.get("state") or "idle")
                r_seq = int(act.get("seq") or 0)
                r_prev = str(act.get("preview") or "").strip()
                r_meta = str(act.get("meta") or "Copper")
                if r_state in ("idle", "listening", "thinking", "speaking"):
                    self._remote_state = r_state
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
        """Relaxed Watch-Together Video Mode: silently samples active monitor at `watch_interval_s`
        (ZERO avatar flicker, 0% GPU on paused/static screens via pixel-diff!), runs on Slot 1 with
        gentle Medium reflection (reasoning_budget=256), and only chimes in when Copper chooses NOT to `[PASS]`!"""
        watch_err_streak = 0
        while not self._closing.is_set():
            self._watch_wake.clear()
            if not self.watch_active:
                watch_err_streak = 0
                self._watch_wake.wait(timeout=1.0)
                continue
            self._watch_wake.wait(timeout=float(self.watch_interval_s))
            if self._closing.is_set() or not self.watch_active:
                continue
            if self.busy or self.speaking or self._capturing_screen or self.muted or self._remote_state in ("thinking", "listening"):
                continue

            # Silent active-monitor grab (thread-safe Win32 ctypes — ZERO Tk calls on worker thread & ZERO avatar flicker!)
            try:
                rx, ry = self._last_root_xy
                bbox = _get_active_monitor_bbox(rx + self.canvas_w // 2, ry + self.canvas_h // 2, None)
                shot = ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGB")
            except Exception:
                continue

            # 0% GPU pixel-diff motion/scene-change gate (skips paused videos & static pages cleanly)
            gray = np.asarray(shot.resize((64, 36), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
            if float(gray.mean()) < 2.0:
                continue  # Black/DRM frame
            if self._prev_watch_gray is not None:
                diff = float(np.mean(np.abs(gray - self._prev_watch_gray)))
                if diff < 5.2:
                    continue
            self._prev_watch_gray = gray

            if not self._turn_lock.acquire(blocking=False):
                continue
            self.busy = True
            self._watching_turn = True
            reply = ""
            want_speak = False
            try:
                max_dim = 1024
                if max(shot.size) > max_dim:
                    sc = max_dim / max(shot.size)
                    shot = shot.resize((int(shot.width * sc), int(shot.height * sc)), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                shot.save(buf, format="JPEG", quality=80, optimize=True)
                data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

                recent_notes = ""
                if self._watch_memory:
                    recent_notes = "\nRecent reactions you already shared (do NOT repeat these): " + " | ".join(self._watch_memory[-4:])

                prompt = (
                    "You are Copper sitting casually beside G watching a video, stream, or X feed together. "
                    "Ignore your own tiny floating avatar in the corner of the screen. "
                    "ONLY react if something genuinely catches your eye, amuses you, surprises you, or shifts scene meaningfully — "
                    "keep it to 1-2 short, natural couch-buddy sentences. "
                    "If nothing noteworthy happened or you feel like just watching quietly right now, reply with EXACTLY: [PASS]"
                    + recent_notes
                )
                payload = {
                    "model": "copper",
                    "id_slot": 1,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }],
                    "temperature": 0.72,
                    "max_tokens": 420,
                    "reasoning_budget": 256,  # Gentle Medium reflection so she gets the joke/plot without stressing!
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
                    # Chose to watch quietly — tiny curious perk, zero spam!
                    self._ui_queue.put(("perk", None))
                else:
                    reply = raw_reply
                    self._watch_memory.append(reply[:140])
                    if len(self._watch_memory) > 6:
                        self._watch_memory = self._watch_memory[-6:]
                    # Maintain strict user -> assistant alternation in chat_history (never append unpaired assistant!)
                    with self._history_lock:
                        self.chat_history.append({"role": "user", "content": "[Watching screen together — shared moment]"})
                        self.chat_history.append({"role": "assistant", "content": reply})
                        if len(self.chat_history) > 16:
                            self.chat_history = self.chat_history[-16:]
                    self.last_reply = reply
                    self.last_reply_meta = "Copper · 📺 Watching"
                    self._ui_queue.put(("bubble", (reply, self.last_reply_meta, 13000)))
                    want_speak = bool(self.tts_enabled and not self.muted and self.watch_active and not self._closing.is_set())
                    if want_speak:
                        with self._tts_lock:
                            self.speaking = True
            except urllib.error.HTTPError as he:
                watch_err_streak += 1
                if he.code in (502, 503) or watch_err_streak >= 2:
                    self.watch_active = False
                    self._ui_queue.put(("refresh_btns", None))
                    self._ui_queue.put(("bubble", (
                        "Watch-Together paused — Copper's brain is resting or sleeping. Wake her in Observatory to resume!",
                        "Copper · 📺 Paused",
                        6500,
                    )))
            except Exception:
                watch_err_streak += 1
                if watch_err_streak >= 2:
                    self.watch_active = False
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
        elif self.watch_active:
            ring_col = "#9b87f5"  # Calm twilight-violet watching shimmer!
            w_ring = 2
            pulse = math.sin(t * 2.2) * 2.0
        else:
            ring_col = BORDER_CU if self.skin == "mandala" else BORDER_DIM
            w_ring = 2 if self.skin == "mandala" else 1
            pulse = math.sin(t * 1.6) * 1.2

        r1 = base_r + pulse
        self.canvas.coords(self._ring_outer, cx - r1, cy - r1, cx + r1, cy + r1)
        self.canvas.itemconfigure(self._ring_outer, outline=ring_col, width=w_ring)

        if disp in ("listening", "speaking") or self.watch_active:
            r2 = base_r + pulse * 0.55 + 4
            self.canvas.coords(self._ring_inner, cx - r2, cy - r2, cx + r2, cy + r2)
            self.canvas.itemconfigure(self._ring_inner, outline=ring_col, width=1)
        else:
            self.canvas.itemconfigure(self._ring_inner, outline="")

        if disp in ("thinking", "speaking") or self.skin == "mandala" or self.watch_active:
            orb_r = base_r + 7
            for i, sp in enumerate(self._sparks):
                ang = t * (2.8 if disp == "thinking" else (1.9 if disp == "speaking" else 1.2)) + i * (2.0 * math.pi / 3.0)
                sx = cx + math.cos(ang) * orb_r
                sy = cy + math.sin(ang) * orb_r
                sr_px = 3.4 if disp == "thinking" else (2.8 if disp == "speaking" else 2.0)
                sp_col = ACCENT_THINK if disp == "thinking" else ("#9b87f5" if (self.watch_active and disp == "idle") else BORDER_CU)
                self.canvas.coords(sp, sx - sr_px, sy - sr_px, sx + sr_px, sy + sr_px)
                self.canvas.itemconfigure(sp, state="normal", fill=sp_col)
        else:
            for sp in self._sparks:
                self.canvas.itemconfigure(sp, state="hidden")

        if self.call_active or self.busy or self.watch_active or self._remote_state != "idle":
            dot_col = (
                ACCENT_MUTE if (self.muted and self.call_active)
                else (ACCENT_THINK if (self.busy or disp == "thinking")
                      else (BORDER_CU if disp == "speaking"
                            else ("#9b87f5" if (self.watch_active and not self.call_active) else ACCENT_LISTEN)))
            )
            self.canvas.itemconfigure(self._badge_bg, state="normal", fill=dot_col)
        else:
            self.canvas.itemconfigure(self._badge_bg, state="hidden")

        self.root.after(33, self._anim_tick)

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser(description="Copper Floating Desktop Companion Avatar")
    ap.add_argument("--port", type=int, default=11440, help="Pantheon proxy port (loopback only)")
    ap.add_argument("--parent-pid", type=int, default=None, help="Optional parent PID")
    args = ap.parse_args()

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
