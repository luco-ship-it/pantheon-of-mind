#!/usr/bin/env python3
"""
Copper Desktop — Native Windows Standalone App Launcher (`copper_desktop.py`)
Zero WSL · Zero browser tabs · Auto-cleans RTX 5090 back to `0 MiB` on window close!

How it works:
  1. Boots `llama-server.exe` (Gemma 4 26B-A4B + Tri-Modal Vision+Audio Stage 4c mmproj + all active Copper `.gguf` LoRAs + `--parallel 2`)
     silently in the background (no console clutter).
  2. Boots `pantheon_server.py --resident Copper --model-label copper` on `:11440`.
  3. Opens Copper Desktop UI (`http://127.0.0.1:11440/`) in a dedicated standalone Windows app window
     (Edge `--app=` with isolated profile, so closing the window exits cleanly and releases VRAM to `0 MiB`!).
"""

from __future__ import annotations

import json as _json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PANTHEON_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PANTHEON_DIR))
import pantheon_config  # noqa: E402
import semantic_router  # noqa: E402

LLAMA_SERVER = Path(pantheon_config.resolve_llama_server())
VENV_PY = Path(pantheon_config.resolve_venv_python())
BANK_DIR = PANTHEON_DIR / "banks" / "Copper"
GEMMA4_BLOB = pantheon_config.resolve_model_gguf()
STAGE4C_MMPROJ = PANTHEON_DIR / "copper_ears" / "copper_vision_audio_mmproj_stage4c.gguf"
GEMMA4_MMPROJ = pantheon_config.resolve_mmproj_gguf()


def _port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _find_app_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if Path(c).is_file():
            return c
    return shutil.which("msedge") or shutil.which("chrome")


def _wait_http(url: str, proc: subprocess.Popen | None = None, timeout_s: int = 90) -> bool:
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
        time.sleep(0.5)
    return False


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


def _clear_saved_maximized_placement(app_profile: Path) -> None:
    """Clear stale `maximized: true` in Edge's isolated `app_window_placement` so `--start-fullscreen` isn't overridden."""
    prefs_p = app_profile / "Default" / "Preferences"
    if not prefs_p.is_file():
        return
    try:
        data = _json.loads(prefs_p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return
        bw = data.get("browser")
        if isinstance(bw, dict) and "app_window_placement" in bw:
            bw.pop("app_window_placement", None)
            semantic_router._atomic_write_text(prefs_p, _json.dumps(data, ensure_ascii=False))
    except Exception:
        pass


def _ensure_copper_borderless_fullscreen(timeout_s: float = 6.0) -> None:
    """Wait for Copper's standalone Chromium window and ensure it occupies full monitor bounds (borderless fullscreen)."""
    if os.name != "nt":
        return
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

        def _find_hwnd() -> int:
            found = 0

            def _cb(hwnd, _lp):
                nonlocal found
                if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
                    cls = _ct.create_unicode_buffer(128)
                    user32.GetClassNameW(hwnd, cls, 128)
                    if "Chrome_WidgetWin" not in cls.value:
                        return True
                    ln = user32.GetWindowTextLengthW(hwnd)
                    if ln > 0:
                        buf = _ct.create_unicode_buffer(ln + 1)
                        user32.GetWindowTextW(hwnd, buf, ln + 1)
                        if _is_copper_app_title(buf.value):
                            found = hwnd
                            return False
                return True

            user32.EnumWindows(EnumWindowsProc(_cb), 0)
            return found

        def _is_borderless_fs(hwnd: int) -> bool:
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

        deadline = time.monotonic() + timeout_s
        hwnd = 0
        while time.monotonic() < deadline:
            hwnd = _find_hwnd()
            if hwnd:
                break
            time.sleep(0.08)
        if not hwnd:
            return
        # Poll up to 0.72s for Edge's native `--start-fullscreen` transition (even under 18 GB GGUF I/O) before pressing F11
        for _ in range(18):
            if _is_borderless_fs(hwnd):
                return
            time.sleep(0.04)
        # Send at most ONE VK_F11 so slow Chromium Mojo IPC never double-toggles fullscreen ON then OFF
        if user32.GetForegroundWindow() == hwnd:
            user32.keybd_event(0x7A, 0x57, 0, 0)
            user32.keybd_event(0x7A, 0x57, 2, 0)
        else:
            user32.PostMessageW(hwnd, 0x0100, 0x7A, 0x00570001)  # WM_KEYDOWN VK_F11
            user32.PostMessageW(hwnd, 0x0101, 0x7A, 0xC0570001)  # WM_KEYUP VK_F11
        for _ in range(15):
            time.sleep(0.035)
            if _is_borderless_fs(hwnd):
                return
    except Exception:
        pass


def main() -> None:
    app_profile = Path(tempfile.gettempdir()) / "copper_desktop_app_profile"
    if _port_in_use(11440):
        stale = True
        try:
            with urllib.request.urlopen("http://127.0.0.1:11440/pantheon/status", timeout=1.5) as r:
                st = _json.loads(r.read().decode("utf-8", errors="replace"))
                stale = bool(st.get("stale_code", False))
        except Exception:
            stale = False
        if stale:
            print("[Copper Desktop] Stale pantheon_server detected on :11440 — shutting down stale proxy for clean reload...", flush=True)
            try:
                _sd = urllib.request.Request("http://127.0.0.1:11440/pantheon/shutdown", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
                urllib.request.urlopen(_sd, timeout=2.0).close()
            except Exception:
                pass
            t_rel = time.monotonic()
            lock_p = app_profile / "lockfile"
            while (time.monotonic() - t_rel) < 12.0 and (_port_in_use(11440) or _port_in_use(11439) or lock_p.exists()):
                time.sleep(0.3)
            time.sleep(0.6)
        if _port_in_use(11440):
            print("[Copper Desktop] Port 11440 is already active — restoring existing Copper Desktop window if open...", flush=True)
            restored_existing = False
            try:
                _rq = urllib.request.Request(
                    "http://127.0.0.1:11440/pantheon/restore",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(_rq, timeout=2.0) as _rr:
                    restored_existing = bool(_json.loads(_rr.read().decode("utf-8", errors="replace")).get("ok"))
            except Exception:
                restored_existing = False
            if restored_existing:
                return
            browser = _find_app_browser()
            if browser:
                _clear_saved_maximized_placement(app_profile)
                subprocess.Popen([
                    browser,
                    "--app=http://127.0.0.1:11440/",
                    f"--user-data-dir={app_profile}",
                    "--start-fullscreen",
                ])
                _ensure_copper_borderless_fullscreen(timeout_s=4.0)
            return
    if _port_in_use(11439):
        raise RuntimeError("Port 127.0.0.1:11439 is already in use by another llama-server process!")

    # Synchronize adapter_id order with PantheonBank so llama-server & semantic_router never drift
    bank = semantic_router.PantheonBank("Copper")
    loras = bank.get_active_lora_paths(persist_ids=True)

    ext_ctx_32k = False
    prefs_file = BANK_DIR / "copper_prefs.json"
    if prefs_file.is_file():
        try:
            ext_ctx_32k = bool(_json.loads(prefs_file.read_text(encoding="utf-8")).get("extended_ctx_32k", False))
        except Exception:
            ext_ctx_32k = False
    ctx_tokens = 32768 if ext_ctx_32k else 16384

    py_exe = str(VENV_PY) if VENV_PY.is_file() else sys.executable
    llama_log = PANTHEON_DIR / "copper_llama_server.log"
    proxy_log = PANTHEON_DIR / "copper_pantheon_proxy.log"
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    llama_proc = None
    proxy_proc = None
    app_proc = None

    try:
        with open(llama_log, "w", encoding="utf-8") as lf, open(proxy_log, "w", encoding="utf-8") as pf:
            cmd = [
                str(LLAMA_SERVER),
                "-m", str(GEMMA4_BLOB),
            ]
            if GEMMA4_MMPROJ is not None and GEMMA4_MMPROJ.is_file():
                cmd += ["--mmproj", str(GEMMA4_MMPROJ)]
            cmd += [
                "--host", "127.0.0.1",
                "--port", "11439",
                "-ngl", "99",
                "-c", str(ctx_tokens),
                "--parallel", str(pantheon_config.resolve_parallel_slots()),
                "--kv-unified",
                "--flash-attn", "on",
                "--reasoning-format", "deepseek",
                "--image-max-tokens", "560",
            ]
            if ext_ctx_32k:
                cmd += ["-ctk", "q8_0", "-ctv", "q8_0"]
            if loras:
                cmd += ["--lora", ",".join(loras), "--lora-init-without-apply"]

            # 1. Boot Pantheon UI proxy FIRST (~0.3s) so the black-screen mandala splash opens INSTANTLY!
            proxy_proc = subprocess.Popen(
                [
                    py_exe,
                    str(PANTHEON_DIR / "pantheon_server.py"),
                    "--resident", "Copper",
                    "--model-label", "copper",
                    "--llama-url", "http://127.0.0.1:11439",
                    "--port", "11440",
                    "--num-ctx", str(ctx_tokens),
                ],
                stdout=pf,
                stderr=subprocess.STDOUT,
                creationflags=creation_flags,
            )
            if not _wait_http("http://127.0.0.1:11440/pantheon/status", proc=proxy_proc, timeout_s=15):
                raise RuntimeError(f"pantheon_server failed to start (rc={proxy_proc.poll()}). See {proxy_log}")

            # 2. Kick off llama-server in the background while the mandala splash plays!
            llama_proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, creationflags=creation_flags)

            # 3. Launch standalone native Windows app window IMMEDIATELY in borderless fullscreen (zero PowerShell!)
            browser = _find_app_browser()
            if browser:
                import threading as _th
                _clear_saved_maximized_placement(app_profile)
                launch_t0 = time.monotonic()
                app_proc = subprocess.Popen([
                    browser,
                    "--app=http://127.0.0.1:11440/",
                    f"--user-data-dir={app_profile}",
                    "--start-fullscreen",
                ])
                _th.Thread(target=_ensure_copper_borderless_fullscreen, kwargs={"timeout_s": 6.0}, daemon=True).start()
                # Exit cleanly if EITHER the user closes the Edge window OR clicks '✕ Exit' (/pantheon/shutdown).
                # Guard against Edge single-instance handoff exiting in <3s while the real window stays open!
                while app_proc.poll() is None and proxy_proc.poll() is None:
                    time.sleep(0.4)
                if proxy_proc.poll() is None and (time.monotonic() - launch_t0) < 3.0:
                    # Edge handed off to an existing profile process; wait for proxy shutdown instead of prematurely dying!
                    proxy_proc.wait()
            else:
                proxy_proc.wait()
    except KeyboardInterrupt:
        pass
    finally:
        print("[Copper Desktop] Shutting down and releasing RTX 5090...", flush=True)
        try:
            _stop_req = urllib.request.Request(
                "http://127.0.0.1:11440/pantheon/avatar/toggle",
                data=b'{"enabled": false}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(_stop_req, timeout=1.5).close()
        except Exception:
            pass
        for p in (app_proc, proxy_proc, llama_proc):
            if p is not None and p.poll() is None:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                        capture_output=True, text=True, timeout=6, check=False, creationflags=creation_flags,
                    )
                else:
                    p.terminate()
                    try:
                        p.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        p.kill()
        # Also stop any llama-server re-woken later via Observatory 'Wake Brain' so RTX 5090 ALWAYS returns to 0 MiB!
        # Guard against killing a brand-new instance's llama-server if a stale reload already re-bound :11440.
        if os.name == "nt" and not _port_in_use(11440):
            try:
                subprocess.run(
                    ["powershell.exe", "-NoProfile", "-Command", "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"],
                    capture_output=True, text=True, timeout=6, check=False, creationflags=creation_flags,
                )
            except Exception:
                pass
        time.sleep(1.0)
        try:
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
                capture_output=True, text=True, check=False, creationflags=creation_flags,
            )
            print(f"[Copper Desktop] Final RTX 5090 VRAM: {smi.stdout.strip()}", flush=True)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
