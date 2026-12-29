#!/usr/bin/env python3
"""
Pantheon Desktop — Cross-Platform Standalone App Launcher (`copper_desktop.py`)
Reads `config.json` (falling back to `config.example.json`) and launches:
  1. `llama-server` (configured GGUF + optional Tri-Modal Vision+Audio mmproj + active `.gguf` LoRAs)
  2. `pantheon_server.py` (OpenAI-compatible proxy + Desktop UI + Observatory)
  3. Dedicated standalone Chromium/Edge `--app=` window (auto-cleans GPU back to `0 MiB` on exit).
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

_CFG = pantheon_config.load_config()
_PRESET = pantheon_config.get_active_preset(_CFG)
_SRV = pantheon_config.resolve_server_config(_CFG)
RESIDENT = str(_CFG.get("resident_name") or "MyCompanion")
LLAMA_SERVER = pantheon_config.resolve_llama_server()
BANK_DIR = PANTHEON_DIR / "banks" / RESIDENT
GEMMA4_BLOB = pantheon_config.resolve_model_gguf(_CFG)
GEMMA4_MMPROJ = pantheon_config.resolve_mmproj_gguf(_CFG)


def _port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _find_app_browser() -> str | None:
    local_app = os.environ.get("LOCALAPPDATA") or ""
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    if local_app:
        candidates += [
            str(Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe"),
            str(Path(local_app) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
        ]
    for c in candidates:
        if Path(c).is_file():
            return c
    for b in ("msedge", "microsoft-edge", "google-chrome", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(b)
        if found:
            return found
    return None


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


def main() -> None:
    srv_host = str(_SRV["host"])
    srv_port = int(_SRV["port"])
    llama_host = str(_SRV["llama_host"])
    llama_port = int(_SRV["llama_port"])
    llama_url = f"http://{llama_host}:{llama_port}"
    ui_url = f"http://127.0.0.1:{srv_port}/"
    parallel_slots = pantheon_config.resolve_parallel_slots(_CFG)

    if _port_in_use(srv_port):
        print(f"[Pantheon Desktop] Port {srv_port} is already active — opening UI window...", flush=True)
        browser = _find_app_browser()
        if browser:
            subprocess.Popen([browser, f"--app={ui_url}"])
        return
    if _port_in_use(llama_port, host=llama_host):
        raise RuntimeError(f"Port {llama_host}:{llama_port} is already in use by another llama-server process!")

    bank = semantic_router.PantheonBank(RESIDENT)
    loras = bank.get_active_lora_paths(persist_ids=True)

    ext_ctx_32k = False
    prefs_file = BANK_DIR / "copper_prefs.json"
    if prefs_file.is_file():
        try:
            ext_ctx_32k = bool(_json.loads(prefs_file.read_text(encoding="utf-8")).get("extended_ctx_32k", False))
        except Exception:
            ext_ctx_32k = False
    base_ctx = int(_PRESET.get("ctx_size") or 16384)
    ctx_tokens = max(32768, base_ctx * 2) if ext_ctx_32k else base_ctx

    py_exe = pantheon_config.resolve_venv_python()
    llama_log = PANTHEON_DIR / "copper_llama_server.log"
    proxy_log = PANTHEON_DIR / "copper_pantheon_proxy.log"
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    llama_proc = None
    proxy_proc = None
    app_proc = None
    app_profile = Path(tempfile.gettempdir()) / "pantheon_desktop_app_profile"

    try:
        with open(llama_log, "w", encoding="utf-8") as lf, open(proxy_log, "w", encoding="utf-8") as pf:
            cmd = [
                str(LLAMA_SERVER),
                "-m", str(GEMMA4_BLOB),
                "--host", llama_host,
                "--port", str(llama_port),
                "-ngl", "99",
                "-c", str(ctx_tokens),
                "--parallel", str(parallel_slots),
                "--kv-unified",
                "--flash-attn", "on",
            ]
            if GEMMA4_MMPROJ is not None and GEMMA4_MMPROJ.is_file():
                cmd += ["--mmproj", str(GEMMA4_MMPROJ)]
            if ext_ctx_32k:
                cmd += ["-ctk", "q8_0", "-ctv", "q8_0"]
            if loras:
                cmd += ["--lora", ",".join(loras), "--lora-init-without-apply"]

            proxy_proc = subprocess.Popen(
                [
                    py_exe,
                    str(PANTHEON_DIR / "pantheon_server.py"),
                    "--resident", RESIDENT,
                    "--model-label", RESIDENT.lower(),
                    "--host", srv_host,
                    "--port", str(srv_port),
                    "--llama-url", llama_url,
                    "--num-ctx", str(ctx_tokens),
                ],
                stdout=pf,
                stderr=subprocess.STDOUT,
                creationflags=creation_flags,
            )
            if not _wait_http(f"http://127.0.0.1:{srv_port}/pantheon/status", proc=proxy_proc, timeout_s=15):
                raise RuntimeError(f"pantheon_server failed to start (rc={proxy_proc.poll()}). See {proxy_log}")

            llama_proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, creationflags=creation_flags)

            browser = _find_app_browser()
            if browser:
                launch_t0 = time.monotonic()
                app_proc = subprocess.Popen([
                    browser,
                    f"--app={ui_url}",
                    f"--user-data-dir={app_profile}",
                    "--start-maximized",
                ])
                while app_proc.poll() is None and proxy_proc.poll() is None:
                    time.sleep(0.4)
                if proxy_proc.poll() is None and (time.monotonic() - launch_t0) < 3.0:
                    proxy_proc.wait()
            else:
                proxy_proc.wait()
    except KeyboardInterrupt:
        pass
    finally:
        print("[Pantheon Desktop] Shutting down and releasing GPU...", flush=True)
        try:
            _stop_req = urllib.request.Request(
                f"http://127.0.0.1:{srv_port}/pantheon/avatar/toggle",
                data=b'{"enabled": false}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(_stop_req, timeout=1.5).close()
        except Exception:
            pass
        for p in (app_proc, proxy_proc, llama_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    p.kill()
        if os.name == "nt":
            try:
                subprocess.run(
                    ["powershell.exe", "-NoProfile", "-Command", "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"],
                    capture_output=True, text=True, timeout=6, check=False, creationflags=creation_flags,
                )
            except Exception:
                pass
        else:
            try:
                subprocess.run(["pkill", "-f", "llama-server"], capture_output=True, text=True, timeout=6, check=False)
            except Exception:
                pass
        time.sleep(1.0)


if __name__ == "__main__":
    main()
