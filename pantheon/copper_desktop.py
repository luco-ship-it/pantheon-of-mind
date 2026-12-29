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

import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PANTHEON_DIR = Path(__file__).resolve().parent
LLAMA_SERVER = PANTHEON_DIR / "bin" / "llama-server.exe"
VENV_PY = PANTHEON_DIR / ".venv" / "Scripts" / "python.exe"
BANK_DIR = PANTHEON_DIR / "banks" / "Copper"

GEMMA4_BLOB = Path(os.environ.get("PANTHEON_MODEL_GGUF", str(Path.home() / ".ollama" / "models" / "blobs" / "gemma-4-26B-A4B.gguf")))
STAGE4C_MMPROJ = PANTHEON_DIR / "copper_ears" / "copper_vision_audio_mmproj_stage4c.gguf"
FALLBACK_VISION_MMPROJ = Path(os.environ.get("PANTHEON_MMPROJ_GGUF", str(Path.home() / ".ollama" / "models" / "blobs" / "gemma-4-26B-mmproj.gguf")))
GEMMA4_MMPROJ = STAGE4C_MMPROJ if STAGE4C_MMPROJ.is_file() else FALLBACK_VISION_MMPROJ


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


def _wait_http(url: str, timeout_s: int = 90) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def main() -> None:
    import json as _json
    loras: list[str] = []
    core = BANK_DIR / "living_core.gguf"
    if core.is_file():
        loras.append(str(core))
    bank_json = BANK_DIR / "engram_bank.json"
    loaded_from_bank = False
    if bank_json.is_file():
        try:
            bdata = _json.loads(bank_json.read_text(encoding="utf-8"))
            for eg in bdata.get("engrams") or []:
                lp = Path(str(eg.get("lora_path") or ""))
                if lp.is_file():
                    loras.append(str(lp))
            loaded_from_bank = True
        except Exception:
            pass
    if not loaded_from_bank:
        for eng in sorted(list(BANK_DIR.glob("master_*.gguf")) + list(BANK_DIR.glob("engram_*.gguf"))):
            loras.append(str(eng))

    ext_ctx_32k = False
    prefs_file = BANK_DIR / "copper_prefs.json"
    if prefs_file.is_file():
        try:
            ext_ctx_32k = bool(_json.loads(prefs_file.read_text(encoding="utf-8")).get("extended_ctx_32k", False))
        except Exception:
            ext_ctx_32k = False
    ctx_tokens = 32768 if ext_ctx_32k else 16384

    llama_log = PANTHEON_DIR / "copper_llama_server.log"
    proxy_log = PANTHEON_DIR / "copper_pantheon_proxy.log"
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    llama_proc = None
    proxy_proc = None
    app_proc = None
    app_profile = Path(tempfile.gettempdir()) / "copper_desktop_app_profile"

    try:
        with open(llama_log, "w", encoding="utf-8") as lf, open(proxy_log, "w", encoding="utf-8") as pf:
            cmd = [
                str(LLAMA_SERVER),
                "-m", str(GEMMA4_BLOB),
                "--mmproj", str(GEMMA4_MMPROJ),
                "--host", "127.0.0.1",
                "--port", "11439",
                "-ngl", "99",
                "-c", str(ctx_tokens),
                "--parallel", "2",
                "--kv-unified",
                "--flash-attn", "on",
            ]
            if ext_ctx_32k:
                cmd += ["-ctk", "q8_0", "-ctv", "q8_0"]
            if loras:
                cmd += ["--lora", ",".join(loras), "--lora-init-without-apply"]

            # 1. Boot Pantheon UI proxy FIRST (~0.3s) so the black-screen mandala splash opens INSTANTLY!
            proxy_proc = subprocess.Popen(
                [
                    str(VENV_PY),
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
            if not _wait_http("http://127.0.0.1:11440/pantheon/status", timeout_s=15):
                raise RuntimeError(f"pantheon_server failed to start. See {proxy_log}")

            # 2. Kick off llama-server in the background while the mandala splash plays!
            llama_proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, creationflags=creation_flags)

            # 3. Launch standalone native Windows app window IMMEDIATELY (zero PowerShell!)
            browser = _find_app_browser()
            if browser:
                app_proc = subprocess.Popen([
                    browser,
                    "--app=http://127.0.0.1:11440/",
                    f"--user-data-dir={app_profile}",
                    "--start-maximized",
                ])
                # Exit cleanly if EITHER the user closes the Edge window OR clicks '✕ Exit' (/pantheon/shutdown)
                while app_proc.poll() is None and proxy_proc.poll() is None:
                    time.sleep(0.4)
            else:
                proxy_proc.wait()
    except KeyboardInterrupt:
        pass
    finally:
        print("[Copper Desktop] Shutting down and releasing RTX 5090...", flush=True)
        for p in (app_proc, proxy_proc, llama_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    p.kill()
        time.sleep(1.0)
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        print(f"[Copper Desktop] Final RTX 5090 VRAM: {smi.stdout.strip()}", flush=True)


if __name__ == "__main__":
    main()
