#!/usr/bin/env python3
"""
Pantheon of Mind — Shared `config.json` & Cross-Platform Path Resolver (`pantheon_config.py`).
Loads `<repo_root>/config.json` (falling back to `config.example.json` and safe defaults)
so `python pantheon/pantheon_server.py`, `copper_desktop.py`, and `morning_wakeup.py` work
out-of-the-box across Windows, Linux, and macOS with zero hardcoded user paths.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import urllib.parse
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

PANTHEON_DIR = Path(__file__).resolve().parent
REPO_ROOT = PANTHEON_DIR.parent


def load_config() -> dict[str, Any]:
    for cand in (REPO_ROOT / "config.json", PANTHEON_DIR / "config.json", REPO_ROOT / "config.example.json"):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


def get_active_preset(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    c = cfg if cfg is not None else load_config()
    presets = c.get("presets") if isinstance(c.get("presets"), dict) else {}
    pname = str(c.get("hardware_preset") or "24gb_gemma4_26b")
    p = presets.get(pname)
    if isinstance(p, dict):
        return p
    if presets:
        first = next(iter(presets.values()))
        if isinstance(first, dict):
            return first
    return {}


def get_inner_gears(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    c = cfg if cfg is not None else load_config()
    gears = c.get("inner_gears")
    return dict(gears) if isinstance(gears, dict) else {}


def resolve_timezone(cfg: dict[str, Any] | None = None) -> ZoneInfo:
    c = cfg if cfg is not None else load_config()
    tz_name = str(os.environ.get("PANTHEON_TIMEZONE") or c.get("timezone") or "Europe/Warsaw").strip()
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return ZoneInfo("Europe/Warsaw")


def resolve_server_config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    c = cfg if cfg is not None else load_config()
    srv = c.get("server") if isinstance(c.get("server"), dict) else {}
    host = str(srv.get("host") or "0.0.0.0").strip()
    try:
        port = int(srv.get("port") or 11440)
    except Exception:
        port = 11440
    llama_url = str(srv.get("llama_server_url") or "http://127.0.0.1:11439").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(llama_url)
    llama_host = parsed.hostname or "127.0.0.1"
    llama_port = int(parsed.port or 11439)
    return {
        "host": host,
        "port": port,
        "llama_url": llama_url,
        "llama_host": llama_host,
        "llama_port": llama_port,
    }


def resolve_parallel_slots(cfg: dict[str, Any] | None = None) -> int:
    preset = get_active_preset(cfg)
    try:
        return max(1, int(preset.get("parallel_slots") or 2))
    except Exception:
        return 2


def resolve_venv_python() -> str:
    """Resolve `.venv` Python across repo root and pantheon dir on Windows, Linux, and macOS."""
    candidates = [
        REPO_ROOT / ".venv" / "Scripts" / "python.exe",
        REPO_ROOT / ".venv" / "bin" / "python",
        PANTHEON_DIR / ".venv" / "Scripts" / "python.exe",
        PANTHEON_DIR / ".venv" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return sys.executable


def _resolve_rel(raw_path: str) -> Path | None:
    s = (raw_path or "").strip()
    if not s:
        return None
    p = Path(s).expanduser()
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    return p


def resolve_llama_server() -> str:
    env_bin = (os.environ.get("PANTHEON_LLAMA_SERVER") or "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for name in ("llama-server.exe", "llama-server"):
        local_bin = PANTHEON_DIR / "bin" / name
        if local_bin.is_file():
            return str(local_bin)
    found = shutil.which("llama-server") or shutil.which("llama-server.exe")
    if found:
        return found
    return str(PANTHEON_DIR / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server"))


def resolve_model_gguf(cfg: dict[str, Any] | None = None) -> Path:
    env_m = (os.environ.get("PANTHEON_MODEL_GGUF") or "").strip()
    if env_m:
        return Path(env_m).expanduser()
    preset = get_active_preset(cfg)
    p = _resolve_rel(str(preset.get("gguf_model_path") or ""))
    if p is not None:
        return p
    return REPO_ROOT / "models" / "gemma-4-26B-A4B-Q4_K_M.gguf"


def resolve_mmproj_gguf(cfg: dict[str, Any] | None = None) -> Path | None:
    env_mm = (os.environ.get("PANTHEON_MMPROJ_GGUF") or "").strip()
    if env_mm:
        p_env = Path(env_mm).expanduser()
        if p_env.is_file():
            return p_env
    preset = get_active_preset(cfg)
    p_cfg = _resolve_rel(str(preset.get("mmproj_path") or ""))
    if p_cfg is not None and p_cfg.is_file():
        return p_cfg
    for cand in (
        REPO_ROOT / "audio_graft" / "copper_vision_audio_mmproj_stage4c.gguf",
        PANTHEON_DIR / "copper_ears" / "copper_vision_audio_mmproj_stage4c.gguf",
        REPO_ROOT / "models" / "copper_vision_audio_mmproj_stage4c.gguf",
    ):
        if cand.is_file():
            return cand
    return p_cfg
