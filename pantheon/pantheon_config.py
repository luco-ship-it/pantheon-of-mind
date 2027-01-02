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

_OLLAMA_GEMMA4_BLOB_SHA = "sha256-a8bdd07a49b895083bb1420bb895ad9ab3e3b8f7d5cc42c7582ca0fa765eede2"
_OLLAMA_VISION_MMPROJ_SHA = "sha256-7e78b02d928be76d0db72d23ba011aeae7fcdd9488358fd83741a8fd10b8556d"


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


def resolve_resident_name(default: str = "Copper", cfg: dict[str, Any] | None = None) -> str:
    env_r = (os.environ.get("PANTHEON_RESIDENT") or "").strip()
    if env_r:
        return env_r
    c = cfg if cfg is not None else load_config()
    r = str(c.get("resident_name") or "").strip()
    return r or default


def resolve_ctx_size(default: int = 16384, cfg: dict[str, Any] | None = None) -> int:
    env_c = (os.environ.get("PANTHEON_CTX_SIZE") or "").strip()
    if env_c:
        try:
            return max(2048, int(env_c))
        except ValueError:
            pass
    preset = get_active_preset(cfg)
    try:
        val = int(preset.get("ctx_size") or 0)
        return max(2048, val) if val > 0 else default
    except Exception:
        return default


def resolve_sleep_max_steps(default: int = 24, cfg: dict[str, Any] | None = None) -> int:
    env_s = (os.environ.get("PANTHEON_SLEEP_MAX_STEPS") or "").strip()
    if env_s:
        try:
            return max(1, int(env_s))
        except ValueError:
            pass
    preset = get_active_preset(cfg)
    try:
        val = int(preset.get("sleep_max_steps") or 0)
        return max(1, val) if val > 0 else default
    except Exception:
        return default


def resolve_deep_checkup_every(default: int = 20, cfg: dict[str, Any] | None = None) -> int:
    raw = (os.environ.get("PANTHEON_DEEP_CHECKUP_EVERY") or "").strip().lower()
    if raw:
        if raw in ("0", "off", "false", "no", "none", "disabled"):
            return 0
        try:
            return max(0, int(raw))
        except ValueError:
            return default
    gears = get_inner_gears(cfg)
    if "deep_checkup_every_cycles" in gears:
        val_g = gears.get("deep_checkup_every_cycles")
        if val_g in (0, False, None, "0", "off", "false", "none", "disabled"):
            return 0
        try:
            return max(0, int(val_g))
        except (TypeError, ValueError):
            return default
    return default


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
    if p is not None and p.is_file():
        return p
    repo_default = REPO_ROOT / "models" / "gemma-4-26B-A4B-Q4_K_M.gguf"
    if repo_default.is_file():
        return repo_default
    ollama_blob = Path.home() / ".ollama" / "models" / "blobs" / _OLLAMA_GEMMA4_BLOB_SHA
    if ollama_blob.is_file():
        return ollama_blob
    return p if p is not None else repo_default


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
        PANTHEON_DIR / "copper_ears" / "copper_vision_audio_mmproj_stage4c.gguf",
        REPO_ROOT / "audio_graft" / "copper_vision_audio_mmproj_stage4c.gguf",
        REPO_ROOT / "models" / "copper_vision_audio_mmproj_stage4c.gguf",
        Path.home() / ".ollama" / "models" / "blobs" / _OLLAMA_VISION_MMPROJ_SHA,
    ):
        if cand.is_file():
            return cand
    return p_cfg
