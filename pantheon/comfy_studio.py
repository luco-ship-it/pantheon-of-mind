#!/usr/bin/env python3
"""
AI CORNER — ComfyUI Local Image & Video Studio Bridge (`comfy_studio.py`)
100% Free ($0 Forever) · Pure Python Stdlib + Pillow · Strict Loopback Security.

Connects Copper Desktop UI directly to a local ComfyUI server (default `http://127.0.0.1:8188`,
including WSL2 `~/start-image-ai.sh` auto-start on Windows) with three built-in production graphs:
  1. `image` — Flux.1-schnell fp8 (4-step fast high-res PNG generation)
  2. `edit`  — Flux.1-schnell fp8 Image-to-Image (8-step denoise edit of any chat/uploaded photo)
  3. `video` — Wan 2.1 T2V 14B fp8 (20-step 16fps MP4/WebM video generation)
Plus zero-lock-in custom ComfyUI API workflow support via `comfy_workflows/*.json`!

Hardware Law (24 GB RTX 5090):
  Always frees ComfyUI VRAM (`POST /free {"unload_models": true, "free_memory": true}`) when a job
  finishes or cancels, pairing seamlessly with `pantheon_server.py`'s two-way VRAM handshake.
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

try:
    import pantheon_config as _pcfg_tz
    CET = _pcfg_tz.resolve_timezone()
except Exception:
    CET = ZoneInfo("Europe/Warsaw")
PANTHEON_DIR = Path(__file__).resolve().parent
WORKFLOWS_DIR = PANTHEON_DIR / "comfy_workflows"
COMFY_LOG_FILE = PANTHEON_DIR / "copper_comfy.log"

DEFAULT_COMFY_URL = os.environ.get("PANTHEON_COMFY_URL", "http://127.0.0.1:8188").strip() or "http://127.0.0.1:8188"

# Proven Wan 2.1 quality negative prompt (from official Comfy-Org Wan 2.1 workflow)
WAN_DEFAULT_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)

_ALLOWED_MEDIA_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm", ".gif"})


def validate_comfy_url(url: str) -> str:
    """Strictly restrict ComfyUI endpoint to loopback (`127.0.0.1` / `localhost` / `::1`) to prevent SSRF."""
    raw = str(url or DEFAULT_COMFY_URL).strip().rstrip("/")
    if not raw.startswith(("http://", "https://")):
        raw = "http://" + raw
    parsed = urllib.parse.urlsplit(raw)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "http" or host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"ComfyUI URL must be local loopback http://127.0.0.1:<port> (got {url!r})")
    port = parsed.port or 8188
    if not (1024 <= port <= 65535):
        raise ValueError(f"Invalid ComfyUI port: {port}")
    return f"http://{host}:{port}"


def _slugify(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return (s[:max_len].strip("_")) or "render"


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 15.0) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {}


def build_flux_image_workflow(
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    steps: int = 4,
    seed: int | None = None,
    checkpoint: str = "flux1-schnell-fp8.safetensors",
) -> dict[str, Any]:
    """Build exact ComfyUI API graph for Flux.1-schnell fp8 (4 steps, CFG 1.0)."""
    w = max(512, min(1536, (int(width) // 64) * 64))
    h = max(512, min(1536, (int(height) // 64) * 64))
    st = max(1, min(30, int(steps)))
    sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**50)
    return {
        "30": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": checkpoint},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": str(prompt).strip(), "clip": ["30", 1]},
        },
        "33": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "", "clip": ["30", 1]},
        },
        "27": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": w, "height": h, "batch_size": 1},
        },
        "31": {
            "class_type": "KSampler",
            "inputs": {
                "seed": sd,
                "steps": st,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["30", 0],
                "positive": ["6", 0],
                "negative": ["33", 0],
                "latent_image": ["27", 0],
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["31", 0], "vae": ["30", 2]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "Copper/flux", "images": ["8", 0]},
        },
    }


def build_flux_edit_workflow(
    prompt: str,
    uploaded_image_name: str,
    steps: int = 8,
    denoise: float = 0.65,
    seed: int | None = None,
    checkpoint: str = "flux1-schnell-fp8.safetensors",
) -> dict[str, Any]:
    """Build exact ComfyUI API graph for Flux.1-schnell Image-to-Image editing."""
    st = max(2, min(30, int(steps)))
    dn = max(0.15, min(0.98, float(denoise)))
    sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**50)
    return {
        "30": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": checkpoint},
        },
        "39": {
            "class_type": "LoadImage",
            "inputs": {"image": str(uploaded_image_name)},
        },
        "38": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["39", 0], "vae": ["30", 2]},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": str(prompt).strip(), "clip": ["30", 1]},
        },
        "33": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "", "clip": ["30", 1]},
        },
        "31": {
            "class_type": "KSampler",
            "inputs": {
                "seed": sd,
                "steps": st,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": dn,
                "model": ["30", 0],
                "positive": ["6", 0],
                "negative": ["33", 0],
                "latent_image": ["38", 0],
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["31", 0], "vae": ["30", 2]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "Copper/edit", "images": ["8", 0]},
        },
    }


def build_wan21_video_workflow(
    prompt: str,
    negative: str = "",
    width: int = 832,
    height: int = 480,
    length: int = 49,
    steps: int = 20,
    cfg: float = 6.0,
    fps: int = 16,
    seed: int | None = None,
    unet: str = "wan2.1_t2v_14B_fp8_e4m3fn.safetensors",
    clip: str = "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    vae: str = "wan_2.1_vae.safetensors",
) -> dict[str, Any]:
    """Build exact ComfyUI API graph for Wan 2.1 T2V 14B fp8 (CreateVideo -> SaveVideo MP4)."""
    w = max(480, min(1280, (int(width) // 16) * 16))
    h = max(320, min(720, (int(height) // 16) * 16))
    # Wan 2.1 frame length must satisfy (length - 1) % 4 == 0 (e.g. 33, 49, 65, 81)
    raw_len = max(17, min(97, int(length)))
    adj_len = ((raw_len - 1) // 4) * 4 + 1
    st = max(8, min(40, int(steps)))
    sd = int(seed) if (seed is not None and int(seed) >= 0) else random.randint(1, 2**50)
    neg = str(negative or "").strip() or WAN_DEFAULT_NEGATIVE
    return {
        "37": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet, "weight_dtype": "default"},
        },
        "48": {
            "class_type": "ModelSamplingSD3",
            "inputs": {"model": ["37", 0], "shift": 8.0},
        },
        "38": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip, "type": "wan", "device": "default"},
        },
        "39": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": str(prompt).strip(), "clip": ["38", 0]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": neg, "clip": ["38", 0]},
        },
        "40": {
            "class_type": "EmptyHunyuanLatentVideo",
            "inputs": {"width": w, "height": h, "length": adj_len, "batch_size": 1},
        },
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": sd,
                "steps": st,
                "cfg": float(cfg),
                "sampler_name": "uni_pc",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["48", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["40", 0],
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["39", 0]},
        },
        "49": {
            "class_type": "CreateVideo",
            "inputs": {"images": ["8", 0], "fps": float(fps)},
        },
        "50": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["49", 0],
                "filename_prefix": "Copper/wan21",
                "format": "auto",
                "codec": "auto",
            },
        },
    }


def list_custom_workflows() -> list[dict[str, str]]:
    """Discover optional user-provided ComfyUI API-format JSON workflows in `comfy_workflows/`."""
    out: list[dict[str, str]] = []
    if not WORKFLOWS_DIR.is_dir():
        return out
    for p in sorted(WORKFLOWS_DIR.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            # ComfyUI API format is a dict of node_id -> {"class_type": ..., "inputs": ...}
            if isinstance(data, dict) and any(isinstance(v, dict) and "class_type" in v for v in data.values()):
                out.append({"id": f"custom:{p.stem}", "name": p.stem.replace("_", " ").replace("-", " ").title(), "file": p.name})
        except Exception:
            continue
    return out


def build_custom_workflow(workflow_stem: str, params: dict[str, Any]) -> dict[str, Any]:
    """Load an API-format workflow JSON from `comfy_workflows/` and replace `{{PLACEHOLDER}}` tokens."""
    safe_name = Path(workflow_stem).name
    if not safe_name.endswith(".json"):
        safe_name += ".json"
    wpath = (WORKFLOWS_DIR / safe_name).resolve()
    if wpath.parent != WORKFLOWS_DIR.resolve() or not wpath.is_file():
        raise FileNotFoundError(f"Custom workflow not found: {safe_name}")
    data = json.loads(wpath.read_text(encoding="utf-8"))

    seed_val = int(params.get("seed")) if (params.get("seed") is not None and int(params.get("seed")) >= 0) else random.randint(1, 2**50)
    repl_exact: dict[str, Any] = {
        "{{SEED}}": seed_val,
        "{{WIDTH}}": int(params.get("width") or 1024),
        "{{HEIGHT}}": int(params.get("height") or 1024),
        "{{STEPS}}": int(params.get("steps") or 20),
        "{{LENGTH}}": int(params.get("length") or 49),
        "{{DENOISE}}": float(params.get("denoise") or 0.65),
    }
    repl_str: dict[str, str] = {
        "{{PROMPT}}": str(params.get("prompt") or ""),
        "{{NEGATIVE}}": str(params.get("negative") or ""),
        "{{IMAGE}}": str(params.get("image") or ""),
    }

    def _walk(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _walk(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_walk(v) for v in obj]
        if isinstance(obj, str):
            if obj in repl_exact:
                return repl_exact[obj]
            out_s = obj
            for k, v in repl_str.items():
                if k in out_s:
                    out_s = out_s.replace(k, v)
            for k, v in repl_exact.items():
                if k in out_s:
                    out_s = out_s.replace(k, str(v))
            return out_s
        return obj

    return _walk(data)


def upload_image_data_url(comfy_url: str, data_url: str) -> str:
    """Validate and upload a JPEG/PNG/WebP base64 data URL to ComfyUI `POST /upload/image`."""
    base_url = validate_comfy_url(comfy_url)
    raw_du = str(data_url or "").strip()
    if len(raw_du) > 14_000_000 or not raw_du.startswith(("data:image/jpeg;base64,", "data:image/png;base64,", "data:image/webp;base64,")):
        raise ValueError("Input image must be a valid JPEG, PNG, or WebP data URL (<= 10 MB).")
    raw_bytes = base64.b64decode(raw_du.split(",", 1)[1], validate=True)
    from PIL import Image
    with Image.open(io.BytesIO(raw_bytes)) as im:
        fmt = (im.format or "").upper()
        if fmt not in ("JPEG", "PNG", "WEBP"):
            raise ValueError(f"Unsupported image format: {fmt}")
        if im.width * im.height > 16_000_000:
            raise ValueError("Input image exceeds 16 megapixel safety limit.")
        rgb = im.convert("RGB")
        # Cap edit input to 1536px max dimension for crisp Flux VRAM safety
        if max(rgb.size) > 1536:
            sc = 1536.0 / max(rgb.size)
            rgb = rgb.resize((max(64, int(rgb.width * sc)), max(64, int(rgb.height * sc))), Image.Resampling.LANCZOS)
        out_buf = io.BytesIO()
        rgb.save(out_buf, format="PNG")
        png_bytes = out_buf.getvalue()

    fname = f"copper_input_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
    boundary = f"----PantheonComfy{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{fname}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8") + png_bytes + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "Content-Length": str(len(body))},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        res = json.loads(resp.read().decode("utf-8", errors="replace"))
    name = str(res.get("name") or fname)
    sub = str(res.get("subfolder") or "").strip("/")
    return f"{sub}/{name}" if sub else name


class ComfyStudioBridge:
    """Manages local ComfyUI reachability, optional WSL auto-start, job submission, output saving, and VRAM release."""

    def __init__(self, renders_dir: Path, comfy_url: str = DEFAULT_COMFY_URL) -> None:
        self.renders_dir = renders_dir
        self.comfy_url = validate_comfy_url(comfy_url)
        self._proc_lock = threading.Lock()
        self._wsl_proc: subprocess.Popen[Any] | None = None
        self.started_by_copper: bool = False
        self._active_lock = threading.Lock()
        self._cancel_ev = threading.Event()
        self.job_state: dict[str, Any] = {
            "running": False,
            "stage": "idle",
            "detail": "",
            "mode": "",
            "prompt": "",
            "started_ts": 0.0,
            "elapsed_s": 0.0,
            "result_seq": 0,
            "post_to_chat": True,
            "last_result": None,
            "last_error": "",
        }

    def update_job_state(self, **patch: Any) -> None:
        with self._active_lock:
            self.job_state.update(patch)
            if self.job_state.get("running") and self.job_state.get("started_ts"):
                self.job_state["elapsed_s"] = round(time.monotonic() - float(self.job_state["started_ts"]), 1)

    def set_url(self, new_url: str) -> str:
        self.comfy_url = validate_comfy_url(new_url)
        return self.comfy_url

    def is_reachable(self, timeout: float = 1.5) -> bool:
        try:
            _http_json(f"{self.comfy_url}/system_stats", None, timeout=timeout)
            return True
        except Exception:
            return False

    def has_wsl_launcher(self) -> bool:
        if os.name != "nt" or not shutil.which("wsl"):
            return False
        try:
            r = subprocess.run(
                ["wsl", "-e", "bash", "-lc", "test -x ~/start-image-ai.sh || test -f ~/ComfyUI/main.py"],
                capture_output=True, text=True, timeout=4.0, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return r.returncode == 0
        except Exception:
            return False

    def ensure_running(self, auto_start: bool = True, timeout_s: float = 75.0) -> tuple[bool, str]:
        if self.is_reachable(timeout=1.5):
            return True, f"ComfyUI online at {self.comfy_url}"
        if not auto_start:
            return False, f"ComfyUI is not running at {self.comfy_url} (start ComfyUI or enable auto-start)."

        with self._proc_lock:
            if os.name == "nt" and shutil.which("wsl"):
                try:
                    # Boot ComfyUI cleanly inside WSL2 using ~/start-image-ai.sh (port 8188) or explicit --port
                    port = urllib.parse.urlsplit(self.comfy_url).port or 8188
                    if port == 8188:
                        cmd_str = "if [ -x ~/start-image-ai.sh ]; then exec ~/start-image-ai.sh; else exec ~/comfy-env/bin/python ~/ComfyUI/main.py --listen 0.0.0.0 --port 8188 --preview-method auto --vram-headroom 1; fi"
                    else:
                        cmd_str = f"exec ~/comfy-env/bin/python ~/ComfyUI/main.py --listen 0.0.0.0 --port {int(port)} --preview-method auto --vram-headroom 1"
                    lf = open(COMFY_LOG_FILE, "w", encoding="utf-8")
                    self._wsl_proc = subprocess.Popen(
                        ["wsl", "-e", "bash", "-lc", cmd_str],
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    lf.close()
                    self.started_by_copper = True
                except Exception as exc:
                    return False, f"Failed to auto-launch WSL ComfyUI: {exc}"
            else:
                return False, f"ComfyUI is not reachable at {self.comfy_url}. Start ComfyUI locally on port 8188 and retry."

        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if self._cancel_ev.is_set():
                return False, "Cancelled while starting ComfyUI."
            if self.is_reachable(timeout=1.5):
                return True, f"ComfyUI booted cleanly at {self.comfy_url}"
            time.sleep(1.2)
        return False, f"ComfyUI did not respond at {self.comfy_url} within {int(timeout_s)}s (see {COMFY_LOG_FILE.name})."

    def free_vram(self) -> bool:
        """Immediately tell ComfyUI to unload all diffusion/VAE/text-encoder weights from VRAM."""
        try:
            _http_json(f"{self.comfy_url}/free", {"unload_models": True, "free_memory": True}, timeout=6.0)
            return True
        except Exception:
            return False

    def interrupt_job(self) -> None:
        self._cancel_ev.set()
        try:
            _http_json(f"{self.comfy_url}/interrupt", {}, timeout=4.0)
        except Exception:
            pass

    def stop_if_owned(self, force: bool = False) -> bool:
        """Free ComfyUI VRAM and cleanly stop WSL ComfyUI process if Copper started it (or `force=True`)."""
        self.free_vram()
        if not (self.started_by_copper or force):
            return False
        with self._proc_lock:
            proc = self._wsl_proc
            self._wsl_proc = None
            self.started_by_copper = False
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if os.name == "nt" and shutil.which("wsl"):
            try:
                subprocess.run(
                    ["wsl", "-e", "bash", "-lc", "pkill -f 'ComfyUI/main.py' 2>/dev/null || true"],
                    capture_output=True, text=True, timeout=6.0, check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception:
                pass
        return True

    def list_renders(self, limit: int = 24) -> list[dict[str, Any]]:
        if not self.renders_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for f in self.renders_dir.iterdir():
            if not f.is_file() or f.suffix.lower() not in _ALLOWED_MEDIA_EXTS:
                continue
            st = f.stat()
            ext = f.suffix.lower()
            kind = "video" if ext in (".mp4", ".webm") else "image"
            meta: dict[str, Any] = {}
            sidecar = f.with_suffix(".json")
            if sidecar.is_file():
                try:
                    meta = json.loads(sidecar.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            items.append({
                "name": f.name,
                "kind": kind,
                "ext": ext,
                "mode": str(meta.get("mode") or kind),
                "prompt": str(meta.get("prompt") or "")[:240],
                "seed": meta.get("seed"),
                "duration_s": meta.get("duration_s"),
                "size_kb": round(st.st_size / 1024.0, 1),
                "mtime": st.st_mtime,
                "mtime_cet": datetime.fromtimestamp(st.st_mtime, tz=CET).strftime("%Y-%m-%d %H:%M CET"),
                "url": f"/pantheon/studio-media?source=comfy&name={urllib.parse.quote(f.name)}",
            })
        items.sort(key=lambda x: x["mtime"], reverse=True)
        return items[:limit]

    def get_status(self) -> dict[str, Any]:
        online = self.is_reachable(timeout=1.0)
        with self._active_lock:
            st = dict(self.job_state)
            if st.get("running") and st.get("started_ts"):
                st["elapsed_s"] = round(time.monotonic() - float(st["started_ts"]), 1)
        return {
            "comfy_url": self.comfy_url,
            "online": online,
            "started_by_copper": self.started_by_copper,
            "custom_workflows": list_custom_workflows(),
            "renders": self.list_renders(limit=18),
            **st,
        }

    def execute_graph(
        self,
        workflow: dict[str, Any],
        mode: str,
        prompt: str,
        seed: int | None = None,
        status_cb: Callable[[str, str], None] | None = None,
        timeout_s: float = 420.0,
    ) -> dict[str, Any]:
        """Queue a ComfyUI API graph, wait for completion, download output media into `renders_dir`, and free VRAM."""
        self._cancel_ev.clear()
        client_id = f"copper_{uuid.uuid4().hex[:10]}"
        t0 = time.monotonic()

        if status_cb:
            status_cb("queuing", f"Submitting {mode} workflow to ComfyUI…")
        q_resp = _http_json(
            f"{self.comfy_url}/prompt",
            {"prompt": workflow, "client_id": client_id},
            timeout=25.0,
        )
        prompt_id = str(q_resp.get("prompt_id") or "")
        if not prompt_id:
            node_errs = q_resp.get("node_errors") or q_resp.get("error") or q_resp
            raise RuntimeError(f"ComfyUI rejected workflow: {node_errs}")

        if status_cb:
            status_cb("rendering", f"ComfyUI rendering ({mode}) on GPU…")

        hist_entry: dict[str, Any] | None = None
        while time.monotonic() - t0 < timeout_s:
            if self._cancel_ev.is_set():
                raise RuntimeError("Cancelled by user.")
            try:
                hist = _http_json(f"{self.comfy_url}/history/{urllib.parse.quote(prompt_id)}", None, timeout=8.0)
                if prompt_id in hist:
                    hist_entry = hist[prompt_id]
                    break
            except Exception:
                pass
            if status_cb:
                el = int(time.monotonic() - t0)
                status_cb("rendering", f"ComfyUI rendering ({mode})… {el}s elapsed")
            time.sleep(0.9)

        if hist_entry is None:
            self.interrupt_job()
            raise RuntimeError(f"ComfyUI render timed out after {int(timeout_s)}s.")

        status_info = hist_entry.get("status") or {}
        if status_info.get("status_str") == "error":
            msgs = status_info.get("messages") or []
            raise RuntimeError(f"ComfyUI execution error: {msgs}")

        outputs = hist_entry.get("outputs") or {}
        found_files: list[dict[str, Any]] = []
        for _nid, node_out in outputs.items():
            if not isinstance(node_out, dict):
                continue
            for bucket in ("videos", "gifs", "images"):
                arr = node_out.get(bucket)
                if isinstance(arr, list):
                    for item in arr:
                        if isinstance(item, dict) and item.get("filename"):
                            found_files.append({
                                "filename": str(item["filename"]),
                                "subfolder": str(item.get("subfolder") or ""),
                                "type": str(item.get("type") or "output"),
                                "bucket": bucket,
                            })
        if not found_files:
            raise RuntimeError("ComfyUI finished cleanly but produced no output image or video.")

        # Prefer video artifacts first if mode == "video", else first output
        if mode == "video":
            vid_first = [f for f in found_files if Path(f["filename"]).suffix.lower() in (".mp4", ".webm", ".webp", ".gif")]
            chosen = vid_first[0] if vid_first else found_files[0]
        else:
            chosen = found_files[0]

        if status_cb:
            status_cb("downloading", f"Saving {chosen['filename']} into Copper Studio…")

        qs = urllib.parse.urlencode({
            "filename": chosen["filename"],
            "subfolder": chosen["subfolder"],
            "type": chosen["type"],
        })
        with urllib.request.urlopen(f"{self.comfy_url}/view?{qs}", timeout=60.0) as vr:
            media_bytes = vr.read()
        if not media_bytes:
            raise RuntimeError("Downloaded empty file from ComfyUI /view.")

        ext = Path(chosen["filename"]).suffix.lower()
        if ext not in _ALLOWED_MEDIA_EXTS:
            ext = ".mp4" if mode == "video" else ".png"
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(CET).strftime("%Y-%m-%d_%H%M%S")
        out_name = f"{ts}_{_slugify(mode, 12)}_{_slugify(prompt, 32)}{ext}"
        out_path = self.renders_dir / out_name
        tmp_path = out_path.with_name(f"{out_name}.tmp")
        tmp_path.write_bytes(media_bytes)
        os.replace(tmp_path, out_path)

        dur_s = round(time.monotonic() - t0, 1)
        kind = "video" if ext in (".mp4", ".webm") else "image"
        meta = {
            "name": out_name,
            "kind": kind,
            "mode": mode,
            "prompt": prompt[:500],
            "seed": seed,
            "duration_s": dur_s,
            "size_kb": round(len(media_bytes) / 1024.0, 1),
            "created_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
            "comfy_source": chosen["filename"],
        }
        out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        return {
            **meta,
            "path": str(out_path),
            "url": f"/pantheon/studio-media?source=comfy&name={urllib.parse.quote(out_name)}",
        }
