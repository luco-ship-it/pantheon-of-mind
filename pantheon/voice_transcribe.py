#!/usr/bin/env python3
"""
AI CORNER — Copper Desktop Local Voice-to-Text (`voice_transcribe.py`)
100% Local · $0 Forever · CPU-only (`int8`, 0 MiB VRAM!) · English + Slovak + Czech.
Uses `imageio-ffmpeg` (browser .webm -> 16 kHz mono .wav) + `faster-whisper` (`small`).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

DOMAIN_PROMPT = (
    "Copper, Pantheon of Mind, AI CORNER, LoRA, QLoRA, GGUF, Engram, "
    "Gemma 4, Slot 0, Slot 1."
)


def _is_16k_mono_pcm16_wav(path: Path) -> bool:
    try:
        with wave.open(str(path), "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == 16000
                and wf.getcomptype() == "NONE"
                and wf.getnframes() > 0
            )
    except Exception:
        return False


def _read_16k_mono_float32(path: Path):
    """Read a verified 16 kHz mono PCM16 WAV straight into float32 numpy samples,
    bypassing `faster_whisper`'s PyAV `av.open(..., metadata_errors='ignore')` call
    which breaks on PyAV >= 19.x."""
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_file(audio_path: Path, model_size: str = "small") -> dict:
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        return {"ok": False, "error": f"faster-whisper not installed: {exc}"}

    wav_path: Path | None = None
    created_tmp = False
    try:
        if _is_16k_mono_pcm16_wav(audio_path):
            wav_path = audio_path
        else:
            try:
                import imageio_ffmpeg
                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception as exc:
                return {"ok": False, "error": f"imageio-ffmpeg unavailable for non-WAV decode: {exc}"}
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                wav_path = Path(tf.name)
                created_tmp = True
            conv = subprocess.run(
                [ffmpeg, "-y", "-i", str(audio_path), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=25,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if conv.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 100:
                return {"ok": False, "error": f"ffmpeg decode failed: {(conv.stderr or '')[-200:]}"}

        audio_np = _read_16k_mono_float32(wav_path)
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, info = model.transcribe(
            audio_np,
            beam_size=3,
            vad_filter=True,
            initial_prompt=DOMAIN_PROMPT,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        return {
            "ok": True,
            "text": text,
            "language": getattr(info, "language", "auto"),
            "duration_s": round(float(getattr(info, "duration", 0.0)), 2),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "Audio decode timed out (25s limit)."}
    except Exception as exc:
        return {"ok": False, "error": f"Transcription error: {exc}"}
    finally:
        if created_tmp and wav_path is not None:
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2:
        print(json.dumps({"ok": False, "error": "Missing audio path"}))
        return
    size = sys.argv[2] if len(sys.argv) > 2 else "small"
    try:
        res = transcribe_file(Path(sys.argv[1]), model_size=size)
    except Exception as exc:
        res = {"ok": False, "error": str(exc)}
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
