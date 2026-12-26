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
from pathlib import Path

import imageio_ffmpeg
from faster_whisper import WhisperModel

DOMAIN_PROMPT = (
    "Copper, Margot, G, Pantheon of Mind, AI CORNER, LoRA, QLoRA, GGUF, Engram, "
    "Gemma 4, RTX 5090, SCAR 18, Slovakia, Bratislava, RareDx, Slot 0, Slot 1."
)


def transcribe_file(audio_path: Path, model_size: str = "small") -> dict:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)
    try:
        conv = subprocess.run(
            [ffmpeg, "-y", "-i", str(audio_path), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if conv.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 100:
            return {"ok": False, "error": f"ffmpeg decode failed: {conv.stderr[-200:]}"}

        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, info = model.transcribe(
            str(wav_path),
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
    finally:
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
    res = transcribe_file(Path(sys.argv[1]), model_size=size)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
