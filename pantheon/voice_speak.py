#!/usr/bin/env python3
"""
AI CORNER — Copper's Voice Synthesizer (`voice_speak.py`)
$0 Forever · 0 MiB VRAM · Uses `edge-tts` (`en-US-AvaMultilingualNeural` — handles English, Slovak & Czech naturally!)
with automatic offline Windows SAPI fallback if no internet connection is present.
"""
from __future__ import annotations

import asyncio
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_VOICE = "en-US-AvaMultilingualNeural"


def _clean_for_speech(text: str) -> str:
    # Strip markdown formatting, code fences, and Slot 1 footnotes for natural speech
    t = re.sub(r"```[\s\S]*?```", " (code block) ", text or "")
    t = re.sub(r"\*\*\[Slot 1\]\*\*[\s\S]*$", "", t)
    t = re.sub(r"[*_`#>]+", "", t)
    t = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:2400]


async def _synth_edge(text: str, out_mp3: Path, voice: str = DEFAULT_VOICE) -> None:
    import edge_tts  # type: ignore
    comm = edge_tts.Communicate(text, voice=voice, rate="+0%")
    await comm.save(str(out_mp3))


def synthesize(text: str, out_path: Path, voice: str = DEFAULT_VOICE) -> tuple[bool, str]:
    clean = _clean_for_speech(text)
    if not clean:
        return False, "Empty text"
    try:
        asyncio.run(_synth_edge(clean, out_path, voice=voice))
        if out_path.is_file() and out_path.stat().st_size > 200:
            return True, "audio/mpeg"
    except Exception:
        pass

    # Offline fallback: Windows native SAPI (.wav)
    try:
        wav_path = out_path.with_suffix(".wav")
        safe_txt = clean.replace("'", "''")
        ps = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.SetOutputToWaveFile('{wav_path}'); $s.Speak('{safe_txt}'); $s.Dispose()"
        )
        subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, timeout=30, check=False)
        if wav_path.is_file() and wav_path.stat().st_size > 200:
            wav_path.replace(out_path)
            return True, "audio/wav"
    except Exception as exc:
        return False, str(exc)
    return False, "TTS synthesis failed"


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(1)
    ok, mime = synthesize(sys.argv[1], Path(sys.argv[2]))
    print(f"{'OK' if ok else 'ERR'}|{mime}")
