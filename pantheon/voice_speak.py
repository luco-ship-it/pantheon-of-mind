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
    # Strip tool blocks, markdown formatting, raw URLs, code fences, and Slot 1 footnotes for natural speech
    t = re.sub(r"\[TOOL:(?:python|draft|shell|write_file)\b[^\]]*\][\s\S]*?\[/TOOL\]", "", text or "", flags=re.I)
    t = re.sub(r"\[TOOL:[a-z_]+[^\]]*\]", "", t, flags=re.I)
    t = re.sub(r"```[\s\S]*?```", " (code block) ", t)
    t = re.sub(r"\*\*\[Slot 1\]\*\*[\s\S]*$", "", t)
    t = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", t)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"[*_`#>]+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:2400]


async def _synth_edge(text: str, out_mp3: Path, voice: str = DEFAULT_VOICE) -> None:
    import edge_tts  # type: ignore
    comm = edge_tts.Communicate(text, voice=voice, rate="+0%")
    await asyncio.wait_for(comm.save(str(out_mp3)), timeout=12.0)


def synthesize(text: str, out_path: Path, voice: str = DEFAULT_VOICE) -> tuple[bool, str]:
    clean = _clean_for_speech(text)
    if not clean:
        return False, "Empty text"
    try:
        asyncio.run(_synth_edge(clean, out_path, voice=voice))
        if out_path.is_file() and out_path.stat().st_size > 200:
            return True, "audio/mpeg"
    except Exception as exc_edge:
        print(f"[voice_speak] edge-tts unavailable, falling back to offline SAPI: {exc_edge}", file=sys.stderr, flush=True)

    # Offline fallback: Windows native SAPI (.wav) — strictly env-var passed (Windows-only guard!)
    import os
    if os.name != "nt":
        return False, "TTS synthesis failed (edge-tts unavailable and SAPI fallback is Windows-only)"
    wav_path = out_path.with_suffix(".wav")
    try:
        ps_env = dict(os.environ)
        ps_env["CU_TTS_WAV"] = str(wav_path)
        ps_env["CU_TTS_TEXT"] = clean
        ps = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.SetOutputToWaveFile($env:CU_TTS_WAV); "
            "$s.Speak($env:CU_TTS_TEXT); "
            "$s.Dispose()"
        )
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", ps],
            capture_output=True,
            env=ps_env,
            timeout=30,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if wav_path.is_file() and wav_path.stat().st_size > 200:
            wav_path.replace(out_path)
            return True, "audio/wav"
    except Exception as exc:
        return False, str(exc)
    finally:
        if wav_path != out_path and wav_path.is_file():
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass
    return False, "TTS synthesis failed"


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(1)
    ok, mime = synthesize(sys.argv[1], Path(sys.argv[2]))
    print(f"{'OK' if ok else 'ERR'}|{mime}")
