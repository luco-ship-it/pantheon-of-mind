#!/usr/bin/env python3
"""
Fast Universal Tri-Modal Benchmark (`Stage 4` / `Stage 4b` apples-to-apples on RTX 5090).
Isolated stock `google/gemma-4-26B-A4B-it` + grafted `mmproj` (zero LoRAs, zero bank mutation).
Tests:
  1. Boot time, `/props` modalities, steady-state VRAM (`nvidia-smi`)
  2. `<turn|>` EOS cleanliness (checks for ZERO literal `<end_of_turn>` suffix leaks!)
  3. Clean English Speech ASR (4 unseen SAPI sentences -> exact WER + latency ms)
  4. Noisy / Mechanical-Keyboard Speech ASR (`12 dB` SNR, 6 clicks/s)
  5. Direct Spoken Q&A (`enable_thinking=False` -> Bratislava / 37 / Mercury)
  6. Real Unseen Czech Speech (`eval_clips/czech_1.wav`, `czech_2.wav`)
  7. Real Unseen Ambient / Environmental Audio (`eval_clips/ambient_1.wav`, `ambient_2.wav` + `konrad_vespers_chime.wav`)
  8. Real Unseen Music (`eval_clips/music_1.wav`, `music_2.wav`) + Copper's Phonograph #22 (`the_blind_instrument.wav`) + Margot's `conservatory_rain_nocturne.wav`
  9. Vision Preservation (2-shape geometric PNG)
Releases RTX 5090 cleanly to 0 MiB in `finally:`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw

CET = ZoneInfo("Europe/Warsaw")
SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_PANTHEON = SCRIPT_DIR.parent / "pantheon"
PANTHEON_DIR = _REPO_PANTHEON if _REPO_PANTHEON.is_dir() else SCRIPT_DIR.parent
LLAMA_SERVER = Path(
    os.environ.get("PANTHEON_LLAMA_SERVER")
    or (str(PANTHEON_DIR / "bin" / "llama-server.exe") if (PANTHEON_DIR / "bin" / "llama-server.exe").is_file() else "")
    or (str(PANTHEON_DIR / "bin" / "llama-server") if (PANTHEON_DIR / "bin" / "llama-server").is_file() else "")
    or shutil.which("llama-server")
    or shutil.which("llama-server.exe")
    or str(PANTHEON_DIR / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server"))
)
GEMMA4_BLOB = Path(os.environ.get("PANTHEON_MODEL_GGUF", str(Path.home() / ".ollama" / "models" / "blobs" / "gemma-4-26B-A4B.gguf")))
EVAL_CLIPS_DIR = SCRIPT_DIR / "eval_clips"
PORT = 11439
BASE_URL = f"http://127.0.0.1:{PORT}"


def _has_eot_leak(s: str) -> bool:
    return bool(re.search(r"<end_of_turn>|<\|turn\|>|<turn\|>", s or ""))


def _strip_eot(s: str) -> str:
    return re.sub(r"<end_of_turn>|<\|turn\|>|<turn\|>", "", s or "").strip()


def _norm_words(s: str) -> list[str]:
    cleaned = re.sub(r"[^\w'\s]", " ", _strip_eot(s).lower())
    return [w for w in cleaned.split() if w]


def compute_wer(ref: str, hyp: str) -> float:
    r = _norm_words(ref)
    h = _norm_words(hyp)
    if not r:
        return 0.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(dp[len(r)][len(h)] / float(len(r)), 4)


def _vram_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def _wait_ready(url: str, timeout_s: int = 180) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return round(time.time() - t0, 2)
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become ready within {timeout_s}s")


def _synth_sapi_wav_16k(text: str, out_path: Path) -> Path:
    tmp_raw = out_path.with_suffix(".raw.wav")
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = 0; "
        f"$s.SetOutputToWaveFile({str(tmp_raw)!r}); "
        f"$s.Speak({text!r}); "
        "$s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, capture_output=True)
    with wave.open(str(tmp_raw), "rb") as wf:
        ch, sw, sr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    assert sw == 2
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        n_new = int(round(len(pcm) * 16000.0 / sr))
        pcm = np.interp(np.linspace(0, 1, n_new, endpoint=False), np.linspace(0, 1, len(pcm), endpoint=False), pcm).astype(np.float32)
    pcm16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_path), "wb") as wo:
        wo.setnchannels(1)
        wo.setsampwidth(2)
        wo.setframerate(16000)
        wo.writeframes(pcm16.tobytes())
    tmp_raw.unlink(missing_ok=True)
    return out_path


def _add_mechanical_keyboard_noise(clean_wav: Path, noisy_wav: Path, snr_db: float = 12.0, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    with wave.open(str(clean_wav), "rb") as wf:
        sr = wf.getframerate()
        sig = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    n = len(sig)
    noise = rng.normal(0.0, 0.015, size=n).astype(np.float32)
    n_clicks = max(4, int((n / sr) * 6))
    click_positions = rng.integers(int(0.05 * sr), max(int(0.06 * sr), n - int(0.05 * sr)), size=n_clicks)
    click_len = int(0.014 * sr)
    t = np.arange(click_len, dtype=np.float32) / sr
    click_env = np.exp(-t * 280.0)
    for pos in click_positions:
        f_clack = rng.uniform(2200.0, 4600.0)
        burst = click_env * (0.65 * np.sin(2.0 * np.pi * f_clack * t) + 0.35 * rng.normal(0, 1, click_len))
        noise[pos : pos + click_len] += burst.astype(np.float32)
    sig_pow = float(np.mean(sig ** 2)) + 1e-12
    noise_pow = float(np.mean(noise ** 2)) + 1e-12
    scaled_noise = noise * math.sqrt((sig_pow / (10.0 ** (snr_db / 10.0))) / noise_pow)
    mixed = np.clip(sig + scaled_noise, -0.98, 0.98)
    with wave.open(str(noisy_wav), "wb") as wo:
        wo.setnchannels(1)
        wo.setsampwidth(2)
        wo.setframerate(sr)
        wo.writeframes((mixed * 32767.0).astype(np.int16).tobytes())
    return noisy_wav


def _trim_wav_to_16k_mono(src_wav: Path, dst_wav: Path, max_sec: float = 12.0, offset_sec: float = 0.0) -> Path:
    import soundfile as sf
    data, sr = sf.read(str(src_wav), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    start = int(sr * offset_sec)
    end = start + int(sr * max_sec)
    data = data[start:end] if start < len(data) else data[: int(sr * max_sec)]
    if sr != 16000:
        n_new = int(round(len(data) * 16000.0 / sr))
        data = np.interp(np.linspace(0, 1, n_new, endpoint=False), np.linspace(0, 1, len(data), endpoint=False), data).astype(np.float32)
    pcm16 = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(dst_wav), "wb") as wo:
        wo.setnchannels(1)
        wo.setsampwidth(2)
        wo.setframerate(16000)
        wo.writeframes(pcm16.tobytes())
    return dst_wav


def _chat_audio(wav_path: Path, prompt: str, max_tokens: int = 128) -> tuple[str, float]:
    b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    payload = {
        "model": "gemma4-26b",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    t0 = time.time()
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt_ms = round((time.time() - t0) * 1000.0, 1)
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    return str(msg.get("content") or "").strip(), dt_ms


def _chat_vision(img_b64: str, prompt: str) -> tuple[str, float]:
    payload = {
        "model": "gemma4-26b",
        "temperature": 0.0,
        "max_tokens": 96,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    t0 = time.time()
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt_ms = round((time.time() - t0) * 1000.0, 1)
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    return str(msg.get("content") or "").strip(), dt_ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmproj", required=True, help="Path to merged tri-modal mmproj .gguf")
    ap.add_argument("--tag", default="stage4", help="Output tag prefix (e.g. stage4, stage4b)")
    args = ap.parse_args()

    mmproj_path = Path(args.mmproj).resolve()
    assert mmproj_path.is_file(), f"Missing mmproj: {mmproj_path}"
    assert GEMMA4_BLOB.is_file(), f"Missing Gemma 4 blob: {GEMMA4_BLOB}"

    out_json = SCRIPT_DIR / f"{args.tag}_universal_results.json"
    log_file = SCRIPT_DIR / f"{args.tag}_universal_llama.log"

    results: dict[str, Any] = {
        "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        "tag": args.tag,
        "mmproj_file": mmproj_path.name,
        "mmproj_bytes": mmproj_path.stat().st_size,
        "vram_before_mib": _vram_mib(),
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"{args.tag}_eval_"))
    eot_leaks = 0
    total_audio_calls = 0
    proc = None
    try:
        with open(log_file, "w", encoding="utf-8") as lf:
            cmd = [
                str(LLAMA_SERVER),
                "-m", str(GEMMA4_BLOB),
                "--mmproj", str(mmproj_path),
                "--host", "127.0.0.1",
                "--port", str(PORT),
                "-ngl", "99",
                "-c", "16384",
                "--parallel", "2",
                "--kv-unified",
                "--flash-attn", "on",
            ]
            print(f"[{args.tag}] Booting stock Gemma 4 26B-A4B + {mmproj_path.name}...", flush=True)
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            boot_s = _wait_ready(f"{BASE_URL}/health", timeout_s=180)
            props = json.loads(urllib.request.urlopen(f"{BASE_URL}/props", timeout=10).read().decode("utf-8"))
            results["boot_s"] = boot_s
            results["modalities"] = props.get("modalities") or {}
            results["vram_loaded_mib"] = _vram_mib()
            print(f"[{args.tag}] Ready in {boot_s}s | modalities={results['modalities']} | VRAM={results['vram_loaded_mib']} MiB", flush=True)

            # Warmup
            req_w = urllib.request.Request(
                f"{BASE_URL}/v1/chat/completions",
                data=json.dumps({
                    "model": "gemma4-26b", "max_tokens": 4, "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": "Say OK."}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req_w, timeout=180).read()

            # 1. Clean English Speech ASR
            clean_tests = [
                "The bonsai pine tree needs careful wiring and morning sunlight.",
                "Our local laptop runs twenty six billion parameters with zero cloud spend.",
                "Remember to check the brake fluid pressure before driving up the mountain.",
                "Denis Villeneuve directed Blade Runner and Dune with massive scale.",
            ]
            clean_rows = []
            for idx, gt in enumerate(clean_tests, start=1):
                w = _synth_sapi_wav_16k(gt, tmp_dir / f"clean_{idx}.wav")
                pred, ms = _chat_audio(w, "Transcribe the speech accurately.")
                total_audio_calls += 1
                if _has_eot_leak(pred):
                    eot_leaks += 1
                wer = compute_wer(gt, pred)
                clean_rows.append({"id": f"clean_{idx}", "gt": gt, "pred": pred, "wer": wer, "eot_leak": _has_eot_leak(pred), "latency_ms": ms})
                print(f"  [CLEAN {idx}] WER={wer*100:.1f}% leak={_has_eot_leak(pred)} ({ms}ms) | {pred!r}", flush=True)
            results["clean_asr"] = clean_rows
            results["clean_asr_mean_wer"] = round(sum(r["wer"] for r in clean_rows) / len(clean_rows), 4)

            # 2. Noisy Mechanical-Keyboard Speech ASR (12 dB SNR)
            noisy_rows = []
            for idx, gt in enumerate(clean_tests[:2], start=1):
                w_noisy = _add_mechanical_keyboard_noise(tmp_dir / f"clean_{idx}.wav", tmp_dir / f"noisy_{idx}.wav", snr_db=12.0, seed=100 + idx)
                pred, ms = _chat_audio(w_noisy, "Transcribe the speech accurately.")
                total_audio_calls += 1
                if _has_eot_leak(pred):
                    eot_leaks += 1
                wer = compute_wer(gt, pred)
                noisy_rows.append({"id": f"noisy_mech_{idx}", "snr_db": 12.0, "gt": gt, "pred": pred, "wer": wer, "eot_leak": _has_eot_leak(pred), "latency_ms": ms})
                print(f"  [NOISY {idx}] WER={wer*100:.1f}% leak={_has_eot_leak(pred)} ({ms}ms) | {pred!r}", flush=True)
            results["noisy_mech_asr"] = noisy_rows
            results["noisy_mech_mean_wer"] = round(sum(r["wer"] for r in noisy_rows) / len(noisy_rows), 4)

            # 3. Direct Spoken Q&A (3 questions)
            qa_items = [
                ("qa_geo", "What is the capital city of Slovakia?", r"\bBratislava\b"),
                ("qa_math", "What is fourteen plus twenty three?", r"\b37\b|thirty[- ]seven"),
                ("qa_sci", "What planet is closest to the Sun?", r"\bMercury\b"),
            ]
            qa_rows = []
            for qid, q_text, q_pat in qa_items:
                w_qa = _synth_sapi_wav_16k(q_text, tmp_dir / f"{qid}.wav")
                qa_direct, qa_ms = _chat_audio(w_qa, "Listen to the spoken question and answer it directly.")
                total_audio_calls += 1
                if _has_eot_leak(qa_direct):
                    eot_leaks += 1
                ok = bool(re.search(q_pat, _strip_eot(qa_direct), flags=re.IGNORECASE))
                qa_rows.append({"id": qid, "gt_question": q_text, "direct_output": qa_direct, "direct_correct": ok, "eot_leak": _has_eot_leak(qa_direct), "latency_ms": qa_ms})
                print(f"  [QA {qid}] ok={ok} ({qa_ms}ms) | {qa_direct!r}", flush=True)
            results["audio_qa_probes"] = qa_rows
            results["audio_qa_direct_passed"] = sum(1 for r in qa_rows if r["direct_correct"])
            results["audio_qa_direct_total"] = len(qa_rows)

            # 4. Real Unseen Cached Clips (Czech + Ambient + Music)
            manifest = json.loads((EVAL_CLIPS_DIR / "manifest.json").read_text(encoding="utf-8"))
            cached_rows = []
            for fn, info in manifest.items():
                wav_p = EVAL_CLIPS_DIR / fn
                kind = info["kind"]
                if kind == "czech":
                    prompt = "Přepiš tuto mluvenou češtinu přesně."
                elif kind == "music":
                    prompt = "Describe the music, instruments, genre, and mood you hear."
                else:
                    prompt = "Describe all the sounds and events you hear in this audio."
                pred, ms = _chat_audio(wav_p, prompt, max_tokens=160)
                total_audio_calls += 1
                if _has_eot_leak(pred):
                    eot_leaks += 1
                row = {"file": fn, "kind": kind, "gt": info["gt"], "pred": pred, "eot_leak": _has_eot_leak(pred), "latency_ms": ms}
                if kind == "czech":
                    row["wer"] = compute_wer(info["gt"], pred)
                cached_rows.append(row)
                print(f"  [{kind.upper()} {fn}] ({ms}ms) GT={info['gt'][:65]!r} | PRED={pred[:110]!r}", flush=True)
            results["unseen_universal_probes"] = cached_rows

            # 5. Copper's Own Vault Audio (Phonograph #22 + Margot Conservatory Rain + Konrad Vespers Chime)
            vault_audio = [
                ("phonograph_22_blind_instrument", PANTHEON_DIR.parent / "_audio_library" / "visitor_tracks" / "visitor_20261225_copper_gemma4-26b_24k_the_blind_instrument.wav", 4.0, "Describe the music, instruments, tempo, and mood you hear."),
                ("margot_conservatory_rain", PANTHEON_DIR.parent / "_audio_library" / "visitor_tracks" / "visitor_20261219_margot_conservatory_rain_nocturne.wav", 4.0, "Describe the music, instruments, and mood you hear."),
                ("konrad_vespers_chime", PANTHEON_DIR.parent / "_data" / "wing1" / "konrad_vespers_chime.wav", 0.0, "Describe the sound you hear in this audio clip."),
            ]
            vault_rows = []
            for vid, src_p, off_s, prompt in vault_audio:
                if not src_p.is_file():
                    continue
                w_v = _trim_wav_to_16k_mono(src_p, tmp_dir / f"{vid}.wav", max_sec=12.0, offset_sec=off_s)
                pred, ms = _chat_audio(w_v, prompt, max_tokens=160)
                total_audio_calls += 1
                if _has_eot_leak(pred):
                    eot_leaks += 1
                vault_rows.append({"id": vid, "track": src_p.name, "pred": pred, "eot_leak": _has_eot_leak(pred), "latency_ms": ms})
                print(f"  [VAULT {vid}] ({ms}ms) | {pred!r}", flush=True)
            results["vault_audio_probes"] = vault_rows

            # 6. Vision Preservation Check
            im = Image.new("RGB", (256, 256), (245, 245, 245))
            dr = ImageDraw.Draw(im)
            dr.rectangle([25, 60, 115, 190], fill=(220, 40, 40))
            dr.ellipse([140, 60, 230, 190], fill=(30, 90, 220))
            ibuf = io.BytesIO()
            im.save(ibuf, format="PNG")
            vis_pred, vis_ms = _chat_vision(base64.b64encode(ibuf.getvalue()).decode("ascii"), "Describe the two colored shapes you see in one sentence.")
            results["vision_probe"] = {"pred": vis_pred, "latency_ms": vis_ms}
            print(f"  [VISION] ({vis_ms}ms) | {vis_pred!r}", flush=True)

            results["eot_leak_count"] = eot_leaks
            results["total_audio_calls"] = total_audio_calls
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force"],
            capture_output=True,
        )
        time.sleep(2.0)
        results["vram_after_mib"] = _vram_mib()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{args.tag}] DONE! EOT leaks={eot_leaks}/{total_audio_calls} | VRAM after={results['vram_after_mib']} MiB | Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
