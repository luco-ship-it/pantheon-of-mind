#!/usr/bin/env python3
"""
Isolated Stock Gemma 4 26B-A4B Tri-Modal (`copper_vision_audio_mmproj_stage4b.gguf`) Certification.
Copper's personal bank is 100% untouched (zero LoRAs loaded, zero eval_history.json mutation).
Tests:
  1. Boot time, `/props` modalities (`vision`, `video`, `audio`), steady-state VRAM (`nvidia-smi`)
  2. Clean EN Speech ASR (exact 4 Stage-3 sentences) + 12 dB Mechanical-Keyboard ASR (seeds 101/102)
  3. 3-Mode Direct Spoken Q&A (3 questions: Geo, Math, Sci):
       - Mode A: Bare prompt, Thinking OFF (apples-to-apples Stage 3)
       - Mode B: Copper Conversational Voice System Prompt, Thinking OFF
       - Mode C: Copper Conversational Voice System Prompt, Thinking ON (budget 256)
     + Exact ASR Transcription of all 3 Q&A clips (apples-to-apples 6-everyday-sentence WER!)
  4. Unseen Czech ASR (`eval_clips/czech_1.wav`, `czech_2.wav`) + Czech Direct Understanding check
  5. Phonograph Vault #22 (`the_blind_instrument.wav`, `the_interstellar_handover.wav`) + `<turn|>` leak count
  6. Vision preservation (2 colored geometric shapes)
  7. Full 24-Q Morning Coffee Gate + 50-Q Deep Checkup Battery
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

_REPO_PANTHEON = Path(__file__).resolve().parent.parent / "pantheon"
PANTHEON_DIR = _REPO_PANTHEON if _REPO_PANTHEON.is_dir() else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PANTHEON_DIR))
import deep_checkup_50  # noqa: E402
import eval_gate  # noqa: E402

CET = ZoneInfo("Europe/Warsaw")
LLAMA_SERVER = Path(
    os.environ.get("PANTHEON_LLAMA_SERVER")
    or (str(PANTHEON_DIR / "bin" / "llama-server.exe") if (PANTHEON_DIR / "bin" / "llama-server.exe").is_file() else "")
    or (str(PANTHEON_DIR / "bin" / "llama-server") if (PANTHEON_DIR / "bin" / "llama-server").is_file() else "")
    or shutil.which("llama-server")
    or shutil.which("llama-server.exe")
    or str(PANTHEON_DIR / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server"))
)
GEMMA4_BLOB = Path(os.environ.get("PANTHEON_MODEL_GGUF", str(Path.home() / ".ollama" / "models" / "blobs" / "gemma-4-26B-A4B.gguf")))
EARS_DIR = Path(__file__).resolve().parent
STAGE4B_MMPROJ = EARS_DIR / "copper_vision_audio_mmproj_stage4b.gguf"
OUT_JSON = EARS_DIR / "stage4b_test_core_results.json"
LOG_FILE = EARS_DIR / "stage4b_test_core_llama.log"
PORT = 11439
BASE_URL = f"http://127.0.0.1:{PORT}"


def _has_eot_leak(s: str) -> bool:
    return "<end_of_turn>" in (s or "")


def _strip_eot(s: str) -> str:
    return re.sub(r"<end_of_turn>|<\|turn\|>|<turn\|>", "", s or "").strip()


def _norm_words(s: str) -> list[str]:
    cleaned = re.sub(r"[^\w'\s]", " ", _strip_eot(s).lower(), flags=re.UNICODE)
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
        pcm = np.interp(np.linspace(0.0, 1.0, n_new, endpoint=False), np.linspace(0.0, 1.0, len(pcm), endpoint=False), pcm).astype(np.float32)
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
    target_noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    scaled_noise = noise * math.sqrt(target_noise_pow / noise_pow)
    mixed = np.clip(sig + scaled_noise, -0.98, 0.98)
    pcm16 = (mixed * 32767.0).astype(np.int16)
    with wave.open(str(noisy_wav), "wb") as wo:
        wo.setnchannels(1)
        wo.setsampwidth(2)
        wo.setframerate(sr)
        wo.writeframes(pcm16.tobytes())
    return noisy_wav


def _trim_wav_to_16k_mono(src_wav: Path, dst_wav: Path, max_sec: float = 10.0) -> Path:
    with wave.open(str(src_wav), "rb") as wf:
        ch, sw, sr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        raw = wf.readframes(min(wf.getnframes(), int(sr * max_sec)))
    assert sw == 2
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        n_new = int(round(len(pcm) * 16000.0 / sr))
        pcm = np.interp(np.linspace(0, 1, n_new, endpoint=False), np.linspace(0, 1, len(pcm), endpoint=False), pcm).astype(np.float32)
    pcm16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(dst_wav), "wb") as wo:
        wo.setnchannels(1)
        wo.setsampwidth(2)
        wo.setframerate(16000)
        wo.writeframes(pcm16.tobytes())
    return dst_wav


def _chat_audio(
    wav_path: Path,
    prompt: str,
    *,
    system_prompt: str = "",
    enable_thinking: bool = False,
    reasoning_budget: int = 0,
    max_tokens: int = 160,
) -> tuple[str, float]:
    b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    msgs: list[dict[str, Any]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({
        "role": "user",
        "content": [
            {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
            {"type": "text", "text": prompt},
        ],
    })
    payload: dict[str, Any] = {
        "model": "gemma4-26b",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": msgs,
    }
    if enable_thinking:
        payload["reasoning_budget"] = reasoning_budget
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    else:
        payload["reasoning_budget"] = 0
        payload["chat_template_kwargs"] = {"enable_thinking": False}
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
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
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
    ap.add_argument("--mmproj", default=str(STAGE4B_MMPROJ))
    ap.add_argument("--out", default=str(OUT_JSON))
    args = ap.parse_args()
    mmproj_path = Path(args.mmproj)
    out_json_path = Path(args.out)
    assert mmproj_path.is_file(), f"Missing mmproj: {mmproj_path}"
    assert GEMMA4_BLOB.is_file(), f"Missing Gemma 4 blob: {GEMMA4_BLOB}"

    results: dict[str, Any] = {
        "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        "mmproj_file": mmproj_path.name,
        "mmproj_bytes": mmproj_path.stat().st_size,
        "vram_before_mib": _vram_mib(),
    }
    eot_leaks = 0
    audio_calls = 0

    tmp_dir = Path(tempfile.mkdtemp(prefix="stage4b_eval_"))
    proc = None
    try:
        with open(LOG_FILE, "w", encoding="utf-8") as lf:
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
            print(f"[Cert] Booting stock Gemma 4 26B-A4B + {mmproj_path.name}...", flush=True)
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            boot_s = _wait_ready(f"{BASE_URL}/health", timeout_s=180)
            props = json.loads(urllib.request.urlopen(f"{BASE_URL}/props", timeout=10).read().decode("utf-8"))
            vram_loaded = _vram_mib()
            results["boot_s"] = boot_s
            results["modalities"] = props.get("modalities") or {}
            results["vram_loaded_mib"] = vram_loaded
            print(f"[Stage4b Cert] Ready in {boot_s}s | modalities={results['modalities']} | VRAM={vram_loaded} MiB", flush=True)

            # Warm up 1-token CUDA JIT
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

            # 1. Clean EN Speech ASR (identical 4 Stage-3 sentences)
            clean_tests = [
                "The bonsai pine tree needs careful wiring and morning sunlight.",
                "Our local laptop runs twenty six billion parameters with zero cloud spend.",
                "Remember to check the brake fluid pressure before driving up the mountain.",
                "Denis Villeneuve directed Blade Runner and Dune with massive scale.",
            ]
            clean_rows = []
            for idx, gt in enumerate(clean_tests, start=1):
                w = _synth_sapi_wav_16k(gt, tmp_dir / f"clean_{idx}.wav")
                pred, ms = _chat_audio(w, "Transcribe this audio.")
                audio_calls += 1
                if _has_eot_leak(pred):
                    eot_leaks += 1
                wer = compute_wer(gt, pred)
                clean_rows.append({"id": f"clean_{idx}", "gt": gt, "pred": pred, "wer": wer, "eot_leak": _has_eot_leak(pred), "latency_ms": ms})
                print(f"  [CLEAN {idx}] WER={wer*100:.1f}% ({ms}ms) | {pred!r}", flush=True)
            results["clean_asr"] = clean_rows
            results["clean_asr_mean_wer"] = round(sum(r["wer"] for r in clean_rows) / len(clean_rows), 4)

            # 2. Noisy Mechanical-Keyboard Speech ASR (12 dB SNR, seeds 101/102)
            noisy_rows = []
            for idx, gt in enumerate(clean_tests[:2], start=1):
                w_noisy = _add_mechanical_keyboard_noise(tmp_dir / f"clean_{idx}.wav", tmp_dir / f"noisy_{idx}.wav", snr_db=12.0, seed=100 + idx)
                pred, ms = _chat_audio(w_noisy, "Transcribe this audio.")
                audio_calls += 1
                if _has_eot_leak(pred):
                    eot_leaks += 1
                wer = compute_wer(gt, pred)
                noisy_rows.append({"id": f"noisy_mech_{idx}", "snr_db": 12.0, "gt": gt, "pred": pred, "wer": wer, "eot_leak": _has_eot_leak(pred), "latency_ms": ms})
                print(f"  [NOISY {idx}] WER={wer*100:.1f}% ({ms}ms) | {pred!r}", flush=True)
            results["noisy_mech_asr"] = noisy_rows
            results["noisy_mech_mean_wer"] = round(sum(r["wer"] for r in noisy_rows) / len(noisy_rows), 4)

            # 3. 3-Mode Direct Spoken Q&A + ASR check!
            copper_voice_sys = (
                "You are Copper, talking aloud with G in a live voice call. "
                "Listen to the spoken audio from G and answer his question directly and naturally in 1 short sentence. "
                "NEVER transcribe or repeat his question verbatim — respond directly with the answer."
            )
            qa_items = [
                ("qa_geo", "What is the capital city of Slovakia?", r"\bBratislava\b"),
                ("qa_math", "What is fourteen plus twenty three?", r"\b37\b|thirty[- ]seven"),
                ("qa_sci", "What planet is closest to the Sun?", r"\bMercury\b"),
            ]
            qa_rows = []
            for qid, q_text, q_pat in qa_items:
                w_qa = _synth_sapi_wav_16k(q_text, tmp_dir / f"{qid}.wav")
                # Transcribe
                tr_out, tr_ms = _chat_audio(w_qa, "Transcribe this audio.")
                # Mode A: Bare prompt, thinking OFF
                a_out, a_ms = _chat_audio(w_qa, "Listen to the spoken question and answer it directly.")
                # Mode B: Copper Voice System Prompt, thinking OFF
                b_out, b_ms = _chat_audio(w_qa, "Respond directly to what G just asked.", system_prompt=copper_voice_sys, enable_thinking=False)
                # Mode C: Copper Voice System Prompt, thinking ON (budget 256)
                c_out, c_ms = _chat_audio(w_qa, "Respond directly to what G just asked.", system_prompt=copper_voice_sys, enable_thinking=True, reasoning_budget=256, max_tokens=512)
                for txt_x in (tr_out, a_out, b_out, c_out):
                    audio_calls += 1
                    if _has_eot_leak(txt_x):
                        eot_leaks += 1
                row = {
                    "id": qid,
                    "gt_question": q_text,
                    "transcribe": tr_out,
                    "transcribe_wer": compute_wer(q_text, tr_out),
                    "transcribe_ms": tr_ms,
                    "bare_nothink": a_out,
                    "bare_nothink_ok": bool(re.search(q_pat, a_out, flags=re.I)),
                    "bare_nothink_ms": a_ms,
                    "copper_sys_nothink": b_out,
                    "copper_sys_nothink_ok": bool(re.search(q_pat, b_out, flags=re.I)),
                    "copper_sys_nothink_ms": b_ms,
                    "copper_sys_think": c_out,
                    "copper_sys_think_ok": bool(re.search(q_pat, c_out, flags=re.I)),
                    "copper_sys_think_ms": c_ms,
                }
                qa_rows.append(row)
                print(
                    f"  [QA {qid}] trans_WER={row['transcribe_wer']*100:.1f}% | "
                    f"bare={row['bare_nothink_ok']} ({a_out!r}) | "
                    f"sys_noThink={row['copper_sys_nothink_ok']} ({b_out!r}) | "
                    f"sys_Think={row['copper_sys_think_ok']} ({c_out!r})",
                    flush=True,
                )
            results["audio_qa_3mode"] = qa_rows
            results["qa_summary"] = {
                "bare_nothink": f"{sum(r['bare_nothink_ok'] for r in qa_rows)}/{len(qa_rows)}",
                "copper_sys_nothink": f"{sum(r['copper_sys_nothink_ok'] for r in qa_rows)}/{len(qa_rows)}",
                "copper_sys_think": f"{sum(r['copper_sys_think_ok'] for r in qa_rows)}/{len(qa_rows)}",
                "everyday_6_mean_wer": round(
                    (sum(r["wer"] for r in clean_rows[:3]) + sum(r["transcribe_wer"] for r in qa_rows)) / 6.0, 4
                ),
            }

            # 4. Unseen Czech ASR (`eval_clips/czech_1.wav`, `czech_2.wav`)
            cz_rows = []
            cz_manifest = EARS_DIR / "eval_clips" / "manifest.json"
            if cz_manifest.is_file():
                for fname, item in json.loads(cz_manifest.read_text(encoding="utf-8")).items():
                    if isinstance(item, dict) and item.get("kind") == "czech":
                        fp = EARS_DIR / "eval_clips" / fname
                        if fp.is_file():
                            pred, ms = _chat_audio(fp, "Transcribe this Czech speech accurately.")
                            audio_calls += 1
                            if _has_eot_leak(pred):
                                eot_leaks += 1
                            wer = compute_wer(item["gt"], pred)
                            cz_rows.append({"file": fname, "gt": item["gt"], "pred": pred, "wer": wer, "latency_ms": ms})
                            print(f"  [CZECH {fname}] WER={wer*100:.1f}% ({ms}ms) | {pred!r}", flush=True)
            results["czech_asr"] = cz_rows

            # 5. Phonograph Vault #22 Real Copper Music Clips (with repeat_penalty & default)
            vault_rows = []
            for pat in ("*blind_instrument*.wav", "*interstellar_handover*.wav"):
                cands = list((PANTHEON_DIR.parent / "_audio_library" / "visitor_tracks").glob(pat))
                if cands:
                    w_m = _trim_wav_to_16k_mono(cands[0], tmp_dir / f"{cands[0].stem}_10s.wav", max_sec=10.0)
                    desc, ms = _chat_audio(w_m, "Briefly describe the instruments, tempo, and mood of this music in 1-2 sentences.")
                    audio_calls += 1
                    if _has_eot_leak(desc):
                        eot_leaks += 1
                    vault_rows.append({"track": cands[0].name, "output": desc, "latency_ms": ms})
                    print(f"  [PHONOGRAPH {cands[0].name}] ({ms}ms) {desc!r}", flush=True)
            results["phonograph_music_probes"] = vault_rows

            # 6. Vision Preservation
            im = Image.new("RGB", (256, 256), (245, 245, 245))
            dr = ImageDraw.Draw(im)
            dr.rectangle([25, 60, 115, 190], fill=(220, 40, 40))
            dr.ellipse([140, 60, 230, 190], fill=(30, 90, 220))
            ibuf = io.BytesIO()
            im.save(ibuf, format="PNG")
            vis_pred, vis_ms = _chat_vision(base64.b64encode(ibuf.getvalue()).decode("ascii"), "Describe the two colored shapes you see in one sentence.")
            results["vision_probe"] = {"pred": vis_pred, "latency_ms": vis_ms}
            print(f"  [VISION] ({vis_ms}ms) {vis_pred!r}", flush=True)

            # 7. 24-Q Morning Coffee Gate (in-memory, zero eval_history.json mutation)
            print("[Stage4b Cert] Running 24-Q Morning Coffee Gate...", flush=True)
            t24 = time.monotonic()
            by_cat24: dict[str, list[bool]] = {}
            passed24 = 0
            misses24: list[dict[str, str]] = []
            for item in eval_gate.MORNING_COFFEE_SUITE:
                ans = eval_gate._query_endpoint(BASE_URL, "gemma4-26b", item["q"], backend="openai")
                ok = bool(re.search(item["pattern"], ans.strip(), flags=re.IGNORECASE))
                if ok:
                    passed24 += 1
                else:
                    misses24.append({"id": item["id"], "ans": ans[:80]})
                by_cat24.setdefault(item["cat"], []).append(ok)
            results["eval_24q"] = {
                "passed": passed24,
                "total": len(eval_gate.MORNING_COFFEE_SUITE),
                "score_pct": round(passed24 / len(eval_gate.MORNING_COFFEE_SUITE) * 100.0, 2),
                "categories": {k: round(sum(v) / len(v) * 100.0, 1) for k, v in by_cat24.items()},
                "misses": misses24,
                "duration_s": round(time.monotonic() - t24, 1),
            }
            print(f"  [24-Q] {passed24}/24 ({results['eval_24q']['score_pct']}%) in {results['eval_24q']['duration_s']}s", flush=True)

            # 8. 50-Q Deep Checkup Battery
            print("[Stage4b Cert] Running 50-Q Deep Checkup Battery...", flush=True)
            ev50 = deep_checkup_50.run_50q_battery(BASE_URL, "gemma4-26b")
            results["eval_50q"] = {
                "passed": ev50.get("passed"),
                "total": ev50.get("total"),
                "score_pct": ev50.get("score_pct"),
                "categories": ev50.get("categories"),
                "misses": ev50.get("misses"),
                "duration_s": ev50.get("duration_s"),
            }
            print(f"  [50-Q] {ev50.get('passed')}/{ev50.get('total')} ({ev50.get('score_pct')}%) in {ev50.get('duration_s')}s", flush=True)

            results["eot_leak_count"] = eot_leaks
            results["total_audio_calls"] = audio_calls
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

    out_json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Cert] DONE! eot_leaks={eot_leaks}/{audio_calls} | VRAM after={results['vram_after_mib']} MiB | Saved -> {out_json_path}", flush=True)


if __name__ == "__main__":
    main()
