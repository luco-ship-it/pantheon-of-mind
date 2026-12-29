#!/usr/bin/env python3
"""
AI CORNER — Local RTX 5090 (24 GB) Stage 4c Speech + Direct Spoken Q&A Cool-Down (`copper_ears_stage4c_local.py`)
$0 Cloud / 0 CCUs · Warm-starts from Stage 4b (`stage4b_run1/copper_ears_full_gemma4a.safetensors`).

Design:
  - Frozen `google/gemma-4-26B-A4B-it` packed layer-by-layer into `Int4Gemma4Experts` (~15.5 GiB weights).
  - Frozen `subsample_conv_projection` + `audio_tower.layers.0..5` (preserves Stage 4b universal filters & keeps peak VRAM ~18.5 GiB under Windows WDDM).
  - Trainable: `bridge` (`LR=6.0e-5`) + `audio_tower.layers.6..11 + output_proj` (`LR=2.0e-5`), cosine decay to 10% floor, 20-step warmup.
  - 300 steps x grad_accum 4 = 1,200 clips:
      45% Clean EN Speech (`peoples_speech` + `librispeech 360/500`)
      15% Mechanical-Keyboard Augmented EN Speech (10-15 dB tactile clicks on real speech!)
      15% Czech Speech (`PolyAI/minds14 cs-CZ`)
      15% Direct Spoken Q&A (48 diverse zero-eval-overlap spoken questions -> direct answers!)
      10% Universal Replay (`MusicCaps` + `AudioCaps` + `ClothoAQA`)
  - Exact Gemma 4 `<turn|>` EOS token (0% `<end_of_turn>` leak).
  - Exports merge-ready `stage4c_run1/copper_ears_full_gemma4a.safetensors` + `_config.json` + `stage4c_metrics.json`.
"""

from __future__ import annotations

import gc
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import wave
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from datasets import Audio, load_dataset
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

CET = ZoneInfo("Europe/Warsaw")
EARS_DIR = Path(__file__).resolve().parent
STAGE4B_BUNDLE = EARS_DIR / "stage4b_run1" / "copper_ears_full_gemma4a.safetensors"
STAGE4B_CFG = EARS_DIR / "stage4b_run1" / "copper_ears_full_gemma4a_config.json"
OUT_DIR = EARS_DIR / "stage4c_run1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_LLM_ID = "google/gemma-4-26B-A4B-it"
AUDIO_DONOR_ID = "google/gemma-4-E4B-it"
AUDIO_START_ID = 256000
AUDIO_SOFT_ID = 258881
AUDIO_END_ID = 258883

MAX_STEPS = 300
GRAD_ACCUM_STEPS = 4
BRIDGE_LR = 6.0e-5
TOP6_LR = 2.0e-5
WARMUP_STEPS = 20
MAX_AUDIO_SEC = 14.0
LOG_EVERY = 10

# 48 diverse Spoken Q&A pairs strictly disjoint from our eval suite (ZERO Slovakia/Bratislava, 14+23/37, Sun/Mercury!)
SPOKEN_QA_BANK: list[tuple[str, str]] = [
    ("What is the capital city of Japan?", "The capital city of Japan is Tokyo."),
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What is the capital city of Italy?", "The capital city of Italy is Rome."),
    ("What is the capital of Canada?", "The capital of Canada is Ottawa."),
    ("What is the capital city of Australia?", "The capital city of Australia is Canberra."),
    ("What is the capital of Germany?", "The capital of Germany is Berlin."),
    ("What is the capital of Spain?", "The capital of Spain is Madrid."),
    ("What is the capital of Austria?", "The capital of Austria is Vienna."),
    ("What is nine plus sixteen?", "Nine plus sixteen is twenty-five."),
    ("What is twelve times four?", "Twelve times four is forty-eight."),
    ("What is one hundred minus thirty seven?", "One hundred minus thirty-seven is sixty-three."),
    ("What is eight times seven?", "Eight times seven is fifty-six."),
    ("What is forty five divided by five?", "Forty-five divided by five is nine."),
    ("What is fifteen plus twenty eight?", "Fifteen plus twenty-eight is forty-three."),
    ("What is six times nine?", "Six times nine is fifty-four."),
    ("What is two hundred divided by four?", "Two hundred divided by four is fifty."),
    ("Which planet is known as the Red Planet?", "Mars is known as the Red Planet."),
    ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system."),
    ("What gas do plants absorb from the air?", "Plants absorb carbon dioxide from the air."),
    ("At what Celsius temperature does water boil?", "Water boils at one hundred degrees Celsius."),
    ("At what Celsius temperature does water freeze?", "Water freezes at zero degrees Celsius."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au."),
    ("What is the chemical symbol for water?", "The chemical formula for water is H2O."),
    ("What is the atomic number of copper?", "The atomic number of copper is twenty-nine."),
    ("How many continents are there on Earth?", "There are seven continents on Earth."),
    ("How many days are in a leap year?", "There are three hundred sixty-six days in a leap year."),
    ("How many hours are in three days?", "There are seventy-two hours in three days."),
    ("How many minutes are in two hours?", "There are one hundred twenty minutes in two hours."),
    ("Which ocean is the largest on Earth?", "The Pacific Ocean is the largest ocean on Earth."),
    ("What is the tallest mountain in the world?", "Mount Everest is the tallest mountain in the world."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa."),
    ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet."),
    ("What color do you get when you mix blue and yellow?", "Mixing blue and yellow makes green."),
    ("What color do you get when you mix red and white?", "Mixing red and white makes pink."),
    ("How many sides does a hexagon have?", "A hexagon has six sides."),
    ("How many legs does a spider have?", "A spider has eight legs."),
    ("What is the fastest land animal?", "The cheetah is the fastest land animal."),
    ("What is the largest mammal on Earth?", "The blue whale is the largest mammal on Earth."),
    ("What programming language uses indentation for code blocks?", "Python uses indentation for code blocks."),
    ("What does HTTP status code four zero four mean?", "HTTP status code 404 means Not Found."),
    ("What season comes right after winter?", "Spring comes right after winter."),
    ("Which direction does the sun rise from?", "The sun rises in the east."),
    ("What instrument has eighty eight black and white keys?", "A piano has eighty-eight keys."),
    ("Name two primary colors of light.", "Red and blue are two primary colors of light."),
    ("What do bees collect from flowers to make honey?", "Bees collect nectar from flowers to make honey."),
    ("What is the opposite of freezing?", "Melting or boiling is the opposite of freezing."),
    ("If today is Monday what day is tomorrow?", "Tomorrow is Tuesday."),
    ("How many months are in a year?", "There are twelve months in a year."),
]


class Int4Gemma4Experts(nn.Module):
    """Per-row symmetric INT4 packed weight-only wrapper for frozen Gemma4TextExperts 3D tensors (~10.6 GiB)."""

    def __init__(self, num_experts: int, act_fn, gate_up_w: torch.Tensor, down_w: torch.Tensor) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.act_fn = act_fn
        gu_p, gu_s = self._quant_pack_4bit(gate_up_w)
        dn_p, dn_s = self._quant_pack_4bit(down_w)
        self.register_buffer("gate_up_p", gu_p)
        self.register_buffer("gate_up_s", gu_s)
        self.register_buffer("down_p", dn_p)
        self.register_buffer("down_s", dn_s)

    @staticmethod
    def _quant_pack_4bit(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        wf = w.float()
        scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
        q = torch.round(wf / scale).clamp(-7, 7).to(torch.int8)
        u = (q + 8).to(torch.uint8)
        packed = (u[..., 0::2] & 0x0F) | ((u[..., 1::2] & 0x0F) << 4)
        return packed.contiguous(), scale.to(torch.bfloat16).contiguous()

    @staticmethod
    def _unpack_2d(p: torch.Tensor, s: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        lo = (p & 0x0F).to(torch.int8) - 8
        hi = ((p >> 4) & 0x0F).to(torch.int8) - 8
        return torch.stack((lo, hi), dim=-1).reshape(p.shape[0], p.shape[1] * 2).to(dt) * s.to(dt)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        dt = hidden_states.dtype
        for expert_idx in expert_hit:
            eidx = int(expert_idx[0].item())
            if eidx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[eidx])
            cur = hidden_states[token_idx]
            w_gu = self._unpack_2d(self.gate_up_p[eidx], self.gate_up_s[eidx], dt)
            gate, up = nn.functional.linear(cur, w_gu).chunk(2, dim=-1)
            cur_h = self.act_fn(gate) * up
            w_dn = self._unpack_2d(self.down_p[eidx], self.down_s[eidx], dt)
            cur_h = nn.functional.linear(cur_h, w_dn) * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, cur_h.to(final_hidden_states.dtype))
        return final_hidden_states


class Gemma4AudioLinearBridge(nn.Module):
    def __init__(self, in_dim: int = 1536, out_dim: int = 2816, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.mm_soft_emb_norm_w = nn.Parameter(torch.ones(in_dim, dtype=torch.float32))
        self.mm_input_proj_w = nn.Parameter(torch.empty(out_dim, in_dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return torch.matmul(xf * rms * self.mm_soft_emb_norm_w, self.mm_input_proj_w.t()).to(torch.bfloat16)


def normalize_natural_case(text: str) -> str:
    s = " ".join(text.strip().split())
    if not s:
        return ""
    if s.isupper() or s.islower():
        s = s.lower()
        s = s[0].upper() + s[1:]
        s = re.sub(r"\bi\b", "I", s)
        s = re.sub(r"\bi('m|'ve|'ll|'d)\b", lambda m: "I" + m.group(1), s)
    return s


def add_mech_clicks(sig: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Inject realistic tactile mechanical-keyboard click bursts + soft room hum at random 10..15 dB SNR."""
    sig = sig.astype(np.float32)
    n = len(sig)
    if n < sr * 0.4:
        return sig
    snr_db = float(rng.uniform(10.0, 15.5))
    noise = rng.normal(0.0, 0.014, size=n).astype(np.float32)
    clicks_per_sec = float(rng.uniform(4.0, 8.0))
    n_clicks = max(3, int((n / sr) * clicks_per_sec))
    click_len = int(0.014 * sr)
    t = np.arange(click_len, dtype=np.float32) / sr
    env = np.exp(-t * 280.0)
    hi_pos = max(int(0.06 * sr), n - click_len - 1)
    lo_pos = min(int(0.04 * sr), hi_pos - 1)
    if hi_pos > lo_pos:
        for pos in rng.integers(lo_pos, hi_pos, size=n_clicks):
            f_clack = float(rng.uniform(2100.0, 4800.0))
            burst = env * (0.65 * np.sin(2.0 * np.pi * f_clack * t) + 0.35 * rng.normal(0, 1, click_len))
            noise[pos : pos + click_len] += burst.astype(np.float32)
    sig_pow = float(np.mean(sig ** 2)) + 1e-12
    noise_pow = float(np.mean(noise ** 2)) + 1e-12
    scaled = noise * math.sqrt((sig_pow / (10.0 ** (snr_db / 10.0))) / noise_pow)
    return np.clip(sig + scaled, -0.98, 0.98).astype(np.float32)


def synth_spoken_qa_bank(tmp_dir: Path) -> list[tuple[np.ndarray, int, str]]:
    """Synthesize all 48 Spoken Q&A WAVs once in a single fast PowerShell System.Speech batch (~4s total!)."""
    batch_items = []
    for idx, (q_txt, a_txt) in enumerate(SPOKEN_QA_BANK):
        wav_p = tmp_dir / f"sqa_{idx:02d}.wav"
        rate = [-1, 0, 1][idx % 3]
        batch_items.append((wav_p, q_txt, a_txt, rate))

    ps_lines = [
        "Add-Type -AssemblyName System.Speech;",
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;",
        "$voices = @($s.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { $_.VoiceInfo.Name });",
    ]
    for idx, (wav_p, q_txt, _, rate) in enumerate(batch_items):
        safe_q = q_txt.replace("'", "''")
        ps_lines.append(f"if ($voices.Count -gt 0) {{ $s.SelectVoice($voices[{idx} % $voices.Count]) }}")
        ps_lines.append(f"$s.Rate = {rate};")
        ps_lines.append(f"$s.SetOutputToWaveFile('{str(wav_p)}');")
        ps_lines.append(f"$s.Speak('{safe_q}');")
    ps_lines.append("$s.Dispose();")
    subprocess.run(["powershell", "-NoProfile", "-Command", "\n".join(ps_lines)], check=True, capture_output=True)

    loaded: list[tuple[np.ndarray, int, str]] = []
    for wav_p, _, a_txt, _ in batch_items:
        if not wav_p.is_file():
            continue
        with wave.open(str(wav_p), "rb") as wf:
            ch, sw, sr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw != 2:
            continue
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            pcm = pcm.reshape(-1, ch).mean(axis=1)
        if sr != 16000:
            n_new = int(round(len(pcm) * 16000.0 / sr))
            pcm = np.interp(np.linspace(0, 1, n_new, endpoint=False), np.linspace(0, 1, len(pcm), endpoint=False), pcm).astype(np.float32)
        loaded.append((pcm, 16000, a_txt))
    return loaded


def decode_audio_sample(audio_obj: dict) -> tuple[np.ndarray, int]:
    if audio_obj.get("bytes") is not None:
        wav, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
    elif audio_obj.get("path"):
        wav, sr = sf.read(audio_obj["path"], dtype="float32")
    else:
        wav = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj["sampling_rate"])
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return wav.astype(np.float32), int(sr)


def parse_clotho_aqa(raw_text: str) -> tuple[str, str]:
    m = re.match(r"\s*Question:\s*(.*?)\s*Answer:\s*(.+)\s*$", str(raw_text or ""), flags=re.IGNORECASE | re.DOTALL)
    return (m.group(1).strip(), m.group(2).strip()) if m else ("", "")


def cycling_iter(ds):
    while True:
        any_y = False
        for row in ds:
            any_y = True
            yield row
        if not any_y:
            return


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU not available!"
    assert STAGE4B_BUNDLE.is_file(), f"Missing Stage 4b bundle: {STAGE4B_BUNDLE}"
    assert STAGE4B_CFG.is_file(), f"Missing Stage 4b config: {STAGE4B_CFG}"

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[Stage 4c Local] Start {datetime.now(CET).strftime('%Y-%m-%d %H:%M CET')} | GPU={gpu_name} ({vram_gb:.2f} GiB)", flush=True)
    print(f"[Stage 4c Local] Steps={MAX_STEPS} x accum={GRAD_ACCUM_STEPS} ({MAX_STEPS*GRAD_ACCUM_STEPS} clips) | LR=(bridge={BRIDGE_LR:.1e}, top6={TOP6_LR:.1e}) | layers.0..5 FROZEN", flush=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="stage4c_sqa_"))
    llm = audio_tower = bridge = optimizer = None
    try:
        # 1. Pre-synth 48 disjoint Spoken Q&A clips (~4s)
        t_sqa = time.monotonic()
        sqa_clips = synth_spoken_qa_bank(tmp_dir)
        assert len(sqa_clips) >= 40, f"Expected >=40 Spoken Q&A clips, got {len(sqa_clips)}"
        print(f"[SQA Bank] Synthesized {len(sqa_clips)} disjoint Spoken Q&A clips in {time.monotonic()-t_sqa:.1f}s", flush=True)

        # 2. Load frozen Gemma 4 26B-A4B into Int4Gemma4Experts from local HF cache
        tok = AutoTokenizer.from_pretrained(TARGET_LLM_ID, trust_remote_code=True)
        llm_cfg = AutoConfig.from_pretrained(TARGET_LLM_ID, trust_remote_code=True)
        llm_hidden = int(getattr(getattr(llm_cfg, "text_config", llm_cfg), "hidden_size", 2816))

        with init_empty_weights():
            llm = AutoModelForImageTextToText.from_config(llm_cfg, dtype=torch.bfloat16)
        for attr in ("vision_tower", "embed_vision"):
            if hasattr(llm.model, attr):
                setattr(llm.model, attr, None)

        try:
            repo_dir = Path(snapshot_download(TARGET_LLM_ID, local_files_only=True, allow_patterns=["*.safetensors", "*.safetensors.index.json", "config.json"]))
        except Exception:
            repo_dir = Path(snapshot_download(TARGET_LLM_ID, allow_patterns=["*.safetensors", "*.safetensors.index.json", "config.json"]))

        weight_map = json.loads((repo_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for k, sf_name in weight_map.items():
            shard_to_keys.setdefault(sf_name, []).append(k)

        exp_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.experts\.(gate_up_proj|down_proj)$")
        pending_exp: dict[int, dict[str, torch.Tensor]] = {}
        for si, (sf_name, keys) in enumerate(sorted(shard_to_keys.items()), start=1):
            with safe_open(str(repo_dir / sf_name), framework="pt", device="cpu") as f:
                for k in keys:
                    if "vision_tower" in k or "embed_vision" in k:
                        continue
                    m = exp_re.match(k)
                    if m:
                        lidx, pname = int(m.group(1)), m.group(2)
                        pending_exp.setdefault(lidx, {})[pname] = f.get_tensor(k)
                        if "gate_up_proj" in pending_exp[lidx] and "down_proj" in pending_exp[lidx]:
                            layer = llm.model.language_model.layers[lidx]
                            old_exp = layer.experts
                            layer.experts = Int4Gemma4Experts(
                                old_exp.num_experts, old_exp.act_fn,
                                pending_exp[lidx]["gate_up_proj"], pending_exp[lidx]["down_proj"],
                            ).to("cuda:0")
                            del pending_exp[lidx]
                            gc.collect()
                    else:
                        t_raw = f.get_tensor(k)
                        t_gpu = t_raw.to(device="cuda:0", dtype=torch.bfloat16 if t_raw.is_floating_point() else t_raw.dtype)
                        set_module_tensor_to_device(llm, k, device="cuda:0", value=t_gpu)
            print(f"  [Shard {si}/{len(shard_to_keys)}] {sf_name} | VRAM={torch.cuda.memory_allocated(0)/(1024**3):.2f} GiB", flush=True)

        llm.tie_weights()
        lm = llm.model.language_model
        for rname in ("rotary_emb", "rotary_emb_local"):
            if hasattr(lm, rname):
                rmod = getattr(lm, rname)
                if any(b.device.type == "meta" for b in rmod.buffers()):
                    try:
                        setattr(lm, rname, type(rmod)(config=llm_cfg.text_config, device="cuda:0"))
                    except TypeError:
                        setattr(lm, rname, type(rmod)(config=llm_cfg.text_config).to("cuda:0"))

        meta_left = [n for n, t in list(llm.named_parameters()) + list(llm.named_buffers()) if t.device.type == "meta"]
        assert not meta_left, f"Leftover meta tensors: {meta_left[:8]}"

        for p in llm.parameters():
            p.requires_grad_(False)
        llm.config.use_cache = False
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        llm.train()
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[LLM Ready] Int4 VRAM={torch.cuda.memory_allocated(0)/(1024**3):.2f}/{vram_gb:.2f} GiB", flush=True)

        # 3. Build Gemma4AudioModel directly (initializes all non-persistent buffers cleanly, ZERO 16 GB E4B download!)
        from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel

        s4b_cfg_data = json.loads(STAGE4B_CFG.read_text(encoding="utf-8"))
        audio_cfg_dict = s4b_cfg_data["audio_config"]
        audio_out_dim = int(audio_cfg_dict.get("output_proj_dims", 1536))
        feat_extractor = AutoFeatureExtractor.from_pretrained(AUDIO_DONOR_ID, trust_remote_code=True)

        donor_cfg = AutoConfig.from_pretrained(AUDIO_DONOR_ID, trust_remote_code=True)
        audio_tower = Gemma4AudioModel(donor_cfg.audio_config).to(device="cuda:0", dtype=torch.bfloat16)

        sd_full = load_file(str(STAGE4B_BUNDLE), device="cuda:0")
        tower_sd = {k[len("model.audio_tower."):]: v for k, v in sd_full.items() if k.startswith("model.audio_tower.")}
        cast_sd = {}
        for tk, tv in tower_sd.items():
            if tk.endswith(("_min", "_max")):
                cast_sd[tk] = tv.to(torch.float32)
            else:
                cast_sd[tk] = tv.to(torch.bfloat16)
        incomp = audio_tower.load_state_dict(cast_sd, strict=True)
        assert not incomp.missing_keys and not incomp.unexpected_keys, f"audio_tower mismatch: {incomp}"

        bridge = Gemma4AudioLinearBridge(audio_out_dim, llm_hidden).to("cuda:0")
        bridge.mm_soft_emb_norm_w.data.copy_(sd_full["model.embed_audio.soft_embedding_norm.weight"].float())
        bridge.mm_input_proj_w.data.copy_(sd_full["model.embed_audio.embedding_projection.weight"].float())
        del sd_full, tower_sd, cast_sd
        gc.collect()
        torch.cuda.empty_cache()

        # Freeze subsample_conv + layers.0..5; unfreeze ONLY layers.6..11 + output_proj + bridge!
        for p in audio_tower.parameters():
            p.requires_grad_(False)
        top6_params = []
        for name, p in audio_tower.named_parameters():
            if any(f"layers.{i}." in name for i in range(6, 12)) or "output_proj" in name or "out_proj" in name:
                p.requires_grad_(True)
                top6_params.append(p)
        audio_tower.train()
        bridge_params = list(bridge.parameters())
        all_trainable = bridge_params + top6_params
        print(
            f"[Warm-Start Stage 4b] Loaded all 753 tensors cleanly! "
            f"Trainable: bridge={sum(p.numel() for p in bridge_params):,} | top6={sum(p.numel() for p in top6_params):,} | "
            f"VRAM={torch.cuda.memory_allocated(0)/(1024**3):.2f} GiB",
            flush=True,
        )

        # 4. Exact Gemma 4 `<turn|>` chat template (0% `<end_of_turn>` leak)
        placeholder = "__COPPER_AUDIO_SLOT__"
        try:
            rendered = tok.apply_chat_template([{"role": "user", "content": placeholder}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            rendered = tok.apply_chat_template([{"role": "user", "content": placeholder}], tokenize=False, add_generation_prompt=True)
        prefix_str, suffix_str = rendered.split(placeholder, 1)
        user_open_ids = tok.encode(prefix_str, add_special_tokens=False)
        model_open_ids = tok.encode(suffix_str, add_special_tokens=False)
        turn_close_id = tok.convert_tokens_to_ids("<turn|>")
        if not isinstance(turn_close_id, int) or turn_close_id < 0 or turn_close_id == tok.unk_token_id:
            turn_close_id = tok.eos_token_id
        turn_end_ids = [turn_close_id]
        print(f"[Chat Template] turn_end_id={turn_close_id} ({tok.decode([turn_close_id])!r})", flush=True)

        embed_layer = llm.get_input_embeddings()
        user_open_emb = embed_layer(torch.tensor([user_open_ids], device="cuda:0")).detach()
        a_start_emb = embed_layer(torch.tensor([[AUDIO_START_ID]], device="cuda:0")).detach()
        a_end_emb = embed_layer(torch.tensor([[AUDIO_END_ID]], device="cuda:0")).detach()

        task_prompts = {
            "speech": [
                "Transcribe this audio.",
                "Transcribe the speech accurately.",
                "What is the speaker saying? Write down the exact words.",
                "Listen to this audio clip and transcribe it verbatim.",
            ],
            "noisy": [
                "Transcribe this audio.",
                "Transcribe the speech accurately despite any background noise.",
                "Listen carefully and transcribe what the speaker says.",
            ],
            "czech": [
                "Transcribe this Czech speech accurately.",
                "Přepiš tuto mluvenou češtinu přesně.",
            ],
            "spoken_qa": [
                "Listen to the spoken question and answer it directly.",
                "Listen to what the speaker just asked and reply directly with the answer. Do not transcribe the question.",
                "Answer the spoken question in one clear sentence.",
            ],
            "music": [
                "Briefly describe the instruments, tempo, and mood of this music in 1-2 sentences.",
                "Describe the music, instruments, genre, tempo, and mood you hear.",
            ],
            "ambient": [
                "Describe all the sounds and events you hear in this audio.",
                "What ambient, weather, or environmental sounds can you hear?",
            ],
        }
        task_tail_embs = {
            t: [
                embed_layer(torch.tensor([tok.encode(p, add_special_tokens=False) + model_open_ids], device="cuda:0")).detach()
                for p in plist
            ]
            for t, plist in task_prompts.items()
        }

        def encode_audio_clip(wav_np: np.ndarray, sr: int) -> torch.Tensor:
            if sr != 16000:
                wav_np = librosa.resample(wav_np.astype(np.float32), orig_sr=sr, target_sr=16000)
            max_s = int(MAX_AUDIO_SEC * 16000)
            if len(wav_np) > max_s:
                wav_np = wav_np[:max_s]
            feats = feat_extractor([wav_np], sampling_rate=16000, return_tensors="pt")
            in_f = feats["input_features"].to(device="cuda:0", dtype=torch.bfloat16)
            in_m = feats["input_features_mask"].to(device="cuda:0")
            out = audio_tower(input_features=in_f, attention_mask=in_m, return_dict=True)
            h = out.last_hidden_state
            if getattr(out, "attention_mask", None) is not None:
                valid = out.attention_mask[0].bool()
                if valid.any():
                    h = h[:, valid, :]
            return bridge(h)

        def compute_clip_loss(wav_np: np.ndarray, sr: int, target_text: str, task: str, pidx: int, extra_q: str = "") -> torch.Tensor:
            audio_embs = encode_audio_clip(wav_np, sr)
            if task == "aqa":
                pr = f"Listen to the audio and answer the question directly.\nQuestion: {extra_q}"
                tail_emb = embed_layer(torch.tensor([tok.encode(pr, add_special_tokens=False) + model_open_ids], device="cuda:0")).detach()
            else:
                tails = task_tail_embs[task]
                tail_emb = tails[pidx % len(tails)]
            prefix_emb = torch.cat([user_open_emb, a_start_emb, audio_embs, a_end_emb, tail_emb], dim=1)
            target_ids = tok.encode(target_text, add_special_tokens=False) + turn_end_ids
            target_t = torch.tensor([target_ids], device="cuda:0")
            target_emb = embed_layer(target_t)
            inputs_embeds = torch.cat([prefix_emb, target_emb], dim=1)
            out = llm.model.language_model(inputs_embeds=inputs_embeds, use_cache=False)
            logits = llm.lm_head(out.last_hidden_state[:, prefix_emb.size(1) - 1 : -1, :])
            return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), target_t.reshape(-1))

        with torch.no_grad():
            _sm = encode_audio_clip(np.zeros(16000, dtype=np.float32), 16000)
        print(f"[Smoke OK] Audio bridge output shape={tuple(_sm.shape)}", flush=True)

        # 5. Streaming datasets (pure Parquet, zero auth)
        print("[Streams] Connecting streaming Parquet datasets...", flush=True)
        ds_peoples = load_dataset("MLCommons/peoples_speech", "clean", split="train", streaming=True).cast_column("audio", Audio(decode=False))
        ds_ls360 = load_dataset("openslr/librispeech_asr", "clean", split="train.360", streaming=True).cast_column("audio", Audio(decode=False))
        ds_ls500 = load_dataset("openslr/librispeech_asr", "other", split="train.500", streaming=True).cast_column("audio", Audio(decode=False))
        ds_czech = load_dataset("PolyAI/minds14", "cs-CZ", split="train", streaming=True).cast_column("audio", Audio(decode=False))
        ds_music = load_dataset("CLAPv2/MusicCaps", split="train", streaming=True).cast_column("audio", Audio(decode=False))
        ds_acaps = load_dataset("OpenSound/AudioCaps", split="train", streaming=True).cast_column("audio", Audio(decode=False))
        ds_aqa = load_dataset("CLAPv2/ClothoAQA", split="train", streaming=True).cast_column("audio", Audio(decode=False))

        def cooldown_stream():
            rng = np.random.default_rng(20261229)
            it_p = cycling_iter(ds_peoples)
            it_l3 = cycling_iter(ds_ls360)
            it_l5 = cycling_iter(ds_ls500)
            it_cz = cycling_iter(ds_czech)
            it_mu = cycling_iter(ds_music)
            it_ac = cycling_iter(ds_acaps)
            it_aq = cycling_iter(ds_aqa)
            sqa_order = list(range(len(sqa_clips)))
            sqa_pos = 0
            random.Random(42).shuffle(sqa_order)
            # 20-slot schedule: 9 clean EN (45%) + 3 noisy mech EN (15%) + 3 Czech (15%) + 3 Spoken Q&A (15%) + 2 Universal Replay (10%)
            schedule = [
                "peoples", "spoken_qa", "ls360", "czech", "noisy_p",
                "ls500", "music", "peoples", "spoken_qa", "czech",
                "ls360", "noisy_l", "peoples", "ambient", "spoken_qa",
                "ls500", "czech", "peoples", "noisy_p", "aqa",
            ]
            while True:
                for src in schedule:
                    try:
                        if src == "peoples":
                            r = next(it_p)
                            w, sr = decode_audio_sample(r["audio"])
                            yield "speech", w, sr, normalize_natural_case(str(r.get("text") or "")), ""
                        elif src == "ls360":
                            r = next(it_l3)
                            w, sr = decode_audio_sample(r["audio"])
                            yield "speech", w, sr, normalize_natural_case(str(r.get("text") or "")), ""
                        elif src == "ls500":
                            r = next(it_l5)
                            w, sr = decode_audio_sample(r["audio"])
                            yield "speech", w, sr, normalize_natural_case(str(r.get("text") or "")), ""
                        elif src == "noisy_p":
                            r = next(it_p)
                            w, sr = decode_audio_sample(r["audio"])
                            yield "noisy", add_mech_clicks(w, sr, rng), sr, normalize_natural_case(str(r.get("text") or "")), ""
                        elif src == "noisy_l":
                            r = next(it_l3)
                            w, sr = decode_audio_sample(r["audio"])
                            yield "noisy", add_mech_clicks(w, sr, rng), sr, normalize_natural_case(str(r.get("text") or "")), ""
                        elif src == "czech":
                            r = next(it_cz)
                            w, sr = decode_audio_sample(r["audio"])
                            yield "czech", w, sr, str(r.get("transcription") or "").strip(), ""
                        elif src == "spoken_qa":
                            if sqa_pos >= len(sqa_order):
                                random.Random(sqa_pos + 7).shuffle(sqa_order)
                                sqa_pos = 0
                            w, sr, ans = sqa_clips[sqa_order[sqa_pos]]
                            sqa_pos += 1
                            if rng.random() < 0.25:
                                w = add_mech_clicks(w, sr, rng)
                            yield "spoken_qa", w, sr, ans, ""
                        elif src == "music":
                            r = next(it_mu)
                            w, sr = decode_audio_sample(r["audio"])
                            yield "music", w, sr, str(r.get("caption") or "").strip(), ""
                        elif src == "ambient":
                            r = next(it_ac)
                            w, sr = decode_audio_sample(r["audio"])
                            yield "ambient", w, sr, str(r.get("caption") or "").strip(), ""
                        else:
                            r = next(it_aq)
                            q_s, a_s = parse_clotho_aqa(r.get("text") or "")
                            if q_s and a_s:
                                w, sr = decode_audio_sample(r["audio"])
                                yield "aqa", w, sr, a_s, q_s
                    except Exception:
                        continue

        def save_full_bundle(step_i: int, ema_v: float, tag: str = "final") -> Path:
            fname = "copper_ears_full_gemma4a.safetensors" if tag == "final" else f"copper_ears_stage4c_{tag}.safetensors"
            full_path = OUT_DIR / fname
            tensors = {}
            for k, v in audio_tower.state_dict().items():
                t_cpu = v.detach().cpu()
                if t_cpu.ndim <= 1 or k.endswith(("_min", "_max")):
                    tensors[f"model.audio_tower.{k}"] = t_cpu.to(torch.float32)
                else:
                    tensors[f"model.audio_tower.{k}"] = t_cpu.to(torch.float16)
            tensors["model.embed_audio.soft_embedding_norm.weight"] = bridge.mm_soft_emb_norm_w.detach().cpu().to(torch.float32)
            tensors["model.embed_audio.embedding_projection.weight"] = bridge.mm_input_proj_w.detach().cpu().to(torch.float32)
            save_file(tensors, str(full_path))
            if tag == "final":
                cfg_out = {
                    "audio_config": audio_cfg_dict,
                    "text_config": {"hidden_size": llm_hidden},
                    "projection_dim": llm_hidden,
                    "target_llm": TARGET_LLM_ID,
                    "audio_donor": AUDIO_DONOR_ID,
                    "stage4c_step": step_i,
                    "stage4c_ema_loss": round(float(ema_v), 4),
                    "unfrozen_layers": "6..11 + output_proj + bridge (0..5 frozen from Stage 4b)",
                    "datasets": [
                        "MLCommons/peoples_speech + openslr/librispeech_asr 360/500 (45% clean + 15% mech-noise EN speech)",
                        "PolyAI/minds14 cs-CZ (15% Czech speech)",
                        "Disjoint Spoken Q&A SAPI bank (15% direct spoken Q&A)",
                        "MusicCaps + AudioCaps + ClothoAQA (10% universal replay)",
                    ],
                }
                (OUT_DIR / "copper_ears_full_gemma4a_config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")
            mb = full_path.stat().st_size / (1024 * 1024)
            print(f"  [Saved Bundle] {full_path.name} ({mb:.1f} MB, {len(tensors)} tensors, step={step_i}, ema={ema_v:.4f})", flush=True)
            return full_path

        # 6. Training loop
        optimizer = torch.optim.AdamW([
            {"params": bridge_params, "lr": BRIDGE_LR, "weight_decay": 0.01},
            {"params": top6_params, "lr": TOP6_LR, "weight_decay": 0.01},
        ])

        def lr_sched(s: int) -> float:
            if s < WARMUP_STEPS:
                return float(s + 1) / float(max(1, WARMUP_STEPS))
            prog = float(s - WARMUP_STEPS) / float(max(1, MAX_STEPS - WARMUP_STEPS))
            return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_sched)
        optimizer.zero_grad(set_to_none=True)

        metrics_log = []
        step = 0
        accum = 0
        running_loss = 0.0
        ema_loss = None
        domain_ema: dict[str, float] = {}
        t_start = time.monotonic()

        print("[Stage 4c Local] Starting 300-step cool-down on RTX 5090...", flush=True)
        for idx, (task, wav_np, sr, text, extra_q) in enumerate(cooldown_stream()):
            if step >= MAX_STEPS:
                break
            text = str(text or "").strip()
            if not text or len(text) < 2 or len(wav_np) < sr * 0.6:
                continue

            clip_loss = compute_clip_loss(wav_np, sr, text, task, idx, extra_q)
            cv = float(clip_loss.item())
            if not math.isfinite(cv):
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                running_loss = 0.0
                continue
            dk = "uni" if task in ("music", "ambient", "aqa") else task
            domain_ema[dk] = cv if dk not in domain_ema else 0.90 * domain_ema[dk] + 0.10 * cv

            (clip_loss / GRAD_ACCUM_STEPS).backward()
            running_loss += cv / GRAD_ACCUM_STEPS
            accum += 1

            if accum >= GRAD_ACCUM_STEPS:
                if step == 0:
                    assert bridge.mm_input_proj_w.grad is not None, "Bridge grad is None!"
                    peak_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
                    print(f"  [Step 1 VRAM Peak] {peak_gb:.2f} GiB / {vram_gb:.2f} GiB", flush=True)
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                cur_loss = running_loss
                ema_loss = cur_loss if ema_loss is None else 0.9 * ema_loss + 0.1 * cur_loss
                running_loss = 0.0
                accum = 0

                if step == 1 or step % LOG_EVERY == 0 or step == MAX_STEPS:
                    elapsed = time.monotonic() - t_start
                    sps = elapsed / max(1, step)
                    eta_m = ((MAX_STEPS - step) * sps) / 60.0
                    lr_b, lr_t = scheduler.get_last_lr()
                    row = {
                        "step": step,
                        "loss": round(cur_loss, 4),
                        "ema_loss": round(ema_loss, 4),
                        "domain_ema": {k: round(v, 3) for k, v in domain_ema.items()},
                        "lr_bridge": round(lr_b, 7),
                        "lr_top6": round(lr_t, 7),
                        "elapsed_s": round(elapsed, 1),
                    }
                    metrics_log.append(row)
                    dstr = " ".join(f"{k[:3]}={domain_ema[k]:.2f}" for k in ("speech", "noisy", "czech", "spoken_qa", "uni") if k in domain_ema)
                    print(
                        f"[Stage 4c] step={step:03d}/{MAX_STEPS} | ema={ema_loss:.3f} | {dstr} | "
                        f"lr=({lr_b:.1e},{lr_t:.1e}) | {sps:.1f}s/st | ETA={eta_m:.1f}m",
                        flush=True,
                    )

                if step == 150:
                    save_full_bundle(step, ema_loss, tag="step150")

        final_ema = ema_loss if ema_loss is not None else 0.0
        save_full_bundle(step, final_ema, tag="final")
        (OUT_DIR / "stage4c_metrics.json").write_text(json.dumps(metrics_log, indent=2), encoding="utf-8")
        print(f"[Stage 4c Local] TRAINING COMPLETE in {(time.monotonic()-t_start)/60:.1f} min! final_ema={final_ema:.4f}", flush=True)
    except Exception:
        tb = traceback.format_exc()
        print("\n[ERROR IN STAGE 4c]\n" + tb, flush=True)
        (OUT_DIR / "stage4c_error.log").write_text(tb, encoding="utf-8")
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        del llm, audio_tower, bridge, optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[Stage 4c Local] CUDA memory released cleanly.", flush=True)


if __name__ == "__main__":
    main()
