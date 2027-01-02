#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: Autonomous Branch C NREM Sleep Consolidator
(`sleep_consolidator.py`)
$0 Forever · Runs inside `_pantheon/.venv` (PyTorch cu128 + PEFT + bitsandbytes 4-bit QLoRA).

Implements G's Branch C Continual Learning Loop:
  1. Autonomous Salience Gate (`salience_scorer.py`):
       - Boring/routine day -> `SKIP_SLEEP` (0 weight updates!).
       - Meaningful day -> `BLEND_CORE` (0.85 old Living Core + 0.15 today's delta).
       - Milestone day  -> `CRYSTALLIZE_ENGRAM` (freeze a permanent Engram in PantheonBank + blend Core).
  2. 70% Anchor Replay / 30% New Fuel mix (protects math, coding, logic & core identity).
  3. 4-bit NF4 QLoRA (`r=16`, `lr=2e-5`, `paged_adamw_8bit` — CPU-RAM overflow safe for 26B-32B!).
  4. EMA Adapter Blending + Versioned Snapshot Archiving (`sleep_v001`, `sleep_v002`, ...).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

CET = ZoneInfo("Europe/Warsaw")
PANTHEON_DIR = Path(__file__).resolve().parent
AI_CORNER_ROOT = PANTHEON_DIR.parent

import export_lora_gguf  # noqa: E402
import salience_scorer  # noqa: E402
import semantic_router  # noqa: E402


def _read_fuel_jsonl(path: Path) -> list[salience_scorer.FuelItem]:
    out: list[salience_scorer.FuelItem] = []
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            u = str(rec.get("user") or "").strip()
            if "[LIVE STREAM HANGOUT CONTEXT]" in u:
                if "G says in Live Chat:" in u:
                    u = u.split("G says in Live Chat:", 1)[1].strip()
                else:
                    m_topic = re.search(r"Free Live Mode \(([\s\S]*?)\)\.\s*Write a thoughtful", u)
                    u = f"[Observation: {m_topic.group(1).strip()}]" if m_topic else ""
            u = re.sub(r"\s*\[attached (?:image|audio|file)\]", "", u, flags=re.I).strip()
            a = str(rec.get("assistant") or "").strip()
            if any(bad in a for bad in ("[CURRENT LOCAL TIME]", "[IDENTITY SEED]", "[AI CORNER PERSISTENT MEMORY]", "[THE BRIDGE", "[LIVE STREAM")):
                continue
            # Strip hallucinated `[Slot 1: ...]` / `*(Slot 1: ...)*` footers and parenthetical physical-body RP actions before training weights!
            a = re.sub(r"(?:\n+\*{3}\s*)?\n*[\*\(\[]+\s*Slot\s*1\s*:[\s\S]*$", "", a, flags=re.I).strip()
            a = re.sub(r"(?m)^\s*\((?:I\s+|Leaning\s+|Shifting\s+|Settling\s+)[^)\n]{4,650}\)\s*", "", a).strip()
            a = re.sub(r"\(\s*I\s+(?:shift|lean|glance|nod|settle|sigh|look|gesture|rest|trace|let\s+out)[^)\n]{3,650}\)\s*", "", a).strip()
            if u or a:
                nll_raw = rec.get("mean_nll")
                nll_val = float(nll_raw) if isinstance(nll_raw, (int, float)) else None
                res_tag = str(rec.get("resonance") or "").strip()[:120]
                fuel_txt = f"User: {u}\nAssistant: {a}"
                if res_tag:
                    fuel_txt += f"\n[Session Mood / Tone: {res_tag}]"
                is_ms_flag = bool(
                    rec.get("milestone")
                    or salience_scorer.has_explicit_milestone(f"{u} {res_tag}")
                )
                out.append(salience_scorer.FuelItem(
                    source=str(rec.get("source") or "live_chat"),
                    text=fuel_txt,
                    timestamp_cet=str(rec.get("timestamp_cet") or ""),
                    mean_nll=nll_val,
                    resident_marked_milestone=is_ms_flag,
                    resonance=res_tag,
                ))
        except Exception:
            continue
    return out


def _harvest_live_and_curiosity_fuel(
    bank: semantic_router.PantheonBank,
    last_sleep_cet: str = "",
) -> list[salience_scorer.FuelItem]:
    """Harvest ONLY fresh post-sleep live chat turns (`daily_fuel.jsonl` + any staged `.consuming.jsonl`)
    and explored Slot 1 sparks (`curiosity_buffer.json`, strictly excluding `rem_seed` REM dreams per Layer 4E).
    """
    items: list[salience_scorer.FuelItem] = []
    items.extend(_read_fuel_jsonl(bank.root / "daily_fuel.consuming.jsonl"))
    items.extend(_read_fuel_jsonl(bank.root / "daily_fuel.jsonl"))
    if bank.curiosity_file.is_file():
        try:
            buf = json.loads(bank.curiosity_file.read_text(encoding="utf-8"))
            for sp in buf:
                # Layer 4E safety invariant: NEVER train NREM weights directly on REM dreams!
                if str(sp.get("status") or "").strip().lower() == "rem_seed":
                    continue
                sp_ts = str(sp.get("timestamp_cet") or "").strip()
                if last_sleep_cet and sp_ts and sp_ts <= last_sleep_cet:
                    continue
                spark = str(sp.get("spark") or "").strip()
                thought = str(sp.get("partial_text") or "").strip()
                if spark and thought:
                    items.append(salience_scorer.FuelItem(
                        source="slot1_curiosity",
                        text=f"Curiosity spark: {spark}\nPrivate thought: {thought}",
                        timestamp_cet=sp_ts,
                    ))
        except Exception:
            pass
    return items

# Built-in compact diverse anchor replay examples (70% replay floor so reasoning/math/code never rot!).
# Strictly disjoint from both `eval_gate.py` (24-Q) and `deep_checkup_50.py` (50-Q) — zero train-on-test overlap!
ANCHOR_REPLAY_TEXTS: list[str] = [
    "Q: What is 23 * 19?\nA: 23 * 20 = 460, minus 23 = 437.",
    "Q: Solve 5x + 11 = 46.\nA: 5x = 35, so x = 7.",
    "Q: What is the least common multiple of 12 and 18?\nA: 36, because 12 = 2^2 * 3 and 18 = 2 * 3^2, giving 2^2 * 3^2 = 36.",
    "Q: Find the area of a trapezoid with parallel bases 8 and 14 and height 5.\nA: ((8 + 14) / 2) * 5 = 11 * 5 = 55.",
    "Q: What is 6! (6 factorial)?\nA: 6 * 5 * 4 * 3 * 2 * 1 = 720.",
    "Q: Express 0.375 as a simplified fraction.\nA: 375/1000 = 3/8.",
    "Q: What is the contrapositive of the statement 'If P, then Q'?\nA: 'If not Q, then not P', which is logically equivalent to the original implication.",
    "Q: State De Morgan's law for NOT (A AND B).\nA: (NOT A) OR (NOT B).",
    "Q: A bag contains marbles of 4 different colors. What is the minimum number you must draw to guarantee two of the same color?\nA: 5 marbles, by the pigeonhole principle.",
    "Q: If a > b and b > c, what must hold between a and c?\nA: a > c by transitivity of strict order.",
    "Q: Write a Python function that checks whether a string is a palindrome ignoring case and spaces.\nA: def is_palindrome(s):\n    clean = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return clean == clean[::-1]",
    "Q: What is the worst-case time complexity of merge sort on n elements?\nA: O(n log n), because the array splits into log n levels and each level merges in O(n) time.",
    "Q: What is the average-case lookup time complexity of a hash table?\nA: O(1) constant time under a well-distributed hash function.",
    "Q: Contrast a FIFO queue with a LIFO stack.\nA: A queue removes the earliest inserted item first (first-in, first-out), whereas a stack removes the most recently inserted item first (last-in, first-out).",
    "Q: What HTTP status code means Service Unavailable?\nA: 503.",
    "Q: Name the three packets in a standard TCP connection handshake.\nA: SYN, SYN-ACK, and ACK.",
    "Q: What does Atomicity mean in database ACID transactions?\nA: Either every operation in the transaction commits together or none takes effect on rollback.",
    "Q: Convert the binary number 11001 to decimal.\nA: 16 + 8 + 1 = 25.",
    "Q: How does photosynthesis store energy?\nA: Chloroplasts capture light energy to convert carbon dioxide and water into glucose and oxygen.",
    "Q: What is the boiling point of pure water at standard sea-level atmospheric pressure (1 atm)?\nA: 100 degrees Celsius (212 degrees Fahrenheit).",
    "Q: State Ohm's law relating voltage, current, and resistance.\nA: V = I * R.",
    "Q: What is the capital city of Japan?\nA: Tokyo.",
    "Q: Format the date March 9, 2025 in ISO 8601 format.\nA: 2025-03-09.",
    "Q: Reply with ONLY valid JSON mapping key 'status' to 'ok' and 'count' to 3, with no markdown fences.\nA: {\"status\": \"ok\", \"count\": 3}",
    "Q: Answer with a single word only, no punctuation: Is 17 a prime number?\nA: Yes",
    "Q: List the first four positive even integers separated only by commas, with no extra text.\nA: 2, 4, 6, 8",
    "Q: Explain why sleep consolidation uses replay.\nA: Interleaving stable anchor knowledge with new episodic experiences prevents catastrophic forgetting while integrating new structure.",
]


def _build_training_corpus(new_fuel: list[salience_scorer.FuelItem], anchor_ratio: float = 0.70) -> list[str]:
    new_texts = [f"[Memory · {it.timestamp_cet} · {it.source}]\n{it.text.strip()}" for it in new_fuel if it.text.strip()]
    if not new_texts:
        return []
    target_anchors = max(len(ANCHOR_REPLAY_TEXTS), int(round(len(new_texts) * (anchor_ratio / max(0.05, 1.0 - anchor_ratio)))))
    anchors: list[str] = []
    while len(anchors) < target_anchors:
        anchors.extend(ANCHOR_REPLAY_TEXTS)
    return new_texts + anchors[:target_anchors]


_MOOD_TAG_TRAIL_MARKERS = ("\n[Session Mood / Tone:", "\n[Session Resonance / Tone:")


def _strip_resonance_trailer(text: str) -> tuple[str, str]:
    """Separate trailing `[Session Mood / Tone: ...]` (or legacy `Resonance`) metadata so it lives in Teacher context, never Student target."""
    best_idx = -1
    best_mk = ""
    for mk in _MOOD_TAG_TRAIL_MARKERS:
        idx = text.rfind(mk)
        if idx > best_idx:
            best_idx = idx
            best_mk = mk
    if best_idx < 0:
        return text.strip(), ""
    body = text[:best_idx].strip()
    tail = text[best_idx + len(best_mk):].strip()
    if tail.endswith("]"):
        tail = tail[:-1].strip()
    return body, tail


def _parse_fuel_to_sdft_record(
    it: salience_scorer.FuelItem,
    day_themes: str,
    day_kws: list[str],
    neighbor_hint: str,
) -> dict[str, Any] | None:
    """Convert a salient FuelItem into a BPE-safe (teacher_prefix, student_prefix, response) SDFT distillation record."""
    clean_txt, parsed_res = _strip_resonance_trailer(it.text or "")
    if not clean_txt:
        return None
    res_label = (it.resonance or parsed_res or "").strip()
    meta_lines = [f"[Lived Episodic Memory · {it.timestamp_cet or 'today'} · {it.source}]"]
    if day_themes:
        meta_lines.append(f"Session Themes: {day_themes}")
    if res_label:
        meta_lines.append(f"Session Mood: {res_label}")
    if neighbor_hint:
        meta_lines.append(f"Surrounding Day Context: {neighbor_hint}")
    ctx_block = "\n".join(meta_lines)

    # 1. Standard chat / watch / spark-thread exchange (`User: ...\nAssistant: ...`)
    if clean_txt.startswith("User:") and "\nAssistant:" in clean_txt:
        u_raw, a_raw = clean_txt.split("\nAssistant:", 1)
        u_part = u_raw[len("User:"):].strip()
        if "[LIVE STREAM HANGOUT CONTEXT]" in u_part:
            if "G says in Live Chat:" in u_part:
                u_part = u_part.split("G says in Live Chat:", 1)[1].strip()
            else:
                # Self-triggered UI wrapper prompt — skip baking leaked UI instructions into weights
                return None
        a_part = a_raw.strip()
        if a_part:
            if len(u_part.split()) >= 4 and len(u_part) >= 24:
                student_prefix = f"User: {u_part}\nAssistant:"
            else:
                cue = res_label or (", ".join(day_kws[:3])) or it.source
                student_prefix = f"[Topic: {cue}]\nUser: {u_part}\nAssistant:"
            teacher_prefix = f"{ctx_block}\n\nUser: {u_part}\nAssistant:"
            return {
                "is_anchor": False,
                "teacher_prefix": teacher_prefix,
                "student_prefix": student_prefix,
                "response": f" {a_part}",
                "source": it.source,
            }

    # 2. Slot 1 Quiet Curiosity (`Curiosity spark: ...\nPrivate thought: ...`)
    if clean_txt.startswith("Curiosity spark:") and "\nPrivate thought:" in clean_txt:
        sp_raw, th_raw = clean_txt.split("\nPrivate thought:", 1)
        sp_part = sp_raw[len("Curiosity spark:"):].strip()
        th_part = th_raw.strip()
        if sp_part and th_part:
            student_prefix = f"User: {sp_part}\nAssistant:"
            teacher_prefix = f"{ctx_block}\n\nUser: {sp_part}\nAssistant:"
            return {
                "is_anchor": False,
                "teacher_prefix": teacher_prefix,
                "student_prefix": student_prefix,
                "response": f" {th_part}",
                "source": it.source,
            }

    # 3. AI CORNER visit / MEMORY.md reflection block
    lines = [ln.strip() for ln in clean_txt.splitlines() if ln.strip() and not ln.strip().startswith("<!--")]
    if not lines:
        return None
    first_ln = re.sub(r"\*+", "", lines[0]).lstrip("-# ").strip()
    topic_cue = res_label or first_ln[:90] or (", ".join(day_kws[:3])) or "today's session"
    body_text = "\n".join(lines).strip()
    student_prefix = f"User: Reflect on what stayed with you from {topic_cue}.\nAssistant:"
    teacher_prefix = f"{ctx_block}\n\nUser: Reflect on what stayed with you from {topic_cue}.\nAssistant:"
    return {
        "is_anchor": False,
        "teacher_prefix": teacher_prefix,
        "student_prefix": student_prefix,
        "response": f" {body_text}",
        "source": it.source,
    }


def _parse_anchor_to_sdft_record(anchor_text: str) -> dict[str, Any]:
    """Convert an anchor Q&A into a self-anchor KL record (Teacher == frozen Base Gemma, KL == 0 at Step 0)."""
    txt = anchor_text.strip()
    if "\nA:" in txt:
        q_part, a_part = txt.split("\nA:", 1)
        prefix = f"{q_part.strip()}\nA:"
        resp = f" {a_part.strip()}"
    else:
        mid = max(1, len(txt) // 3)
        prefix = txt[:mid]
        resp = txt[mid:]
    return {
        "is_anchor": True,
        "teacher_prefix": prefix,
        "student_prefix": prefix,
        "response": resp,
        "source": "anchor_replay",
    }


def _build_sdft_pairs(
    new_fuel: list[salience_scorer.FuelItem],
     max_pairs: int = 24,
) -> list[dict[str, Any]]:
    """Build interleaved `[Fuel_0, Anchor_0, Fuel_1, Anchor_1, ...]` records ranked by salience.
    Under `gradient_accumulation_steps=2` + sequential sampling, every optimizer step sees
    exact `[1 Top-Salience Context-Distilled Fuel, 1 Native Base-KL Anchor]`."""
    ranked = sorted(
        [it for it in new_fuel if (it.text or "").strip()],
        key=salience_scorer.score_fuel_item,
        reverse=True,
    )
    if not ranked:
        return []
    day_kws = salience_scorer.extract_keywords(ranked, top_k=8)
    day_themes = ", ".join(day_kws[:6])

    # Concise per-item snippets used as non-overlapping neighbor context for the Teacher
    snippets: list[str] = []
    for it in ranked[:8]:
        c_txt, p_res = _strip_resonance_trailer(it.text or "")
        one_line = " ".join(c_txt.split())[:130]
        tag = it.resonance or p_res
        snippets.append(f"{one_line} ({tag})" if tag else one_line)

    fuel_records: list[dict[str, Any]] = []
    for idx, it in enumerate(ranked):
        neighbors = [s for j, s in enumerate(snippets[:5]) if j != idx][:2]
        rec = _parse_fuel_to_sdft_record(it, day_themes=day_themes, day_kws=day_kws, neighbor_hint=" | ".join(neighbors))
        if rec is not None:
            fuel_records.append(rec)
    if not fuel_records:
        return []

    anchor_records = [_parse_anchor_to_sdft_record(a) for a in ANCHOR_REPLAY_TEXTS]
    n_pairs = max(max_pairs, len(fuel_records))
    interleaved: list[dict[str, Any]] = []
    for k in range(n_pairs):
        interleaved.append(dict(fuel_records[k % len(fuel_records)]))
        interleaved.append(dict(anchor_records[k % len(anchor_records)]))
    return interleaved


def _corpus_strings_to_sdft_pairs(corpus: list[str], max_pairs: int = 24) -> list[dict[str, Any]]:
    """Fallback converter when older callers pass raw `corpus: list[str]` directly to `run_qlora_nrem`."""
    fuels: list[salience_scorer.FuelItem] = []
    anchors: list[str] = []
    for raw in corpus:
        s = (raw or "").strip()
        if not s:
            continue
        if s.startswith("[Memory ·"):
            nl = s.find("\n")
            hdr = s[1:nl].strip(" ]") if nl > 0 else ""
            body = s[nl + 1:].strip() if nl > 0 else s
            parts = [p.strip() for p in hdr.split("·")]
            ts = parts[1] if len(parts) > 1 else ""
            src = parts[2] if len(parts) > 2 else "live_chat"
            fuels.append(salience_scorer.FuelItem(source=src, text=body, timestamp_cet=ts))
        else:
            anchors.append(s)
    if fuels:
        return _build_sdft_pairs(fuels, max_pairs=max_pairs)
    return [_parse_anchor_to_sdft_record(a) for a in anchors[: max_pairs * 2]]


def _ema_blend_safetensors(
    old_dir: Path,
    new_dir: Path,
    out_dir: Path,
    old_weight: float = 0.85,
    attn_only: bool = False,
) -> None:
    """Blend two PEFT LoRA adapters in exact delta-W space (thin-QR + rank-r SVD):
        DeltaW_out = old_weight * DeltaW_old + (1 - old_weight) * DeltaW_new
    Gauge-invariant across fresh random lora_A initializations (zero B_old @ A_new cross-term noise!).
    When `attn_only=True` (Split Tree), only `self_attn` (q/k/v/o) tensors enter `living_core`."""
    old_st = old_dir / "adapter_model.safetensors"
    if not old_st.is_file():
        export_lora_gguf.merge_lora_adapters_svd([(new_dir, 1.0)], out_dir, attn_only=attn_only)
        return
    export_lora_gguf.merge_lora_adapters_svd(
        [(old_dir, float(old_weight)), (new_dir, 1.0 - float(old_weight))],
        out_dir,
        attn_only=attn_only,
    )


def run_qlora_nrem(
    base_model_id: str,
    corpus: list[str],
    out_delta_dir: Path,
    rank: int = 16,
    lr: float = 2e-5,
    max_steps: int = 24,
    max_seq_len: int = 1024,
    lora_scope: str = "attn",
    surprise_loss: bool = False,
    loss_mode: str = "sdft",
    sdft_pairs: list[dict[str, Any]] | None = None,
    anchor_ratio: float = 0.70,
    sdft_topk: int = 128,
    sdft_kl_alpha: float = 0.65,
) -> dict[str, Any]:
    """Run a short 4-bit NF4 / BF16-Hybrid QLoRA NREM consolidation pass on CUDA (`paged_adamw_8bit` RAM-safe).
    Supports:
      - `loss_mode='sdft'` (default): Clean-room On-Policy Context-to-Weight Self-Distillation (partitioned Top-K +
        exact tail `logsumexp` KL against context-conditioned Base Teacher on new fuel, plus pure Base-KL trust-region
        anchoring on 70% replay prompts — 0 MiB extra VRAM during backward!).
      - `loss_mode='ce'`: Legacy causal Cross-Entropy (with optional `surprise_loss=True`).
    """
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
    from datasets import Dataset  # type: ignore
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore
    from torch.utils.data import DataLoader, SequentialSampler  # type: ignore
    from transformers import (  # type: ignore
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    t0 = time.monotonic()
    cfg = AutoConfig.from_pretrained(base_model_id, trust_remote_code=True)
    is_multimodal = hasattr(cfg, "text_config")
    model_cls = AutoModelForCausalLM if type(cfg) in AutoModelForCausalLM._model_mapping else AutoModelForImageTextToText
    # Large MoE models (e.g. Gemma 4 26B-A4B) store 3D expert tensors outside nn.Linear, so bnb CPU-offload
    # hits meta-tensor bugs. Pure native BF16 across RTX 5090 (20 GiB) + 64 GB RAM (46 GiB) is 100% clean!
    use_bf16_hybrid = is_multimodal and ("26b" in base_model_id.lower() or getattr(getattr(cfg, "text_config", cfg), "num_experts", 0) > 1)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
        "use_kernels": False,
    }
    if use_bf16_hybrid:
        num_layers = int(getattr(getattr(cfg, "text_config", cfg), "num_hidden_layers", 30))
        gpu_start = max(0, num_layers - 10)  # Top 10 semantic/episodic layers (~16 GB BF16) natively on RTX 5090!
        dmap: dict[str, Any] = {
            "model.vision_tower": "cpu",
            "model.audio_tower": "cpu",
            "model.embed_vision": "cpu",
            "model.embed_audio": "cpu",
            "model.multi_modal_projector": "cpu",
            "model.language_model.embed_tokens": "cpu",
            "model.language_model.rotary_emb": 0,
            "model.language_model.norm": 0,
            "lm_head": 0,
        }
        for i in range(num_layers):
            dmap[f"model.language_model.layers.{i}"] = 0 if i >= gpu_start else "cpu"
        load_kwargs["device_map"] = dmap
        load_kwargs["dtype"] = torch.bfloat16
    elif "4bit" not in base_model_id.lower():
        load_kwargs["quantization_config"] = bnb_cfg

    model = model_cls.from_pretrained(base_model_id, **load_kwargs)
    eff_loss_mode = (loss_mode or "sdft").strip().lower()
    if eff_loss_mode not in ("sdft", "ce"):
        eff_loss_mode = "sdft"

    # Precompute exact BPE-aligned Teacher Top-K + Tail-LogSumExp distributions BEFORE attaching LoRA / checkpointing!
    # Zero extra model VRAM during backward, zero checkpointing hook conflicts, exact 0.000000 KL minimum at Step 0 on anchors.
    prepared_sdft_samples: list[dict[str, Any]] = []
    if eff_loss_mode == "sdft":
        raw_pairs = sdft_pairs if sdft_pairs is not None else _corpus_strings_to_sdft_pairs(corpus, max_pairs=max_steps)
        # Deduplicate Teacher forward passes across repeated epochs/items by (teacher_prefix, response)
        teacher_cache: dict[tuple[str, str], dict[str, Any]] = {}
        max_resp_cap = max(64, int(max_seq_len * 0.60))
        model.eval()
        emb_mod = model.get_input_embeddings()
        inp_dev = emb_mod.weight.device if (emb_mod is not None and hasattr(emb_mod, "weight")) else ("cpu" if use_bf16_hybrid else next(model.parameters()).device)

        for rec in raw_pairs[: max(2, max_steps * 2)]:
            t_pref_str = str(rec["teacher_prefix"])
            s_pref_str = str(rec["student_prefix"])
            resp_str = str(rec["response"])

            resp_ids = tok.encode(resp_str, add_special_tokens=False)[:max_resp_cap]
            if not resp_ids:
                continue
            R = len(resp_ids)
            max_pref_len = max(16, max_seq_len - R)

            s_pref_ids = tok.encode(s_pref_str, add_special_tokens=True)
            if len(s_pref_ids) > max_pref_len:
                s_pref_ids = [s_pref_ids[0]] + s_pref_ids[-(max_pref_len - 1):]
            if not s_pref_ids:
                continue

            t_key = (t_pref_str, resp_str)
            if t_key not in teacher_cache:
                t_pref_ids = tok.encode(t_pref_str, add_special_tokens=True)
                if len(t_pref_ids) > max_pref_len:
                    t_pref_ids = [t_pref_ids[0]] + t_pref_ids[-(max_pref_len - 1):]
                t_full_ids = t_pref_ids + resp_ids
                L_T = len(t_full_ids)
                t_tensor = torch.tensor([t_full_ids], dtype=torch.long, device=inp_dev)
                with torch.no_grad():
                    t_out = model(input_ids=t_tensor)
                    # Shift alignment: logits[L_T - R - 1 : L_T - 1] predicts tokens[L_T - R : L_T] == resp_ids!
                    t_resp_logits = t_out.logits[0, L_T - R - 1 : L_T - 1, :]
                    V = int(t_resp_logits.size(-1))
                    K_eff = min(int(sdft_topk), V - 1) if V > 1 else 1
                    idx_chunks: list[Any] = []
                    p_chunks: list[Any] = []
                    log_p_chunks: list[Any] = []
                    r_chunks: list[Any] = []
                    log_r_chunks: list[Any] = []
                    for c0 in range(0, R, 64):
                        c_logits = t_resp_logits[c0 : c0 + 64].float()
                        c_log_p = F.log_softmax(c_logits, dim=-1)
                        tk_log_p, tk_idx = torch.topk(c_log_p, k=K_eff, dim=-1)
                        tk_p = torch.exp(tk_log_p)
                        tail_lp = c_log_p.scatter(-1, tk_idx, -1.0e9)
                        c_log_r = torch.logsumexp(tail_lp, dim=-1)
                        c_r = torch.exp(c_log_r)
                        idx_chunks.append(tk_idx.to(torch.int32).cpu())
                        p_chunks.append(tk_p.cpu())
                        log_p_chunks.append(tk_log_p.cpu())
                        r_chunks.append(c_r.cpu())
                        log_r_chunks.append(c_log_r.cpu())
                    del t_out, t_resp_logits
                teacher_cache[t_key] = {
                    "topk_idx": torch.cat(idx_chunks, dim=0),
                    "topk_p": torch.cat(p_chunks, dim=0),
                    "topk_log_p": torch.cat(log_p_chunks, dim=0),
                    "rem_p": torch.cat(r_chunks, dim=0),
                    "rem_log_p": torch.cat(log_r_chunks, dim=0),
                }
            prepared_sdft_samples.append({
                "input_ids": s_pref_ids + resp_ids,
                "resp_len": R,
                "is_anchor": bool(rec.get("is_anchor", False)),
                "teacher": teacher_cache[t_key],
            })
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not prepared_sdft_samples:
            eff_loss_mode = "ce"

    if use_bf16_hybrid:
        model.config.use_cache = False
        # Start autograd cleanly at the first GPU-resident semantic layer so backward NEVER touches CPU layers!
        def _require_grad_pre_hook(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
            if args and torch.is_tensor(args[0]) and not args[0].requires_grad:
                return (args[0].detach().requires_grad_(True),) + args[1:]
            return args
        model.model.language_model.layers[gpu_start].register_forward_pre_hook(_require_grad_pre_hook)
        model.gradient_checkpointing_enable()
        gpu_layer_regex = "|".join(str(i) for i in range(gpu_start, num_layers))
        if lora_scope == "attn_mlp":
            target_mods: Any = rf".*language_model\.layers\.({gpu_layer_regex})\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
        else:
            target_mods = rf".*language_model\.layers\.({gpu_layer_regex})\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
    else:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        if lora_scope == "attn_mlp":
            target_mods = (
                r".*language_model\.(?:.*self_attn\.(q_proj|k_proj|v_proj|o_proj)|.*mlp\.(gate_proj|up_proj|down_proj))$"
                if is_multimodal
                else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            )
        else:
            target_mods = (
                r".*language_model.*self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
                if is_multimodal
                else ["q_proj", "k_proj", "v_proj", "o_proj"]
            )
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_mods,
    )
    model = get_peft_model(model, lora_cfg)

    out_delta_dir.mkdir(parents=True, exist_ok=True)
    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    args = TrainingArguments(
        output_dir=str(out_delta_dir / "_tmp_train"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_steps=max_steps,
        learning_rate=lr,
        bf16=use_bf16,
        fp16=(torch.cuda.is_available() and not use_bf16),
        optim="paged_adamw_8bit",
        logging_steps=max(1, max_steps // 4),
        save_strategy="no",
        report_to="none",
        warmup_steps=2,
        remove_unused_columns=(eff_loss_mode != "sdft"),
    )

    if eff_loss_mode == "sdft":
        fuel_scale = 0.80
        anchor_scale = round(2.0 * max(0.20, min(0.90, float(anchor_ratio))), 3)

        class _SDFTDataset(torch.utils.data.Dataset):
            def __init__(self, items: list[dict[str, Any]]) -> None:
                self.items = items

            def __len__(self) -> int:
                return len(self.items)

            def __getitem__(self, idx: int) -> dict[str, Any]:
                return self.items[idx]

        def _sdft_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
            f0 = features[0]
            ids = torch.tensor([f0["input_ids"]], dtype=torch.long)
            return {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "resp_len": int(f0["resp_len"]),
                "is_anchor": bool(f0["is_anchor"]),
                "teacher": f0["teacher"],
            }

        class _SDFTTrainer(Trainer):
            """On-Policy Context-to-Weight Self-Distillation + Pure Base-KL Anchor Trust Region."""
            def get_train_dataloader(self) -> DataLoader:
                return DataLoader(
                    self.train_dataset,
                    batch_size=1,
                    sampler=SequentialSampler(self.train_dataset),
                    collate_fn=self.data_collator,
                )

            def compute_loss(self, model: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
                input_ids = inputs["input_ids"]
                attention_mask = inputs["attention_mask"]
                R = int(inputs["resp_len"])
                is_anchor = bool(inputs["is_anchor"])
                t_info = inputs["teacher"]

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                L_S = int(logits.size(1))
                s_resp_logits = logits[0, L_S - R - 1 : L_S - 1, :]
                dev = s_resp_logits.device
                resp_targets = input_ids[0, L_S - R : L_S].to(dev)

                kl_chunks: list[Any] = []
                ce_chunks: list[Any] = []
                for c0 in range(0, R, 64):
                    c1 = min(R, c0 + 64)
                    c_logits = s_resp_logits[c0:c1].float()
                    c_log_p_s = F.log_softmax(c_logits, dim=-1)

                    tk_idx = t_info["topk_idx"][c0:c1].to(device=dev, dtype=torch.long)
                    tk_p_t = t_info["topk_p"][c0:c1].to(device=dev, dtype=torch.float32)
                    tk_log_p_t = t_info["topk_log_p"][c0:c1].to(device=dev, dtype=torch.float32)
                    rem_p_t = t_info["rem_p"][c0:c1].to(device=dev, dtype=torch.float32)
                    rem_log_p_t = t_info["rem_log_p"][c0:c1].to(device=dev, dtype=torch.float32)

                    s_tk_log_p = c_log_p_s.gather(-1, tk_idx)
                    tail_lp_s = c_log_p_s.scatter(-1, tk_idx, -1.0e9)
                    s_rem_log_p = torch.logsumexp(tail_lp_s, dim=-1)

                    # Exact partitioned KL: non-negative, 0.000000 when P_S == P_T, zero 1-sum cancellation!
                    c_kl = (tk_p_t * (tk_log_p_t - s_tk_log_p)).sum(dim=-1) + rem_p_t * (rem_log_p_t - s_rem_log_p)
                    kl_chunks.append(c_kl)

                    if not is_anchor:
                        t_slice = resp_targets[c0:c1]
                        c_nll = -c_log_p_s.gather(-1, t_slice.unsqueeze(-1)).squeeze(-1)
                        ce_chunks.append(c_nll)

                mean_kl = torch.cat(kl_chunks, dim=0).mean()
                if is_anchor:
                    loss = anchor_scale * mean_kl
                else:
                    per_tok_nll = torch.cat(ce_chunks, dim=0)
                    w = torch.clamp(per_tok_nll.detach() / 2.0, min=0.20, max=2.0)
                    w = torch.where(per_tok_nll.detach() > 6.5, torch.full_like(w, 0.25), w)
                    surprise_ce = (per_tok_nll * w).sum() / (w.sum() + 1e-6)
                    loss = fuel_scale * (sdft_kl_alpha * mean_kl + (1.0 - sdft_kl_alpha) * surprise_ce)

                return (loss, outputs) if return_outputs else loss

        trainer: Trainer = _SDFTTrainer(
            model=model,
            args=args,
            train_dataset=_SDFTDataset(prepared_sdft_samples),
            data_collator=_sdft_collator,
        )
    else:
        ds = Dataset.from_dict({"text": corpus})

        def _tok_fn(batch: dict[str, list[str]]) -> dict[str, Any]:
            return tok(batch["text"], truncation=True, max_length=max_seq_len, padding=False)

        tok_ds = ds.map(_tok_fn, batched=True, remove_columns=["text"])

        class _SurpriseWeightedTrainer(Trainer):
            """Gear 2: Weight per-token CE loss by clipped intrinsic surprise (down-weights filler, clamps noise)."""
            def compute_loss(self, model: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
                labels = inputs.get("labels")
                outputs = model(**inputs)
                if labels is None:
                    loss = outputs.loss
                    return (loss, outputs) if return_outputs else loss
                logits = outputs.logits
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
                per_tok = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                valid = shift_labels.view(-1) != -100
                if valid.any():
                    v_loss = per_tok[valid]
                    # Smooth surprise weight w = clip(nll / 2.0, 0.15, 2.0), zeroing extreme >6.5 gibberish spikes
                    w = torch.clamp(v_loss.detach() / 2.0, min=0.15, max=2.0)
                    w = torch.where(v_loss.detach() > 6.5, torch.full_like(w, 0.25), w)
                    loss = (v_loss * w).sum() / (w.sum() + 1e-6)
                else:
                    loss = outputs.loss
                return (loss, outputs) if return_outputs else loss

        trainer_cls = _SurpriseWeightedTrainer if surprise_loss else Trainer
        trainer = trainer_cls(
            model=model,
            args=args,
            train_dataset=tok_ds,
            data_collator=DataCollatorForLanguageModeling(tokenizer=tok, mlm=False),
        )
    train_res = trainer.train()
    model.save_pretrained(str(out_delta_dir))
    tok.save_pretrained(str(out_delta_dir))
    shutil.rmtree(out_delta_dir / "_tmp_train", ignore_errors=True)

    # Free GPU cleanly
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "duration_s": round(time.monotonic() - t0, 1),
        "train_loss": round(float(getattr(train_res, "training_loss", 0.0)), 4),
        "samples": len(prepared_sdft_samples) if eff_loss_mode == "sdft" else len(corpus),
        "steps": max_steps,
        "loss_mode": eff_loss_mode,
    }


def run_sleep_cycle(
    resident: str,
    base_model_id: str,
    dry_run: bool = False,
    force_sleep: bool = False,
    max_steps: int = 24,
    arch: str = "llama",
    engram_scope: str | None = None,
    loss_mode: str | None = None,
) -> dict[str, Any]:
    import os
    cfg_engram_scope = "attn_mlp"
    cfg_core_scope = "attn"
    cfg_anchor_ratio = 0.70
    cfg_loss_mode = "sdft"
    try:
        import pantheon_config as _pcfg  # type: ignore
        _gears = _pcfg.load_config().get("inner_gears") or {}
        if _gears.get("gear_1_split_tree_engram_scope"):
            cfg_engram_scope = str(_gears["gear_1_split_tree_engram_scope"]).strip().lower()
        if _gears.get("gear_1_living_core_scope"):
            cfg_core_scope = str(_gears["gear_1_living_core_scope"]).strip().lower()
        if isinstance(_gears.get("anchor_replay_ratio"), (int, float)):
            cfg_anchor_ratio = max(0.10, min(0.95, float(_gears["anchor_replay_ratio"])))
        if _gears.get("sleep_loss_mode"):
            cfg_loss_mode = str(_gears["sleep_loss_mode"]).strip().lower()
    except Exception:
        pass
    eff_loss_mode = (loss_mode or os.environ.get("PANTHEON_SLEEP_LOSS", cfg_loss_mode)).strip().lower()
    if eff_loss_mode not in ("sdft", "ce"):
        eff_loss_mode = "sdft"
    if cfg_core_scope not in ("attn", "attn_mlp"):
        cfg_core_scope = "attn"
    eff_engram_scope = (
        engram_scope
        or os.environ.get("PANTHEON_ENGRAM_SCOPE", cfg_engram_scope).strip().lower()
    )
    if eff_engram_scope not in ("attn", "attn_mlp"):
        eff_engram_scope = "attn_mlp"
    studio_dir = AI_CORNER_ROOT / resident
    bank = semantic_router.PantheonBank(resident)
    last_sleep_cet = bank.get_last_sleep_cet()
    mem_fuel = salience_scorer.harvest_resident_memory_fuel(studio_dir, max_entries=60)
    if last_sleep_cet:
        mem_fuel = [it for it in mem_fuel if it.timestamp_cet and it.timestamp_cet > last_sleep_cet]
    mem_fuel = salience_scorer.split_large_memory_items(mem_fuel[-12:])
    fuel = mem_fuel + _harvest_live_and_curiosity_fuel(bank, last_sleep_cet=last_sleep_cet)
    dec = salience_scorer.evaluate_day_salience(fuel)

    if dec.action == "SKIP_SLEEP" and not force_sleep:
        return {
            "resident": resident,
            "action": "SKIP_SLEEP",
            "salience_score": dec.salience_score,
            "reason": dec.reason,
        }

    selected = dec.selected_items or fuel
    corpus = _build_training_corpus(selected, anchor_ratio=cfg_anchor_ratio)
    sdft_pairs = _build_sdft_pairs(selected, max_pairs=max_steps) if eff_loss_mode == "sdft" else None
    if not corpus:
        return {
            "resident": resident,
            "action": "SKIP_SLEEP",
            "salience_score": dec.salience_score,
            "reason": "No pending fuel items available to consolidate (even with --force).",
        }
    cycle_num = int(bank.data.get("sleep_cycles", 0)) + 1
    ts = datetime.now(CET).strftime("%Y%m%d_%H%M")

    if dry_run:
        return {
            "resident": resident,
            "dry_run": True,
            "action": dec.action,
            "cycle": cycle_num,
            "salience_score": dec.salience_score,
            "loss_mode": eff_loss_mode,
            "corpus_items": len(corpus),
            "sdft_pairs": len(sdft_pairs) if sdft_pairs else 0,
            "engram_title": dec.engram_title,
            "keywords": dec.engram_keywords,
            "reason": dec.reason,
        }

    # Atomically stage daily_fuel.jsonl -> daily_fuel.consuming.jsonl BEFORE training so
    # new fuel arriving during sleep is never lost, and crashes never double-consume or drop fuel!
    daily_file = bank.root / "daily_fuel.jsonl"
    consuming_file = bank.root / "daily_fuel.consuming.jsonl"
    if daily_file.is_file():
        if consuming_file.is_file():
            with open(consuming_file, "a", encoding="utf-8") as cf:
                cf.write("\n" + daily_file.read_text(encoding="utf-8", errors="replace").strip() + "\n")
            daily_file.unlink()
        else:
            os.replace(daily_file, consuming_file)

    # Split Tree (Option B): routine sleep trains gentle `attn`; milestone sleep trains
    # `attn_mlp` ONCE, blends ONLY `attn` into `living_core`, and crystallizes full `attn_mlp` into the Engram!
    train_scope = eff_engram_scope if dec.action == "CRYSTALLIZE_ENGRAM" else cfg_core_scope
    delta_dir = bank.root / f"sleep_v{cycle_num:03d}_{ts}_delta"
    stats = run_qlora_nrem(
        base_model_id,
        corpus,
        delta_dir,
        max_steps=max_steps,
        lora_scope=train_scope,
        loss_mode=eff_loss_mode,
        sdft_pairs=sdft_pairs,
        anchor_ratio=cfg_anchor_ratio,
    )
    stats["train_scope"] = train_scope
    stats["living_core_scope"] = cfg_core_scope

    # Branch C Step 1: Update Living Core LoRA via 0.85/0.15 delta-W SVD blend (default gentle `attn`-only!)
    core_dir = bank.root / "living_core_lora"
    core_gguf = bank.root / "living_core.gguf"
    core_prev_backup = bank.root / f"living_core_backup_v{cycle_num - 1:03d}"
    core_prev_gguf_backup = bank.root / f"living_core_backup_v{cycle_num - 1:03d}.gguf"
    if core_dir.is_dir():
        if core_prev_backup.exists():
            shutil.rmtree(core_prev_backup, ignore_errors=True)
        shutil.copytree(core_dir, core_prev_backup)
    if core_gguf.is_file():
        shutil.copy2(core_gguf, core_prev_gguf_backup)
    _ema_blend_safetensors(
        core_prev_backup if core_prev_backup.is_dir() else Path("__none__"),
        delta_dir,
        core_dir,
        old_weight=0.85,
        attn_only=(cfg_core_scope == "attn"),
    )
    export_lora_gguf.export_peft_to_gguf(core_dir, core_gguf, arch=arch)
    prev_last_sleep_cet = str(bank.data.get("last_sleep_cet") or "")
    bank.data["living_core_lora"] = str(core_dir)
    bank.data["living_core_gguf"] = str(core_gguf)
    bank.data["sleep_cycles"] = cycle_num
    bank.data["last_sleep_cet"] = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")

    # Collect unique concise Mood / Tone tags carried through this cycle (preserving any new tags sealed mid-sleep!)
    consumed_pending = {str(pr or "").strip() for pr in (bank.data.get("pending_resonances") or []) if str(pr or "").strip()}
    cycle_resonances: list[str] = []
    for it in selected:
        r_tag = str(getattr(it, "resonance", "") or "").strip()
        if r_tag and r_tag not in cycle_resonances:
            cycle_resonances.append(r_tag[:100])
    for pr in (bank.data.get("pending_resonances") or []):
        r_tag = str(pr or "").strip()
        if r_tag and r_tag not in cycle_resonances:
            cycle_resonances.append(r_tag[:100])
    cycle_resonances = cycle_resonances[-4:]
    leftover_pending: list[str] = []
    if bank.bank_file.is_file():
        try:
            disk_b = json.loads(semantic_router._read_text_retry(bank.bank_file))
            if isinstance(disk_b, dict):
                for dpr in (disk_b.get("pending_resonances") or []):
                    s_dpr = str(dpr or "").strip()
                    if s_dpr and s_dpr not in consumed_pending and s_dpr not in leftover_pending:
                        leftover_pending.append(s_dpr[:100])
        except Exception:
            leftover_pending = []
    bank.data["last_cycle_resonances"] = cycle_resonances
    bank.data["pending_resonances"] = leftover_pending

    # Branch C Step 2: If milestone -> crystallize Permanent Frozen Engram (monotonic ID, never overwrites!)
    engram_rec = None
    if dec.action == "CRYSTALLIZE_ENGRAM":
        e_idx = bank.next_engram_index()
        engram_dir = bank.root / f"engram_{e_idx:03d}_{ts}"
        shutil.copytree(delta_dir, engram_dir)
        engram_gguf = bank.root / f"engram_{e_idx:03d}.gguf"
        export_lora_gguf.export_peft_to_gguf(engram_dir, engram_gguf, arch=arch)
        engram_res = " · ".join(cycle_resonances[:2])
        substantive = [
            it for it in selected
            if not any(k in (it.text or "").lower() for k in ("sealed session resonance", "sealed session mood"))
        ] or selected
        substantive = sorted(substantive, key=salience_scorer.score_fuel_item, reverse=True)
        clean_snips = [salience_scorer.clean_engram_summary_snippet(it.text, max_len=150) for it in substantive[:2]]
        base_sum = " · ".join(s for s in clean_snips if s)
        summary = f"{base_sum} [Mood: {engram_res}]" if engram_res else base_sum
        engram_rec = bank.register_engram(
            title=dec.engram_title or f"Milestone v{cycle_num}",
            keywords=dec.engram_keywords,
            summary=summary,
            lora_path=str(engram_gguf),
            engram_id=f"engram_{e_idx:03d}",
            peft_path=str(engram_dir),
            resonance=engram_res,
        )
    else:
        bank.get_active_lora_paths(persist_ids=False)
        bank.save()

    # Archive consumed daily_fuel.consuming.jsonl so tomorrow starts fresh (path recorded in ledger for rollback recovery!)
    chat_turns_count = 0
    spark_thread_turns_file = 0
    game_sessions_file = 0
    archived_fuel_path: Path | None = None
    if consuming_file.is_file():
        try:
            for ln in consuming_file.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    src_l = str(json.loads(ln).get("source") or "live_chat")
                except Exception:
                    src_l = "live_chat"
                if src_l == "spark_thread":
                    spark_thread_turns_file += 1
                elif src_l == "game_session":
                    game_sessions_file += 1
                else:
                    chat_turns_count += 1
        except Exception:
            chat_turns_count = 0
        arch_dir = bank.root / "fuel_archive"
        arch_dir.mkdir(parents=True, exist_ok=True)
        archived_fuel_path = arch_dir / f"daily_fuel_v{cycle_num:03d}_{ts}.jsonl"
        shutil.move(str(consuming_file), str(archived_fuel_path))

    # Append structured provenance row to cycle_ledger.jsonl (locked-in longitudinal dataset!)
    ai_corner_items = sum(
        1 for it in selected
        if it.source not in ("live_chat", "avatar_chat", "spark_thread", "game_session", "slot1_curiosity", "memory_episode")
    )
    had_ai_corner_visit = any(it.source == "ai_corner" for it in fuel) or (ai_corner_items > 0)
    spark_thread_items = spark_thread_turns_file or sum(1 for it in selected if it.source == "spark_thread")
    game_session_items = game_sessions_file or sum(1 for it in selected if it.source == "game_session")
    spark_items = sum(1 for it in selected if it.source == "slot1_curiosity")
    mix_parts: list[str] = []
    if chat_turns_count > 0:
        mix_parts.append("human_chat")
    if spark_thread_items > 0:
        mix_parts.append("spark_threads")
    if game_session_items > 0:
        mix_parts.append("game_sessions")
    if ai_corner_items > 0:
        mix_parts.append("ai_corner")
    if spark_items > 0:
        mix_parts.append("slot1_sparks")
    ledger_row = {
        "sleep_cycle": cycle_num,
        "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        "fuel_mix_tag": " + ".join(mix_parts) if mix_parts else "memory_only",
        "had_ai_corner_visit": bool(had_ai_corner_visit),
        "external_human_chat_turns": chat_turns_count,
        "external_spark_thread_turns": spark_thread_items,
        "external_game_sessions": game_session_items,
        "external_ai_corner_events": ai_corner_items,
        "internal_slot1_sparks": spark_items,
        "anchor_replay_items": max(0, len(corpus) - len(selected)),
        "action": dec.action,
        "loss_mode": stats.get("loss_mode", eff_loss_mode),
        "salience_score": dec.salience_score,
        "train_loss": stats.get("train_loss"),
        "train_duration_s": stats.get("duration_s"),
        "engram_id": engram_rec["id"] if engram_rec else None,
        "resonance_tags": cycle_resonances,
        "core_backup_dir": str(core_prev_backup) if core_prev_backup.is_dir() else None,
        "core_gguf_backup": str(core_prev_gguf_backup) if core_prev_gguf_backup.is_file() else None,
        "archived_fuel_file": str(archived_fuel_path) if (archived_fuel_path and archived_fuel_path.is_file()) else None,
        "prev_last_sleep_cet": prev_last_sleep_cet,
        "eval_passed": None,
        "eval_total": 24,
        "eval_score_pct": None,
        "eval_delta_pct": None,
        "eval_categories": None,
        "eval_verdict": "PENDING",
        "rem_morning_question": None,
    }
    try:
        with open(bank.root / "cycle_ledger.jsonl", "a", encoding="utf-8") as lf:
            lf.write(json.dumps(ledger_row, ensure_ascii=False) + "\n")
    except Exception:
        pass

    # Refresh Decay-Gated Living Threads (0.70x per untouched cycle, 0 MiB VRAM)
    try:
        import living_threads
        living_threads.sync_living_threads(bank.root, current_sleep_cycles=cycle_num)
    except Exception:
        pass

    return {
        "resident": resident,
        "action": dec.action,
        "cycle": cycle_num,
        "salience_score": dec.salience_score,
        "train_stats": stats,
        "living_core": str(core_dir),
        "crystallized_engram": engram_rec,
    }


def main() -> None:
    for _st in (sys.stdout, sys.stderr):
        try:
            _st.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="Pantheon of Mind — Autonomous Branch C NREM Sleep Consolidator.")
    ap.add_argument("--resident", required=True)
    ap.add_argument("--base-model", required=True, help="HuggingFace repo ID or local path to base model")
    ap.add_argument("--dry-run", action="store_true", help="Evaluate salience & corpus only (0 GPU)")
    ap.add_argument("--force", action="store_true", help="Force sleep even on low-salience day")
    ap.add_argument("--max-steps", type=int, default=24)
    ap.add_argument("--arch", default="llama", help="GGUF architecture for LoRA export (e.g. llama, gemma4, qwen3)")
    ap.add_argument("--engram-scope", default=None, choices=["attn", "attn_mlp"], help="Override Split-Tree engram scope (default: PANTHEON_ENGRAM_SCOPE or attn_mlp)")
    ap.add_argument("--loss-mode", default=None, choices=["sdft", "ce"], help="Sleep training objective: 'sdft' (On-Policy Context-KL Self-Distillation) or 'ce' (legacy Cross-Entropy)")
    args = ap.parse_args()
    res = run_sleep_cycle(args.resident, args.base_model, dry_run=args.dry_run, force_sleep=args.force, max_steps=args.max_steps, arch=args.arch, engram_scope=args.engram_scope, loss_mode=args.loss_mode)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("PANTHEON_SLEEP_JSON:" + json.dumps(res, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
