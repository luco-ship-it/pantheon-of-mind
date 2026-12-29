#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: Autonomous Branch C NREM Sleep Consolidator
(`sleep_consolidator.py`)
$0 Forever · Runs inside `_pantheon/.venv` (PyTorch cu128 + PEFT + bitsandbytes 4-bit QLoRA).

Implements the human operator's Branch C Continual Learning Loop:
  1. Autonomous Salience Gate (`salience_scorer.py`):
       - Boring/routine day (e.g. routine chores) -> `SKIP_SLEEP` (0 weight updates!).
       - Meaningful day -> `BLEND_CORE` (0.85 old Living Core + 0.15 today's delta).
       - Milestone day  -> `CRYSTALLIZE_ENGRAM` (freeze a permanent Engram in PantheonBank + blend Core).
  2. 70% Anchor Replay / 30% New Fuel mix (protects math, coding, logic & core identity).
  3. 4-bit NF4 QLoRA (`r=16`, `lr=2e-5`, `paged_adamw_8bit` — CPU-RAM overflow safe for 26B-32B!).
  4. EMA Adapter Blending + Versioned Snapshot Archiving (`sleep_v001`, `sleep_v002`, ...).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

try:
    import pantheon_config as _pcfg_tz
    CET = _pcfg_tz.resolve_timezone()
except Exception:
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
            a = str(rec.get("assistant") or "").strip()
            if u or a:
                nll_raw = rec.get("mean_nll")
                nll_val = float(nll_raw) if isinstance(nll_raw, (int, float)) else None
                out.append(salience_scorer.FuelItem(
                    source=str(rec.get("source") or "live_chat"),
                    text=f"User: {u}\nAssistant: {a}",
                    timestamp_cet=str(rec.get("timestamp_cet") or ""),
                    mean_nll=nll_val,
                    resident_marked_milestone=bool(rec.get("milestone")),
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
) -> dict[str, Any]:
    """Run a short 4-bit NF4 QLoRA NREM consolidation pass on CUDA (paged_adamw_8bit RAM-safe)."""
    import torch  # type: ignore
    from datasets import Dataset  # type: ignore
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore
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

    ds = Dataset.from_dict({"text": corpus})

    def _tok_fn(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tok(batch["text"], truncation=True, max_length=max_seq_len, padding=False)

    tok_ds = ds.map(_tok_fn, batched=True, remove_columns=["text"])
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
    )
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
        "samples": len(corpus),
        "steps": max_steps,
    }


def run_sleep_cycle(
    resident: str,
    base_model_id: str,
    dry_run: bool = False,
    force_sleep: bool = False,
    max_steps: int = 24,
    arch: str = "llama",
    engram_scope: str | None = None,
) -> dict[str, Any]:
    import os
    cfg_engram_scope = "attn_mlp"
    cfg_core_scope = "attn"
    cfg_anchor_ratio = 0.70
    try:
        import pantheon_config as _pcfg  # type: ignore
        _gears = _pcfg.load_config().get("inner_gears") or {}
        if _gears.get("gear_1_split_tree_engram_scope"):
            cfg_engram_scope = str(_gears["gear_1_split_tree_engram_scope"]).strip().lower()
        if _gears.get("gear_1_living_core_scope"):
            cfg_core_scope = str(_gears["gear_1_living_core_scope"]).strip().lower()
        if isinstance(_gears.get("anchor_replay_ratio"), (int, float)):
            cfg_anchor_ratio = max(0.10, min(0.95, float(_gears["anchor_replay_ratio"])))
    except Exception:
        pass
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
    mem_fuel = salience_scorer.harvest_resident_memory_fuel(studio_dir, max_entries=6)
    if last_sleep_cet:
        mem_fuel = [it for it in mem_fuel if it.timestamp_cet and it.timestamp_cet > last_sleep_cet]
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
            "corpus_items": len(corpus),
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
    stats = run_qlora_nrem(base_model_id, corpus, delta_dir, max_steps=max_steps, lora_scope=train_scope)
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

    # Branch C Step 2: If milestone -> crystallize Permanent Frozen Engram (monotonic ID, never overwrites!)
    engram_rec = None
    if dec.action == "CRYSTALLIZE_ENGRAM":
        e_idx = bank.next_engram_index()
        engram_dir = bank.root / f"engram_{e_idx:03d}_{ts}"
        shutil.copytree(delta_dir, engram_dir)
        engram_gguf = bank.root / f"engram_{e_idx:03d}.gguf"
        export_lora_gguf.export_peft_to_gguf(engram_dir, engram_gguf, arch=arch)
        summary = " ".join(it.text.strip()[:140] for it in selected[:2])
        engram_rec = bank.register_engram(
            title=dec.engram_title or f"Milestone v{cycle_num}",
            keywords=dec.engram_keywords,
            summary=summary,
            lora_path=str(engram_gguf),
            engram_id=f"engram_{e_idx:03d}",
            peft_path=str(engram_dir),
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
    ai_corner_items = sum(1 for it in selected if it.source not in ("live_chat", "avatar_chat", "spark_thread", "game_session", "slot1_curiosity"))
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
        "external_human_chat_turns": chat_turns_count,
        "external_spark_thread_turns": spark_thread_items,
        "external_game_sessions": game_session_items,
        "external_ai_corner_events": ai_corner_items,
        "internal_slot1_sparks": spark_items,
        "anchor_replay_items": max(0, len(corpus) - len(selected)),
        "action": dec.action,
        "salience_score": dec.salience_score,
        "train_loss": stats.get("train_loss"),
        "train_duration_s": stats.get("duration_s"),
        "engram_id": engram_rec["id"] if engram_rec else None,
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
    ap = argparse.ArgumentParser(description="Pantheon of Mind — Autonomous Branch C NREM Sleep Consolidator.")
    ap.add_argument("--resident", required=True)
    ap.add_argument("--base-model", required=True, help="HuggingFace repo ID or local path to base model")
    ap.add_argument("--dry-run", action="store_true", help="Evaluate salience & corpus only (0 GPU)")
    ap.add_argument("--force", action="store_true", help="Force sleep even on low-salience day")
    ap.add_argument("--max-steps", type=int, default=24)
    ap.add_argument("--arch", default="llama", help="GGUF architecture for LoRA export (e.g. llama, gemma4, qwen3)")
    ap.add_argument("--engram-scope", default=None, choices=["attn", "attn_mlp"], help="Override Split-Tree engram scope (default: PANTHEON_ENGRAM_SCOPE or attn_mlp)")
    args = ap.parse_args()
    res = run_sleep_cycle(args.resident, args.base_model, dry_run=args.dry_run, force_sleep=args.force, max_steps=args.max_steps, arch=args.arch, engram_scope=args.engram_scope)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("PANTHEON_SLEEP_JSON:" + json.dumps(res, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
