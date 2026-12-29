#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: Autonomous Branch C NREM Sleep Consolidator
(`sleep_consolidator.py`)
$0 Forever · Runs inside `_pantheon/.venv` (PyTorch cu128 + PEFT + bitsandbytes 4-bit QLoRA).

Implements Commander G's Branch C Continual Learning Loop:
  1. Autonomous Salience Gate (`salience_scorer.py`):
       - Boring/routine day (e.g. RareDx) -> `SKIP_SLEEP` (0 weight updates!).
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

CET = ZoneInfo("Europe/Warsaw")
PANTHEON_DIR = Path(__file__).resolve().parent
AI_CORNER_ROOT = PANTHEON_DIR.parent

import export_lora_gguf  # noqa: E402
import salience_scorer  # noqa: E402
import semantic_router  # noqa: E402


def _harvest_live_and_curiosity_fuel(
    bank: semantic_router.PantheonBank,
    last_sleep_cet: str = "",
) -> list[salience_scorer.FuelItem]:
    """Harvest ONLY fresh post-sleep live chat turns (`daily_fuel.jsonl`) and explored Slot 1 sparks
    (`curiosity_buffer.json`, strictly excluding `rem_seed` REM dreams per Layer 4E `0` weight updates!).
    """
    items: list[salience_scorer.FuelItem] = []
    daily_file = bank.root / "daily_fuel.jsonl"
    if daily_file.is_file():
        for line in daily_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                u = str(rec.get("user") or "").strip()
                a = str(rec.get("assistant") or "").strip()
                if u or a:
                    items.append(salience_scorer.FuelItem(
                        source=str(rec.get("source") or "live_chat"),
                        text=f"User: {u}\nAssistant: {a}",
                        timestamp_cet=str(rec.get("timestamp_cet") or ""),
                    ))
            except Exception:
                continue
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

# Built-in compact diverse anchor replay examples (70% replay floor so reasoning/math/code never rot!)
ANCHOR_REPLAY_TEXTS: list[str] = [
    "Q: What is 17 * 24?\nA: 17 * 20 = 340, 17 * 4 = 68, 340 + 68 = 408.",
    "Q: Solve 3x - 7 = 20.\nA: 3x = 27, so x = 9.",
    "Q: Write a Python function to check if a number is prime.\nA: def is_prime(n):\n    if n < 2: return False\n    for i in range(2, int(n**0.5)+1):\n        if n % i == 0: return False\n    return True",
    "Q: What is the worst-case time complexity of binary search?\nA: O(log n), because the search interval halves at every step.",
    "Q: All blorps are razzies and all razzies are lazzies. Are all blorps lazzies?\nA: YES, by transitivity of universal inclusion.",
    "Q: A bat and a ball cost $1.10 total; the bat costs $1.00 more than the ball. Ball cost?\nA: 5 cents ($0.05 + $1.05 = $1.10).",
    "Q: What is the capital of Slovakia?\nA: Bratislava.",
    "Q: Explain why sleep consolidation uses replay.\nA: Interleaving old anchor knowledge with new episodic experiences prevents catastrophic forgetting while integrating new structure.",
    "Q: In Python, what does `'abcdef'[1:4]` evaluate to?\nA: `'bcd'` (indices 1, 2, 3).",
    "Q: What HTTP status code means Not Found?\nA: 404.",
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
    """Blend two PEFT LoRA adapters: out = old_weight * old + (1 - old_weight) * new.
    When `attn_only=True` (Split Tree), only `self_attn` (q/k/v/o) tensors enter `living_core`."""
    from safetensors.torch import load_file, save_file  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy metadata/config: keep old_dir's adapter_config.json when attn_only Split Tree is active
    cfg_src = old_dir if (attn_only and (old_dir / "adapter_config.json").is_file()) else new_dir
    for f in new_dir.iterdir():
        if f.is_file() and f.name not in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copy2(f, out_dir / f.name)
    if (cfg_src / "adapter_config.json").is_file():
        shutil.copy2(cfg_src / "adapter_config.json", out_dir / "adapter_config.json")

    def _keep(key: str) -> bool:
        if not attn_only:
            return True
        return any(p in key for p in (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj."))

    old_st = old_dir / "adapter_model.safetensors"
    new_st = new_dir / "adapter_model.safetensors"
    t_new = {k: v for k, v in load_file(str(new_st)).items() if _keep(k)}
    if not old_st.is_file():
        save_file(t_new, str(out_dir / "adapter_model.safetensors"))
        return

    t_old = {k: v for k, v in load_file(str(old_st)).items() if _keep(k)}
    blended = {}
    new_w = 1.0 - old_weight
    for k, v_new in t_new.items():
        if k in t_old and t_old[k].shape == v_new.shape:
            blended[k] = (t_old[k].float() * old_weight + v_new.float() * new_w).to(v_new.dtype)
        else:
            blended[k] = v_new
    save_file(blended, str(out_dir / "adapter_model.safetensors"))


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
    args = TrainingArguments(
        output_dir=str(out_delta_dir / "_tmp_train"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_steps=max_steps,
        learning_rate=lr,
        bf16=True,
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
    eff_engram_scope = (
        engram_scope
        or os.environ.get("PANTHEON_ENGRAM_SCOPE", "attn_mlp").strip().lower()
    )
    if eff_engram_scope not in ("attn", "attn_mlp"):
        eff_engram_scope = "attn_mlp"
    studio_dir = AI_CORNER_ROOT / resident
    bank = semantic_router.PantheonBank(resident)
    last_sleep_cet = bank.get_last_sleep_cet()
    mem_fuel = salience_scorer.harvest_resident_memory_fuel(studio_dir, max_entries=6)
    if last_sleep_cet:
        mem_fuel = [it for it in mem_fuel if not it.timestamp_cet or it.timestamp_cet > last_sleep_cet]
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
    corpus = _build_training_corpus(selected, anchor_ratio=0.70)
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

    # Split Tree (Option B): routine sleep trains gentle `attn`; milestone sleep trains
    # `attn_mlp` ONCE, blends ONLY `attn` into `living_core`, and crystallizes full `attn_mlp` into the Engram!
    train_scope = eff_engram_scope if dec.action == "CRYSTALLIZE_ENGRAM" else "attn"
    delta_dir = bank.root / f"sleep_v{cycle_num:03d}_{ts}_delta"
    stats = run_qlora_nrem(base_model_id, corpus, delta_dir, max_steps=max_steps, lora_scope=train_scope)
    stats["train_scope"] = train_scope
    stats["living_core_scope"] = "attn"

    # Branch C Step 1: Update Living Core LoRA via 0.85/0.15 EMA blend (ALWAYS gentle `attn`-only!)
    core_dir = bank.root / "living_core_lora"
    core_prev_backup = bank.root / f"living_core_backup_v{cycle_num - 1:03d}"
    if core_dir.is_dir():
        if core_prev_backup.exists():
            shutil.rmtree(core_prev_backup, ignore_errors=True)
        shutil.copytree(core_dir, core_prev_backup)
    _ema_blend_safetensors(
        core_prev_backup if core_prev_backup.is_dir() else Path("__none__"),
        delta_dir,
        core_dir,
        old_weight=0.85,
        attn_only=True,
    )
    core_gguf = bank.root / "living_core.gguf"
    export_lora_gguf.export_peft_to_gguf(core_dir, core_gguf, arch=arch)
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
        )
    else:
        bank.get_active_lora_paths(persist_ids=False)
        bank.save()

    # Archive consumed daily_fuel.jsonl so tomorrow starts fresh
    daily_file = bank.root / "daily_fuel.jsonl"
    chat_turns_count = 0
    spark_thread_turns_file = 0
    game_sessions_file = 0
    if daily_file.is_file():
        try:
            for ln in daily_file.read_text(encoding="utf-8").splitlines():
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
        shutil.move(str(daily_file), str(arch_dir / f"daily_fuel_v{cycle_num:03d}_{ts}.jsonl"))

    # Append structured provenance row to cycle_ledger.jsonl (locked-in longitudinal dataset!)
    ai_corner_items = sum(1 for it in selected if it.source not in ("live_chat", "spark_thread", "game_session", "slot1_curiosity"))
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


if __name__ == "__main__":
    main()
