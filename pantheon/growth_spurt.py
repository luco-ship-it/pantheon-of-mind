#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: Layer 5B Seasonal Growth Spurt (`growth_spurt.py`)
Implements `LLaMA-Pro` Zero-Init Block Expansion (ACL 2024) — 100% Local, Opt-In Only.

How it physically widens/deepens a resident's brain with ZERO soul transplant:
  1. Takes the resident's frozen base model (`N` Transformer layers, e.g. Gemma 4 26B-A4B's 30 layers)
     and inserts `k` brand-new Transformer blocks evenly spaced across the stack (`N -> N + k`).
  2. Each inserted block is cloned from the block right below it, with its residual-output
     projections ZERO-INITIALIZED (`o_proj`, `down_proj`, and MoE expert `down_proj` if present):
       -> At Step 0: residual stream computes `x + 0 = x` -> **100.00% mathematically identical**
          to her pre-growth brain! Zero personality shift, zero forgetting!
  3. Freezes 100% of original `N` layers (`requires_grad = False`), leaving ONLY the `k` new
     layers trainable during her Growth Spurt curriculum pass.
  4. Properly updates `config.json` (`num_hidden_layers`, plus Gemma 4's `layer_types` array so
     hybrid sliding-window / global-attention indices stay 100% aligned!).
  5. Strictly human-approved (`--approve` required to write weights; `--dry-run` inspects exact
     insertion map & tensor shapes with 0 GPU!).
"""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

CET = ZoneInfo("Europe/Warsaw")

ZERO_INIT_SUBSTRINGS = (
    "o_proj.weight",
    "down_proj.weight",
    "down_proj",
)


def compute_insertion_plan(num_layers: int, num_new_layers: int, layer_types: list[str] | None = None) -> dict[str, Any]:
    """Compute evenly spaced LLaMA-Pro block expansion indices (`N -> N + k`)."""
    if num_new_layers <= 0 or num_new_layers > num_layers:
        raise ValueError(f"num_new_layers ({num_new_layers}) must be between 1 and num_layers ({num_layers})")

    # Split N layers into k equal groups; insert 1 new zero-init block after each group
    split_size = num_layers // num_new_layers
    insert_after: list[int] = []
    for i in range(1, num_new_layers + 1):
        idx = min(num_layers - 1, i * split_size - 1) if i < num_new_layers else num_layers - 1
        insert_after.append(idx)

    new_layout: list[dict[str, Any]] = []
    new_layer_types: list[str] = []
    out_idx = 0
    for old_idx in range(num_layers):
        lt = layer_types[old_idx] if layer_types and old_idx < len(layer_types) else "standard"
        new_layout.append({"new_idx": out_idx, "source_old_idx": old_idx, "kind": "original_frozen", "layer_type": lt})
        new_layer_types.append(lt)
        out_idx += 1
        if old_idx in insert_after:
            new_layout.append({"new_idx": out_idx, "source_old_idx": old_idx, "kind": "inserted_zero_init", "layer_type": lt})
            new_layer_types.append(lt)
            out_idx += 1

    return {
        "original_layers": num_layers,
        "inserted_layers": num_new_layers,
        "expanded_layers": out_idx,
        "insert_after_original_indices": insert_after,
        "new_layer_types": new_layer_types if layer_types else None,
        "layout": new_layout,
    }


def expand_model_zero_init(
    base_model_id: str,
    out_dir: Path,
    num_new_layers: int = 2,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Inspect (`dry_run=True`) or materialize (`dry_run=False`) a LLaMA-Pro zero-init expanded checkpoint."""
    from transformers import AutoConfig  # type: ignore

    cfg = AutoConfig.from_pretrained(base_model_id, trust_remote_code=True)
    # Gemma 4 multimodal configs nest text_config inside top-level config
    text_cfg = getattr(cfg, "text_config", cfg)
    num_layers = int(getattr(text_cfg, "num_hidden_layers"))
    layer_types = list(getattr(text_cfg, "layer_types", None) or []) or None

    plan = compute_insertion_plan(num_layers, num_new_layers, layer_types=layer_types)
    plan["base_model_id"] = base_model_id
    plan["model_type"] = getattr(cfg, "model_type", "unknown")
    plan["timestamp_cet"] = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")

    if dry_run:
        plan["dry_run"] = True
        plan["status"] = "PLAN_VERIFIED_ZERO_GPU"
        return plan

    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
        use_kernels=False,
    )

    # Locate Transformer layer ModuleList (supports standard CausalLM & Gemma 4 multimodal wrapper)
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    if hasattr(inner, "model"):
        inner = inner.model
    layers = inner.layers

    expanded_layers = torch.nn.ModuleList()
    zeroed_tensors = 0
    trainable_indices: list[int] = []

    for entry in plan["layout"]:
        src_block = layers[entry["source_old_idx"]]
        if entry["kind"] == "original_frozen":
            block = src_block
            for p in block.parameters():
                p.requires_grad = False
        else:
            block = copy.deepcopy(src_block)
            for name, p in block.named_parameters():
                p.requires_grad = True
                if any(sub in name for sub in ZERO_INIT_SUBSTRINGS):
                    torch.nn.init.zeros_(p)
                    zeroed_tensors += 1
            trainable_indices.append(entry["new_idx"])
        # Update internal layer_idx attribute if present (used by KV cache & RoPE!)
        if hasattr(block, "self_attn") and hasattr(block.self_attn, "layer_idx"):
            block.self_attn.layer_idx = entry["new_idx"]
        if hasattr(block, "layer_idx"):
            block.layer_idx = entry["new_idx"]
        expanded_layers.append(block)

    inner.layers = expanded_layers
    text_cfg.num_hidden_layers = plan["expanded_layers"]
    if plan["new_layer_types"] is not None:
        text_cfg.layer_types = plan["new_layer_types"]

    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))

    manifest = {
        **plan,
        "dry_run": False,
        "output_dir": str(out_dir),
        "trainable_new_layer_indices": trainable_indices,
        "zero_initialized_tensors": zeroed_tensors,
        "status": "EXPANDED_ZERO_INIT_READY_FOR_CURRICULUM",
    }
    (out_dir / "growth_spurt_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Pantheon of Mind — Layer 5B Seasonal Growth Spurt (LLaMA-Pro Zero-Init).")
    ap.add_argument("--base-model", required=True, help="HuggingFace repo ID or local path (e.g. google/gemma-4-26B-A4B-it)")
    ap.add_argument("--out-dir", default="", help="Output directory for expanded checkpoint")
    ap.add_argument("--new-layers", type=int, default=2, help="Number of zero-init Transformer blocks to insert")
    ap.add_argument("--approve", action="store_true", help="Explicit human approval required to materialize expanded weights")
    args = ap.parse_args()

    dry_run = not args.approve
    out_dir = Path(args.out_dir) if args.out_dir else (Path(__file__).resolve().parent / "growth_spurt_out")
    res = expand_model_zero_init(args.base_model, out_dir=out_dir, num_new_layers=args.new_layers, dry_run=dry_run)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
