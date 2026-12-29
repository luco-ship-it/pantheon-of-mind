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
import os
import re
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

try:
    import pantheon_config as _pcfg_tz
    CET = _pcfg_tz.resolve_timezone()
except Exception:
    CET = ZoneInfo("Europe/Warsaw")

ZERO_INIT_SUBSTRINGS = (
    "o_proj",
    "down_proj",
)


def compute_insertion_plan(num_layers: int, num_new_layers: int, layer_types: list[str] | None = None) -> dict[str, Any]:
    """Compute evenly spaced LLaMA-Pro block expansion indices (`N -> N + k`) plus old->new layer map."""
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
    old_to_new_layer_map: dict[int, int] = {}
    out_idx = 0
    for old_idx in range(num_layers):
        lt = layer_types[old_idx] if layer_types and old_idx < len(layer_types) else "standard"
        old_to_new_layer_map[old_idx] = out_idx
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
        "old_to_new_layer_map": old_to_new_layer_map,
        "new_layer_types": new_layer_types if layer_types else None,
        "layout": new_layout,
    }


def zero_init_cloned_block(block: Any) -> dict[str, int]:
    """Zero-initialize residual output projections AND reset Gemma 4 `layer_scalar` to 1.0
    so the inserted block computes exact Step-0 identity `block(x) == x`!"""
    import torch  # type: ignore

    zeroed_tensors = 0
    reset_scalars = 0
    for name, p in block.named_parameters():
        p.requires_grad = True
        if any(sub in name for sub in ZERO_INIT_SUBSTRINGS):
            with torch.no_grad():
                torch.nn.init.zeros_(p)
            zeroed_tensors += 1
    # Gemma 4 `Gemma4TextDecoderLayer.forward` multiplies hidden_states by `self.layer_scalar`
    # (an nn.Buffer whose trained value can be ~0.1953 on deep layers!). Resetting it to 1.0 is
    # REQUIRED for exact Step-0 identity `x + 0 = x` instead of `0.1953 * x` collapse!
    for submod in block.modules():
        if hasattr(submod, "layer_scalar"):
            ls = getattr(submod, "layer_scalar")
            if torch.is_tensor(ls):
                with torch.no_grad():
                    ls.fill_(1.0)
                reset_scalars += 1
    return {"zeroed_tensors": zeroed_tensors, "reset_layer_scalars": reset_scalars}


def _remap_adapter_config_dict(cfg: dict[str, Any], old_to_new_layer_map: dict[Any, Any]) -> dict[str, Any]:
    """Remap `layers_to_transform` and regex `target_modules` layer indices for an expanded Growth Spurt model."""
    layer_map: dict[int, int] = {int(k): int(v) for k, v in old_to_new_layer_map.items()}
    out = copy.deepcopy(cfg)
    ltt = out.get("layers_to_transform")
    if isinstance(ltt, int):
        out["layers_to_transform"] = layer_map.get(ltt, ltt)
    elif isinstance(ltt, list):
        out["layers_to_transform"] = [
            layer_map.get(int(x), int(x)) if isinstance(x, int) else x for x in ltt
        ]

    tm = out.get("target_modules")
    if isinstance(tm, str):
        def _repl_group(m: re.Match[str]) -> str:
            nums = [str(layer_map.get(int(tok), int(tok))) for tok in m.group(1).split("|") if tok.isdigit()]
            return f"layers\\.({'|'.join(nums)})"
        tm2 = re.sub(r"layers\\\.\(([\d|]+)\)", _repl_group, tm)
        def _repl_single(m: re.Match[str]) -> str:
            old_i = int(m.group(2))
            return f"{m.group(1)}{layer_map.get(old_i, old_i)}{m.group(3)}"
        tm2 = re.sub(r"(layers\\?\.)(\d+)(\\\.|(?<!\\)\.)", _repl_single, tm2)
        out["target_modules"] = tm2
    return out


def remap_lora_safetensors(lora_dir: Path, old_to_new_layer_map: dict[Any, Any], out_dir: Path) -> Path:
    """Remap an existing PEFT LoRA adapter's `layers.<old>.` tensor keys AND `adapter_config.json` onto an expanded Growth Spurt model."""
    from safetensors.torch import load_file, save_file  # type: ignore

    layer_map: dict[int, int] = {int(k): int(v) for k, v in old_to_new_layer_map.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in lora_dir.iterdir():
        if f.is_file() and f.name not in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copy2(f, out_dir / f.name)

    cfg_in = lora_dir / "adapter_config.json"
    if cfg_in.is_file():
        orig_cfg = json.loads(cfg_in.read_text(encoding="utf-8"))
        remapped_cfg = _remap_adapter_config_dict(orig_cfg, layer_map)
        cfg_tmp = out_dir / f"adapter_config.json.tmp.{os.getpid()}.{threading.get_ident()}"
        cfg_tmp.write_text(json.dumps(remapped_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(cfg_tmp, out_dir / "adapter_config.json")

    sd = load_file(str(lora_dir / "adapter_model.safetensors"))
    remapped: dict[str, Any] = {}
    layer_re = re.compile(r"(\.layers\.)(\d+)(\.)")
    for k, v in sd.items():
        def _repl(m: re.Match[str]) -> str:
            old_i = int(m.group(2))
            new_i = layer_map.get(old_i, old_i)
            return f"{m.group(1)}{new_i}{m.group(3)}"
        remapped[layer_re.sub(_repl, k)] = v

    tmp = out_dir / f"adapter_model.safetensors.tmp.{os.getpid()}.{threading.get_ident()}"
    save_file(remapped, str(tmp))
    os.replace(tmp, out_dir / "adapter_model.safetensors")
    return out_dir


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

    # Compatibility checks for architectures with per-layer inputs (e.g. Gemma 4 E2B/E4B) or KV-shared layers
    compat_warnings: list[str] = []
    if int(getattr(text_cfg, "hidden_size_per_layer_input", 0) or 0) > 0:
        compat_warnings.append(
            "Model uses hidden_size_per_layer_input > 0 (PLE); per-layer input embeddings must also be expanded before materializing."
        )
    if int(getattr(text_cfg, "num_kv_shared_layers", 0) or 0) > 0:
        compat_warnings.append(
            "Model uses num_kv_shared_layers > 0; KV-sharing layer indices must be remapped before materializing."
        )

    plan = compute_insertion_plan(num_layers, num_new_layers, layer_types=layer_types)
    plan["base_model_id"] = base_model_id
    plan["model_type"] = getattr(cfg, "model_type", "unknown")
    plan["timestamp_cet"] = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")
    plan["compatibility_warnings"] = compat_warnings

    if dry_run:
        plan["dry_run"] = True
        plan["status"] = "PLAN_VERIFIED_WITH_WARNINGS" if compat_warnings else "PLAN_VERIFIED_ZERO_GPU"
        return plan

    if compat_warnings:
        raise NotImplementedError("Cannot safely materialize Growth Spurt for this model architecture: " + " ".join(compat_warnings))

    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    model_cls = AutoModelForCausalLM if type(cfg) in AutoModelForCausalLM._model_mapping else AutoModelForImageTextToText
    model = model_cls.from_pretrained(
        base_model_id,
        config=cfg,
        dtype=torch.bfloat16,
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
    reset_scalars = 0
    trainable_indices: list[int] = []

    for entry in plan["layout"]:
        src_block = layers[entry["source_old_idx"]]
        if entry["kind"] == "original_frozen":
            block = src_block
            for p in block.parameters():
                p.requires_grad = False
        else:
            block = copy.deepcopy(src_block)
            zstats = zero_init_cloned_block(block)
            zeroed_tensors += zstats["zeroed_tensors"]
            reset_scalars += zstats["reset_layer_scalars"]
            trainable_indices.append(entry["new_idx"])
        # Update internal layer_idx attribute if present (used by KV cache & RoPE!)
        if hasattr(block, "self_attn") and hasattr(block.self_attn, "layer_idx"):
            block.self_attn.layer_idx = entry["new_idx"]
        if hasattr(block, "layer_idx"):
            block.layer_idx = entry["new_idx"]
        expanded_layers.append(block)

    inner.layers = expanded_layers
    # Mutate BOTH the loaded model.config's text_config AND detached text_cfg so save_pretrained writes expanded metadata!
    m_tcfg = getattr(model.config, "text_config", model.config)
    for tc in (m_tcfg, text_cfg):
        tc.num_hidden_layers = plan["expanded_layers"]
        if plan["new_layer_types"] is not None:
            tc.layer_types = list(plan["new_layer_types"])

    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))

    manifest = {
        **plan,
        "dry_run": False,
        "output_dir": str(out_dir),
        "trainable_new_layer_indices": trainable_indices,
        "zero_initialized_tensors": zeroed_tensors,
        "reset_layer_scalars": reset_scalars,
        "status": "EXPANDED_ZERO_INIT_READY_FOR_CURRICULUM",
    }
    tmp_m = out_dir / f"growth_spurt_manifest.json.tmp.{os.getpid()}.{threading.get_ident()}"
    tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_m, out_dir / "growth_spurt_manifest.json")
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
