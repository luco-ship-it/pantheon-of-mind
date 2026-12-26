#!/usr/bin/env python3
"""
AI CORNER — Zero-Skew PEFT Safetensors -> llama.cpp GGUF LoRA Exporter (`export_lora_gguf.py`)
Converts any PEFT attention LoRA (`q_proj`, `k_proj`, `v_proj`, `o_proj`) cleanly to
llama.cpp GGUF LoRA format (`general.type="adapter"`, `adapter.type="lora"`),
compatible with Llama-3, Qwen3/3.5, and Gemma 4 attention layers!
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import gguf
import numpy as np
from safetensors.torch import load_file

PROJ_MAP = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
    "gate_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "down_proj": "ffn_down",
}


def export_peft_to_gguf(adapter_dir: Path, out_gguf: Path, arch: str = "llama") -> Path:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    alpha = float(cfg.get("lora_alpha", cfg.get("r", 16)))
    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_gguf), arch=arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", alpha)

    exported = 0
    for key, t in tensors.items():
        m = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.lora_(A|B)\.weight$", key)
        if not m:
            continue
        layer_idx = int(m.group(1))
        proj_gguf = PROJ_MAP[m.group(2)]
        ab = m.group(3).lower()
        t_name = f"blk.{layer_idx}.{proj_gguf}.weight.lora_{ab}"
        arr = t.float().cpu().numpy()
        # GGUFWriter reverses NumPy (rows, cols) -> ggml (ne0=cols, ne1=rows):
        #   PyTorch lora_A [rank, in_dim]  -> ggml ne0=in_dim, ne1=rank  (exact match!)
        #   PyTorch lora_B [out_dim, rank] -> ggml ne0=rank, ne1=out_dim (exact match!)
        writer.add_tensor(t_name, arr.astype(np.float16))
        exported += 1

    if exported == 0:
        raise RuntimeError(f"No attention LoRA tensors matched in {adapter_dir}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"[GGUF LoRA] Exported {exported} tensors (alpha={alpha}, arch={arch}) -> {out_gguf.name} ({out_gguf.stat().st_size / (1024*1024):.1f} MB)", flush=True)
    return out_gguf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter_dir")
    ap.add_argument("--outfile", required=True)
    ap.add_argument("--arch", default="llama")
    args = ap.parse_args()
    export_peft_to_gguf(Path(args.adapter_dir), Path(args.outfile), arch=args.arch)


if __name__ == "__main__":
    main()
