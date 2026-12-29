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
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Any

import gguf
import numpy as np
from safetensors.torch import load_file, save_file

PROJ_MAP = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
    "gate_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "down_proj": "ffn_down",
}

_ATTN_PROJS = (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.")


def _read_lora_scale(adapter_dir: Path) -> tuple[int, float, dict[str, Any]]:
    cfg_path = adapter_dir / "adapter_config.json"
    cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    r = int(cfg.get("r", 16) or 16)
    alpha = float(cfg.get("lora_alpha", r * 2) or (r * 2))
    return r, alpha / float(max(1, r)), cfg


def merge_lora_adapters_svd(
    adapters_and_weights: list[tuple[Path, float]],
    out_dir: Path,
    attn_only: bool = False,
) -> Path:
    """Exact delta-W space LoRA merge via thin-QR + small-SVD rank-r compression.

    Computes the optimal rank-r approximation to:
        DeltaW_target = sum_i w_i * (alpha_i / r_i) * (B_i @ A_i)
    without ever allocating a dense (d_out x d_in) matrix, invariant to random
    LoRA gauge basis (eliminating B_old @ A_new cross-term noise!), and over the
    FULL UNION of module keys across all adapters (so mixed attn / attn_mlp
    clusters never erase MLP projections).
    """
    import torch  # type: ignore

    valid: list[tuple[Path, float, dict[str, Any], int, float, dict[str, Any]]] = []
    for adir, w in adapters_and_weights:
        st_path = adir / "adapter_model.safetensors"
        if not st_path.is_file():
            continue
        r_i, scale_i, cfg_i = _read_lora_scale(adir)
        sd_i = load_file(str(st_path))
        if attn_only:
            sd_i = {k: v for k, v in sd_i.items() if any(p in k for p in _ATTN_PROJS)}
        if sd_i:
            valid.append((adir, float(w), sd_i, r_i, scale_i, cfg_i))

    if not valid:
        raise RuntimeError("merge_lora_adapters_svd: no valid PEFT safetensors adapters found")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Pick richest adapter config (prefer one containing MLP if not attn_only, else first)
    best_cfg_entry = valid[0]
    if not attn_only:
        for entry in valid:
            if any(".mlp." in k for k in entry[2]):
                best_cfg_entry = entry
                break
    for f in best_cfg_entry[0].iterdir():
        if f.is_file() and f.name not in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copy2(f, out_dir / f.name)

    target_cfg = dict(best_cfg_entry[5])
    target_r = max(entry[3] for entry in valid)
    target_alpha = float(target_cfg.get("lora_alpha", target_r * 2) or (target_r * 2))
    target_scale = target_alpha / float(max(1, target_r))
    target_cfg["r"] = target_r
    target_cfg["lora_alpha"] = int(target_alpha) if float(target_alpha).is_integer() else target_alpha
    if attn_only:
        tm = target_cfg.get("target_modules")
        if isinstance(tm, list):
            target_cfg["target_modules"] = [m for m in tm if m not in ("gate_proj", "up_proj", "down_proj")]
        elif isinstance(tm, str):
            tm_clean = re.sub(r"\|mlp\\\.\([^)]*\)", "", tm)
            tm_clean = re.sub(r"\|(?:gate_proj|up_proj|down_proj)\b", "", tm_clean)
            tm_clean = re.sub(r"\(\?:(self_attn\\\.\([^)]*\))\)", r"\1", tm_clean)
            target_cfg["target_modules"] = tm_clean

    # Discover UNION of all LoRA module prefixes `(prefix + ".lora_A.weight", prefix + ".lora_B.weight")`
    prefixes: list[str] = []
    seen_prefixes: set[str] = set()
    extra_keys: list[str] = []
    seen_extra: set[str] = set()
    for _, _, sd_i, _, _, _ in valid:
        for k in sd_i:
            if k.endswith(".lora_A.weight"):
                pref = k[:-len(".lora_A.weight")]
                if pref not in seen_prefixes:
                    seen_prefixes.add(pref)
                    prefixes.append(pref)
            elif k.endswith(".lora_B.weight"):
                pref = k[:-len(".lora_B.weight")]
                if pref not in seen_prefixes:
                    seen_prefixes.add(pref)
                    prefixes.append(pref)
            elif k not in seen_extra:
                seen_extra.add(k)
                extra_keys.append(k)

    merged: dict[str, Any] = {}
    for pref in prefixes:
        ka = pref + ".lora_A.weight"
        kb = pref + ".lora_B.weight"
        b_blocks: list[Any] = []
        a_blocks: list[Any] = []
        ref_dtype = None
        d_out = None
        d_in = None

        for _, w_i, sd_i, _, scale_i, _ in valid:
            if ka not in sd_i or kb not in sd_i or w_i == 0.0:
                continue
            ta = sd_i[ka].float().cpu()  # [r_i, d_in]
            tb = sd_i[kb].float().cpu()  # [d_out, r_i]
            if ref_dtype is None:
                ref_dtype = sd_i[ka].dtype
                d_out, d_in = int(tb.shape[0]), int(ta.shape[1])
            elif int(tb.shape[0]) != d_out or int(ta.shape[1]) != d_in:
                continue
            factor = (w_i * scale_i) / max(1e-12, target_scale)
            b_blocks.append(tb * factor)
            a_blocks.append(ta)

        if not b_blocks or d_out is None or d_in is None or ref_dtype is None:
            continue

        b_cat = torch.cat(b_blocks, dim=1)  # [d_out, R]
        a_cat = torch.cat(a_blocks, dim=0)  # [R, d_in]
        r_total = int(b_cat.shape[1])

        # Thin QR + small (R x R) SVD: exact Eckart-Young rank-r compression of B_cat @ A_cat
        q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")        # [d_out, q1], [q1, R]
        q_a, r_a = torch.linalg.qr(a_cat.T, mode="reduced")      # [d_in, q2], [q2, R]
        core = r_b @ r_a.T                                       # [q1, q2]
        u, s, vh = torch.linalg.svd(core, full_matrices=False)   # [q1, m], [m], [m, q2]

        k = min(target_r, int(s.shape[0]))
        s_top = torch.clamp(s[:k], min=0.0)
        sqrt_s = torch.sqrt(s_top)
        b_out = (q_b @ u[:, :k]) * sqrt_s.unsqueeze(0)           # [d_out, k]
        a_out = sqrt_s.unsqueeze(1) * (vh[:k, :] @ q_a.T)        # [k, d_in]

        if k < target_r:
            b_pad = torch.zeros((d_out, target_r), dtype=torch.float32)
            a_pad = torch.zeros((target_r, d_in), dtype=torch.float32)
            b_pad[:, :k] = b_out
            a_pad[:k, :] = a_out
            b_out, a_out = b_pad, a_pad

        merged[ka] = a_out.to(ref_dtype).contiguous()
        merged[kb] = b_out.to(ref_dtype).contiguous()

    # Preserve any non-A/B auxiliary keys via weighted average
    for k in extra_keys:
        acc = None
        w_sum = 0.0
        ref_dt = None
        for _, w_i, sd_i, _, _, _ in valid:
            if k in sd_i:
                t = sd_i[k].float().cpu()
                if acc is None:
                    acc = t * w_i
                    ref_dt = sd_i[k].dtype
                elif acc.shape == t.shape:
                    acc = acc + t * w_i
                w_sum += w_i
        if acc is not None and ref_dt is not None:
            merged[k] = (acc / max(1e-12, w_sum)).to(ref_dt).contiguous()

    # Atomic save for both safetensors and adapter_config.json
    st_out = out_dir / "adapter_model.safetensors"
    st_tmp = out_dir / f"adapter_model.safetensors.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        save_file(merged, str(st_tmp))
        os.replace(st_tmp, st_out)
    finally:
        if st_tmp.exists():
            try:
                st_tmp.unlink()
            except Exception:
                pass

    cfg_out = out_dir / "adapter_config.json"
    cfg_tmp = out_dir / f"adapter_config.json.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        cfg_tmp.write_text(json.dumps(target_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(cfg_tmp, cfg_out)
    finally:
        if cfg_tmp.exists():
            try:
                cfg_tmp.unlink()
            except Exception:
                pass
    return out_dir


def export_peft_to_gguf(adapter_dir: Path, out_gguf: Path, arch: str = "llama") -> Path:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    alpha = float(cfg.get("lora_alpha", cfg.get("r", 16)))
    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_gguf = out_gguf.with_suffix(f".gguf.tmp.{os.getpid()}.{threading.get_ident()}")
    writer = gguf.GGUFWriter(str(tmp_gguf), arch=arch)
    try:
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
            raise RuntimeError(f"No LoRA tensors matched in {adapter_dir}")

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    except Exception:
        try:
            writer.close()
        except Exception:
            pass
        if tmp_gguf.exists():
            try:
                tmp_gguf.unlink()
            except Exception:
                pass
        raise
    else:
        writer.close()
        os.replace(tmp_gguf, out_gguf)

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
