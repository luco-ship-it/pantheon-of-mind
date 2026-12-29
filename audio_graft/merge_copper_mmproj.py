#!/usr/bin/env python3
"""
merge_copper_mmproj.py — Unified Gemma 4 Vision + Audio mmproj.gguf Builder
===========================================================================
Merges Copper's existing Vision-only `gemma4v` mmproj.gguf (read-only) with a
Colab-trained `gemma4a` Conformer audio checkpoint (`.safetensors` + JSON config)
into a single unified `copper_vision_audio_mmproj.gguf` compliant with stock
`llama.cpp` `b13683` (`tools/mtmd/mtmd-model.cpp` + `tools/mtmd/models/gemma4a.cpp`).

Zero third-party dependencies beyond Python stdlib + NumPy ($0, 0 GPU, 0 downloads).

Key llama.cpp b13683 invariants enforced:
  1. Mixed-modality KV routing (`mtmd-model.cpp:87-151`):
       - `clip.has_vision_encoder = true`, `clip.has_audio_encoder = true`
       - `clip.vision.projector_type = "gemma4v"`
       - `clip.audio.projector_type  = "gemma4a"`
       - Drops ambiguous single `clip.projector_type` so mtmd reads both per-modality keys.
  2. Never sets both `clip.use_gelu = true` and `clip.use_silu = true`
     (`mtmd-model.cpp:248` throws if both are true; gemma4v hardcodes GELU and gemma4a
     hardcodes SiLU in C++).
  3. Validates `clip.audio.projection_dim == clip.vision.projection_dim`
     (`mtmd.cpp:1019-1042`, 2816 == 2816 on Gemma 4 26B-A4B with 0 deepstack layers).
  4. Keeps all audio weights inside the `a.*` / `mm.a.*` namespaces (zero collision with
     vision `v.*` / `mm.*`).
  5. Handles the upstream `tensor_mapping.py` `conv_norm` / `norm_conv` swap enforced by
     `mtmd-model.cpp:4263-4272`:
       - Pre-conv_pw1 norm (`lconv1d.pre_layer_norm` -> `layer.norm_conv_w`) writes to
         `a.blk.{il}.conv_norm.{weight,bias}`.
       - Post-conv_dw norm (`lconv1d.conv_norm` -> `layer.conv_norm_w`) writes to
         `a.blk.{il}.norm_conv.{weight,bias}`.
     Already-GGUF `a.blk.*` inputs are NOT double-swapped (override via flags if needed).
  6. Preserves `Gemma4ClippableLinear` clamp metadata as companion scalar F32 tensors:
     `<tensor_base>.{input_min,input_max,output_min,output_max}` (`mtmd-model.cpp:4285-4304`).
  7. Squeezes depthwise Conv1d weights `[C, 1, K]` -> `[C, K]` (GGUF `ne=[K, C]`) for
     `ggml_ssm_conv` (`gemma4a.cpp:28, 265-272`).
  8. Copies all Vision tensors byte-for-byte (supports F32/F16/BF16/Q8_0/Q4_*/etc.).

Usage:
  python merge_copper_mmproj.py --self-test
  python merge_copper_mmproj.py \
      --vision-mmproj path/to/mmproj-gemma-4-26B-A4B-it-BF16.gguf \
      --audio-safetensors path/to/copper_gemma4a.safetensors \
      --audio-config path/to/copper_gemma4a_config.json \
      --output path/to/copper_vision_audio_mmproj.gguf \
      --audio-dtype preserve
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# GGUF v3 Constants & Minimal Pure-Python Reader/Writer
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCT: Dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

# GGML tensor type IDs (verified against ggml-org/llama.cpp b13683)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q8_1 = 9
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15
GGML_TYPE_BF16 = 30

# (block_size, type_size_bytes) for exact size verification when known
_GGML_TYPE_LAYOUT: Dict[int, Tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q5_0: (32, 22),
    GGML_TYPE_Q5_1: (32, 24),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q8_1: (32, 36),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_Q8_K: (256, 292),
    GGML_TYPE_BF16: (1, 2),
}

_GGML_TYPE_NAME: Dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q4_1: "Q4_1",
    GGML_TYPE_Q5_0: "Q5_0",
    GGML_TYPE_Q5_1: "Q5_1",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_Q8_1: "Q8_1",
    GGML_TYPE_Q2_K: "Q2_K",
    GGML_TYPE_Q3_K: "Q3_K",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_Q5_K: "Q5_K",
    GGML_TYPE_Q6_K: "Q6_K",
    GGML_TYPE_Q8_K: "Q8_K",
    GGML_TYPE_BF16: "BF16",
}

_SAFETENSORS_DTYPES: Dict[str, Tuple[str, int]] = {
    "F32": ("f4", GGML_TYPE_F32),
    "F16": ("f2", GGML_TYPE_F16),
    "BF16": ("bf16", GGML_TYPE_BF16),
}


def _align_up(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _pad_bytes(fp, alignment: int) -> None:
    pos = fp.tell()
    target = _align_up(pos, alignment)
    if target > pos:
        fp.write(b"\x00" * (target - pos))


def _bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    u32 = np.asarray(raw_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _f32_to_bf16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even (handles normal, subnormal, inf/nan cleanly)
    rounding_bias = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    return ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)


@dataclass
class GGUFKV:
    vtype: int
    value: Any
    elem_type: Optional[int] = None  # populated when vtype == GGUF_TYPE_ARRAY


@dataclass
class GGUFTensorInfo:
    name: str
    ne: Tuple[int, ...]  # GGUF order (innermost dim first)
    ggml_type: int
    offset: int          # relative to data_start
    nbytes: int          # computed exact or span-bounded byte count


@dataclass
class GGUFFile:
    path: Path
    version: int
    alignment: int
    kvs: Dict[str, GGUFKV]
    kv_order: List[str]
    tensors: List[GGUFTensorInfo]
    data_start: int


def _read_exact(fp, n: int) -> bytes:
    buf = fp.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF: wanted {n} bytes, got {len(buf)}")
    return buf


def _read_gguf_str(fp) -> str:
    (n,) = struct.unpack("<Q", _read_exact(fp, 8))
    return _read_exact(fp, n).decode("utf-8")


def _write_gguf_str(fp, s: str) -> None:
    b = s.encode("utf-8")
    fp.write(struct.pack("<Q", len(b)))
    fp.write(b)


def _read_gguf_val(fp, vtype: int) -> GGUFKV:
    if vtype == GGUF_TYPE_STRING:
        return GGUFKV(vtype=vtype, value=_read_gguf_str(fp))
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12))
        if elem_type == GGUF_TYPE_STRING:
            vals = [_read_gguf_str(fp) for _ in range(count)]
        elif elem_type in _SCALAR_STRUCT:
            fmt = _SCALAR_STRUCT[elem_type]
            size = struct.calcsize(fmt)
            raw = _read_exact(fp, size * count)
            vals = [x[0] for x in struct.iter_unpack(fmt, raw)] if count > 0 else []
        elif elem_type == GGUF_TYPE_ARRAY:
            vals = [_read_gguf_val(fp, elem_type) for _ in range(count)]
        else:
            raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
        return GGUFKV(vtype=vtype, value=vals, elem_type=elem_type)
    if vtype in _SCALAR_STRUCT:
        fmt = _SCALAR_STRUCT[vtype]
        (val,) = struct.unpack(fmt, _read_exact(fp, struct.calcsize(fmt)))
        return GGUFKV(vtype=vtype, value=val)
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def _write_gguf_val(fp, kv: GGUFKV) -> None:
    vtype = kv.vtype
    if vtype == GGUF_TYPE_STRING:
        _write_gguf_str(fp, str(kv.value))
    elif vtype == GGUF_TYPE_ARRAY:
        assert kv.elem_type is not None, "Array KV missing elem_type"
        vals = list(kv.value)
        fp.write(struct.pack("<IQ", kv.elem_type, len(vals)))
        if kv.elem_type == GGUF_TYPE_STRING:
            for item in vals:
                _write_gguf_str(fp, str(item))
        elif kv.elem_type in _SCALAR_STRUCT:
            fmt = _SCALAR_STRUCT[kv.elem_type]
            for item in vals:
                fp.write(struct.pack(fmt, item))
        elif kv.elem_type == GGUF_TYPE_ARRAY:
            for item in vals:
                _write_gguf_val(fp, item)
        else:
            raise ValueError(f"Unsupported GGUF array element type: {kv.elem_type}")
    elif vtype in _SCALAR_STRUCT:
        fp.write(struct.pack(_SCALAR_STRUCT[vtype], kv.value))
    else:
        raise ValueError(f"Unsupported GGUF value type: {vtype}")


def _ggml_nbytes(ne: Sequence[int], ggml_type: int) -> Optional[int]:
    if ggml_type not in _GGML_TYPE_LAYOUT:
        return None
    blck, type_size = _GGML_TYPE_LAYOUT[ggml_type]
    if not ne:
        return 0
    if ne[0] % blck != 0:
        raise ValueError(
            f"Tensor dim ne[0]={ne[0]} is not divisible by block size {blck} for type {_GGML_TYPE_NAME.get(ggml_type, ggml_type)}"
        )
    n_blocks = ne[0] // blck
    rest = 1
    for d in ne[1:]:
        rest *= d
    return n_blocks * type_size * rest


def read_gguf(path: Path) -> GGUFFile:
    file_size = path.stat().st_size
    with path.open("rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: invalid GGUF magic {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fp, 20))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version} (expected 2 or 3)")

        kvs: Dict[str, GGUFKV] = {}
        kv_order: List[str] = []
        for _ in range(n_kv):
            key = _read_gguf_str(fp)
            (vtype,) = struct.unpack("<I", _read_exact(fp, 4))
            kvs[key] = _read_gguf_val(fp, vtype)
            kv_order.append(key)

        raw_tensors: List[Tuple[str, Tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(fp)
            (n_dims,) = struct.unpack("<I", _read_exact(fp, 4))
            ne = struct.unpack(f"<{n_dims}Q", _read_exact(fp, 8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(fp, 12))
            raw_tensors.append((name, tuple(int(x) for x in ne), int(ggml_type), int(offset)))

        alignment = int(kvs["general.alignment"].value) if "general.alignment" in kvs else DEFAULT_ALIGNMENT
        data_start = _align_up(fp.tell(), alignment)

    # Sort offsets to bound unknown quant tensor byte spans accurately
    offsets_sorted = sorted((off, idx) for idx, (_, _, _, off) in enumerate(raw_tensors))
    span_by_idx: Dict[int, int] = {}
    data_total = file_size - data_start
    for pos, (off, idx) in enumerate(offsets_sorted):
        nxt = offsets_sorted[pos + 1][0] if pos + 1 < len(offsets_sorted) else data_total
        span_by_idx[idx] = max(0, nxt - off)

    tensors: List[GGUFTensorInfo] = []
    for idx, (name, ne, ggml_type, off) in enumerate(raw_tensors):
        exact = _ggml_nbytes(ne, ggml_type)
        nbytes = exact if exact is not None else span_by_idx[idx]
        if exact is not None and off + exact > data_total:
            raise ValueError(f"{path}: tensor {name} exceeds file bounds ({off}+{exact} > {data_total})")
        tensors.append(GGUFTensorInfo(name=name, ne=ne, ggml_type=ggml_type, offset=off, nbytes=nbytes))

    return GGUFFile(
        path=path,
        version=version,
        alignment=alignment,
        kvs=kvs,
        kv_order=kv_order,
        tensors=tensors,
        data_start=data_start,
    )


# ---------------------------------------------------------------------------
# Pure-Python Safetensors Reader (F32 / F16 / BF16)
# ---------------------------------------------------------------------------

@dataclass
class AudioTensor:
    name: str
    np_shape: Tuple[int, ...]  # PyTorch / NumPy row-major shape
    ggml_type: int
    raw_bytes: bytes


def read_safetensors(path: Path) -> Dict[str, Tuple[str, Tuple[int, ...], bytes]]:
    """Returns {tensor_name: (dtype_str, shape_tuple, raw_bytes)}."""
    with path.open("rb") as fp:
        (header_len,) = struct.unpack("<Q", _read_exact(fp, 8))
        header = json.loads(_read_exact(fp, header_len).decode("utf-8"))
        data_base = 8 + header_len
        out: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype_str = meta["dtype"]
            if dtype_str not in _SAFETENSORS_DTYPES:
                raise ValueError(f"{path}: unsupported safetensors dtype {dtype_str!r} on {name}")
            shape = tuple(int(d) for d in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            fp.seek(data_base + start)
            raw = _read_exact(fp, end - start)
            out[name] = (dtype_str, shape, raw)
    return out


def _convert_tensor_bytes(
    name: str,
    dtype_str: str,
    shape: Tuple[int, ...],
    raw_bytes: bytes,
    target_dtype: str,
    force_f32: bool = False,
) -> Tuple[int, Tuple[int, ...], bytes]:
    """Converts tensor bytes to requested GGML dtype while preserving exact row-major layout."""
    # Check 1-element scalar or 0-D scalar -> GGUF 1-D [1]
    if len(shape) == 0:
        shape = (1,)

    # Decode to float32 only if dtype conversion is actually needed
    orig_ggml = _SAFETENSORS_DTYPES[dtype_str][1]
    if force_f32:
        desired = "f32"
    elif target_dtype == "preserve":
        return orig_ggml, shape, raw_bytes
    else:
        desired = target_dtype

    desired_ggml = {"f32": GGML_TYPE_F32, "f16": GGML_TYPE_F16, "bf16": GGML_TYPE_BF16}[desired]
    if desired_ggml == orig_ggml:
        return orig_ggml, shape, raw_bytes

    if dtype_str == "F32":
        f32 = np.frombuffer(raw_bytes, dtype=np.float32).reshape(shape)
    elif dtype_str == "F16":
        f32 = np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32).reshape(shape)
    elif dtype_str == "BF16":
        u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
        f32 = _bf16_to_f32(u16)
    else:
        raise ValueError(f"{name}: unsupported dtype {dtype_str}")

    if desired_ggml == GGML_TYPE_F32:
        return GGML_TYPE_F32, shape, np.ascontiguousarray(f32, dtype=np.float32).tobytes()
    if desired_ggml == GGML_TYPE_F16:
        return GGML_TYPE_F16, shape, np.ascontiguousarray(f32, dtype=np.float16).tobytes()
    return GGML_TYPE_BF16, shape, np.ascontiguousarray(_f32_to_bf16(f32), dtype=np.uint16).tobytes()


# ---------------------------------------------------------------------------
# Gemma 4 Audio (`gemma4a`) Tensor Name Mapping for llama.cpp b13683
# ---------------------------------------------------------------------------

_CLAMP_SUFFIXES = (".input_min", ".input_max", ".output_min", ".output_max")
_GGUF_AUDIO_PREFIXES = ("a.conv1d.", "a.input_projection.", "a.pre_encode.", "a.blk.", "mm.a.")

# Ordered rules applied AFTER stripping outer HF prefixes (model.audio_tower., audio_tower., etc.)
# and normalizing `.linear.<attr>` -> `.<attr>` for Gemma4ClippableLinear.
_HF_STATIC_RULES: List[Tuple[str, str]] = [
    # Subsampling conv projection
    ("subsample_conv_projection.layer0.conv.", "a.conv1d.0."),
    ("subsample_conv_projection.layer1.conv.", "a.conv1d.1."),
    ("subsample_conv_projection.layer0.norm.", "a.conv1d.0.norm."),
    ("subsample_conv_projection.layer1.norm.", "a.conv1d.1.norm."),
    ("subsample_conv_projection.input_proj_linear.", "a.input_projection."),
    # Output projection
    ("output_proj.", "a.pre_encode.out."),
    ("conformer.output_proj.", "a.pre_encode.out."),
    # Audio multimodal embedder (mm.a.* namespace — distinct from vision mm.*)
    ("embed_audio.soft_embedding_norm", "mm.a.soft_emb_norm"),
    ("audio_embedder.soft_embedding_norm", "mm.a.soft_emb_norm"),
    ("mm_soft_emb_norm", "mm.a.soft_emb_norm"),
    ("embed_audio.embedding_projection", "mm.a.input_projection"),
    ("audio_embedder.embedding_projection", "mm.a.input_projection"),
    ("mm_input_proj", "mm.a.input_projection"),
]

# Per-layer rules inside `layers.{il}.<rest>` (after stripping `conformer.`).
# NOTE the deliberate b13683 GGUF swap (mtmd-model.cpp:4263-4272):
#   - pre_layer_norm (runs BEFORE conv_pw1 -> layer.norm_conv_w)  => a.blk.{il}.conv_norm.*
#   - conv_norm      (runs AFTER  conv_dw  -> layer.conv_norm_w)  => a.blk.{il}.norm_conv.*
_HF_LAYER_RULES: List[Tuple[str, str]] = [
    # FFN 1 (half-step)
    ("feed_forward1.pre_layer_norm.", "ffn_norm."),
    ("feed_forward1.ffw_layer_1.", "ffn_up."),
    ("feed_forward1.ffw_layer_2.", "ffn_down."),
    ("feed_forward1.post_layer_norm.", "ffn_post_norm."),
    # Attention
    ("norm_pre_attn.", "attn_pre_norm."),
    ("norm_post_attn.", "attn_post_norm."),
    ("self_attn.q_proj.", "attn_q."),
    ("self_attn.k_proj.", "attn_k."),
    ("self_attn.v_proj.", "attn_v."),
    ("self_attn.relative_k_proj.", "attn_k_rel."),
    ("self_attn.post.", "attn_out."),
    ("self_attn.o_proj.", "attn_out."),
    ("self_attn.per_dim_key_scale", "per_dim_k_scale"),
    ("self_attn.per_dim_scale", "per_dim_scale"),
    ("attention.attn.per_dim_key_scale", "per_dim_k_scale"),
    ("attention.attn.per_dim_scale", "per_dim_scale"),
    # Convolution module (exact b13683 swap!)
    ("lconv1d.pre_layer_norm.", "conv_norm."),
    ("conv_module.pre_layer_norm.", "conv_norm."),
    ("lconv1d.conv_norm.", "norm_conv."),
    ("conv_module.norm.", "norm_conv."),
    ("lconv1d.linear_start.", "conv_pw1."),
    ("conv_module.pointwise_conv1.", "conv_pw1."),
    ("conv_module.conv_pw1.", "conv_pw1."),
    ("lconv1d.depthwise_conv1d.", "conv_dw."),
    ("conv_module.depthwise_conv.", "conv_dw."),
    ("conv_module.conv_dw.", "conv_dw."),
    ("lconv1d.linear_end.", "conv_pw2."),
    ("conv_module.pointwise_conv2.", "conv_pw2."),
    ("conv_module.conv_pw2.", "conv_pw2."),
    # FFN 2 (half-step)
    ("feed_forward2.pre_layer_norm.", "ffn_norm_1."),
    ("feed_forward2.ffw_layer_1.", "ffn_up_1."),
    ("feed_forward2.ffw_layer_2.", "ffn_down_1."),
    ("feed_forward2.post_layer_norm.", "ffn_post_norm_1."),
    # Layer output norm (transformers Gemma4AudioLayer uses `norm_out`)
    ("norm_out.", "ln2."),
    ("norm.", "ln2."),
    ("final_layer_norm.", "ln2."),
    ("ln2.", "ln2."),
]

_LAYER_RE = re.compile(r"^(?:conformer\.)?layers\.(\d+)\.(.+)$")


def _ensure_attr_suffix(name: str, default_attr: str = "weight") -> str:
    known_endings = (".weight", ".bias") + _CLAMP_SUFFIXES
    if name.endswith(known_endings):
        return name
    return f"{name}.{default_attr}"


def _strip_hf_prefixes(name: str) -> str:
    s = name
    for pfx in (
        "model.audio_tower.",
        "audio_tower.",
        "model.audio_model.",
        "audio_model.",
        "model.",
    ):
        if s.startswith(pfx):
            s = s[len(pfx):]
            break
    if s.startswith("conformer.subsample_conv_projection."):
        s = s[len("conformer."):]
    # Gemma4ClippableLinear stores linear.weight alongside input_min/max, output_min/max
    s = s.replace(".linear.weight", ".weight").replace(".linear.bias", ".bias")
    for suf in _CLAMP_SUFFIXES:
        s = s.replace(f".linear{suf}", suf)
    return s


def map_audio_tensor_name(
    raw_name: str,
    input_is_gguf: bool,
    swap_conv_norm_for_gguf: Optional[bool] = None,
) -> str:
    """Maps HF or GGUF gemma4a tensor name to exact llama.cpp b13683 GGUF name."""
    if input_is_gguf:
        mapped = raw_name
        # Already-GGUF names are NOT double-swapped unless explicitly requested.
        if swap_conv_norm_for_gguf is True:
            if ".conv_norm." in mapped:
                mapped = mapped.replace(".conv_norm.", ".norm_conv.")
            elif ".norm_conv." in mapped:
                mapped = mapped.replace(".norm_conv.", ".conv_norm.")
        return mapped

    s = _strip_hf_prefixes(raw_name)
    for src, dst in _HF_STATIC_RULES:
        if s.startswith(src):
            tail = s[len(src):]
            if not dst.endswith(".") and not tail:
                return f"{dst}.weight"
            return _ensure_attr_suffix(dst + tail)

    m = _LAYER_RE.match(s)
    if m:
        il, rest = m.group(1), m.group(2)
        for src, dst in _HF_LAYER_RULES:
            if rest.startswith(src):
                tail = rest[len(src):]
                if not dst.endswith(".") and not tail:
                    mapped = f"a.blk.{il}.{dst}.weight"
                else:
                    mapped = _ensure_attr_suffix(f"a.blk.{il}.{dst}{tail}")
                if swap_conv_norm_for_gguf is False:
                    if ".conv_norm." in mapped:
                        mapped = mapped.replace(".conv_norm.", ".norm_conv.")
                    elif ".norm_conv." in mapped:
                        mapped = mapped.replace(".norm_conv.", ".conv_norm.")
                return mapped

    raise ValueError(
        f"Unrecognized gemma4a audio tensor name: {raw_name!r} (normalized: {s!r}). "
        "Add a mapping rule or supply pre-mapped GGUF names (a.* / mm.a.*)."
    )


def _detect_input_is_gguf(names: Sequence[str]) -> bool:
    hits = sum(1 for n in names if n.startswith(_GGUF_AUDIO_PREFIXES))
    if hits == 0:
        return False
    if hits == len(names):
        return True
    raise ValueError(
        f"Mixed HF and GGUF audio tensor names detected ({hits}/{len(names)} start with a.*/mm.a.*). "
        "Supply one consistent naming convention."
    )


def _normalize_audio_shape(gguf_name: str, shape: Tuple[int, ...]) -> Tuple[int, ...]:
    """Adjusts PyTorch conv shapes to exact ggml tensor conventions."""
    if gguf_name.endswith(".conv_dw.weight") and len(shape) == 3:
        # PyTorch depthwise Conv1d [C, 1, K] -> [C, K] => GGUF ne=[K, C] for ggml_ssm_conv
        if shape[1] != 1:
            raise ValueError(f"{gguf_name}: expected depthwise shape [C, 1, K], got {shape}")
        return (shape[0], shape[2])
    if (gguf_name.endswith(".conv_pw1.weight") or gguf_name.endswith(".conv_pw2.weight")) and len(shape) == 3:
        if shape[2] != 1:
            raise ValueError(f"{gguf_name}: expected pointwise 1x1 shape [Out, In, 1], got {shape}")
        return (shape[0], shape[1])
    return shape


def _infer_audio_hparams(
    audio_tensors: Dict[str, AudioTensor],
    audio_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Builds verified clip.audio.* metadata from JSON config + tensor shapes."""
    cfg = audio_cfg.get("audio_config", audio_cfg)

    block_ids = set()
    for name in audio_tensors:
        m = re.match(r"^a\.blk\.(\d+)\.", name)
        if m:
            block_ids.add(int(m.group(1)))
    if not block_ids:
        raise ValueError("No a.blk.{il}.* Conformer tensors found in audio checkpoint.")

    n_layer = int(cfg.get("num_hidden_layers", max(block_ids) + 1))
    if len(block_ids) != n_layer or max(block_ids) + 1 != n_layer:
        raise ValueError(f"Audio layer mismatch: config expects {n_layer}, found indices {sorted(block_ids)}")

    # Infer n_embd & n_ff directly from blk.0.ffn_up.weight (NumPy shape = [n_ff, n_embd])
    ffn_up_0 = audio_tensors.get("a.blk.0.ffn_up.weight")
    if ffn_up_0 is None:
        raise ValueError("Missing required tensor a.blk.0.ffn_up.weight")
    n_ff_t, n_embd_t = ffn_up_0.np_shape
    n_embd = int(cfg.get("hidden_size", n_embd_t))
    n_ff = int(cfg.get("intermediate_size", n_ff_t))
    if n_embd != n_embd_t or n_ff != n_ff_t:
        raise ValueError(
            f"Audio config mismatch vs weights: config (n_embd={n_embd}, n_ff={n_ff}) "
            f"!= a.blk.0.ffn_up.weight shape ({n_embd_t}, {n_ff_t})"
        )

    mm_inp = audio_tensors.get("mm.a.input_projection.weight")
    if mm_inp is None:
        raise ValueError("Missing required tensor mm.a.input_projection.weight (Gemma 4 audio embedder)")
    proj_dim_t, soft_dim_t = mm_inp.np_shape
    proj_dim = int(
        cfg.get(
            "text_hidden_size",
            audio_cfg.get(
                "text_hidden_size",
                cfg.get("projection_dim", audio_cfg.get("projection_dim", proj_dim_t)),
            ),
        )
    )
    if proj_dim != proj_dim_t:
        raise ValueError(f"Audio projection_dim mismatch: config={proj_dim} vs mm.a.input_projection={proj_dim_t}")

    out_proj = audio_tensors.get("a.pre_encode.out.weight")
    if out_proj is not None:
        out_dim, in_dim = out_proj.np_shape
        if out_dim != soft_dim_t or in_dim != n_embd:
            raise ValueError(
                f"a.pre_encode.out.weight shape {out_proj.np_shape} inconsistent with "
                f"n_embd={n_embd} and mm.a.input_projection in_dim={soft_dim_t}"
            )

    n_head = int(cfg.get("num_attention_heads", 8))
    if n_embd % n_head != 0:
        raise ValueError(f"Audio hidden_size={n_embd} not divisible by num_attention_heads={n_head}")
    head_dim = n_embd // n_head
    n_mel_bins = int(cfg.get("num_mel_bins", cfg.get("feature_size", 128)))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))

    return {
        "n_layer": n_layer,
        "n_embd": n_embd,
        "n_ff": n_ff,
        "n_head": n_head,
        "head_dim": head_dim,
        "projection_dim": proj_dim,
        "n_mel_bins": n_mel_bins,
        "rms_norm_eps": rms_eps,
    }


def _verify_required_gemma4a_tensors(audio_tensors: Dict[str, AudioTensor], n_layer: int) -> None:
    required = [
        "a.conv1d.0.weight",
        "a.conv1d.1.weight",
        "a.input_projection.weight",
        "mm.a.input_projection.weight",
    ]
    for il in range(n_layer):
        required.extend([
            f"a.blk.{il}.ffn_norm.weight",
            f"a.blk.{il}.ffn_up.weight",
            f"a.blk.{il}.ffn_down.weight",
            f"a.blk.{il}.attn_out.weight",
            f"a.blk.{il}.conv_pw1.weight",
            f"a.blk.{il}.conv_dw.weight",
            f"a.blk.{il}.conv_pw2.weight",
            f"a.blk.{il}.ffn_norm_1.weight",
            f"a.blk.{il}.ffn_up_1.weight",
            f"a.blk.{il}.ffn_down_1.weight",
        ])
    missing = [name for name in required if name not in audio_tensors]
    if missing:
        raise ValueError(f"Missing required llama.cpp b13683 gemma4a tensors: {missing}")


# ---------------------------------------------------------------------------
# Unified Vision + Audio GGUF Merge
# ---------------------------------------------------------------------------

def _set_kv(kvs: Dict[str, GGUFKV], order: List[str], key: str, kv: GGUFKV) -> None:
    if key not in kvs:
        order.append(key)
    kvs[key] = kv


def _del_kv(kvs: Dict[str, GGUFKV], order: List[str], key: str) -> None:
    if key in kvs:
        del kvs[key]
        order.remove(key)


def _decode_to_f32(dtype_str: str, shape: Tuple[int, ...], raw_bytes: bytes) -> np.ndarray:
    if dtype_str == "F32":
        return np.frombuffer(raw_bytes, dtype=np.float32).reshape(shape).copy()
    if dtype_str == "F16":
        return np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype_str == "BF16":
        return _bf16_to_f32(np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape))
    raise ValueError(f"Unsupported dtype {dtype_str!r}")


def _softplus_f32(x: np.ndarray) -> np.ndarray:
    # Numerically exact softplus(x) = ln(1 + exp(x)) with zero overflow for all finite floats
    return np.logaddexp(0.0, x.astype(np.float32, copy=False)).astype(np.float32, copy=False)


def merge_copper_mmproj(
    vision_mmproj_path: Path,
    audio_safetensors_path: Path,
    audio_config_path: Path,
    output_path: Path,
    audio_dtype: str = "preserve",
    swap_conv_norm_for_gguf: Optional[bool] = None,
    per_dim_softplus: Optional[bool] = None,
) -> Dict[str, Any]:
    if vision_mmproj_path.resolve() == output_path.resolve():
        raise ValueError("Refusing to overwrite input --vision-mmproj in-place!")

    vis = read_gguf(vision_mmproj_path)
    if "clip.vision.projection_dim" not in vis.kvs:
        raise ValueError(f"{vision_mmproj_path}: missing required KV clip.vision.projection_dim")
    vision_proj_dim = int(vis.kvs["clip.vision.projection_dim"].value)

    audio_cfg = json.loads(audio_config_path.read_text(encoding="utf-8"))
    st_raw = read_safetensors(audio_safetensors_path)
    if not st_raw:
        raise ValueError(f"{audio_safetensors_path}: no tensors found")

    input_is_gguf = _detect_input_is_gguf(list(st_raw.keys()))
    apply_per_dim_softplus = (not input_is_gguf) if per_dim_softplus is None else bool(per_dim_softplus)
    audio_tensors: Dict[str, AudioTensor] = {}
    audio_order: List[str] = []
    clamp_count = 0
    per_dim_softplus_count = 0
    forced_f32_conv_dw = 0

    for raw_name, (dtype_str, shape, raw_bytes) in st_raw.items():
        gguf_name = map_audio_tensor_name(
            raw_name,
            input_is_gguf=input_is_gguf,
            swap_conv_norm_for_gguf=swap_conv_norm_for_gguf,
        )
        if gguf_name in audio_tensors:
            raise ValueError(f"Duplicate mapped audio tensor name {gguf_name!r} (from {raw_name!r})")

        is_clamp = gguf_name.endswith(_CLAMP_SUFFIXES)
        is_conv_dw = gguf_name.endswith(".conv_dw.weight")
        is_per_dim_scale = gguf_name.endswith(".per_dim_scale.weight")
        is_per_dim_any = is_per_dim_scale or gguf_name.endswith(".per_dim_k_scale.weight")
        is_conv2d = gguf_name.startswith("a.conv1d.") and gguf_name.endswith(".weight") and not gguf_name.endswith(".norm.weight")
        is_1d_or_bias = len(shape) <= 1 or gguf_name.endswith(".bias")
        norm_shape = _normalize_audio_shape(gguf_name, shape)

        # BUGFIX #1 (HTML gibberish): modeling_gemma4.py:313 applies F.softplus(self.per_dim_scale),
        # while llama.cpp gemma4a.cpp:147-149 multiplies Qcur directly without softplus!
        # Raw HF E4B values are strictly negative (-5.34..-0.08), causing sign-flipped explosion.
        if is_per_dim_scale and apply_per_dim_softplus:
            f32_vals = _softplus_f32(_decode_to_f32(dtype_str, norm_shape, raw_bytes))
            dtype_str = "F32"
            raw_bytes = np.ascontiguousarray(f32_vals, dtype=np.float32).tobytes()
            per_dim_softplus_count += 1

        # BUGFIX #2 (ggml-backend.cpp:1774 crash under --audio-dtype f16 / preserve):
        # GGML_OP_SSM_CONV strictly requires src[1] (conv_dw.weight) == GGML_TYPE_F32 on CUDA & CPU,
        # and GGML_OP_CONV_2D (a.conv1d.*.weight) allows only F16 or F32 (not BF16).
        conv2d_would_be_bf16 = is_conv2d and (
            audio_dtype == "bf16" or (audio_dtype == "preserve" and dtype_str == "BF16")
        )
        must_f32 = (
            is_clamp
            or is_conv_dw
            or is_per_dim_any
            or conv2d_would_be_bf16
            or (audio_dtype in ("f16", "bf16") and is_1d_or_bias)
        )
        if is_conv_dw and dtype_str != "F32":
            forced_f32_conv_dw += 1

        ggml_type, out_shape, out_bytes = _convert_tensor_bytes(
            gguf_name,
            dtype_str,
            norm_shape,
            raw_bytes,
            target_dtype=audio_dtype,
            force_f32=must_f32,
        )
        if is_clamp:
            if out_shape != (1,):
                raise ValueError(f"Clamp scalar {gguf_name} must have 1 element, got shape {out_shape}")
            clamp_count += 1
        audio_tensors[gguf_name] = AudioTensor(
            name=gguf_name,
            np_shape=out_shape,
            ggml_type=ggml_type,
            raw_bytes=out_bytes,
        )
        audio_order.append(gguf_name)

    # Check namespace isolation vs Vision tensors
    vis_names = {t.name for t in vis.tensors}
    overlap = sorted(vis_names.intersection(audio_tensors.keys()))
    if overlap:
        raise ValueError(f"Vision/audio tensor name collision detected: {overlap[:10]}")

    hp = _infer_audio_hparams(audio_tensors, audio_cfg)
    _verify_required_gemma4a_tensors(audio_tensors, hp["n_layer"])

    if hp["projection_dim"] != vision_proj_dim:
        raise ValueError(
            f"Projection dim mismatch: clip.vision.projection_dim={vision_proj_dim} "
            f"!= clip.audio.projection_dim={hp['projection_dim']} (mtmd.cpp:1019-1042 requires equality)."
        )

    # Build merged metadata preserving all Vision keys
    kvs = dict(vis.kvs)
    kv_order = list(vis.kv_order)

    # Ensure mixed-modality routing per mtmd-model.cpp:87-151
    _del_kv(kvs, kv_order, "clip.projector_type")
    _set_kv(kvs, kv_order, "clip.has_vision_encoder", GGUFKV(GGUF_TYPE_BOOL, True))
    _set_kv(kvs, kv_order, "clip.has_audio_encoder", GGUFKV(GGUF_TYPE_BOOL, True))
    _set_kv(kvs, kv_order, "clip.vision.projector_type", GGUFKV(GGUF_TYPE_STRING, "gemma4v"))
    _set_kv(kvs, kv_order, "clip.audio.projector_type", GGUFKV(GGUF_TYPE_STRING, "gemma4a"))

    # CRITICAL: mtmd-model.cpp:248 throws if both clip.use_gelu and clip.use_silu are True.
    # gemma4v hardcodes FFN_GELU and gemma4a hardcodes FFN_SILU internally.
    if kvs.get("clip.use_gelu", GGUFKV(GGUF_TYPE_BOOL, False)).value is True:
        _set_kv(kvs, kv_order, "clip.use_silu", GGUFKV(GGUF_TYPE_BOOL, False))

    # Required & standard gemma4a metadata keys
    _set_kv(kvs, kv_order, "clip.audio.block_count", GGUFKV(GGUF_TYPE_UINT32, hp["n_layer"]))
    _set_kv(kvs, kv_order, "clip.audio.embedding_length", GGUFKV(GGUF_TYPE_UINT32, hp["n_embd"]))
    _set_kv(kvs, kv_order, "clip.audio.feed_forward_length", GGUFKV(GGUF_TYPE_UINT32, hp["n_ff"]))
    _set_kv(kvs, kv_order, "clip.audio.attention.head_count", GGUFKV(GGUF_TYPE_UINT32, hp["n_head"]))
    _set_kv(kvs, kv_order, "clip.audio.attention.head_dim", GGUFKV(GGUF_TYPE_UINT32, hp["head_dim"]))
    _set_kv(kvs, kv_order, "clip.audio.projection_dim", GGUFKV(GGUF_TYPE_UINT32, hp["projection_dim"]))
    _set_kv(kvs, kv_order, "clip.audio.num_mel_bins", GGUFKV(GGUF_TYPE_UINT32, hp["n_mel_bins"]))
    _set_kv(
        kvs,
        kv_order,
        "clip.audio.attention.layer_norm_epsilon",
        GGUFKV(GGUF_TYPE_FLOAT32, float(hp["rms_norm_eps"])),
    )

    # Descriptive label (preserve original name if present)
    orig_name = str(kvs["general.name"].value) if "general.name" in kvs else "Copper Gemma 4 26B-A4B"
    if "audio" not in orig_name.lower():
        _set_kv(kvs, kv_order, "general.name", GGUFKV(GGUF_TYPE_STRING, f"{orig_name} (Vision+Audio mmproj)"))
    _set_kv(
        kvs,
        kv_order,
        "general.description",
        GGUFKV(
            GGUF_TYPE_STRING,
            "Unified gemma4v + gemma4a mmproj.gguf for Copper (Gemma 4 26B-A4B) — llama.cpp b13683 compliant",
        ),
    )
    alignment = vis.alignment
    _set_kv(kvs, kv_order, "general.alignment", GGUFKV(GGUF_TYPE_UINT32, alignment))

    # Plan tensor table offsets (Vision tensors verbatim first, then Audio tensors)
    planned_entries: List[Tuple[str, Tuple[int, ...], int, int, str, Any]] = []
    rel_offset = 0
    for vt in vis.tensors:
        planned_entries.append((vt.name, vt.ne, vt.ggml_type, rel_offset, "vision", vt))
        rel_offset = _align_up(rel_offset + vt.nbytes, alignment)
    for name in audio_order:
        at = audio_tensors[name]
        ne = tuple(reversed(at.np_shape))  # NumPy row-major -> GGUF innermost-first
        planned_entries.append((at.name, ne, at.ggml_type, rel_offset, "audio", at))
        rel_offset = _align_up(rel_offset + len(at.raw_bytes), alignment)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    with vision_mmproj_path.open("rb") as vfp, tmp_path.open("wb") as ofp:
        # 1. Header
        ofp.write(GGUF_MAGIC)
        ofp.write(struct.pack("<IQQ", GGUF_VERSION, len(planned_entries), len(kv_order)))

        # 2. Metadata KVs
        for key in kv_order:
            kv = kvs[key]
            _write_gguf_str(ofp, key)
            ofp.write(struct.pack("<I", kv.vtype))
            _write_gguf_val(ofp, kv)

        # 3. Tensor info directory
        for name, ne, ggml_type, off, _, _ in planned_entries:
            _write_gguf_str(ofp, name)
            ofp.write(struct.pack("<I", len(ne)))
            ofp.write(struct.pack(f"<{len(ne)}Q", *ne))
            ofp.write(struct.pack("<IQ", ggml_type, off))

        # 4. Align start of tensor payload block
        _pad_bytes(ofp, alignment)
        data_start = ofp.tell()

        # 5. Stream tensor payloads (chunked copy for Vision tensors so RAM stays tiny)
        for name, _, _, expected_off, src_kind, obj in planned_entries:
            actual_off = ofp.tell() - data_start
            if actual_off != expected_off:
                raise RuntimeError(f"Offset bug on {name}: expected {expected_off}, got {actual_off}")
            if src_kind == "vision":
                vt: GGUFTensorInfo = obj
                vfp.seek(vis.data_start + vt.offset)
                remaining = vt.nbytes
                while remaining > 0:
                    chunk = vfp.read(min(remaining, 8 * 1024 * 1024))
                    if not chunk:
                        raise EOFError(f"Truncated vision tensor {vt.name}")
                    ofp.write(chunk)
                    remaining -= len(chunk)
            else:
                at: AudioTensor = obj
                ofp.write(at.raw_bytes)
            _pad_bytes(ofp, alignment)

    os.replace(tmp_path, output_path)
    conv_norm_swapped = (not input_is_gguf and swap_conv_norm_for_gguf is not False) or (
        input_is_gguf and swap_conv_norm_for_gguf is True
    )
    return {
        "output": str(output_path),
        "output_bytes": output_path.stat().st_size,
        "alignment": alignment,
        "input_audio_naming": "gguf" if input_is_gguf else "hf",
        "conv_norm_swap_applied": conv_norm_swapped,
        "per_dim_softplus_applied": apply_per_dim_softplus,
        "per_dim_softplus_count": per_dim_softplus_count,
        "conv_dw_forced_f32_count": forced_f32_conv_dw,
        "vision_tensors": len(vis.tensors),
        "audio_tensors": len(audio_order),
        "clamp_scalars": clamp_count,
        "audio_hparams": hp,
    }


# ---------------------------------------------------------------------------
# Pure-Python Synthetic Writers (used ONLY by --self-test)
# ---------------------------------------------------------------------------

def _write_safetensors(path: Path, tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]]) -> None:
    header: Dict[str, Any] = {}
    blobs: List[bytes] = []
    cursor = 0
    for name, (dtype_str, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [cursor, cursor + len(raw)]}
        blobs.append(raw)
        cursor += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for b in blobs:
            fp.write(b)


def _write_synthetic_vision_mmproj(path: Path, n_embd_v: int = 32, proj_dim: int = 64) -> Dict[str, bytes]:
    alignment = DEFAULT_ALIGNMENT
    kvs = [
        ("general.architecture", GGUFKV(GGUF_TYPE_STRING, "clip")),
        ("general.name", GGUFKV(GGUF_TYPE_STRING, "Synthetic Gemma4 26B Vision")),
        ("general.alignment", GGUFKV(GGUF_TYPE_UINT32, alignment)),
        ("clip.projector_type", GGUFKV(GGUF_TYPE_STRING, "gemma4v")),
        ("clip.has_vision_encoder", GGUFKV(GGUF_TYPE_BOOL, True)),
        ("clip.use_gelu", GGUFKV(GGUF_TYPE_BOOL, True)),
        ("clip.vision.embedding_length", GGUFKV(GGUF_TYPE_UINT32, n_embd_v)),
        ("clip.vision.projection_dim", GGUFKV(GGUF_TYPE_UINT32, proj_dim)),
        ("clip.vision.block_count", GGUFKV(GGUF_TYPE_UINT32, 1)),
    ]
    rng = np.random.default_rng(42)
    vis_tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = [
        ("v.blk.0.attn_q.weight", (n_embd_v, n_embd_v), GGML_TYPE_F16,
         rng.standard_normal((n_embd_v, n_embd_v)).astype(np.float16).tobytes()),
        ("v.blk.0.ln1.weight", (n_embd_v,), GGML_TYPE_F32,
         np.ones((n_embd_v,), dtype=np.float32).tobytes()),
        ("mm.input_projection.weight", (n_embd_v, proj_dim), GGML_TYPE_F16,
         rng.standard_normal((proj_dim, n_embd_v)).astype(np.float16).tobytes()),
    ]
    # Also include a Q8_0-shaped dummy tensor (32-elem block = 34 bytes) to confirm verbatim quantized copy
    vis_tensors.append(("v.blk.0.ffn_down.weight", (32, 4), GGML_TYPE_Q8_0, bytes(range(256))[:34 * 4]))

    rel = 0
    offsets: List[int] = []
    expected_bytes: Dict[str, bytes] = {}
    for name, ne, ttype, raw in vis_tensors:
        offsets.append(rel)
        expected_bytes[name] = raw
        rel = _align_up(rel + len(raw), alignment)

    with path.open("wb") as fp:
        fp.write(GGUF_MAGIC)
        fp.write(struct.pack("<IQQ", GGUF_VERSION, len(vis_tensors), len(kvs)))
        for k, kv in kvs:
            _write_gguf_str(fp, k)
            fp.write(struct.pack("<I", kv.vtype))
            _write_gguf_val(fp, kv)
        for (name, ne, ttype, _), off in zip(vis_tensors, offsets):
            _write_gguf_str(fp, name)
            fp.write(struct.pack("<I", len(ne)))
            fp.write(struct.pack(f"<{len(ne)}Q", *ne))
            fp.write(struct.pack("<IQ", ttype, off))
        _pad_bytes(fp, alignment)
        for _, _, _, raw in vis_tensors:
            fp.write(raw)
            _pad_bytes(fp, alignment)
    return expected_bytes


def _build_synthetic_hf_audio(
    d_a: int = 16,
    n_ff: int = 32,
    soft_dim: int = 24,
    proj_dim: int = 64,
    k_dw: int = 5,
) -> Dict[str, Tuple[str, Tuple[int, ...], bytes]]:
    rng = np.random.default_rng(7)
    def f32(shape, val=None):
        arr = np.full(shape, val, dtype=np.float32) if val is not None else rng.standard_normal(shape).astype(np.float32)
        return ("F32", shape, arr.tobytes())
    def f16(shape):
        return ("F16", shape, rng.standard_normal(shape).astype(np.float16).tobytes())
    def bf16(shape):
        return ("BF16", shape, _f32_to_bf16(rng.standard_normal(shape).astype(np.float32)).tobytes())
    def sclr(val):
        return ("F32", (), np.array(val, dtype=np.float32).tobytes())

    pfx = "model.audio_tower.conformer.layers.0"
    return {
        "model.audio_tower.conformer.subsample_conv_projection.layer0.conv.weight": f16((8, 1, 3, 3)),
        "model.audio_tower.conformer.subsample_conv_projection.layer0.norm.weight": f32((8,), 1.0),
        "model.audio_tower.conformer.subsample_conv_projection.layer1.conv.weight": f16((4, 8, 3, 3)),
        "model.audio_tower.conformer.subsample_conv_projection.layer1.norm.weight": f32((4,), 1.0),
        "model.audio_tower.conformer.subsample_conv_projection.input_proj_linear.weight": f16((d_a, 16)),
        f"{pfx}.feed_forward1.pre_layer_norm.weight": f32((d_a,), 1.0),
        f"{pfx}.feed_forward1.ffw_layer_1.linear.weight": bf16((n_ff, d_a)),
        f"{pfx}.feed_forward1.ffw_layer_1.input_min": sclr(-4.5),
        f"{pfx}.feed_forward1.ffw_layer_1.input_max": sclr(4.5),
        f"{pfx}.feed_forward1.ffw_layer_1.output_min": sclr(-12.25),
        f"{pfx}.feed_forward1.ffw_layer_1.output_max": sclr(12.25),
        f"{pfx}.feed_forward1.ffw_layer_2.linear.weight": bf16((d_a, n_ff)),
        f"{pfx}.feed_forward1.post_layer_norm.weight": f32((d_a,), 1.0),
        f"{pfx}.norm_pre_attn.weight": f32((d_a,), 1.0),
        f"{pfx}.self_attn.q_proj.linear.weight": f16((d_a, d_a)),
        f"{pfx}.self_attn.k_proj.linear.weight": f16((d_a, d_a)),
        f"{pfx}.self_attn.v_proj.linear.weight": f16((d_a, d_a)),
        f"{pfx}.self_attn.relative_k_proj.linear.weight": f16((d_a, d_a)),
        f"{pfx}.self_attn.post.linear.weight": f16((d_a, d_a)),
        f"{pfx}.self_attn.per_dim_scale": f32((4,), -3.0),
        f"{pfx}.self_attn.per_dim_key_scale": f32((4,), 0.25),
        f"{pfx}.norm_post_attn.weight": f32((d_a,), 1.0),
        # DISTINCT SENTINELS to verify the exact b13683 conv_norm / norm_conv swap!
        f"{pfx}.lconv1d.pre_layer_norm.weight": f32((d_a,), 2.0),  # MUST land in a.blk.0.conv_norm.weight
        f"{pfx}.lconv1d.linear_start.linear.weight": f16((d_a * 2, d_a)),
        f"{pfx}.lconv1d.depthwise_conv1d.weight": f16((d_a, 1, k_dw)),  # F16 input MUST coerce to F32 ne=[5, 16]!
        f"{pfx}.lconv1d.conv_norm.weight": f32((d_a,), 7.0),       # MUST land in a.blk.0.norm_conv.weight
        f"{pfx}.lconv1d.linear_end.linear.weight": f16((d_a, d_a)),
        f"{pfx}.feed_forward2.pre_layer_norm.weight": f32((d_a,), 1.0),
        f"{pfx}.feed_forward2.ffw_layer_1.linear.weight": f16((n_ff, d_a)),
        f"{pfx}.feed_forward2.ffw_layer_2.linear.weight": f16((d_a, n_ff)),
        f"{pfx}.feed_forward2.post_layer_norm.weight": f32((d_a,), 1.0),
        f"{pfx}.norm_out.weight": f32((d_a,), 1.0),
        "model.audio_tower.conformer.output_proj.weight": f16((soft_dim, d_a)),
        "model.embed_audio.soft_embedding_norm.weight": f32((soft_dim,), 3.0),
        "model.embed_audio.embedding_projection.weight": f16((proj_dim, soft_dim)),
    }


def run_self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="copper_mmproj_selftest_") as td:
        tmp = Path(td)
        vis_path = tmp / "vision_only.gguf"
        st_path = tmp / "audio_hf.safetensors"
        cfg_path = tmp / "audio_cfg.json"
        out_path = tmp / "copper_vision_audio_mmproj.gguf"

        expected_vis = _write_synthetic_vision_mmproj(vis_path, n_embd_v=32, proj_dim=64)
        audio_hf = _build_synthetic_hf_audio(d_a=16, n_ff=32, soft_dim=24, proj_dim=64, k_dw=5)
        _write_safetensors(st_path, audio_hf)
        cfg_path.write_text(json.dumps({
            "audio_config": {
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_mel_bins": 128,
                "rms_norm_eps": 1e-6,
            },
            "text_hidden_size": 64,
        }), encoding="utf-8")

        summary = merge_copper_mmproj(vis_path, st_path, cfg_path, out_path, audio_dtype="preserve")
        merged = read_gguf(out_path)

        # 1. Header & KV checks
        assert merged.version == 3
        assert merged.alignment == 32
        assert "clip.projector_type" not in merged.kvs, "Ambiguous clip.projector_type must be removed!"
        assert merged.kvs["clip.has_vision_encoder"].value is True
        assert merged.kvs["clip.has_audio_encoder"].value is True
        assert merged.kvs["clip.vision.projector_type"].value == "gemma4v"
        assert merged.kvs["clip.audio.projector_type"].value == "gemma4a"
        assert merged.kvs["clip.use_gelu"].value is True
        assert merged.kvs["clip.use_silu"].value is False
        assert merged.kvs["clip.audio.projection_dim"].value == merged.kvs["clip.vision.projection_dim"].value == 64
        assert merged.kvs["clip.audio.num_mel_bins"].value == 128
        assert merged.kvs["clip.audio.block_count"].value == 1
        assert merged.kvs["clip.audio.embedding_length"].value == 16
        assert merged.kvs["clip.audio.feed_forward_length"].value == 32
        assert merged.kvs["clip.audio.attention.head_count"].value == 4
        assert merged.kvs["clip.audio.attention.head_dim"].value == 4
        assert abs(merged.kvs["clip.audio.attention.layer_norm_epsilon"].value - 1e-6) < 1e-12

        by_name = {t.name: t for t in merged.tensors}
        with out_path.open("rb") as fp:
            def read_tensor(name: str) -> bytes:
                ti = by_name[name]
                fp.seek(merged.data_start + ti.offset)
                return fp.read(ti.nbytes)

            # 2. Byte-for-byte vision round-trip (incl. Q8_0 dummy tensor!)
            for vname, raw in expected_vis.items():
                assert read_tensor(vname) == raw, f"Vision tensor mismatch on {vname}"

            # 3. BF16 preservation check
            assert by_name["a.blk.0.ffn_up.weight"].ggml_type == GGML_TYPE_BF16
            assert read_tensor("a.blk.0.ffn_up.weight") == audio_hf["model.audio_tower.conformer.layers.0.feed_forward1.ffw_layer_1.linear.weight"][2]

            # 4. Exact b13683 conv_norm / norm_conv swap verified with sentinel values!
            pre_vals = np.frombuffer(read_tensor("a.blk.0.conv_norm.weight"), dtype=np.float32)
            post_vals = np.frombuffer(read_tensor("a.blk.0.norm_conv.weight"), dtype=np.float32)
            assert np.allclose(pre_vals, 2.0), f"pre_layer_norm failed swap: {pre_vals[:4]}"
            assert np.allclose(post_vals, 7.0), f"conv_norm failed swap: {post_vals[:4]}"

            # 5. Depthwise Conv1d squeezed [16, 1, 5] -> GGUF ne=[5, 16] AND forced F32 for SSM_CONV!
            assert by_name["a.blk.0.conv_dw.weight"].ne == (5, 16), by_name["a.blk.0.conv_dw.weight"].ne
            assert by_name["a.blk.0.conv_dw.weight"].ggml_type == GGML_TYPE_F32, "conv_dw MUST be F32 for GGML_OP_SSM_CONV!"

            # 5b. per_dim_scale MUST have softplus applied: -3.0 -> ln(1 + exp(-3.0)) ≈ +0.04858735
            assert by_name["a.blk.0.per_dim_scale.weight"].ggml_type == GGML_TYPE_F32
            pds = np.frombuffer(read_tensor("a.blk.0.per_dim_scale.weight"), dtype=np.float32)
            expected_pds = float(np.logaddexp(0.0, -3.0))
            assert np.allclose(pds, expected_pds, atol=1e-6), f"per_dim_scale softplus failed: {pds} vs {expected_pds}"

            # 6. Companion ClippableLinear clamp scalars preserved with exact F32 values
            for suf, expected in (("input_min", -4.5), ("input_max", 4.5), ("output_min", -12.25), ("output_max", 12.25)):
                cname = f"a.blk.0.ffn_up.{suf}"
                assert by_name[cname].ggml_type == GGML_TYPE_F32
                assert by_name[cname].ne == (1,)
                val = float(np.frombuffer(read_tensor(cname), dtype=np.float32)[0])
                assert val == expected, f"{cname}: {val} != {expected}"

            # 7. mm.a.* namespace & projection shapes
            assert by_name["mm.a.soft_emb_norm.weight"].ne == (24,)
            assert by_name["mm.a.input_projection.weight"].ne == (24, 64)
            assert by_name["a.pre_encode.out.weight"].ne == (16, 24)
            assert np.allclose(np.frombuffer(read_tensor("mm.a.soft_emb_norm.weight"), dtype=np.float32), 3.0)

            # 8. Test f16 conversion path + already-GGUF pass-through (NO double swap, NO double softplus!)
            gguf_named = {
                map_audio_tensor_name(k, input_is_gguf=False): v
                for k, v in audio_hf.items()
            }
            # Put already-softplus'd sentinel in GGUF-named input to confirm zero double-softplus!
            gguf_named["a.blk.0.per_dim_scale.weight"] = (
                "F32", (4,), np.full((4,), expected_pds, dtype=np.float32).tobytes()
            )
            st_gguf_path = tmp / "audio_gguf_named.safetensors"
            out_gguf_path = tmp / "copper_merged_f16.gguf"
            _write_safetensors(st_gguf_path, gguf_named)
            merge_copper_mmproj(vis_path, st_gguf_path, cfg_path, out_gguf_path, audio_dtype="f16")
            m2 = read_gguf(out_gguf_path)
            b2 = {t.name: t for t in m2.tensors}
            with out_gguf_path.open("rb") as fp2:
                fp2.seek(m2.data_start + b2["a.blk.0.conv_norm.weight"].offset)
                p2_pre = np.frombuffer(fp2.read(b2["a.blk.0.conv_norm.weight"].nbytes), dtype=np.float32)
                fp2.seek(m2.data_start + b2["a.blk.0.norm_conv.weight"].offset)
                p2_post = np.frombuffer(fp2.read(b2["a.blk.0.norm_conv.weight"].nbytes), dtype=np.float32)
                fp2.seek(m2.data_start + b2["a.blk.0.per_dim_scale.weight"].offset)
                p2_pds = np.frombuffer(fp2.read(b2["a.blk.0.per_dim_scale.weight"].nbytes), dtype=np.float32)
            assert np.allclose(p2_pre, 2.0) and np.allclose(p2_post, 7.0), "Already-GGUF input was double-swapped!"
            assert np.allclose(p2_pds, expected_pds, atol=1e-6), "Already-GGUF per_dim_scale was double-softplus'd!"
            assert b2["a.blk.0.ffn_up.weight"].ggml_type == GGML_TYPE_F16
            assert b2["a.blk.0.conv_dw.weight"].ggml_type == GGML_TYPE_F32, "conv_dw MUST stay F32 under --audio-dtype f16!"
            assert b2["a.blk.0.ffn_up.input_min"].ggml_type == GGML_TYPE_F32

            # 8b. Verify BF16 a.conv1d.0.weight coerces to F32 (GGML_OP_CONV_2D allows only F16/F32)
            bf16_conv_hf = dict(audio_hf)
            bf16_conv_hf["model.audio_tower.conformer.subsample_conv_projection.layer0.conv.weight"] = (
                "BF16", (8, 1, 3, 3), _f32_to_bf16(np.ones((8, 1, 3, 3), dtype=np.float32)).tobytes()
            )
            st_bf16_conv = tmp / "audio_bf16_conv.safetensors"
            out_bf16_conv = tmp / "copper_merged_bf16.gguf"
            _write_safetensors(st_bf16_conv, bf16_conv_hf)
            merge_copper_mmproj(vis_path, st_bf16_conv, cfg_path, out_bf16_conv, audio_dtype="preserve")
            m3 = read_gguf(out_bf16_conv)
            b3 = {t.name: t for t in m3.tensors}
            assert b3["a.conv1d.0.weight"].ggml_type == GGML_TYPE_F32, "BF16 conv1d.0 MUST coerce to F32!"

            # 9. Negative test: mismatched projection_dim MUST fail loudly
            bad_cfg_path = tmp / "bad_cfg.json"
            bad_cfg_path.write_text(json.dumps({
                "audio_config": {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4},
                "text_hidden_size": 99,
            }), encoding="utf-8")
            failed = False
            try:
                merge_copper_mmproj(vis_path, st_path, bad_cfg_path, tmp / "should_fail.gguf")
            except ValueError:
                failed = True
            assert failed, "Expected ValueError on mismatched projection_dim!"

    print("PASS: merge_copper_mmproj.py --self-test")
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge Copper Vision mmproj.gguf + gemma4a audio checkpoint (llama.cpp b13683).")
    ap.add_argument("--self-test", action="store_true", help="Run offline synthetic round-trip verification.")
    ap.add_argument("--vision-mmproj", type=Path, help="Read-only input Copper Vision-only mmproj.gguf.")
    ap.add_argument("--audio-safetensors", type=Path, help="Trained gemma4a audio checkpoint (.safetensors).")
    ap.add_argument("--audio-config", type=Path, help="JSON config describing gemma4a hparams + text_hidden_size.")
    ap.add_argument("--output", type=Path, help="Output unified copper_vision_audio_mmproj.gguf.")
    ap.add_argument(
        "--audio-dtype",
        choices=("preserve", "f32", "f16", "bf16"),
        default="preserve",
        help="Dtype for 2D+ audio tensors (norms/biases/clamp scalars stay F32 when converting).",
    )
    swap_grp = ap.add_mutually_exclusive_group()
    swap_grp.add_argument("--force-conv-norm-swap", action="store_true", help="Swap conv_norm/norm_conv even on GGUF-named input.")
    swap_grp.add_argument("--no-conv-norm-swap", action="store_true", help="Never swap conv_norm/norm_conv.")
    sp_grp = ap.add_mutually_exclusive_group()
    sp_grp.add_argument("--force-per-dim-softplus", action="store_true", help="Apply softplus(per_dim_scale) even on GGUF-named input.")
    sp_grp.add_argument("--no-per-dim-softplus", action="store_true", help="Disable softplus(per_dim_scale) transform.")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    for flag, val in (
        ("--vision-mmproj", args.vision_mmproj),
        ("--audio-safetensors", args.audio_safetensors),
        ("--audio-config", args.audio_config),
        ("--output", args.output),
    ):
        if val is None:
            ap.error(f"{flag} is required unless --self-test is specified.")

    swap_opt: Optional[bool] = None
    if args.force_conv_norm_swap:
        swap_opt = True
    elif args.no_conv_norm_swap:
        swap_opt = False

    softplus_opt: Optional[bool] = None
    if args.force_per_dim_softplus:
        softplus_opt = True
    elif args.no_per_dim_softplus:
        softplus_opt = False

    summary = merge_copper_mmproj(
        vision_mmproj_path=args.vision_mmproj,
        audio_safetensors_path=args.audio_safetensors,
        audio_config_path=args.audio_config,
        output_path=args.output,
        audio_dtype=args.audio_dtype,
        swap_conv_norm_for_gguf=swap_opt,
        per_dim_softplus=softplus_opt,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
