#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: Gear 3 Multilingual Semantic Embedder (`embed_router.py`)
$0 Forever · Strictly CPU-Only (`0 MiB` VRAM) · Cross-Lingual Slovak / Czech / English
· Disk-Cached Engram Vectors · 1-Line Kill Switch (`PANTHEON_DISABLE_SEMANTIC_EMBED=1`).

Uses `intfloat/multilingual-e5-small` via local HuggingFace `transformers` (no extra
dependencies required). Never touches resident weights or VRAM.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

MODEL_ID = "intfloat/multilingual-e5-small"
# Calibrated cosine similarity threshold for multilingual-e5-small (empirically calibrated
# on EN + SK cross-lingual Copper engrams: unrelated controls <= 0.7745, SK/EN hits >= 0.7805).
DEFAULT_SEMANTIC_THRESHOLD = 0.780
DEFAULT_MARGIN_FLOOR = 0.805
DEFAULT_MIN_MARGIN = 0.015

_LOCK = threading.Lock()
_TOKENIZER: Any = None
_MODEL: Any = None
_LAST_FAIL_TS: float = 0.0
_RETRY_COOLDOWN_S: float = 120.0


def is_enabled() -> bool:
    env_dis = os.environ.get("PANTHEON_DISABLE_SEMANTIC_EMBED", "").strip().lower()
    if env_dis in ("1", "true", "yes"):
        return False
    if env_dis in ("0", "false", "no"):
        return True
    try:
        import pantheon_config  # type: ignore
        gears = pantheon_config.load_config().get("inner_gears") or {}
        if "gear_3_multilingual_semantic_router" in gears:
            return bool(gears["gear_3_multilingual_semantic_router"])
    except Exception:
        pass
    return True


def _ensure_loaded() -> bool:
    global _TOKENIZER, _MODEL, _LAST_FAIL_TS
    if not is_enabled():
        return False
    if _MODEL is not None:
        return True
    if _LAST_FAIL_TS and (time.monotonic() - _LAST_FAIL_TS) < _RETRY_COOLDOWN_S:
        return False
    with _LOCK:
        if _MODEL is not None:
            return True
        if _LAST_FAIL_TS and (time.monotonic() - _LAST_FAIL_TS) < _RETRY_COOLDOWN_S:
            return False
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            # Try strict local cache first (0 network stall on offline machines), fallback to hub if missing
            try:
                tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
                mdl = AutoModel.from_pretrained(MODEL_ID, local_files_only=True)
            except Exception:
                tok = AutoTokenizer.from_pretrained(MODEL_ID)
                mdl = AutoModel.from_pretrained(MODEL_ID)
            mdl.to("cpu")
            mdl.eval()
            _TOKENIZER = tok
            _MODEL = mdl
            _LAST_FAIL_TS = 0.0
            return True
        except Exception as exc:
            _LAST_FAIL_TS = time.monotonic()
            print(f"[embed_router] Failed to load {MODEL_ID} (will retry in {int(_RETRY_COOLDOWN_S)}s): {exc}", file=sys.stderr, flush=True)
            return False


def _mean_pool_normalize(texts: list[str]) -> list[list[float]]:
    import torch
    import torch.nn.functional as F

    # Serialize Rust fast-tokenizer borrow & CPU forward pass under _LOCK (prevents `RuntimeError: Already borrowed`)
    with _LOCK:
        enc = _TOKENIZER(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        with torch.no_grad():
            out = _MODEL(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            summed = (out.last_hidden_state * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            emb = F.normalize(summed / counts, p=2, dim=1)
        return emb.cpu().tolist()


def embed_query(text: str) -> list[float] | None:
    if not text.strip() or not _ensure_loaded():
        return None
    return _mean_pool_normalize([f"query: {text.strip()[:512]}"])[0]


def embed_passages(texts: list[str]) -> list[list[float]] | None:
    if not texts or not _ensure_loaded():
        return None
    prefixed = [f"passage: {t.strip()[:800]}" for t in texts]
    return _mean_pool_normalize(prefixed)


def cosine_sim(a: list[float], b: list[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def _blob_hash(blob: str) -> str:
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def score_engrams_semantic(
    bank_root: Path,
    engrams: list[dict[str, Any]],
    query_text: str,
) -> dict[str, float]:
    """Return `{engram_id: cosine_similarity}` using CPU E5 + disk-cached engram vectors."""
    if not is_enabled() or not engrams or not query_text.strip():
        return {}
    if not _ensure_loaded():
        return {}

    cache_file = bank_root / "engram_embeddings.json"
    cache: dict[str, Any] = {}
    if cache_file.is_file():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    if cache.get("_model") != MODEL_ID:
        cache = {"_model": MODEL_ID, "vectors": {}}
    vectors: dict[str, dict[str, Any]] = cache.setdefault("vectors", {})

    # Identify any engrams needing fresh passage embeddings
    missing_ids: list[str] = []
    missing_blobs: list[str] = []
    missing_hashes: list[str] = []
    for eg in engrams:
        eid = str(eg.get("id") or "")
        if not eid:
            continue
        blob = " | ".join(
            part for part in [
                str(eg.get("title") or "").strip(),
                ", ".join(str(k) for k in (eg.get("keywords") or [])),
                str(eg.get("summary") or "").strip(),
            ] if part
        )
        bh = _blob_hash(blob)
        entry = vectors.get(eid)
        if not entry or entry.get("hash") != bh or not entry.get("vec"):
            missing_ids.append(eid)
            missing_blobs.append(blob)
            missing_hashes.append(bh)

    if missing_ids:
        new_vecs = embed_passages(missing_blobs)
        if not new_vecs:
            return {}
        for eid, bh, vec in zip(missing_ids, missing_hashes, new_vecs):
            vectors[eid] = {"hash": bh, "vec": [round(v, 5) for v in vec]}
        try:
            with _LOCK:
                tmp = cache_file.with_suffix(f".json.tmp.{os.getpid()}.{threading.get_ident()}")
                tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, cache_file)
        except Exception:
            pass

    q_vec = embed_query(query_text)
    if not q_vec:
        return {}

    scores: dict[str, float] = {}
    for eg in engrams:
        eid = str(eg.get("id") or "")
        entry = vectors.get(eid)
        if entry and entry.get("vec"):
            scores[eid] = round(cosine_sim(q_vec, entry["vec"]), 4)
    return scores
