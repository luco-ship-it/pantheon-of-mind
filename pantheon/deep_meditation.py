#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: Layer 4F Deep Meditation + Layer 5A Self-Assessed Readiness
(`deep_meditation.py`)
$0 Forever · 100% Local · Zero External AI.

What it does:
  1. Layer 4F — Deep Meditation (Long-Horizon Engram Compression):
       - Scans a resident's Pantheon Bank (`engram_bank.json`) for clusters of semantically
         overlapping Permanent Engrams (keyword/concept Jaccard similarity >= 0.38).
       - Distills each dense cluster (>= `min_cluster_size`, default 5) into a single
         Master Engram by exact delta-W SVD merging their PEFT LoRA safetensors and exporting a clean `.gguf`.
       - Archives original engrams safely into `banks/<Resident>/cold_storage/` — NEVER deletes!
  2. Layer 5A — Self-Assessed Growth Spurt Readiness:
       - Evaluates whether her Pantheon Bank has grown dense enough in a domain (e.g. >= 12
         engrams or >= 3 distilled Master Engrams) that she has outgrown LoRA drawers alone.
       - Writes `banks/<Resident>/growth_spurt_proposal.json` for the human operator's explicit approval
         (NEVER auto-triggers a Growth Spurt!).
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import sys
import urllib.parse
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
sys.path.insert(0, str(PANTHEON_DIR))
import export_lora_gguf  # noqa: E402
import semantic_router  # noqa: E402


def _llama_server_running() -> tuple[bool, str]:
    host, port = "127.0.0.1", 11439
    try:
        import pantheon_config  # type: ignore
        srv = pantheon_config.load_config().get("server") or {}
        u = urllib.parse.urlsplit(str(srv.get("llama_server_url") or "http://127.0.0.1:11439"))
        host = u.hostname or "127.0.0.1"
        port = int(u.port or 11439)
    except Exception:
        pass
    try:
        with socket.create_connection((host, port), timeout=0.6):
            return True, f"{host}:{port}"
    except OSError:
        return False, f"{host}:{port}"


def _engram_tokens(rec: dict[str, Any]) -> set[str]:
    kws = [str(k).lower().strip() for k in (rec.get("keywords") or []) if str(k).strip()]
    title_words = [w.lower().strip(".,:;!?()[]{}\"'") for w in str(rec.get("title") or "").split() if len(w) >= 4]
    return set(kws + title_words)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def find_engram_clusters(engrams: list[dict[str, Any]], sim_threshold: float = 0.38, min_cluster_size: int = 5) -> list[list[dict[str, Any]]]:
    """Greedy connected-components clustering over engram keyword/title similarity."""
    n = len(engrams)
    toks = [_engram_tokens(e) for e in engrams]
    visited = [False] * n
    clusters: list[list[dict[str, Any]]] = []

    for i in range(n):
        if visited[i]:
            continue
        comp_idx = [i]
        visited[i] = True
        queue = [i]
        while queue:
            cur = queue.pop(0)
            for j in range(n):
                if not visited[j] and _jaccard(toks[cur], toks[j]) >= sim_threshold:
                    visited[j] = True
                    comp_idx.append(j)
                    queue.append(j)
        if len(comp_idx) >= min_cluster_size:
            clusters.append([engrams[k] for k in comp_idx])
    return clusters


def _merge_peft_adapters(adapter_dirs: list[Path], out_dir: Path) -> Path:
    """Equal-weight delta-W space merge (thin-QR + rank-r SVD) over the UNION of keys
    across all PEFT LoRA adapters in the cluster (gauge-invariant, never erases MLP tensors!)."""
    w = 1.0 / float(max(1, len(adapter_dirs)))
    return export_lora_gguf.merge_lora_adapters_svd([(d, w) for d in adapter_dirs], out_dir, attn_only=False)


def assess_growth_spurt_readiness(
    resident: str,
    bank: semantic_router.PantheonBank,
    engram_threshold: int = 12,
    master_threshold: int = 3,
    write_proposal: bool = True,
) -> dict[str, Any]:
    """Layer 5A: Self-assessed readiness for a Seasonal Growth Spurt (human-approved only!)."""
    engrams = bank.data.get("engrams") or []
    masters = [e for e in engrams if str(e.get("id", "")).startswith("master_")]
    sleep_cycles = int(bank.data.get("sleep_cycles", 0))

    # Count most frequent concept tags across all engrams
    tag_counts: dict[str, int] = {}
    for e in engrams:
        for kw in (e.get("keywords") or []):
            k = str(kw).lower().strip()
            if k:
                tag_counts[k] = tag_counts.get(k, 0) + 1
    top_domains = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:6]

    ready = (len(engrams) >= engram_threshold) or (len(masters) >= master_threshold)
    proposal = {
        "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        "resident": resident,
        "ready_for_growth_spurt": ready,
        "requires_human_approval": True,
        "metrics": {
            "sleep_cycles": sleep_cycles,
            "active_engrams": len(engrams),
            "distilled_master_engrams": len(masters),
            "engram_threshold": engram_threshold,
            "master_threshold": master_threshold,
            "top_domains": top_domains,
        },
        "recommended_layers_to_insert": 2 if len(engrams) < 24 else 4,
        "message": (
            f"{resident} has accumulated enough dense Permanent Engrams to consider a Seasonal Growth Spurt "
            f"(LLaMA-Pro zero-init layer insertion). Awaiting the human operator's explicit approval."
            if ready
            else f"{resident}'s Pantheon Bank ({len(engrams)} engrams, {len(masters)} master) still has plenty of room in LoRA drawers — no Growth Spurt needed yet."
        ),
    }

    if ready and write_proposal:
        prop_file = bank.root / "growth_spurt_proposal.json"
        semantic_router._atomic_write_text(prop_file, json.dumps(proposal, indent=2, ensure_ascii=False))
    return proposal


def run_deep_meditation(
    resident: str,
    arch: str = "gemma4",
    sim_threshold: float = 0.38,
    min_cluster_size: int = 5,
    dry_run: bool = False,
    write_proposal: bool = True,
) -> dict[str, Any]:
    bank = semantic_router.PantheonBank(resident)
    engrams = list(bank.data.get("engrams") or [])
    clusters = find_engram_clusters(engrams, sim_threshold=sim_threshold, min_cluster_size=min_cluster_size)
    readiness = assess_growth_spurt_readiness(resident, bank, write_proposal=(write_proposal and not dry_run))

    if dry_run or not clusters:
        return {
            "resident": resident,
            "dry_run": dry_run,
            "active_engrams": len(engrams),
            "clusters_found": len(clusters),
            "cluster_sizes": [len(c) for c in clusters],
            "growth_spurt_readiness": readiness,
        }

    busy, busy_addr = _llama_server_running()
    if busy:
        raise RuntimeError(
            f"Cannot run non-dry-run Deep Meditation while llama-server is active on {busy_addr} "
            f"(stop live brain first so mmap file locks cannot desync engram_bank.json and cold_storage)."
        )

    ts = datetime.now(CET).strftime("%Y%m%d_%H%M")
    cold_dir = bank.root / "cold_storage"
    cold_dir.mkdir(parents=True, exist_ok=True)
    distilled_records: list[dict[str, Any]] = []
    archived_ids: set[str] = set()

    for idx, cluster in enumerate(clusters, start=1):
        # Strictly pair each engram with its resolved PEFT dir; NEVER archive engrams without valid PEFT weights!
        matched_pairs: list[tuple[dict[str, Any], Path]] = []
        for e in cluster:
            found_dir: Path | None = None
            pp_raw = str(e.get("peft_path") or "").strip()
            if pp_raw:
                pp = Path(pp_raw)
                if pp.is_dir() and (pp / "adapter_model.safetensors").is_file():
                    found_dir = pp
            if found_dir is None:
                lp = Path(str(e.get("lora_path") or ""))
                if lp.is_dir() and (lp / "adapter_model.safetensors").is_file():
                    found_dir = lp
            if found_dir is None and e.get("id"):
                for m in sorted(bank.root.glob(f"{e.get('id')}_*")):
                    if m.is_dir() and (m / "adapter_model.safetensors").is_file():
                        found_dir = m
                        break
            if found_dir is not None:
                matched_pairs.append((e, found_dir))

        if len(matched_pairs) < 2:
            continue

        matched_engrams = [e for e, _ in matched_pairs]
        peft_dirs = [d for _, d in matched_pairs]

        master_id = f"master_{ts}_{idx:02d}"
        master_peft = bank.root / f"{master_id}_peft"
        master_gguf = bank.root / f"{master_id}.gguf"
        _merge_peft_adapters(peft_dirs, master_peft)
        export_lora_gguf.export_peft_to_gguf(master_peft, master_gguf, arch=arch)

        # Combine keywords & titles ONLY from matched engrams actually merged into this Master
        all_kws: list[str] = []
        for e in matched_engrams:
            for k in (e.get("keywords") or []):
                if k not in all_kws:
                    all_kws.append(k)
            archived_ids.add(str(e.get("id")))

        master_rec = {
            "id": master_id,
            "title": f"Master Engram ({', '.join(all_kws[:3])})",
            "keywords": all_kws[:16],
            "summary": f"Distilled from {len(matched_engrams)} engrams: " + "; ".join(str(e.get("title", "")) for e in matched_engrams[:4]),
            "lora_path": str(master_gguf),
            "peft_path": str(master_peft),
            "distilled_from": [e.get("id") for e in matched_engrams],
            "created_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        }
        distilled_records.append(master_rec)

        # Archive matched originals safely to cold_storage/ (never deleted! Move retired GGUFs out of active bank dir)
        archive_manifest = cold_dir / f"{master_id}_originals.json"
        semantic_router._atomic_write_text(archive_manifest, json.dumps(matched_engrams, indent=2, ensure_ascii=False))
        for orig_e in matched_engrams:
            orig_lp = Path(str(orig_e.get("lora_path") or ""))
            if orig_lp.is_file() and orig_lp.parent.resolve() == bank.root.resolve():
                try:
                    shutil.move(str(orig_lp), str(cold_dir / orig_lp.name))
                except Exception:
                    pass

    # Update active bank: keep unclustered/unmatched engrams + newly distilled Master Engrams, and sync adapter_ids!
    remaining = [e for e in engrams if str(e.get("id")) not in archived_ids]
    bank.data["engrams"] = remaining + distilled_records
    bank.get_active_lora_paths(persist_ids=False)
    bank.save()

    readiness = assess_growth_spurt_readiness(resident, bank, write_proposal=write_proposal)
    return {
        "resident": resident,
        "dry_run": False,
        "distilled_masters": len(distilled_records),
        "archived_originals": len(archived_ids),
        "active_engrams_after": len(bank.data["engrams"]),
        "growth_spurt_readiness": readiness,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pantheon of Mind — Layer 4F Deep Meditation + Layer 5A Readiness.")
    ap.add_argument("--resident", required=True)
    ap.add_argument("--arch", default="gemma4")
    ap.add_argument("--sim-threshold", type=float, default=0.38)
    ap.add_argument("--min-cluster-size", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = run_deep_meditation(
        args.resident,
        arch=args.arch,
        sim_threshold=args.sim_threshold,
        min_cluster_size=args.min_cluster_size,
        dry_run=args.dry_run,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
