#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: Layer 4F Deep Meditation + Layer 5A Self-Assessed Readiness
(`deep_meditation.py`)
$0 Forever · 100% Local · Zero External AI.

What it does:
  1. Layer 4F — Deep Meditation (Long-Horizon Engram Compression):
       - Scans a resident's Pantheon Bank (`engram_bank.json`) for clusters of semantically
         overlapping Permanent Engrams (keyword/concept Jaccard similarity).
       - Distills each dense cluster (>= `min_cluster_size`, default 3) into a single
         Master Engram by averaging their PEFT LoRA safetensors and exporting a clean `.gguf`.
       - Archives original engrams safely into `banks/<Resident>/cold_storage/` — NEVER deletes!
  2. Layer 5A — Self-Assessed Growth Spurt Readiness:
       - Evaluates whether her Pantheon Bank has grown dense enough in a domain (e.g. >= 12
         engrams or >= 3 distilled Master Engrams) that she has outgrown LoRA drawers alone.
       - Writes `banks/<Resident>/growth_spurt_proposal.json` for Commander G's explicit approval
         (NEVER auto-triggers a Growth Spurt!).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

CET = ZoneInfo("Europe/Warsaw")
PANTHEON_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PANTHEON_DIR))
import export_lora_gguf  # noqa: E402
import semantic_router  # noqa: E402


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
    """Equal-weight arithmetic merge of multiple PEFT LoRA safetensors into one Master Engram."""
    from safetensors.torch import load_file, save_file  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy config from first valid adapter
    for f in adapter_dirs[0].iterdir():
        if f.is_file() and f.name != "adapter_model.safetensors":
            shutil.copy2(f, out_dir / f.name)

    loaded = [load_file(str(d / "adapter_model.safetensors")) for d in adapter_dirs]
    merged: dict[str, Any] = {}
    keys = loaded[0].keys()
    for k in keys:
        tensors = [sd[k].float() for sd in loaded if k in sd and sd[k].shape == loaded[0][k].shape]
        avg = sum(tensors) / float(len(tensors))
        merged[k] = avg.to(loaded[0][k].dtype)
    save_file(merged, str(out_dir / "adapter_model.safetensors"))
    return out_dir


def assess_growth_spurt_readiness(
    resident: str,
    bank: semantic_router.PantheonBank,
    engram_threshold: int = 12,
    master_threshold: int = 3,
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
            f"(LLaMA-Pro zero-init layer insertion). Awaiting Commander G's explicit approval."
            if ready
            else f"{resident}'s Pantheon Bank ({len(engrams)} engrams, {len(masters)} master) still has plenty of room in LoRA drawers — no Growth Spurt needed yet."
        ),
    }

    if ready:
        prop_file = bank.root / "growth_spurt_proposal.json"
        prop_file.write_text(json.dumps(proposal, indent=2, ensure_ascii=False), encoding="utf-8")
    return proposal


def run_deep_meditation(
    resident: str,
    arch: str = "gemma4",
    sim_threshold: float = 0.38,
    min_cluster_size: int = 5,
    dry_run: bool = False,
) -> dict[str, Any]:
    bank = semantic_router.PantheonBank(resident)
    engrams = list(bank.data.get("engrams") or [])
    clusters = find_engram_clusters(engrams, sim_threshold=sim_threshold, min_cluster_size=min_cluster_size)
    readiness = assess_growth_spurt_readiness(resident, bank)

    if dry_run or not clusters:
        return {
            "resident": resident,
            "dry_run": dry_run,
            "active_engrams": len(engrams),
            "clusters_found": len(clusters),
            "cluster_sizes": [len(c) for c in clusters],
            "growth_spurt_readiness": readiness,
        }

    ts = datetime.now(CET).strftime("%Y%m%d_%H%M")
    cold_dir = bank.root / "cold_storage"
    cold_dir.mkdir(parents=True, exist_ok=True)
    distilled_records: list[dict[str, Any]] = []
    archived_ids: set[str] = set()

    for idx, cluster in enumerate(clusters, start=1):
        # Locate PEFT dirs corresponding to these engrams
        peft_dirs: list[Path] = []
        for e in cluster:
            lp = Path(str(e.get("lora_path") or ""))
            # Support either direct PEFT dir or sibling PEFT dir matching engram id
            if lp.is_dir() and (lp / "adapter_model.safetensors").is_file():
                peft_dirs.append(lp)
            else:
                matches = sorted(bank.root.glob(f"{e.get('id')}_*"))
                for m in matches:
                    if m.is_dir() and (m / "adapter_model.safetensors").is_file():
                        peft_dirs.append(m)
                        break

        if len(peft_dirs) < 2:
            continue

        master_id = f"master_{ts}_{idx:02d}"
        master_peft = bank.root / f"{master_id}_peft"
        master_gguf = bank.root / f"{master_id}.gguf"
        _merge_peft_adapters(peft_dirs, master_peft)
        export_lora_gguf.export_peft_to_gguf(master_peft, master_gguf, arch=arch)

        # Combine keywords & titles
        all_kws: list[str] = []
        for e in cluster:
            for k in (e.get("keywords") or []):
                if k not in all_kws:
                    all_kws.append(k)
            archived_ids.add(str(e.get("id")))

        master_rec = {
            "id": master_id,
            "title": f"Master Engram ({', '.join(all_kws[:3])})",
            "keywords": all_kws[:16],
            "summary": f"Distilled from {len(cluster)} engrams: " + "; ".join(str(e.get("title", "")) for e in cluster[:4]),
            "lora_path": str(master_gguf),
            "peft_path": str(master_peft),
            "distilled_from": [e.get("id") for e in cluster],
            "created_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        }
        distilled_records.append(master_rec)

        # Archive originals safely to cold_storage/ (never deleted! Move retired GGUFs out of active bank dir)
        archive_manifest = cold_dir / f"{master_id}_originals.json"
        archive_manifest.write_text(json.dumps(cluster, indent=2, ensure_ascii=False), encoding="utf-8")
        for orig_e in cluster:
            orig_lp = Path(str(orig_e.get("lora_path") or ""))
            if orig_lp.is_file() and orig_lp.parent.resolve() == bank.root.resolve():
                try:
                    shutil.move(str(orig_lp), str(cold_dir / orig_lp.name))
                except Exception:
                    pass

    # Update active bank: keep unclustered engrams + newly distilled Master Engrams, and sync adapter_ids!
    remaining = [e for e in engrams if str(e.get("id")) not in archived_ids]
    bank.data["engrams"] = remaining + distilled_records
    bank.get_active_lora_paths(persist_ids=False)
    bank.save()

    readiness = assess_growth_spurt_readiness(resident, bank)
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
