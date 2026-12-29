#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: Decay-Gated Multi-Cycle Living Threads (`living_threads.py`)
$0 Forever · Strictly CPU-Only (`0 MiB` VRAM) · Reuses Gear 3 Multilingual E5 Embedder.

Groups semantically related `Slot 1` curiosity sparks and `REM` morning questions across
sleep cycles into evolving Living Threads:
  - Re-evoked by human conversation / REM -> strength boosts back to 1.00 and appends evolution step.
  - Untouched across a sleep cycle        -> strength decays by `0.70x` (1.00 -> 0.70 -> 0.49 -> 0.34 -> <0.25 faded).
  - Non-destructive                       -> never deletes raw sparks from `curiosity_buffer.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

try:
    import pantheon_config as _pcfg_tz
    CET = _pcfg_tz.resolve_timezone()
except Exception:
    CET = ZoneInfo("Europe/Warsaw")
DECAY_FACTOR = 0.70
try:
    import pantheon_config as _pcfg  # type: ignore
    _gears = _pcfg.load_config().get("inner_gears") or {}
    if isinstance(_gears.get("living_threads_decay_factor"), (int, float)):
        DECAY_FACTOR = max(0.10, min(0.99, float(_gears["living_threads_decay_factor"])))
except Exception:
    pass
ACTIVE_FLOOR = 0.45
FADED_FLOOR = 0.25
MATURE_CYCLES_THRESHOLD = 3
SEMANTIC_GROUP_THRESHOLD = 0.875
_THREADS_LOCK = threading.Lock()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)

_STOP = {
    "that", "this", "with", "from", "have", "what", "when", "where", "there", "about",
    "would", "could", "should", "their", "into", "your", "does", "just", "like", "some",
    "more", "than", "been", "were", "will", "between", "through", "concept", "imply",
    "within", "does", "how", "can", "the", "and", "for", "are", "not", "its", "own",
}


def _kw_set(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-zA-Z0-9áäčďéíĺľňóôŕšťúýžěščřžýáíéúů-]{4,}", (text or "").lower())
        if w not in _STOP
    }


def _short_title(spark: str) -> str:
    clean = re.sub(r"^(?:what|how|does|can|is|why|do)\s+(?:does|is|are|the|a|an)?\s*", "", spark.strip(), flags=re.I)
    clean = clean.rstrip("?.! ").strip()
    if len(clean) > 64:
        clean = clean[:61].rsplit(" ", 1)[0] + "..."
    return clean[:1].upper() + clean[1:] if clean else "Untitled Thread"


def _infer_cycle_for_ts(ts_cet: str, cycle_timestamps: list[tuple[int, str]]) -> int:
    """Assign each spark/dream to the sleep cycle window it belonged to (1-indexed)."""
    if not cycle_timestamps:
        return 1
    for c_num, c_ts in cycle_timestamps:
        if ts_cet <= c_ts:
            return c_num
    return cycle_timestamps[-1][0] + 1


def _load_cycle_boundaries(bank_root: Path) -> list[tuple[int, str]]:
    ledger = bank_root / "cycle_ledger.jsonl"
    bounds: list[tuple[int, str]] = []
    if ledger.is_file():
        for ln in ledger.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
                if d.get("rolled_back") or str(d.get("eval_verdict") or "").upper() == "ROLLED_BACK":
                    continue
                c = int(d.get("sleep_cycle", 0))
                ts = str(d.get("timestamp_cet") or "")
                if c > 0 and ts:
                    bounds.append((c, ts))
            except Exception:
                pass
    bounds.sort(key=lambda x: x[0])
    return bounds


def _cosine(a: list[float], b: list[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def sync_living_threads(
    bank_root: Path,
    current_sleep_cycles: int | None = None,
    buf_override: list[dict[str, Any]] | None = None,
    write_disk: bool = True,
) -> list[dict[str, Any]]:
    """Build/refresh `living_threads.json` from `curiosity_buffer.json` + `cycle_ledger.jsonl` (0 MiB VRAM)."""
    with _THREADS_LOCK:
        return _sync_living_threads_locked(
            bank_root,
            current_sleep_cycles=current_sleep_cycles,
            buf_override=buf_override,
            write_disk=write_disk,
        )


def _sync_living_threads_locked(
    bank_root: Path,
    current_sleep_cycles: int | None = None,
    buf_override: list[dict[str, Any]] | None = None,
    write_disk: bool = True,
) -> list[dict[str, Any]]:
    cur_file = bank_root / "curiosity_buffer.json"
    out_file = bank_root / "living_threads.json"
    if buf_override is not None:
        sparks = list(buf_override)
    elif cur_file.is_file():
        try:
            sparks = json.loads(cur_file.read_text(encoding="utf-8"))
        except Exception:
            return []
    else:
        return []
    if not isinstance(sparks, list) or not sparks:
        return []

    bounds = _load_cycle_boundaries(bank_root)
    max_cycle = current_sleep_cycles if current_sleep_cycles is not None else (bounds[-1][0] if bounds else 1)
    max_cycle = max(1, int(max_cycle))

    # Optional CPU multilingual E5 embeddings for semantic thread linking (disk-cached by content hash
    # so GET /pantheon/observatory only embeds NEW/unseen sparks instead of re-embedding 360 sparks every poll!)
    vecs: list[list[float]] | None = None
    try:
        import embed_router
        if embed_router.is_enabled():
            texts = [
                f"{str(it.get('spark') or '')} {str(it.get('partial_text') or '')[:180]}"
                for it in sparks
            ]
            hashes = [hashlib.sha256(t.encode("utf-8", errors="ignore")).hexdigest()[:16] for t in texts]
            sp_cache_file = bank_root / "spark_embeddings.json"
            sp_cache: dict[str, Any] = {}
            if sp_cache_file.is_file():
                try:
                    sp_cache = json.loads(sp_cache_file.read_text(encoding="utf-8"))
                except Exception:
                    sp_cache = {}
            if sp_cache.get("_model") != getattr(embed_router, "MODEL_ID", ""):
                sp_cache = {"_model": getattr(embed_router, "MODEL_ID", ""), "vectors": {}}
            vec_map: dict[str, list[float]] = sp_cache.setdefault("vectors", {})

            miss_hashes: list[str] = []
            miss_texts: list[str] = []
            seen_miss: set[str] = set()
            for h, t in zip(hashes, texts):
                if h not in vec_map and h not in seen_miss:
                    seen_miss.add(h)
                    miss_hashes.append(h)
                    miss_texts.append(t)

            if miss_texts:
                new_vecs = embed_router.embed_passages(miss_texts)
                if new_vecs:
                    for h, v in zip(miss_hashes, new_vecs):
                        vec_map[h] = [round(x, 5) for x in v]
                    # Cap cache size cleanly to avoid unbounded growth
                    if len(vec_map) > 1200:
                        keep_set = set(hashes)
                        vec_map = {k: v for k, v in vec_map.items() if k in keep_set}
                        sp_cache["vectors"] = vec_map
                    if write_disk:
                        try:
                            _atomic_write_json(sp_cache_file, sp_cache)
                        except Exception:
                            pass
            if all(h in vec_map for h in hashes):
                vecs = [vec_map[h] for h in hashes]
            else:
                vecs = [vec_map.get(h, []) for h in hashes]
    except Exception:
        vecs = None

    threads: list[dict[str, Any]] = []
    thread_vecs: list[list[float]] = []

    for idx, it in enumerate(sparks):
        spark_txt = str(it.get("spark") or "").strip()
        if not spark_txt:
            continue
        ts_cet = str(it.get("timestamp_cet") or "")
        kind = str(it.get("status") or "explored")
        partial = str(it.get("partial_text") or "").strip()[:220]
        c_num = _infer_cycle_for_ts(ts_cet, bounds)
        kws = _kw_set(spark_txt + " " + partial)
        v_cur = vecs[idx] if (vecs and idx < len(vecs)) else None

        best_ti = -1
        best_sim = 0.0
        for ti, th in enumerate(threads):
            sem_sim = _cosine(v_cur, thread_vecs[ti]) if (v_cur and thread_vecs[ti]) else 0.0
            # Compare against seed + latest entry keywords only (prevents snowballing into 1 giant cluster!)
            th_kws: set[str] = th["_seed_kws"] | th["_last_kws"]
            shared = len(kws & th_kws)
            matched = (sem_sim >= SEMANTIC_GROUP_THRESHOLD) or (shared >= 3) or (sem_sim >= 0.845 and shared >= 1)
            score = sem_sim + 0.04 * shared
            if matched and score > best_sim:
                best_sim = score
                best_ti = ti

        entry = {
            "cycle": c_num,
            "timestamp_cet": ts_cet,
            "kind": kind,
            "spark": spark_txt,
        }
        if best_ti >= 0:
            th = threads[best_ti]
            th["entries"].append(entry)
            th["title"] = _short_title(spark_txt)
            th["_last_kws"] = set(kws)
            th["last_cycle"] = max(th["last_cycle"], c_num)
            th["last_seen_cet"] = ts_cet
            if v_cur and thread_vecs[best_ti]:
                merged = [0.7 * a + 0.3 * b for a, b in zip(thread_vecs[best_ti], v_cur)]
                norm = sum(x * x for x in merged) ** 0.5 or 1.0
                thread_vecs[best_ti] = [x / norm for x in merged]
        else:
            threads.append({
                "id": f"thread_{len(threads) + 1:02d}",
                "title": _short_title(spark_txt),
                "first_cycle": c_num,
                "last_cycle": c_num,
                "last_seen_cet": ts_cet,
                "entries": [entry],
                "_seed_kws": set(kws),
                "_last_kws": set(kws),
            })
            thread_vecs.append(v_cur or [])

    # Load any cached 3-Branch Crown Expansions (keyed by thread_id + last_cycle)
    crown_file = bank_root / "crown_branches.json"
    crown_cache: dict[str, Any] = {}
    if crown_file.is_file():
        try:
            crown_cache = json.loads(crown_file.read_text(encoding="utf-8"))
        except Exception:
            crown_cache = {}

    # Compute natural decay strength based on untouched sleep cycles since last re-evocation
    final_threads: list[dict[str, Any]] = []
    for th in threads:
        distinct_cycles = sorted({int(e["cycle"]) for e in th["entries"]})
        untouched = max(0, max_cycle - int(th["last_cycle"]))
        # Multi-cycle threads earn a gentle resilience floor (+0.05 per extra cycle spanned, capped at 1.0)
        strength = round(min(1.0, (DECAY_FACTOR ** untouched) + 0.05 * max(0, len(distinct_cycles) - 1)), 3)
        if untouched == 0:
            strength = 1.0
        status = "active" if strength >= ACTIVE_FLOOR else ("fading" if strength >= FADED_FLOOR else "faded")
        is_mature = (len(distinct_cycles) >= MATURE_CYCLES_THRESHOLD and status == "active")
        ckey = f"{th['id']}_c{th['last_cycle']}"
        branches = (crown_cache.get(ckey) or {}).get("branches") or []
        # Collect per-cycle anchor sparks (earliest + latest spark in EVERY distinct cycle) so decay pruning
        # never evicts middle-cycle bridges or shrinks `cycles_spanned` / `mature` status!
        by_cycle: dict[int, list[str]] = {}
        for e in th["entries"]:
            c_id = int(e["cycle"])
            by_cycle.setdefault(c_id, []).append(str(e.get("spark") or ""))
        cycle_anchors: list[str] = []
        for c_id in sorted(by_cycle):
            arr = by_cycle[c_id]
            if arr:
                cycle_anchors.append(arr[0])
                if len(arr) > 1 and arr[-1] != arr[0]:
                    cycle_anchors.append(arr[-1])

        final_threads.append({
            "id": th["id"],
            "title": th["title"],
            "status": status,
            "strength": strength,
            "cycles_spanned": len(distinct_cycles),
            "cycles": distinct_cycles,
            "last_cycle": int(th["last_cycle"]),
            "mature": is_mature,
            "crown_branches": branches,
            "entry_count": len(th["entries"]),
            "last_seen_cet": th["last_seen_cet"],
            "root_spark": th["entries"][0]["spark"] if th["entries"] else "",
            "cycle_anchor_sparks": cycle_anchors,
            "entries": ([th["entries"][0]] + th["entries"][-5:]) if len(th["entries"]) > 6 else th["entries"],
        })

    # Sort: multi-cycle active threads first, then by strength & entry_count
    final_threads.sort(key=lambda t: (t["cycles_spanned"] > 1, t["strength"], t["entry_count"]), reverse=True)
    payload = {
        "updated_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        "current_sleep_cycles": max_cycle,
        "decay_factor": DECAY_FACTOR,
        "threads": final_threads,
    }
    if write_disk:
        try:
            _atomic_write_json(out_file, payload)
        except Exception:
            pass
    return final_threads


MAX_ACTIVE_SPARKS = 360


def prune_curiosity_buffer_decay_aware(
    bank_root: Path,
    max_sparks: int = MAX_ACTIVE_SPARKS,
    buf_override: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Layer 5C Graceful Forgetting for `curiosity_buffer.json`:
    When the buffer exceeds `max_sparks` (default 360), refreshes living threads in-memory so
    recent re-evocations are never missed, archives faded/dead-end sparks losslessly into
    `cold_storage/curiosity_archive.jsonl` FIRST while protecting:
      1. Every `root_spark` + per-cycle anchor sparks (`cycle_anchor_sparks`) + recent chain of
         every active or multi-cycle living thread (preserving `cycles_spanned` & `mature` status!).
      2. The newest 60 sparks (recent waking context).
    When called standalone (`buf_override is None`), writes `kept` atomically back to `curiosity_buffer.json`.
    """
    cur_file = bank_root / "curiosity_buffer.json"
    if buf_override is not None:
        buf = list(buf_override)
    elif cur_file.is_file():
        try:
            buf = json.loads(cur_file.read_text(encoding="utf-8"))
        except Exception:
            buf = []
    else:
        return []

    if len(buf) <= max_sparks:
        return buf

    # Refresh threads in-memory against current `buf` so re-evoked threads are never pruned stale!
    threads_data: list[dict[str, Any]] = []
    try:
        threads_data = sync_living_threads(bank_root, buf_override=buf, write_disk=False)
    except Exception:
        lt_file = bank_root / "living_threads.json"
        if lt_file.is_file():
            try:
                threads_data = json.loads(lt_file.read_text(encoding="utf-8")).get("threads") or []
            except Exception:
                threads_data = []

    root_texts: set[str] = set()
    protected_texts: set[str] = set()
    for th in threads_data:
        if th.get("status") == "active" or int(th.get("cycles_spanned") or 0) >= 2:
            if th.get("root_spark"):
                rs = str(th["root_spark"]).strip().lower()
                root_texts.add(rs)
                protected_texts.add(rs)
            for ca in th.get("cycle_anchor_sparks") or []:
                s_ca = str(ca or "").strip().lower()
                if s_ca:
                    protected_texts.add(s_ca)
            for e in th.get("entries") or []:
                sp = str(e.get("spark") or "").strip().lower()
                if sp:
                    protected_texts.add(sp)

    n = len(buf)
    recent_cutoff = max(0, n - 60)
    excess = n - max_sparks
    evict_indices: set[int] = set()

    # Pass 1: Evict oldest NON-protected sparks first (faded / one-off dead ends)
    for idx in range(recent_cutoff):
        if len(evict_indices) >= excess:
            break
        sp_low = str(buf[idx].get("spark") or "").strip().lower()
        if sp_low not in protected_texts:
            evict_indices.add(idx)

    # Pass 2: If still over cap, evict oldest remaining NON-ROOT sparks (protects thread roots!)
    if len(evict_indices) < excess:
        for idx in range(recent_cutoff):
            if len(evict_indices) >= excess:
                break
            if idx in evict_indices:
                continue
            sp_low = str(buf[idx].get("spark") or "").strip().lower()
            if sp_low not in root_texts:
                evict_indices.add(idx)

    # Pass 3 (extreme safety valve only if >360 sparks are ALL roots): evict oldest remaining
    if len(evict_indices) < excess:
        for idx in range(recent_cutoff):
            if len(evict_indices) >= excess:
                break
            if idx not in evict_indices:
                evict_indices.add(idx)

    archived = [buf[i] for i in sorted(evict_indices)]
    kept = [buf[i] for i in range(n) if i not in evict_indices]

    if archived:
        cold_dir = bank_root / "cold_storage"
        cold_dir.mkdir(parents=True, exist_ok=True)
        arch_file = cold_dir / "curiosity_archive.jsonl"
        ts_now = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")
        with open(arch_file, "a", encoding="utf-8") as af:
            for item in archived:
                rec = dict(item)
                rec["archived_cet"] = ts_now
                af.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if buf_override is None:
        _atomic_write_json(cur_file, kept)

    return kept


def is_crown_branching_enabled() -> bool:
    """Opt-in switch for structured 3-Branch Crown Expansion (default OFF = 100% pure natural branching)."""
    env_v = os.environ.get("PANTHEON_CROWN_BRANCHING", "").strip().lower()
    if env_v in ("1", "true", "yes"):
        return True
    if env_v in ("0", "false", "no"):
        return False
    try:
        import pantheon_config  # type: ignore
        gears = pantheon_config.load_config().get("inner_gears") or {}
        if "crown_branching_opt_in" in gears:
            return bool(gears["crown_branching_opt_in"])
    except Exception:
        pass
    return False


def sprout_crown_branches_if_needed(
    bank_root: Path,
    llama_url: str,
    model_name: str,
    current_sleep_cycles: int,
) -> list[dict[str, str]]:
    """Mature-Thread 3-Branch Crown Expansion (opt-in via PANTHEON_CROWN_BRANCHING=1; default OFF = natural branching):
    For any active thread spanning >=3 cycles without branches for its current cycle, sprouts:
      1. DEEPEN  — concrete craft / real-world mechanics one level deeper
      2. LATERAL — cross-domain bridge to an unexpected neighboring field (cures one-sidedness)
      3. COUNTER — gentle counter-question flipping the assumption
    """
    if not is_crown_branching_enabled():
        return []
    threads = sync_living_threads(bank_root, current_sleep_cycles=current_sleep_cycles)
    crown_file = bank_root / "crown_branches.json"
    crown_cache: dict[str, Any] = {}
    if crown_file.is_file():
        try:
            crown_cache = json.loads(crown_file.read_text(encoding="utf-8"))
        except Exception:
            crown_cache = {}

    target = None
    for th in threads:
        if th.get("mature") and not th.get("crown_branches"):
            target = th
            break
    if target is None:
        return []

    recent_lines = "\n".join(f"- Cycle {e['cycle']}: {e['spark']}" for e in (target.get("entries") or [])[-4:])
    prompt = (
        f"This curiosity thread has evolved across {target['cycles_spanned']} sleep cycles:\n"
        f"{recent_lines}\n\n"
        f"Sprout 3 short, distinct 1-sentence side-branches to keep thinking broad and grounded (avoid repeating the same words):\n"
        f"DEEPEN: (one concrete, tangible real-world mechanism or craft question)\n"
        f"LATERAL: (one surprising bridge to a completely different everyday hobby, science, or physical field)\n"
        f"COUNTER: (one gentle counter-question that flips the underlying assumption)"
    )
    payload: dict[str, Any] = {
        "model": model_name,
        "temperature": 0.78,
        "max_tokens": 180,
        "id_slot": 1,
        "messages": [{"role": "user", "content": prompt}],
    }
    if any(k in model_name.lower() for k in ("gemma4", "copper", "pantheon", "qwen3")):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    try:
        req = urllib.request.Request(
            f"{llama_url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw = str((((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
    except Exception:
        return []

    branches: list[dict[str, str]] = []
    for kind in ("DEEPEN", "LATERAL", "COUNTER"):
        m = re.search(rf"{kind}\s*:\s*(.+)", raw, flags=re.IGNORECASE)
        if m:
            txt = m.group(1).strip().strip("*\"' ")
            if txt:
                branches.append({"kind": kind.lower(), "text": txt[:200]})
    if not branches:
        return []

    ckey = f"{target['id']}_c{target['last_cycle']}"
    crown_cache[ckey] = {
        "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        "thread_title": target["title"],
        "branches": branches,
    }
    try:
        _atomic_write_json(crown_file, crown_cache)
        sync_living_threads(bank_root, current_sleep_cycles=current_sleep_cycles)
    except Exception:
        pass
    return branches


if __name__ == "__main__":
    import sys
    res = sys.argv[1] if len(sys.argv) > 1 else "Copper"
    root = Path(__file__).resolve().parent / "banks" / res
    bank_json = root / "engram_bank.json"
    cyc = json.loads(bank_json.read_text(encoding="utf-8")).get("sleep_cycles", 1) if bank_json.is_file() else 1
    ths = sync_living_threads(root, current_sleep_cycles=cyc)
    print(f"[Living Threads] {res} (cycle={cyc}): {len(ths)} thread(s)")
    for t in ths[:8]:
        print(f"  - [{t['status'].upper():6s} {int(t['strength']*100):3d}% | {t['cycles_spanned']}c/{t['entry_count']}e] {t['title']}")
