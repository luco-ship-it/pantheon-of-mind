#!/usr/bin/env python3
"""
AI CORNER — Pantheon of Mind: Associative Semantic LoRA Router & Entropy-Fork Curiosity
(`semantic_router.py`)
$0 Forever · <1ms Concept-Triggered Engram Routing · llama-server `/lora-adapters` Hot-Swap
· Post-<EOS> 3-Token Entropy-Fork Micro-Probes · Slot 0 / Slot 1 Graceful Pause Buffer.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import threading
import time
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
PANTHEON_DIR = Path(__file__).resolve().parent
BANKS_DIR = PANTHEON_DIR / "banks"
_BANK_LOCK = threading.RLock()
_CURIOSITY_LOCK = threading.Lock()
_RETRY_WINERRORS = (5, 32, 33, 1224)


def _is_retryable_fs_error(exc: OSError) -> bool:
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in _RETRY_WINERRORS


def _read_text_retry(path: Path, retries: int = 6) -> str:
    """Read UTF-8 file with Windows NTFS transient sharing-violation retry."""
    for attempt in range(retries):
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            if (not _is_retryable_fs_error(exc)) or attempt >= retries - 1:
                raise
            time.sleep(0.03 * (attempt + 1))
    return path.read_text(encoding="utf-8")


def _atomic_write_text(path: Path, text: str) -> None:
    """Crash-safe atomic UTF-8 file write (`tmp -> os.replace`) with Windows NTFS retry and zero leaked `.tmp`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    norm_text = text.replace("\r\n", "\n").replace("\r", "\n")
    try:
        tmp.write_text(norm_text, encoding="utf-8")
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                return
            except OSError as exc:
                if (not _is_retryable_fs_error(exc)) or attempt >= 5:
                    raise
                time.sleep(0.03 * (attempt + 1))
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


_ROUTER_STOPWORDS = frozenset({
    "the", "and", "that", "this", "with", "from", "have", "your", "what", "when",
    "for", "are", "was", "not", "shared", "mutual", "together", "mood", "tone",
    "session", "quiet", "quietly", "melancholy", "melancholic", "resonance", "resonances",
})


def _tokenize(text: str) -> list[str]:
    return [
        w for w in re.findall(r"[a-zA-Z0-9áäčďéíĺľňóôŕšťúýžěščřžýáíéúů]{3,}", (text or "").lower())
        if w not in _ROUTER_STOPWORDS
    ]


class PantheonBank:
    """Manages a resident's Living Core LoRA + growing Permanent Frozen Engrams + Curiosity Buffer."""

    def __init__(self, resident: str) -> None:
        self.resident = resident
        self.root = BANKS_DIR / resident
        self.root.mkdir(parents=True, exist_ok=True)
        self.bank_file = self.root / "engram_bank.json"
        self.curiosity_file = self.root / "curiosity_buffer.json"
        self.data = self._load_bank()

    def _load_bank(self, fallback_existing: dict[str, Any] | None = None) -> dict[str, Any]:
        with _BANK_LOCK:
            if self.bank_file.is_file():
                try:
                    raw_txt = _read_text_retry(self.bank_file)
                except OSError as exc:
                    if fallback_existing is not None:
                        print(f"[PantheonBank] Transient read lock on {self.bank_file.name}, keeping in-RAM state: {exc}", file=sys.stderr, flush=True)
                        return fallback_existing
                    raise
                try:
                    loaded = json.loads(raw_txt)
                    if isinstance(loaded, dict):
                        return loaded
                    raise ValueError(f"Expected JSON object in {self.bank_file.name}, got {type(loaded).__name__}")
                except (json.JSONDecodeError, ValueError, TypeError) as exc:
                    bak = self.bank_file.with_suffix(f".corrupt.{datetime.now(CET).strftime('%Y%m%d_%H%M%S')}.bak")
                    try:
                        shutil.copy2(self.bank_file, bak)
                    except Exception:
                        pass
                    print(f"[PantheonBank] Corrupt engram_bank.json backed up to {bak.name}: {exc}", file=sys.stderr, flush=True)
            return {
                "resident": self.resident,
                "living_core_lora": "",
                "sleep_cycles": 0,
                "updated_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
                "engrams": [],
            }

    def reload_in_place(self) -> dict[str, Any]:
        """Thread-safe in-place refresh so all holders of this PantheonBank instance see fresh post-sleep data."""
        with _BANK_LOCK:
            fresh = self._load_bank(fallback_existing=self.data)
            self.data = fresh
            return self.data

    def save(self) -> None:
        with _BANK_LOCK:
            self.data["updated_cet"] = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")
            _atomic_write_text(self.bank_file, json.dumps(self.data, indent=2, ensure_ascii=False))

    def get_last_sleep_cet(self) -> str:
        """Return the true last ACCEPTED sleep timestamp (skips ROLLED_BACK rows; never overwritten by route_query())."""
        with _BANK_LOCK:
            explicit = str(self.data.get("last_sleep_cet") or "").strip()
        if explicit:
            return explicit
        ledger = self.root / "cycle_ledger.jsonl"
        if ledger.is_file():
            try:
                lines = [ln.strip() for ln in _read_text_retry(ledger).splitlines() if ln.strip()]
                for raw in reversed(lines):
                    row = json.loads(raw)
                    if row.get("rolled_back") or str(row.get("eval_verdict") or "").upper() == "ROLLED_BACK":
                        continue
                    ts = str(row.get("timestamp_cet") or "").strip()
                    if ts:
                        return ts
            except Exception:
                pass
        return ""

    def next_engram_index(self) -> int:
        """Compute monotonically increasing engram index across active bank, root dir, and cold_storage/."""
        with _BANK_LOCK:
            engrams_snap = list(self.data.get("engrams") or [])
        max_idx = 0
        for eg in engrams_snap:
            for cand in [str(eg.get("id") or "")] + [str(x) for x in (eg.get("distilled_from") or [])]:
                m = re.match(r"engram_(\d+)", cand)
                if m:
                    max_idx = max(max_idx, int(m.group(1)))
        for d in (self.root, self.root / "cold_storage"):
            if d.is_dir():
                for p in d.iterdir():
                    m = re.match(r"engram_(\d+)", p.name)
                    if m:
                        max_idx = max(max_idx, int(m.group(1)))
        return max_idx + 1

    def get_active_lora_paths(self, persist_ids: bool = True) -> list[str]:
        """Return exact ordered `--lora` list: [living_core.gguf (ID 0), active engrams/masters (IDs 1..N)].
        Synchronizes `adapter_id` in lockstep with `engram_bank.json` so llama-server and router never drift!
        """
        with _BANK_LOCK:
            paths: list[str] = []
            core = Path(str(self.data.get("living_core_gguf") or (self.root / "living_core.gguf")))
            if not core.is_file():
                core = self.root / "living_core.gguf"
            if core.is_file():
                paths.append(str(core))

            changed = False
            next_id = 1 if paths else 0
            for eg in self.data.get("engrams") or []:
                lp = Path(str(eg.get("lora_path") or ""))
                if lp.is_file():
                    if eg.get("adapter_id") != next_id:
                        eg["adapter_id"] = next_id
                        changed = True
                    paths.append(str(lp))
                    next_id += 1
                else:
                    if eg.get("adapter_id") != -1:
                        eg["adapter_id"] = -1
                        changed = True
            if changed and persist_ids:
                self.save()
            return paths

    def register_engram(
        self,
        title: str,
        keywords: list[str],
        summary: str,
        lora_path: str,
        adapter_id: int | None = None,
        engram_id: str | None = None,
        peft_path: str = "",
        resonance: str = "",
    ) -> dict[str, Any]:
        with _BANK_LOCK:
            engrams: list[dict[str, Any]] = self.data.setdefault("engrams", [])
            eid = engram_id or f"engram_{self.next_engram_index():03d}"
            clean_res = str(resonance or "").strip()[:140]
            rec: dict[str, Any] = {
                "id": eid,
                "adapter_id": adapter_id if adapter_id is not None else len(engrams) + 1,
                "title": title,
                "created_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
                "keywords": keywords,
                "summary": summary[:400],
                "lora_path": lora_path,
                "trigger_count": 0,
            }
            if peft_path:
                rec["peft_path"] = peft_path
            if clean_res:
                rec["resonance"] = clean_res
            engrams.append(rec)
            self.get_active_lora_paths(persist_ids=False)
            self.save()
            return rec

    def route_query(
        self,
        prompt_text: str,
        top_k: int = 2,
        min_score: float = 0.22,
        semantic_threshold: float | None = None,
        read_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Hybrid associative router: BM25 exact keywords + Gear 3 CPU Multilingual E5 (SK/CS/EN)."""
        with _BANK_LOCK:
            engrams: list[dict[str, Any]] = list(self.data.get("engrams") or [])
        if not engrams or not (prompt_text or "").strip():
            return []
        q_toks = set(_tokenize(prompt_text))

        # Optional Gear 3: CPU-only multilingual E5 semantic cosine scores (0 MiB VRAM)
        sem_scores: dict[str, float] = {}
        sem_thresh = 0.780 if semantic_threshold is None else float(semantic_threshold)
        margin_floor = 0.805
        min_margin = 0.015
        try:
            import embed_router
            if semantic_threshold is None:
                sem_thresh = embed_router.DEFAULT_SEMANTIC_THRESHOLD
            margin_floor = getattr(embed_router, "DEFAULT_MARGIN_FLOOR", 0.805)
            min_margin = getattr(embed_router, "DEFAULT_MIN_MARGIN", 0.015)
            sem_scores = embed_router.score_engrams_semantic(self.root, engrams, prompt_text)
        except Exception:
            sem_scores = {}

        # Compute median semantic score for relative-margin anti-false-positive guard
        sorted_sem = sorted(sem_scores.values())
        sem_median = sorted_sem[len(sorted_sem) // 2] if sorted_sem else 0.0

        n_docs = len(engrams)
        df: dict[str, int] = {}
        doc_tokens: list[list[str]] = []
        for eg in engrams:
            blob = " ".join([eg.get("title", ""), " ".join(eg.get("keywords") or []), eg.get("summary", ""), eg.get("resonance", "")])
            toks = _tokenize(blob)
            doc_tokens.append(toks)
            for t in set(toks):
                df[t] = df.get(t, 0) + 1

        avg_dl = sum(len(t) for t in doc_tokens) / max(1, n_docs)
        scored: list[tuple[float, str, float, dict[str, Any]]] = []
        for eg, toks in zip(engrams, doc_tokens):
            eid = str(eg.get("id") or "")
            bm25_norm = 0.0
            hits = 0
            if toks and q_toks:
                tf: dict[str, int] = {}
                for t in toks:
                    tf[t] = tf.get(t, 0) + 1
                dl = len(toks)
                score = 0.0
                for qt in q_toks:
                    if qt in tf:
                        hits += 1
                        idf = math.log(1.0 + (n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
                        num = tf[qt] * 2.2
                        den = tf[qt] + 1.2 * (1.0 - 0.75 + 0.75 * (dl / max(1.0, avg_dl)))
                        score += idf * (num / den)
                bm25_norm = score / max(1.0, math.sqrt(len(q_toks)))

            sem_cos = float(sem_scores.get(eid, 0.0))
            kw_pass = hits >= 1 and bm25_norm >= min_score
            # Semantic pass: high absolute match OR calibrated cross-lingual match with clear separation
            if len(sem_scores) >= 2:
                sem_pass = (sem_cos >= margin_floor) or (sem_cos >= sem_thresh and (sem_cos - sem_median) >= min_margin)
            else:
                sem_pass = sem_cos >= margin_floor

            if kw_pass or sem_pass:
                sem_norm = max(0.0, (sem_cos - 0.76) / 0.24) if sem_cos > 0.0 else 0.0
                if kw_pass and sem_pass:
                    combined = round(max(bm25_norm, sem_norm) + 0.12, 4)
                    mode = "hybrid"
                elif sem_pass:
                    combined = round(sem_norm, 4)
                    mode = "semantic"
                else:
                    combined = round(bm25_norm, 4)
                    mode = "keyword"
                scored.append((combined, mode, round(sem_cos, 4), eg))

        scored.sort(key=lambda x: x[0], reverse=True)
        chosen: list[dict[str, Any]] = []
        chosen_ids: set[str] = set()
        for sc, mode, sem_cos, eg in scored[:top_k]:
            eid = str(eg.get("id") or "")
            if eid:
                chosen_ids.add(eid)
            chosen.append({"score": sc, "route_mode": mode, "sem_cos": sem_cos, **eg})
        if chosen and not read_only:
            # Merge ONLY trigger_count increments onto fresh on-disk state under _BANK_LOCK
            # so a concurrent chat turn can NEVER clobber post-sleep engram_bank.json changes!
            with _BANK_LOCK:
                if self.bank_file.is_file():
                    self.reload_in_place()
                for eg_live in self.data.get("engrams") or []:
                    if str(eg_live.get("id") or "") in chosen_ids:
                        eg_live["trigger_count"] = int(eg_live.get("trigger_count", 0)) + 1
                self.save()
            for item in chosen:
                item["trigger_count"] = int(item.get("trigger_count", 0)) + 1
        return chosen

    def apply_llama_server_adapters(
        self,
        server_url: str,
        routed_engrams: list[dict[str, Any]],
        core_scale: float = 0.75,
        engram_scale: float = 0.55,
    ) -> bool:
        """Hot-swap active LoRA scales live on llama-server via POST /lora-adapters (zero KV wipe!).
        Verifies actual loaded adapter IDs via GET /lora-adapters first so a stale ID never aborts the batch."""
        with _BANK_LOCK:
            self.get_active_lora_paths(persist_ids=False)
            core = Path(str(self.data.get("living_core_gguf") or (self.root / "living_core.gguf")))
            if not core.is_file():
                core = self.root / "living_core.gguf"
            has_core = core.is_file()
            engrams_snap = list(self.data.get("engrams") or [])

        # Discover actually loaded adapter IDs on llama-server (if endpoint responds)
        loaded_ids: set[int] | None = None
        base_url = server_url.rstrip("/")
        try:
            with urllib.request.urlopen(f"{base_url}/lora-adapters", timeout=5) as gresp:
                raw_loaded = json.loads(gresp.read().decode("utf-8"))
                if isinstance(raw_loaded, list):
                    loaded_ids = {int(a["id"]) for a in raw_loaded if isinstance(a, dict) and "id" in a}
        except Exception:
            loaded_ids = None

        payload: list[dict[str, Any]] = []
        if has_core:
            payload.append({"id": 0, "scale": core_scale})
        routed_ids_str = {str(e.get("id") or "") for e in routed_engrams if e.get("id")}
        active_ids = {
            int(eg.get("adapter_id", -1))
            for eg in engrams_snap
            if str(eg.get("id") or "") in routed_ids_str and (int(eg.get("adapter_id", -1)) > 0 or (not has_core and int(eg.get("adapter_id", -1)) == 0))
        }
        active_ids |= {
            int(e["adapter_id"])
            for e in routed_engrams
            if e.get("adapter_id") is not None and (int(e["adapter_id"]) > 0 or (not has_core and int(e["adapter_id"]) == 0))
        }
        # Scale down if >1 engram active to avoid multi-LoRA interference ("adapter soup")
        eff_scale = engram_scale if len(active_ids) <= 1 else round(engram_scale * 0.65, 2)
        seen_payload_ids: set[int] = {p["id"] for p in payload}
        for eg in engrams_snap:
            aid = eg.get("adapter_id")
            if aid is None:
                continue
            aid_i = int(aid)
            if aid_i in seen_payload_ids:
                continue
            if aid_i > 0 or (not has_core and aid_i == 0 and Path(str(eg.get("lora_path") or "")).is_file()):
                payload.append({"id": aid_i, "scale": eff_scale if aid_i in active_ids else 0.0})
                seen_payload_ids.add(aid_i)

        if loaded_ids is not None:
            payload = [p for p in payload if int(p["id"]) in loaded_ids]
            # Zero out any server-loaded adapter ID not explicitly in our payload
            for lid in sorted(loaded_ids):
                if lid not in {int(p["id"]) for p in payload}:
                    payload.append({"id": lid, "scale": 0.0})

        if not payload:
            return True
        try:
            req = urllib.request.Request(
                f"{base_url}/lora-adapters",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp.read()
            return True
        except Exception:
            return False

    # ── Entropy-Fork Micro-Probes & Curiosity Buffer (Slot 1) ────────────────
    def detect_entropy_forks(self, completion_probs: list[dict[str, Any]], max_forks: int = 4) -> list[dict[str, Any]]:
        """Identify genuine high-entropy bifurcations (~3-5% of tokens): p1 < 0.55 & p2 > 0.22."""
        forks: list[dict[str, Any]] = []
        for idx, step in enumerate(completion_probs):
            top = step.get("probs") or step.get("top_logprobs") or []
            if len(top) < 2:
                continue
            p1 = float(top[0].get("prob") if "prob" in top[0] else math.exp(float(top[0].get("logprob", -10))))
            p2 = float(top[1].get("prob") if "prob" in top[1] else math.exp(float(top[1].get("logprob", -10))))
            t1 = str(top[0].get("tok_str") or top[0].get("token") or "").strip()
            t2 = str(top[1].get("tok_str") or top[1].get("token") or "").strip()
            if p1 < 0.55 and p2 > 0.22 and t1.lower() != t2.lower() and len(t2) >= 3:
                probs = [
                    float(c.get("prob") if "prob" in c else math.exp(float(c.get("logprob", -10))))
                    for c in top
                ]
                entropy = -sum(p * math.log2(max(p, 1e-12)) for p in probs if p > 0.0)
                forks.append({
                    "token_index": idx,
                    "main_token": t1,
                    "chosen": t1,
                    "alt_token": t2,
                    "p1": round(p1, 3),
                    "p2": round(p2, 3),
                    "entropy": round(entropy, 3),
                })
        forks.sort(key=lambda f: f["p2"], reverse=True)
        return forks[:max_forks]

    def park_curiosity_spark(self, spark_note: str, partial_text: str = "", status: str = "parked") -> None:
        with _CURIOSITY_LOCK:
            buf: list[dict[str, Any]] = []
            if self.curiosity_file.is_file():
                try:
                    raw_c = _read_text_retry(self.curiosity_file)
                except OSError as exc:
                    print(f"[PantheonBank] Transient lock on curiosity_buffer.json, skipping overwrite: {exc}", file=sys.stderr, flush=True)
                    return
                try:
                    loaded = json.loads(raw_c)
                    if isinstance(loaded, list):
                        buf = loaded
                    else:
                        raise ValueError("curiosity_buffer root is not a list")
                except (json.JSONDecodeError, ValueError, TypeError) as exc:
                    bak = self.curiosity_file.with_suffix(f".corrupt.{datetime.now(CET).strftime('%Y%m%d_%H%M%S')}.bak")
                    try:
                        shutil.copy2(self.curiosity_file, bak)
                    except Exception:
                        pass
                    print(f"[PantheonBank] Corrupt curiosity_buffer.json backed up to {bak.name}: {exc}", file=sys.stderr, flush=True)
                    buf = []
            buf.append({
                "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
                "status": status,  # "parked" | "paused_mid_thought" | "explored"
                "spark": spark_note[:240],
                "partial_text": partial_text[:1200],
            })
            if len(buf) > 360:
                try:
                    import living_threads
                    buf = living_threads.prune_curiosity_buffer_decay_aware(self.root, max_sparks=360, buf_override=buf)
                except Exception:
                    buf = buf[-360:]
            _atomic_write_text(self.curiosity_file, json.dumps(buf, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    # Quick <1ms self-test
    b = PantheonBank("_selftest")
    b.data["engrams"] = []
    b.register_engram("D Dorian Lock & Chopin", ["dorian", "chopin", "lock", "persistence", "cello"], "Built 31-shape harmonic lock after Chopin Nocturne.", "engram_001.gguf", 1)
    b.register_engram("Helix Nebula Cathedral", ["helix", "nebula", "cathedral", "spire", "raven"], "Painted gothic cathedral silhouetted against Helix Nebula.", "engram_002.gguf", 2)
    hits = b.route_query("Remember that harmonic lock and Chopin melody?")
    assert hits and hits[0]["id"] == "engram_001", hits
    miss = b.route_query("What is the weather in Tokyo tomorrow?")
    assert not miss, miss
    import shutil as _shutil
    _shutil.rmtree(b.root, ignore_errors=True)
    print("[OK Semantic Router] hit=", hits[0]["title"], "score=", hits[0]["score"], "| unrelated_miss=", len(miss))
