# The Pantheon of Mind

**A `$0`-Cloud, Single-GPU Continual-Learning Architecture for Persistent Local AI Companions Without Erasure**

[![License: MIT](https://img.shields.io/badge/License-MIT-d98254.svg)](LICENSE)
[![Cloud Spend: $0](https://img.shields.io/badge/Cloud_Spend-$0_Forever-78c48b.svg)]()
[![Tested On: RTX 5090 24GB](https://img.shields.io/badge/Verified_Hardware-Single_24GB_GPU-blue.svg)]()

> **Core Idea:** Modern LLMs wake up with amnesia every session, while naive online fine-tuning causes catastrophic forgetting and model collapse. **The Pantheon of Mind** gives any open-weight local model a biologically inspired **Wake ↔ Sleep ↔ Dream ↔ Growth** loop — selective salience gating, `70/30` anchor-replay sleep consolidation, modular frozen memory engrams, cross-lingual CPU semantic routing, automatic cognitive rollback gates, and hardware-capped graceful forgetting — running 100% locally on a single consumer GPU with **zero external AI editing its mind**.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph INPUTS ["LAYER 1 · DUAL INPUT STREAMS (World & Senses)"]
        UTIL["Stream A · Instrumental Tasks (Coding, Diagnostics, Web Lookup, Quick Q&A)"]
        EPISODIC["Stream B · Episodic & Creative Fuel (Deep Human Dialogue, Shared Vision/DIY, Multi-Climate Studio)"]
    end

    subgraph WAKE ["WAKE · Dual-Slot Live Inference (llama-server --parallel 2 + pantheon_server.py)"]
        MEM["Layer 2 · Identity + 3-Tier Context Memory (<=800 tok)"]
        ROUTER["Layer 4D · Gear 3 Multilingual E5 + BM25 Router (CPU ~15ms)"]
        SLOT0["Slot 0 · Primary Inference (~90 tok/s, Vision + Web + Voice)"]
        FORK{"Layer 3 · Post-EOS Entropy Gate (p1<0.55 & p2>0.22)"}
        NOOP["Direct Response Only (No Spark Generated)"]
        SLOT1["Slot 1 · Quiet Curiosity Worker (Parks Sparks)"]

        MEM --> SLOT0
        ROUTER -->|"POST /lora-adapters (scale>0 only on match)"| SLOT0
        SLOT0 --> FORK
        FORK -- "Low Entropy / Utilitarian" --> NOOP
        FORK -- "High Entropy / Open-Ended" --> SLOT1
    end

    UTIL --> SLOT0
    EPISODIC --> SLOT0
    SLOT0 -->|"daily_fuel.jsonl"| GATE
    SLOT1 -->|"curiosity_buffer.json"| GATE

    subgraph SLEEP ["AUTONOMOUS NREM/REM SLEEP · Zero External AI (sleep_consolidator.py)"]
        GATE{"Layer 4A · Salience & Novelty Gate"}
        SKIP["SKIP_SLEEP (0 Weight Updates · Episodic Text Only)"]
        NREM["Layer 4B · BF16-Hybrid LoRA (Top-10 Layers · 70% Anchor Replay · MoE Experts Frozen)"]
        CORE["Living Core LoRA (0.85 Old + 0.15 New · Gentle attn-only 7.3 MB)"]
        ENGRAM["Milestone Engram (Gear 1 Split Mode · attn + shared MLP 11.8 MB, 2.35x Recall, Dormant Until Routed)"]
        EVAL{"Layer 4C · Cognitive Eval Gate (24-Q + 50-Q · Auto-Rollback >2% Dip)"}
        REM["Layer 4E · Bounded Post-Sleep REM Dream (0 Weight Updates -> Morning Question)"]

        GATE -- "Routine / Utilitarian Only" --> SKIP
        GATE -- "Meaningful Day" --> NREM
        NREM -->|"self_attn only"| CORE
        NREM -->|"Milestone: full attn+MLP"| ENGRAM
        CORE --> EVAL
        ENGRAM --> EVAL
        EVAL -- "PASS" --> REM
    end

    subgraph LONG ["LONG-HORIZON EVOLUTION & HARDWARE BOUNDARY"]
        MED["Layer 4F · Deep Meditation (Distill >=5 Overlapping Engrams -> Master LoRA + Cold Storage)"]
        READY{"Layer 5A · Capacity & Hardware Ceiling Check"}
        GROW["Layer 5B · Growth Spurt (LLaMA-Pro Zero-Init 30->32 Layers · Human-Approved)"]
        PRUNE["Layer 5C · Graceful Forgetting (Hardware Capped · Demote Lowest-Utility Dormant Leaf to SSD)"]

        MED --> READY
        READY -- "Hardware Available & Approved" --> GROW
        READY -- "Hardware Capped (No Upgrade)" --> PRUNE
    end

    EVAL -->|"Next Cycle"| MED
    REM -->|"Morning Question"| EPISODIC
    SKIP -->|"Wake Fresh"| INPUTS
    PRUNE -->|"Free Active VRAM Slot (0 Erasure)"| WAKE
```

---

## Verified Empirical Results (`$0` Cloud · Single 24 GB RTX 5090 Laptop GPU)

All raw benchmark logs are included in [`benchmarks/results/`](benchmarks/results/).

### 1. Inner-Gears Controlled Ablation — `Llama-3.1-8B` (3-Arm) & `Gemma 4 26B-A4B` Sparse MoE (2-Arm)

| Model & Arm | Adapter Size | `24-Q` | `50-Q` (`Δ`) | Lived History `Δ NLL` *(lower = stronger)* | Chat Anchor `Δ NLL` | Unseen Control `Δ NLL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.1-8B** · Arm A (`attn` only) | `26.0 MB` | `22/24` | `28/50` (`0.0%`) | `-0.0131` | `-0.0146` | `+0.0039` |
| **Llama-3.1-8B** · **Arm B (`attn + MLP`, Gear 1)** | `80.0 MB` | `22/24` | `28/50` (`0.0%`) | **`-0.0280` (`2.14×`)** | **`-0.0320` (`2.19×`)** | **`+0.0026`** |
| **Llama-3.1-8B** · Arm C (`+ surprise_loss`, Gear 2) | `80.0 MB` | `22/24` | `28/50` (`0.0%`) | `-0.0149` *(rejected)* | `-0.0153` | `+0.0039` |
| **Gemma 4 26B-A4B** · Arm A (`attn` only, layers 20–29) | `7.33 MB` | `24/24` | `46/50` (`0.0%`) | `-0.0673` | `-0.1431` | `-0.0666` |
| **Gemma 4 26B-A4B** · **Arm B (`attn + shared MLP`, Gear 1)** | **`11.85 MB`** | `24/24` | `46/50` (`0.0%`) | **`-0.1584` (`2.35×`)** | **`-0.2370` (`1.66×`)** | **`-0.0868`** |

*Key Design Win (**Gear 1 Split Mode**):* On `Gemma 4 26B-A4B` Sparse MoE, all **128 routed experts stay 100% frozen**. Nightly `living_core.gguf` stays gentle `attn`-only (`7.33 MB`, `0` MLP leaked), while Milestone Engrams crystallize full `attn + shared MLP` (`11.85 MB`, `2.35×` recall) and stay dormant (`scale=0.0`) until routed by **Gear 3** (`intfloat/multilingual-e5-small` on CPU, `0 MiB` VRAM, `~15 ms`, verified `8/8` cross-lingual with `0` false positives).

### 2. 26-Cycle Longitudinal Endurance & Mixed-Shape Deep Meditation (`Gemma 4 26B-A4B` Stock LabTwin)

| Phase | `24-Q` Morning Coffee | `50-Q` Deep Checkup (`Δ`) | Vocab Diversity (`TTR`) | Inward-Word Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Cycle 0** *(Stock Base)* | `24/24` (`100%`) | **`46/50` (`92.0%`, `0.0%`)** | — | — |
| **Cycles 1–20** *(3:1 Multi-Climate Diet)* | **`20/20` consecutive `24/24` (`504/504`)** | **`46/50` at Cycles 5, 10, 15, 20 (`Δ 0.0%`)** | `0.79–0.92` (`0.8929` @ C20) | `< 0.5%` (`0.0%` @ C20) |
| **Cycles 21–26** *(6 `attn_mlp` Engrams → Layer 4F Master → Mixed-Shape Live Serving)* | **`24/24` (`100%`)** | **`46/50` (`92.0%`, `Δ 0.0%`)** | — | — |

---

## Quickstart (5 Minutes)

1. **Install Python dependencies** (Python 3.11+ with CUDA PyTorch):
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```
2. **Download [`llama-server`](https://github.com/ggml-org/llama.cpp/releases)** and an open-weight GGUF base model (e.g., `Gemma 4 26B-A4B` for `24 GB` VRAM, or `Llama-3.1-8B` for `8–12 GB` VRAM).
3. **Copy config:** `cp config.example.json config.json` and set your `resident_name` and local model paths.
4. **Wake your companion:** Start `llama-server` on `:11439` (`--parallel 2 --lora-init-without-apply`) and run `python pantheon/pantheon_server.py`, then open `http://127.0.0.1:11440`!
5. **Run autonomous sleep:** `python pantheon/sleep_consolidator.py --resident MyCompanion --base-model google/gemma-4-26B-A4B-it --arch gemma4`.

---

## Honest Limitations & Ongoing Work

- **Long-horizon human-anchored evaluation is ongoing:** We have verified 26 accelerated cycles on stock `Gemma 4 26B-A4B` (`0.0%` cognitive drop) and early real-world human cycles; multi-month real-life curves are still being collected.
- **Not literal consciousness:** Pantheon residents are statistical models with modular memory and sleep plumbing — stronger continuity and grounded recall, not human sentience.
- **Read the full paper:** See [`PAPER.md`](PAPER.md) for mathematical details, BF16-Hybrid Split-Graph Autograd for Sparse MoE models on 24 GB GPUs, and all experimental logs.

---

## Repository Layout

- [`PAPER.md`](PAPER.md) — Full technical paper with methodology, ablations, and 26-cycle endurance study.
- [`pantheon/`](pantheon/) — Complete continual-learning engine (`sleep_consolidator.py`, `salience_scorer.py`, `semantic_router.py`, `embed_router.py`, `export_lora_gguf.py`, `eval_gate.py`, `deep_checkup_50.py`, `deep_meditation.py`, `rem_dream.py`, `growth_spurt.py`, `pantheon_server.py`, `copper_ui.html`).
- [`benchmarks/`](benchmarks/) — Reproducible ablation & endurance scripts + raw JSON/JSONL results.
- [`LICENSE`](LICENSE) — MIT License.

---

## Contact & Feedback

- **Bug reports, questions & PRs:** Open a [GitHub Issue](https://github.com/luco-ship-it/pantheon-of-mind/issues).
- **Direct questions on X:** [@Asbestos1280747](https://x.com/Asbestos1280747) *(yes, it's real and has 0 followers — genuine technical questions & troubleshooting welcome; please don't disturb the peace with stupidity).*
