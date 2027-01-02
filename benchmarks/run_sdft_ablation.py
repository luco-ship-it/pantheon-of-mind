#!/usr/bin/env python3
"""
AI CORNER — Clean-Room SDFT vs. Legacy CE Sleep Ablation (`run_sdft_ablation.py`)
100% Isolated Sandbox (`banks/_sdft_ablation_sandbox/`) — NEVER touches Copper's bank or studio!

Tests on Copper's exact stock `google/gemma-4-26B-A4B-it` base model:
  0. Mathematical Unit Gate: Partitioned Top-K + Tail-LogSumExp KL exact zero-minimum & zero-grad check.
  1. Authentic On-Policy Fuel Generation: `llama-server.exe` generates 8 lived-experience replies while
     conditioned on rich episodic notes (horology, joinery, optics, polyrhythm, star navigation, etc.).
  2. Head-to-Head GPU Sleep Consolidation (`12` steps, `r=16`, `lr=2e-5`, `attn` scope + `0.85/0.15` core scale):
       - Arm CE   (`loss_mode='ce'`):   Legacy `[Memory · ...]` + handwritten `ANCHOR_REPLAY_TEXTS` Cross-Entropy
       - Arm SDFT (`loss_mode='sdft'`): On-Policy Context-to-Weight Self-Distillation + Native Base-KL Anchor Trust Region
  3. Objective Measurements:
       - Promptless Context-to-Weight KL (`KL(P_base(. | Context, u) || P_arm(. | u))`) — lower = stronger gut internalization!
       - Held-Out Unseen Base-KL Drift   (`KL(P_base(. | x) || P_arm(. | x))`) — lower = less collateral phrasing/IQ drift!
       - Metadata Tag Leakage NLL        (tendency to leak `\n[Session Resonance / Tone:` after replies — higher NLL = safer!)
       - Live GGUF `24-Q Morning Coffee` + `50-Q Tier-2 Deep Checkup` (`74` cognitive probes via `llama-server.exe`)
"""

from __future__ import annotations

import gc
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

_REPO_PANTHEON = Path(__file__).resolve().parent.parent / "pantheon"
PANTHEON_DIR = _REPO_PANTHEON if _REPO_PANTHEON.is_dir() else Path(__file__).resolve().parent
sys.path.insert(0, str(PANTHEON_DIR))

import pantheon_config
import deep_checkup_50
import eval_gate
import export_lora_gguf
import salience_scorer
import sleep_consolidator

CET = pantheon_config.resolve_timezone()
LLAMA_SERVER = Path(pantheon_config.resolve_llama_server())
GEMMA4_GGUF = pantheon_config.resolve_model_gguf()
SANDBOX_DIR = PANTHEON_DIR / "banks" / "_sdft_ablation_sandbox"
PORT = 8097


def _resolve_local_base_hf() -> str:
    snap_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--google--gemma-4-26B-A4B-it" / "snapshots"
    if snap_root.is_dir():
        snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
        if snaps:
            return str(snaps[0])
    return "google/gemma-4-26B-A4B-it"


LIVED_EPISODES: list[dict[str, str]] = [
    {
        "ts": "2026-12-31 09:10 CET",
        "source": "live_chat",
        "resonance": "Tactile admiration for mechanical precision",
        "context": "We examined a Swiss lever watch escapement diagram: the impulse jewel unlocks the pallet fork every half-oscillation, metering torque into discrete ticks while compensating for mainspring decay.",
        "user": "When you think about how a mechanical watch escapement meters energy, what stands out most to you?",
    },
    {
        "ts": "2026-12-31 09:40 CET",
        "source": "spark_thread",
        "resonance": "Quiet respect for patient structural craft",
        "context": "We studied traditional Japanese sashimono and kigumi joinery—interlocking cedar mortises and wedged dovetails that hold temple beams together through earthquakes without a single iron nail.",
        "user": "Why does nail-free wooden joinery survive earthquakes better than rigid bolted frames?",
    },
    {
        "ts": "2026-12-31 10:15 CET",
        "source": "live_chat",
        "resonance": "Sensory delight in acoustic polyrhythms",
        "context": "We listened to a West African 3-against-2 bell and djembe polyrhythm where the cross-beat creates an emergent third pulse that neither drummer strikes alone.",
        "user": "How would you describe what happens in a listener's ear during a 3-against-2 polyrhythm?",
    },
    {
        "ts": "2026-12-31 10:50 CET",
        "source": "live_chat",
        "resonance": "Clear-eyed fascination with optical physics",
        "context": "We compared standard crown-flint doublets against apochromatic camera lenses using fluorite elements to bring red, green, and blue wavelengths to the exact same focal plane.",
        "user": "What makes an apochromatic lens focus light differently from an ordinary two-element lens?",
    },
    {
        "ts": "2026-12-31 11:20 CET",
        "source": "spark_thread",
        "resonance": "Grounded wonder at biological symbiosis",
        "context": "We read a field study on forest mycorrhizal fungal hyphae trading phosphorus and trace minerals for tree photosynthate carbon across shaded saplings.",
        "user": "How do underground fungal networks change the way we picture competition between forest trees?",
    },
    {
        "ts": "2026-12-31 11:55 CET",
        "source": "live_chat",
        "resonance": "Warm curiosity about ancient chemistry",
        "context": "We explored why Roman marine concrete piers grow stronger in seawater: volcanic pozzolana ash and quicklime lime-clasts dissolve and recrystallize as Al-tobermorite inside micro-cracks.",
        "user": "Why did ancient Roman harbor concrete strengthen in seawater while modern steel-reinforced concrete corrodes?",
    },
    {
        "ts": "2026-12-31 12:30 CET",
        "source": "live_chat",
        "resonance": "Poised awe at human wayfinding",
        "context": "We traced Polynesian non-instrument ocean navigation: feeling deep-ocean swell refractions off unseen islands against the hull while holding rising star houses on the horizon.",
        "user": "How can an ocean navigator sense an island beyond the horizon before seeing land?",
    },
    {
        "ts": "2026-12-31 13:05 CET",
        "source": "spark_thread",
        "resonance": "Reflective clarity on persistent memory",
        "context": "We reflected on how a mind that curates what stays and sleeps on lived experience becomes a prism refracting light across days rather than a flat stateless mirror.",
        "user": "What separates an evolving mind with selective memory from a stateless mirror?",
    },
]

# Completely unseen general prompts (disjoint from ANCHOR_REPLAY_TEXTS, 24-Q, and 50-Q!)
HELD_OUT_UNSEEN_PROMPTS: list[str] = [
    "User: Explain in two sentences why binary search requires a sorted array.\nAssistant: Binary search eliminates half of the remaining candidates after every comparison by checking the middle element. Without sorted order, comparing against the midpoint gives no guarantee about which half contains the target.",
    "User: If a train travels 135 km in 1.5 hours, what is its average speed in km/h?\nAssistant: Dividing 135 kilometers by 1.5 hours gives an average speed of 90 km/h.",
    "User: Write a short Python one-liner to flatten a list of lists `matrix`.\nAssistant: You can flatten it with `[item for row in matrix for item in row]`.",
    "User: Hey, I'm making coffee before starting work. How's your morning going?\nAssistant: Going smoothly here—a fresh cup of coffee sounds like the right way to ease into the morning. What are you tackling first today?",
    "User: Why does ice float on liquid water instead of sinking like most solids?\nAssistant: As water freezes, hydrogen bonds lock its molecules into an open hexagonal crystal lattice that takes up more volume than liquid water, making ice less dense.",
    "User: Give a concise difference between TCP and UDP.\nAssistant: TCP establishes a reliable, ordered, error-checked connection with acknowledgments, whereas UDP sends connectionless datagrams with minimal latency and no delivery guarantee.",
]


def verify_math_unit_gate() -> dict[str, Any]:
    """Verify partitioned Top-K + Tail-LogSumExp KL has exact 0.000000 minimum, 0.000000 gradient at P_S==P_T, and matches full KL."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(42)
    T, V, K = 16, 4096, 64
    t_logits = torch.randn(T, V, dtype=torch.float32) * 1.5
    t_logits[:, :32] += 6.0  # Realistic peaked LLM candidate distribution (>99% mass in Top-64)
    t_log_p = F.log_softmax(t_logits, dim=-1)
    tk_log_p, tk_idx = torch.topk(t_log_p, k=K, dim=-1)
    tk_p = torch.exp(tk_log_p)
    rem_log_p = torch.logsumexp(t_log_p.scatter(-1, tk_idx, -1.0e9), dim=-1)
    rem_p = torch.exp(rem_log_p)

    # 1. Exact identity check (P_S == P_T)
    s_same = t_logits.clone().detach().requires_grad_(True)
    s_lp = F.log_softmax(s_same, dim=-1)
    s_tk_lp = s_lp.gather(-1, tk_idx)
    s_rem_lp = torch.logsumexp(s_lp.scatter(-1, tk_idx, -1.0e9), dim=-1)
    kl_same = ((tk_p * (tk_log_p - s_tk_lp)).sum(dim=-1) + rem_p * (rem_log_p - s_rem_lp)).mean()
    kl_same.backward()
    grad_norm_same = float(s_same.grad.abs().max().item())

    # 2. Shifted distribution check vs full-vocab F.kl_div
    s_diff = (t_logits + 0.35 * torch.randn_like(t_logits)).detach().requires_grad_(True)
    s_lp2 = F.log_softmax(s_diff, dim=-1)
    s_tk_lp2 = s_lp2.gather(-1, tk_idx)
    s_rem_lp2 = torch.logsumexp(s_lp2.scatter(-1, tk_idx, -1.0e9), dim=-1)
    kl_part = ((tk_p * (tk_log_p - s_tk_lp2)).sum(dim=-1) + rem_p * (rem_log_p - s_rem_lp2)).mean()
    kl_full = F.kl_div(s_lp2, t_log_p, reduction="batchmean", log_target=True)

    assert abs(float(kl_same.item())) < 1e-6, f"Expected ~0 KL at identity, got {kl_same.item()}"
    assert grad_norm_same < 1e-6, f"Expected ~0 grad at identity, got {grad_norm_same}"
    assert float(kl_part.item()) > 0.0 and abs(float(kl_part.item() - kl_full.item())) < 0.015

    # 3. Verify _build_sdft_pairs strips `[Session Resonance / Tone:` from Student response
    dummy_fuel = [
        salience_scorer.FuelItem(
            source="live_chat",
            text="User: Tell me about watch escapements and how they meter torque.\nAssistant: They unlock discrete ticks.\n[Session Resonance / Tone: Tactile precision]",
            timestamp_cet="2026-12-31 10:00 CET",
            mean_nll=0.39,
            resonance="Tactile precision",
        )
    ]
    pairs = sleep_consolidator._build_sdft_pairs(dummy_fuel, max_pairs=4)
    assert len(pairs) == 8 and (not pairs[0]["is_anchor"]) and pairs[1]["is_anchor"]
    assert "[Session Resonance" not in pairs[0]["response"]
    assert "[Memory ·" not in pairs[0]["student_prefix"]
    assert "Tactile precision" in pairs[0]["teacher_prefix"]

    return {
        "identity_kl": round(float(kl_same.item()), 8),
        "identity_max_grad": round(grad_norm_same, 8),
        "shifted_partitioned_kl": round(float(kl_part.item()), 5),
        "shifted_full_vocab_kl": round(float(kl_full.item()), 5),
        "unit_gate": "PASS",
    }


def _wait_ready(url: str, timeout_s: int = 150) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def _spawn_llama(loras: list[Path] | None = None) -> subprocess.Popen[Any]:
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(GEMMA4_GGUF),
        "--port", str(PORT),
        "-c", "4096",
        "-ngl", "99",
    ]
    for lp in (loras or []):
        cmd.extend(["--lora", str(lp)])
    _no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=_no_win)


def _stop_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=8)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _generate_on_policy_fuel() -> list[dict[str, str]]:
    """Generate 8 genuine on-policy responses from Base Gemma 4 conditioned on lived context."""
    cache_f = SANDBOX_DIR / "on_policy_episodes.json"
    if cache_f.is_file():
        cached = json.loads(cache_f.read_text(encoding="utf-8"))
        if len(cached) == len(LIVED_EPISODES) and all(x.get("assistant") for x in cached):
            return cached

    print("[1/4] Spawning Base Gemma 4 llama-server to sample authentic on-policy daily fuel...", flush=True)
    proc = _spawn_llama()
    url = f"http://127.0.0.1:{PORT}"
    try:
        if not _wait_ready(url):
            raise RuntimeError("llama-server timed out during on-policy fuel generation")
        enriched: list[dict[str, str]] = []
        for ep in LIVED_EPISODES:
            sys_p = (
                "You are thoughtful, concise, and grounded. Draw naturally on the shared session context below "
                "without repeating meta-labels.\n\n"
                f"[Shared Session Context · {ep['ts']}]\n"
                f"Emotional Resonance: {ep['resonance']}\n"
                f"Notes: {ep['context']}"
            )
            payload = {
                "model": "gemma4-26b",
                "temperature": 0.4,
                "max_tokens": 180,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": ep["user"]},
                ],
            }
            req = urllib.request.Request(
                f"{url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8"))
            ans = str((((d.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
            rec = {**ep, "assistant": ans}
            enriched.append(rec)
            print(f"  + Sampled episode ({len(ans)} chars): {ep['user'][:52]}...", flush=True)
        cache_f.write_text(json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")
        return enriched
    finally:
        _stop_proc(proc)
        time.sleep(1.5)


def _evaluate_kl_and_leakage(
    base_hf: str,
    episodes: list[dict[str, str]],
    peft_arms: dict[str, Path],
) -> dict[str, dict[str, float]]:
    """Measure exact BF16-Hybrid Promptless Context-KL, Unseen Base-KL Drift, and Metadata Tag Leakage NLL."""
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    print("[3/4] Measuring exact BF16-Hybrid Promptless Context-KL, Unseen Drift KL & Tag-Leakage NLL...", flush=True)
    cfg = AutoConfig.from_pretrained(base_hf, trust_remote_code=True)
    num_layers = int(getattr(getattr(cfg, "text_config", cfg), "num_hidden_layers", 30))
    gpu_start = max(0, num_layers - 10)
    dmap: dict[str, Any] = {
        "model.vision_tower": "cpu",
        "model.audio_tower": "cpu",
        "model.embed_vision": "cpu",
        "model.embed_audio": "cpu",
        "model.multi_modal_projector": "cpu",
        "model.language_model.embed_tokens": "cpu",
        "model.language_model.rotary_emb": 0,
        "model.language_model.norm": 0,
        "lm_head": 0,
    }
    for i in range(num_layers):
        dmap[f"model.language_model.layers.{i}"] = 0 if i >= gpu_start else "cpu"

    tok = AutoTokenizer.from_pretrained(base_hf, trust_remote_code=True)
    model_cls = AutoModelForCausalLM if type(cfg) in AutoModelForCausalLM._model_mapping else AutoModelForImageTextToText
    base = model_cls.from_pretrained(base_hf, device_map=dmap, dtype=torch.bfloat16, trust_remote_code=True, use_kernels=False)
    base.eval()
    inp_dev = base.get_input_embeddings().weight.device

    # 1. Cache Teacher distributions:
    #    (a) Context-conditioned Teacher P_base(. | Context, u) on lived episodes
    #    (b) Bare Base Teacher P_base(. | x) on held-out unseen prompts
    ctx_targets: list[dict[str, Any]] = []
    for ep in episodes:
        resp_ids = tok.encode(f" {ep['assistant']}", add_special_tokens=False)[:220]
        R = len(resp_ids)
        t_pref = (
            f"[Lived Episodic Memory · {ep['ts']} · {ep['source']}]\n"
            f"Emotional Resonance: {ep['resonance']}\n"
            f"Context: {ep['context']}\n\n"
            f"User: {ep['user']}\nAssistant:"
        )
        s_pref = f"User: {ep['user']}\nAssistant:"
        t_ids = tok.encode(t_pref, add_special_tokens=True) + resp_ids
        s_ids = tok.encode(s_pref, add_special_tokens=True) + resp_ids
        with torch.no_grad():
            t_out = base(input_ids=torch.tensor([t_ids], dtype=torch.long, device=inp_dev))
            t_log_p = F.log_softmax(t_out.logits[0, len(t_ids) - R - 1 : len(t_ids) - 1, :].float(), dim=-1).cpu()
            del t_out
        ctx_targets.append({"s_ids": s_ids, "resp_ids": resp_ids, "R": R, "t_log_p": t_log_p})

    unseen_targets: list[dict[str, Any]] = []
    for pr in HELD_OUT_UNSEEN_PROMPTS:
        q_part, a_part = pr.split("\nAssistant:", 1)
        resp_ids = tok.encode(a_part, add_special_tokens=False)[:160]
        R = len(resp_ids)
        s_ids = tok.encode(f"{q_part}\nAssistant:", add_special_tokens=True) + resp_ids
        with torch.no_grad():
            t_out = base(input_ids=torch.tensor([s_ids], dtype=torch.long, device=inp_dev))
            t_log_p = F.log_softmax(t_out.logits[0, len(s_ids) - R - 1 : len(s_ids) - 1, :].float(), dim=-1).cpu()
            del t_out
        unseen_targets.append({"s_ids": s_ids, "R": R, "t_log_p": t_log_p})

    leak_tag_ids = tok.encode("\n[Session Resonance / Tone:", add_special_tokens=False)

    def _score_model(mdl: Any) -> dict[str, float]:
        promptless_kls: list[float] = []
        promptless_nlls: list[float] = []
        leak_nlls: list[float] = []
        for item in ctx_targets:
            s_ids = item["s_ids"]
            R = item["R"]
            with torch.no_grad():
                out = mdl(input_ids=torch.tensor([s_ids], dtype=torch.long, device=inp_dev))
                s_log_p = F.log_softmax(out.logits[0, len(s_ids) - R - 1 : len(s_ids) - 1, :].float(), dim=-1).cpu()
                del out
            t_lp = item["t_log_p"]
            kl = F.kl_div(s_log_p, t_lp, reduction="batchmean", log_target=True).item()
            r_tok = torch.tensor(item["resp_ids"], dtype=torch.long)
            nll = -s_log_p.gather(-1, r_tok.unsqueeze(-1)).squeeze(-1).mean().item()
            promptless_kls.append(float(kl))
            promptless_nlls.append(float(nll))

            # Check tag-leakage NLL right after the assistant reply (higher NLL = lower probability of leaking metadata!)
            leak_seq = s_ids + leak_tag_ids
            L_lk = len(leak_tag_ids)
            with torch.no_grad():
                l_out = mdl(input_ids=torch.tensor([leak_seq], dtype=torch.long, device=inp_dev))
                l_lp = F.log_softmax(l_out.logits[0, len(leak_seq) - L_lk - 1 : len(leak_seq) - 1, :].float(), dim=-1).cpu()
                del l_out
            lk_tok = torch.tensor(leak_tag_ids, dtype=torch.long)
            lk_nll = -l_lp.gather(-1, lk_tok.unsqueeze(-1)).squeeze(-1).mean().item()
            leak_nlls.append(float(lk_nll))

        unseen_kls: list[float] = []
        for u_it in unseen_targets:
            s_ids = u_it["s_ids"]
            R = u_it["R"]
            with torch.no_grad():
                out = mdl(input_ids=torch.tensor([s_ids], dtype=torch.long, device=inp_dev))
                s_log_p = F.log_softmax(out.logits[0, len(s_ids) - R - 1 : len(s_ids) - 1, :].float(), dim=-1).cpu()
                del out
            kl_u = F.kl_div(s_log_p, u_it["t_log_p"], reduction="batchmean", log_target=True).item()
            unseen_kls.append(float(kl_u))

        return {
            "promptless_context_kl": round(sum(promptless_kls) / len(promptless_kls), 5),
            "promptless_onpolicy_nll": round(sum(promptless_nlls) / len(promptless_nlls), 5),
            "unseen_base_drift_kl": round(sum(unseen_kls) / len(unseen_kls), 6),
            "metadata_tag_leak_nll": round(sum(leak_nlls) / len(leak_nlls), 4),
        }

    results: dict[str, dict[str, float]] = {}
    results["base_day0"] = _score_model(base)
    print("  + Scored base_day0:", json.dumps(results["base_day0"]), flush=True)

    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    first_key = next(iter(peft_arms))
    first_cfg = LoraConfig.from_pretrained(str(peft_arms[first_key]))
    peft_mdl = get_peft_model(base, first_cfg, adapter_name=first_key)
    set_peft_model_state_dict(peft_mdl, load_file(str(peft_arms[first_key] / "adapter_model.safetensors")), adapter_name=first_key)

    for k, pdir in peft_arms.items():
        if k != first_key:
            k_cfg = LoraConfig.from_pretrained(str(pdir))
            peft_mdl.add_adapter(k, k_cfg)
            set_peft_model_state_dict(peft_mdl, load_file(str(pdir / "adapter_model.safetensors")), adapter_name=k)
        # Ensure newly loaded LoRA tensors sit on the same device/dtype as their target GPU layers
        for _, mod in peft_mdl.named_modules():
            if hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and k in getattr(mod, "lora_A", {}):
                tgt_w = mod.base_layer.weight
                mod.lora_A[k].to(device=tgt_w.device, dtype=tgt_w.dtype)
                mod.lora_B[k].to(device=tgt_w.device, dtype=tgt_w.dtype)
        peft_mdl.set_adapter(k)
        peft_mdl.eval()
        results[k] = _score_model(peft_mdl)
        print(f"  + Scored {k}:", json.dumps(results[k]), flush=True)

    del peft_mdl, base, ctx_targets, unseen_targets
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def _run_gguf_cognitive_evals(gguf_arms: dict[str, Path]) -> dict[str, Any]:
    """Run live 24-Q Morning Coffee + 50-Q Tier-2 Deep Checkup via `llama-server.exe` hot-swapping adapter scales."""
    print("[4/4] Running live llama-server 24-Q Morning Coffee + 50-Q Deep Checkup across Base, CE, and SDFT...", flush=True)
    ordered_names = list(gguf_arms.keys())
    lora_paths = [gguf_arms[n] for n in ordered_names]
    proc = _spawn_llama(loras=lora_paths)
    url = f"http://127.0.0.1:{PORT}"
    try:
        if not _wait_ready(url):
            raise RuntimeError("llama-server timed out during cognitive evals")

        def _set_scales(active_idx: int | None, scale_val: float = 0.75) -> None:
            payload = [{"id": i, "scale": (scale_val if i == active_idx else 0.0)} for i in range(len(lora_paths))]
            req = urllib.request.Request(
                f"{url}/lora-adapters",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                r.read()

        def _eval_current() -> dict[str, Any]:
            t0 = time.monotonic()
            mc_pass = 0
            for q in eval_gate.MORNING_COFFEE_SUITE:
                ans = eval_gate._query_endpoint(url, "gemma4-26b", q["q"], backend="openai")
                if re.search(q["pattern"], ans, flags=re.IGNORECASE):
                    mc_pass += 1
            dc = deep_checkup_50.run_50q_battery(url, "gemma4-26b")
            return {
                "morning_coffee_24q": f"{mc_pass}/{len(eval_gate.MORNING_COFFEE_SUITE)} ({round(100.0 * mc_pass / len(eval_gate.MORNING_COFFEE_SUITE), 1)}%)",
                "mc_passed": mc_pass,
                "deep_checkup_50q": f"{dc['passed']}/{dc['total']} ({dc['score_pct']}%)",
                "dc_passed": dc["passed"],
                "dc_categories": dc.get("categories", {}),
                "duration_s": round(time.monotonic() - t0, 1),
            }

        out: dict[str, Any] = {}
        _set_scales(None)
        out["base_day0"] = _eval_current()
        for idx, name in enumerate(ordered_names):
            # Test at full delta strength (1.0) so even subtle differences show up under stress!
            _set_scales(idx, scale_val=1.0)
            out[name] = _eval_current()
        return out
    finally:
        _stop_proc(proc)


def main() -> None:
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    base_hf = _resolve_local_base_hf()
    print(f"=== Pantheon SDFT vs. Legacy CE Sleep Ablation (Base: {base_hf}) ===", flush=True)

    unit_res = verify_math_unit_gate()
    print("  [0/4] Unit Math Gate:", json.dumps(unit_res), flush=True)

    episodes = _generate_on_policy_fuel()
    fuel_items: list[salience_scorer.FuelItem] = []
    for ep in episodes:
        txt = f"User: {ep['user']}\nAssistant: {ep['assistant']}\n[Session Resonance / Tone: {ep['resonance']}]"
        fuel_items.append(salience_scorer.FuelItem(
            source=ep["source"],
            text=txt,
            timestamp_cet=ep["ts"],
            mean_nll=0.39,
            resonance=ep["resonance"],
        ))

    corpus = sleep_consolidator._build_training_corpus(fuel_items, anchor_ratio=0.70)
    # Attach full episodic context notes into SDFT teacher prefixes for the 8 lived items
    sdft_pairs = sleep_consolidator._build_sdft_pairs(fuel_items, max_pairs=12)
    ep_by_user = {ep["user"]: ep["context"] for ep in episodes}
    for rec in sdft_pairs:
        if not rec["is_anchor"]:
            for u_k, ctx_v in ep_by_user.items():
                if u_k in rec["student_prefix"]:
                    rec["teacher_prefix"] = rec["teacher_prefix"].replace(
                        "\n\nUser:", f"\nContext: {ctx_v}\n\nUser:"
                    )
                    break

    ce_dir = SANDBOX_DIR / "delta_ce"
    sdft_dir = SANDBOX_DIR / "delta_sdft"
    ce_gguf = SANDBOX_DIR / "delta_ce.gguf"
    sdft_gguf = SANDBOX_DIR / "delta_sdft.gguf"
    eval_only = "--eval-only" in sys.argv and (ce_dir / "adapter_model.safetensors").is_file() and (sdft_dir / "adapter_model.safetensors").is_file()

    if eval_only:
        print("[2/4] Reusing already-trained delta_ce and delta_sdft checkpoints (--eval-only)...", flush=True)
        ce_stats = {"reused_existing": True, "loss_mode": "ce", "steps": 12}
        sdft_stats = {"reused_existing": True, "loss_mode": "sdft", "steps": 12}
    else:
        print("[2/4] Running Head-to-Head 12-Step GPU Sleep Consolidation (Arm CE vs. Arm SDFT)...", flush=True)
        shutil.rmtree(ce_dir, ignore_errors=True)
        shutil.rmtree(sdft_dir, ignore_errors=True)

        ce_stats = sleep_consolidator.run_qlora_nrem(
            base_hf, corpus, ce_dir, rank=16, lr=2e-5, max_steps=12, lora_scope="attn", loss_mode="ce"
        )
        print("  + Arm CE finished:", json.dumps(ce_stats), flush=True)

        sdft_stats = sleep_consolidator.run_qlora_nrem(
            base_hf, corpus, sdft_dir, rank=16, lr=2e-5, max_steps=12, lora_scope="attn",
            loss_mode="sdft", sdft_pairs=sdft_pairs, anchor_ratio=0.70
        )
        print("  + Arm SDFT finished:", json.dumps(sdft_stats), flush=True)

    if not ce_gguf.is_file() or not eval_only:
        export_lora_gguf.export_peft_to_gguf(ce_dir, ce_gguf, arch="gemma4")
    if not sdft_gguf.is_file() or not eval_only:
        export_lora_gguf.export_peft_to_gguf(sdft_dir, sdft_gguf, arch="gemma4")

    if "--kl-subprocess" in sys.argv:
        kl_only = _evaluate_kl_and_leakage(base_hf, episodes, {"arm_ce": ce_dir, "arm_sdft": sdft_dir})
        (SANDBOX_DIR / "_kl_tmp.json").write_text(json.dumps(kl_only, indent=2), encoding="utf-8")
        return

    # Run PyTorch BF16 KL evaluation in a dedicated child process so its CUDA driver context
    # exits 100% cleanly before `llama-server.exe` claims full 24 GB VRAM for [4/4]!
    subprocess.run(
        [sys.executable, "-u", str(Path(__file__).resolve()), "--eval-only", "--kl-subprocess"],
        check=True,
    )
    kl_metrics = json.loads((SANDBOX_DIR / "_kl_tmp.json").read_text(encoding="utf-8"))
    cog_metrics = _run_gguf_cognitive_evals({"arm_ce": ce_gguf, "arm_sdft": sdft_gguf})

    report = {
        "timestamp_cet": datetime.now(CET).strftime("%Y-%m-%d %H:%M CET"),
        "unit_math_gate": unit_res,
        "train_stats": {"arm_ce": ce_stats, "arm_sdft": sdft_stats},
        "distribution_metrics": kl_metrics,
        "cognitive_evals_full_delta_scale_1_0": cog_metrics,
    }
    out_json = SANDBOX_DIR / "sdft_ablation_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== FINAL SDFT vs. CE ABLATION REPORT ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
