#!/usr/bin/env python3
r"""
AI CORNER — Gold-Standard Two-Tier In-Session Context Compaction
100% Python Stdlib | $0 | 0 Extra Models | Zero GPU unless Tier 2 triggers on live chat
Maintained for G.

Designed to pair cleanly with `unified_memory.py` (Cross-Session 3-Tier Memory):
  - Tier 1 (Pure Python, 0ms, 0 VRAM): When live context crosses `tier1_ratio * num_ctx`
    (default 65%), trims bulky old `<think>` blocks, `thinking` fields, large tool/log
    outputs, and oversized older messages BEFORE the verbatim tail.
  - Tier 2 (Structured Summary + Keep Last N Turns Verbatim): If context STILL crosses
    `tier2_ratio * num_ctx` (default 82%), summarizes ONLY the older prefix via the
    already-loaded model (or deterministic extractive fallback) into a compact structured
    brief, while ALWAYS keeping system prompts + the last `keep_recent_turns` (default 4
    user/assistant exchanges = 8 messages) completely verbatim!

Reusable by:
  - `AI CORNER\_toolkit\ollama_memory_proxy.py` (:11436 local Ollama bridge)
  - `AI CORNER\_toolkit\open_webui_memory_filter.py` (Open WebUI `tier_memory` filter)
  - `AI CORNER\_white_space\white_space.py` (Margot's Room #24 seamless KV rollover)
"""

from __future__ import annotations

import copy
import hashlib
import http.client
import json
import re
import threading
from dataclasses import dataclass
from typing import Callable, Optional

COMPACT_MARKER = "[TWO-TIER COMPACTION SUMMARY]"
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
CHANNEL_THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL | re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")

SummarizerFn = Callable[[list[dict]], str]


def _strip_thoughts(text: str, replacement: str = "") -> str:
    out = THINK_BLOCK_RE.sub(replacement, text)
    out = CHANNEL_THOUGHT_RE.sub(replacement, out)
    return out


@dataclass
class CompactionResult:
    messages: list[dict]
    tier_applied: int  # 0 = untouched, 1 = micro-compacted, 2 = structured summary
    tokens_before: int
    tokens_after: int
    compacted_messages: int
    kept_verbatim_messages: int
    used_llm_summary: bool = False


def estimate_message_tokens(msg: dict) -> int:
    """Fast ~4 chars/token estimate across content, thinking, and tool calls."""
    chars = len(str(msg.get("role", ""))) + 8
    content = msg.get("content", "")
    if isinstance(content, str):
        chars += len(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                chars += len(str(part.get("text", "")))
                ptype = str(part.get("type") or "")
                if ptype == "image_url" or "image" in part:
                    chars += 1024  # rough vision token budget
                elif ptype == "input_audio" or "input_audio" in part:
                    chars += 1024  # rough audio token budget (~256 tokens)
            else:
                chars += len(str(part))
    if msg.get("thinking"):
        chars += len(str(msg["thinking"]))
    if msg.get("reasoning_content"):
        chars += len(str(msg["reasoning_content"]))
    if msg.get("reasoning"):
        chars += len(str(msg["reasoning"]))
    if msg.get("tool_calls"):
        try:
            chars += len(json.dumps(msg["tool_calls"]))
        except Exception:
            chars += len(str(msg["tool_calls"]))
    return max(1, (chars + 3) // 4)


def estimate_tokens(messages: list[dict]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def _clip_middle(text: str, max_chars: int, label: str = "trimmed") -> str:
    if len(text) <= max_chars:
        return text
    head = max(80, int(max_chars * 0.65))
    tail = max(40, max_chars - head - 36)
    dropped = max(0, len(text) - head - tail)
    return f"{text[:head].rstrip()}\n... [{label} {dropped} chars] ...\n{text[-tail:].lstrip()}"


def _micro_compact_message(msg: dict, max_old_tool_chars: int, max_old_msg_chars: int) -> dict:
    """Tier 1: Strip bulky old thinking blocks, giant code/tool dumps, old media blobs, and oversized text."""
    m = copy.deepcopy(msg)
    role = str(m.get("role", "")).lower()

    if m.get("thinking"):
        m["thinking"] = "[older thinking trimmed]"
    if "reasoning_content" in m and m["reasoning_content"]:
        m["reasoning_content"] = ""
    if "reasoning" in m and m["reasoning"]:
        m["reasoning"] = ""

    content = m.get("content", "")
    if isinstance(content, list):
        new_parts: list[dict] = []
        has_media = False
        for part in content:
            if isinstance(part, dict):
                ptype = str(part.get("type") or "")
                if ptype == "image_url" or "image" in part:
                    new_parts.append({"type": "text", "text": "[earlier image omitted]"})
                elif ptype == "input_audio" or "input_audio" in part:
                    new_parts.append({"type": "text", "text": "[earlier audio clip omitted]"})
                elif ptype == "text" or "text" in part:
                    txt = str(part.get("text", ""))
                    if role == "assistant":
                        txt = _strip_thoughts(txt, "[older thinking trimmed]").strip()
                    if len(txt) > max_old_msg_chars:
                        txt = _clip_middle(txt, max_old_msg_chars, label="older turn trimmed")
                    if txt.strip():
                        new_parts.append({**part, "type": ptype or "text", "text": txt})
                else:
                    has_media = True
                    new_parts.append(part)
            else:
                new_parts.append({"type": "text", "text": _clip_middle(str(part), max_old_msg_chars, label="older turn trimmed")})
        # Coalesce adjacent text parts so Gemma 4 Jinja (`item['text'] | trim`) never glues words with zero separator
        coalesced: list[dict] = []
        for np_item in new_parts:
            if isinstance(np_item, dict) and str(np_item.get("type") or "") == "text":
                t_val = str(np_item.get("text") or "").strip()
                if not t_val:
                    continue
                if coalesced and str(coalesced[-1].get("type") or "") == "text":
                    coalesced[-1]["text"] = f"{coalesced[-1]['text']}\n\n{t_val}"
                else:
                    coalesced.append({"type": "text", "text": t_val})
            else:
                coalesced.append(np_item)
        if not has_media and all(isinstance(x, dict) and x.get("type") == "text" for x in coalesced):
            m["content"] = "\n\n".join(str(x.get("text") or "") for x in coalesced).strip()
        else:
            m["content"] = coalesced
        return m

    if not isinstance(content, str):
        return m

    # Strip <think>...</think> and Gemma 4 <|channel>thought...<channel|> in older assistant messages
    if role == "assistant" and ("<think>" in content.lower() or "<|channel>thought" in content.lower()):
        content = _strip_thoughts(content, "[older thinking trimmed]").strip()

    # Tool outputs get aggressive middle-clipping
    if role == "tool":
        m["content"] = _clip_middle(content, max_old_tool_chars, label="tool output trimmed")
        return m

    # Trim giant fenced code/log blocks inside older turns
    def _shrink_fence(match: re.Match) -> str:
        blk = match.group(0)
        if len(blk) <= max_old_tool_chars:
            return blk
        return _clip_middle(blk, max_old_tool_chars, label="code/log trimmed")

    if "```" in content:
        content = CODE_FENCE_RE.sub(_shrink_fence, content)

    if len(content) > max_old_msg_chars:
        content = _clip_middle(content, max_old_msg_chars, label="older turn trimmed")

    m["content"] = content
    return m


def _deterministic_extractive_summary(older_msgs: list[dict], max_chars: int = 1800) -> str:
    """Zero-LLM deterministic fallback summary if no model summarizer is provided or fails."""
    lines: list[str] = [
        f"{COMPACT_MARKER} ({len(older_msgs)} older messages compacted via extractive fallback)",
        "Key points carried forward from earlier in this session:",
    ]
    used = sum(len(x) for x in lines)
    for idx, msg in enumerate(older_msgs, 1):
        role = str(msg.get("role", "unknown")).upper()
        raw = msg.get("content", "")
        if isinstance(raw, list):
            parts_txt: list[str] = []
            for p in raw:
                if isinstance(p, dict):
                    if p.get("type") == "image_url" or "image" in p:
                        parts_txt.append("[image]")
                    elif p.get("type") == "input_audio" or "input_audio" in p:
                        parts_txt.append("[audio]")
                    elif p.get("text"):
                        parts_txt.append(str(p.get("text")))
            raw = " ".join(parts_txt)
        text = _strip_thoughts(str(raw)).strip()
        text = re.sub(r"\s+", " ", text)
        if not text:
            continue
        # Preserve prior compaction summaries cleanly without nesting headers
        if COMPACT_MARKER in text:
            snippet = text[:550]
        else:
            snippet = text[:200] + ("..." if len(text) > 200 else "")
        entry = f"- [{idx} {role}] {snippet}"
        if used + len(entry) + 1 > max_chars:
            break
        lines.append(entry)
        used += len(entry) + 1
    return "\n".join(lines)


def make_ollama_summarizer(
    host: str,
    port: int,
    model_tag: str,
    num_ctx: int = 8192,
    timeout: int = 90,
) -> SummarizerFn:
    """Create a Tier 2 structured summarizer calling the already-loaded Ollama model (no model swap)."""

    def _summarize(older_msgs: list[dict]) -> str:
        transcript_parts: list[str] = []
        budget_chars = max(2400, min(16000, int(num_ctx * 2.0)))
        used = 0
        for msg in older_msgs:
            role = str(msg.get("role", "user")).upper()
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
            clean = _strip_thoughts(str(content)).strip()
            if not clean:
                continue
            chunk = f"{role}: {_clip_middle(clean, 1000, label='trimmed')}"
            if used + len(chunk) > budget_chars:
                break
            transcript_parts.append(chunk)
            used += len(chunk) + 2

        prompt = (
            "You are compacting earlier turns of an active conversation so it can continue "
            "seamlessly without amnesia. Produce a tight, factual structured brief (<= 350 words) with:\n"
            "1. Goal / Task\n"
            "2. Key Facts, Decisions & Exact Identifiers (file paths, numbers, formulas, names)\n"
            "3. What Worked / Failed\n"
            "4. Open Threads to Continue\n\n"
            "Do NOT invent anything not present below.\n\n"
            + "\n\n".join(transcript_parts)
        )

        payload = json.dumps(
            {
                "model": model_tag,
                "stream": False,
                "messages": [
                    {"role": "system", "content": "You write ultra-concise, accurate session compaction summaries."},
                    {"role": "user", "content": prompt},
                ],
                "options": {
                    "num_ctx": num_ctx,
                    "num_predict": 640,
                    "temperature": 0.2,
                },
            }
        ).encode("utf-8")

        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            conn.request(
                "POST",
                "/api/chat",
                body=payload,
                headers={"Content-Type": "application/json", "Content-Length": str(len(payload))},
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"Ollama HTTP {resp.status}: {raw[:160]}")
            data = json.loads(raw)
            summary = str((data.get("message") or {}).get("content") or "").strip()
            summary = _strip_thoughts(summary).strip()
            if not summary:
                raise RuntimeError("Empty Tier-2 summary returned")
            return f"{COMPACT_MARKER} ({len(older_msgs)} older messages compacted)\n{summary}"
        finally:
            conn.close()

    return _summarize


class TwoTierCompactor:
    """Stateful helper with thread-safe full-content prefix-hash caching."""

    def __init__(self, max_cache_entries: int = 32) -> None:
        self._cache: dict[str, str] = {}
        self._max_cache_entries = max_cache_entries
        self._lock = threading.Lock()

    def _prefix_key(self, session_key: str, older_msgs: list[dict]) -> str:
        h = hashlib.sha256()
        h.update(session_key.encode("utf-8", errors="ignore"))
        h.update(b"\x00")
        for m in older_msgs:
            h.update(str(m.get("role", "")).encode("utf-8", errors="ignore"))
            h.update(b"\x01")
            c = m.get("content", "")
            if isinstance(c, str):
                h.update(c.encode("utf-8", errors="ignore"))
            else:
                try:
                    h.update(json.dumps(c, sort_keys=True, ensure_ascii=False).encode("utf-8", errors="ignore"))
                except Exception:
                    h.update(str(c).encode("utf-8", errors="ignore"))
            if m.get("tool_calls"):
                try:
                    h.update(json.dumps(m["tool_calls"], sort_keys=True, ensure_ascii=False).encode("utf-8", errors="ignore"))
                except Exception:
                    h.update(str(m["tool_calls"]).encode("utf-8", errors="ignore"))
            h.update(b"\x02")
        return h.hexdigest()[:32]

    def compact(
        self,
        messages: list[dict],
        num_ctx: int = 8192,
        keep_recent_turns: int = 4,
        tier1_ratio: float = 0.65,
        tier2_ratio: float = 0.82,
        max_old_tool_chars: int = 400,
        max_old_msg_chars: int = 900,
        summarizer: Optional[SummarizerFn] = None,
        session_key: str = "default",
    ) -> CompactionResult:
        """
        Apply Gold-Standard Two-Tier Compaction to `messages`:
          - System messages at the front are ALWAYS preserved untouched.
          - The last `keep_recent_turns` user/assistant exchanges (~2*N messages) are ALWAYS kept verbatim.
          - Tier 1 (pure Python) trims bulky old tool outputs / `<think>` / long messages first.
          - Tier 2 (LLM summary or extractive fallback) summarizes the older prefix ONLY if still > tier2_ratio.
        """
        tokens_before = estimate_tokens(messages)
        tier1_limit = int(num_ctx * tier1_ratio)
        tier2_limit = int(num_ctx * tier2_ratio)

        if tokens_before <= tier1_limit:
            return CompactionResult(
                messages=messages,
                tier_applied=0,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                compacted_messages=0,
                kept_verbatim_messages=len(messages),
            )

        # Split leading system messages from conversation body
        sys_msgs: list[dict] = []
        body: list[dict] = []
        in_leading_sys = True
        for m in messages:
            if in_leading_sys and str(m.get("role", "")).lower() == "system":
                sys_msgs.append(m)
            else:
                in_leading_sys = False
                body.append(m)

        # Keep the last `keep_recent_turns` exchanges (~2 * keep_recent_turns messages) verbatim
        keep_tail_count = max(2, keep_recent_turns * 2)
        if len(body) <= keep_tail_count:
            return CompactionResult(
                messages=messages,
                tier_applied=0,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                compacted_messages=0,
                kept_verbatim_messages=len(body),
            )

        split_idx = len(body) - keep_tail_count
        # Ensure verbatim tail starts cleanly on a `user` turn (prevents strict Jinja template role collisions!)
        if split_idx > 0 and str(body[split_idx].get("role", "")).lower() != "user":
            back_idx = split_idx
            while back_idx > 1 and str(body[back_idx].get("role", "")).lower() != "user":
                back_idx -= 1
            if str(body[back_idx].get("role", "")).lower() == "user" and back_idx > 0:
                split_idx = back_idx
            else:
                fwd_idx = split_idx
                while fwd_idx < len(body) - 1 and str(body[fwd_idx].get("role", "")).lower() != "user":
                    fwd_idx += 1
                if str(body[fwd_idx].get("role", "")).lower() == "user":
                    split_idx = fwd_idx

        older = body[:split_idx]
        tail_verbatim = body[split_idx:]

        # --- TIER 1: Pure-Python Micro-Compaction (0ms, 0 LLM calls) ---
        older_t1 = [
            _micro_compact_message(m, max_old_tool_chars=max_old_tool_chars, max_old_msg_chars=max_old_msg_chars)
            for m in older
        ]
        candidate_t1 = sys_msgs + older_t1 + tail_verbatim
        tokens_t1 = estimate_tokens(candidate_t1)

        if tokens_t1 <= tier2_limit:
            return CompactionResult(
                messages=candidate_t1,
                tier_applied=1,
                tokens_before=tokens_before,
                tokens_after=tokens_t1,
                compacted_messages=len(older),
                kept_verbatim_messages=len(tail_verbatim),
                used_llm_summary=False,
            )

        # --- TIER 2: Structured Summary of Older Prefix + Keep Tail Verbatim ---
        cache_key = self._prefix_key(session_key, older_t1)
        used_llm = False
        with self._lock:
            cached = self._cache.get(cache_key)
        if cached is not None:
            summary_text = cached
        else:
            summary_text = ""
            if summarizer is not None:
                try:
                    summary_text = summarizer(older_t1)
                    used_llm = bool(summary_text)
                except Exception:
                    summary_text = ""
            if not summary_text:
                summary_text = _deterministic_extractive_summary(older_t1)
            with self._lock:
                if len(self._cache) >= self._max_cache_entries:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[cache_key] = summary_text

        # Use `system` role for the compacted prefix brief so strict alternating-role templates
        # (Gemma 4 / Mistral / Llama) never fail on `system -> assistant` or `assistant -> assistant`!
        summary_msg = {"role": "system", "content": summary_text}
        candidate_t2 = sys_msgs + [summary_msg] + tail_verbatim
        tokens_t2 = estimate_tokens(candidate_t2)

        return CompactionResult(
            messages=candidate_t2,
            tier_applied=2,
            tokens_before=tokens_before,
            tokens_after=tokens_t2,
            compacted_messages=len(older),
            kept_verbatim_messages=len(tail_verbatim),
            used_llm_summary=used_llm,
        )


def run_self_test() -> None:
    """100% offline unit self-test (0 GPU, 0 Ollama calls)."""
    compactor = TwoTierCompactor()

    # Build a synthetic 12-turn conversation with huge old thinking + tool dumps
    msgs: list[dict] = [{"role": "system", "content": "You are a sharp local assistant. [AI CORNER PERSISTENT MEMORY] core [/AI CORNER PERSISTENT MEMORY]"}]
    for i in range(1, 13):
        msgs.append({"role": "user", "content": f"Turn {i}: analyze log batch {i} " + ("x" * 200)})
        if i <= 6:
            msgs.append({"role": "tool", "content": f"RAW LOG {i}: " + ("error_line_12345\n" * 180)})
        msgs.append(
            {
                "role": "assistant",
                "content": f"<think>{'deep chain of thought ' * 90}</think>Final answer for turn {i}.",
            }
        )

    # Test 1: Tier 1 micro-compaction alone should bring a medium num_ctx under tier2_limit
    res_t1 = compactor.compact(msgs, num_ctx=8192, keep_recent_turns=4)
    assert res_t1.tier_applied == 1, f"Expected Tier 1, got Tier {res_t1.tier_applied}"
    assert res_t1.tokens_after < res_t1.tokens_before, "Tier 1 did not reduce tokens"
    assert res_t1.messages[0]["role"] == "system"
    # Verify last 4 turns (8 messages) are 100% verbatim untouched!
    assert res_t1.messages[-8:] == msgs[-8:], "Verbatim tail was modified!"

    # Test 2: Tight num_ctx forces Tier 2 with a mocked LLM summarizer while STILL keeping last 4 turns verbatim
    mock_called = {"n": 0}

    def _mock_llm(older: list[dict]) -> str:
        mock_called["n"] += 1
        return f"{COMPACT_MARKER} ({len(older)} older messages compacted)\n1. Goal: Analyze batches 1-8\n2. Decisions: Keep exact paths."

    res_t2 = compactor.compact(msgs, num_ctx=2048, keep_recent_turns=4, summarizer=_mock_llm, session_key="test-s1")
    assert res_t2.tier_applied == 2, f"Expected Tier 2, got Tier {res_t2.tier_applied}"
    assert res_t2.used_llm_summary is True and mock_called["n"] == 1
    assert COMPACT_MARKER in res_t2.messages[1]["content"]
    assert res_t2.messages[-8:] == msgs[-8:], "Tier 2 modified verbatim tail!"

    # Test 3: Prefix cache hit prevents redundant LLM summarizer call
    res_t2_cached = compactor.compact(msgs, num_ctx=2048, keep_recent_turns=4, summarizer=_mock_llm, session_key="test-s1")
    assert res_t2_cached.tier_applied == 2 and mock_called["n"] == 1, "Cache miss on identical prefix!"

    print(
        f"TWO_TIER_COMPACTION_SELF_TEST_OK "
        f"(before={res_t1.tokens_before} tok -> T1={res_t1.tokens_after} tok, "
        f"T2={res_t2.tokens_after} tok, kept_verbatim={res_t2.kept_verbatim_messages} msgs)"
    )


if __name__ == "__main__":
    run_self_test()
