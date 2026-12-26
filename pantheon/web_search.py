#!/usr/bin/env python3
"""
AI CORNER — Copper's $0 Forever Live Web & News Search (`web_search.py`)
Zero API keys · Zero subscriptions · Pure Python stdlib (`urllib` + `xml.etree.ElementTree`).

Sources:
  1. Google News RSS (`news.google.com/rss` & `/rss/search?q=...`) — fast, clean, reliable XML headlines.
  2. DuckDuckGo HTML/Lite (`html.duckduckgo.com/html/`) — clean general web search snippets.
  3. Wikipedia REST Summary API — crisp factual fallback for encyclopedia/concept lookups.
"""

from __future__ import annotations

import html as html_mod
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

CET = ZoneInfo("Europe/Warsaw")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

AUTO_NEWS_TRIGGERS = (
    "today's news", "todays news", "latest news", "news today", "what happened today",
    "in the news", "current events", "headlines", "breaking news", "what's new in the world",
)
AUTO_WEB_TRIGGERS = (
    "search the web", "look up online", "google ", "check online", "find online",
    "latest release", "latest version", "current price", "weather in", "who won ",
    "did anything happen", "recent paper", "announced today", "this week in",
)


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw or "")
    txt = html_mod.unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


def detect_web_intent(user_text: str, web_mode: str = "auto") -> tuple[str | None, str]:
    """Return `(kind, clean_query)` where kind is `'news'`, `'web'`, or `None`.
    web_mode: `'off'` | `'auto'` | `'on'`
    """
    t = (user_text or "").strip()
    if not t or web_mode == "off":
        return None, ""

    low = t.lower()
    if low.startswith("/news"):
        return "news", t[5:].strip()
    if low.startswith("/web "):
        return "web", t[5:].strip()
    if low.startswith("/search "):
        return "web", t[8:].strip()

    if web_mode == "on":
        # User explicitly forced Web ON for this message
        if any(k in low for k in ("news", "headline", "today")):
            return "news", t
        return "web", t

    # web_mode == "auto": only fire on clear news/current-event/lookup intent
    if any(k in low for k in AUTO_NEWS_TRIGGERS):
        return "news", t
    if any(k in low for k in AUTO_WEB_TRIGGERS):
        return "web", t
    return None, ""


def search_google_news_rss(query: str = "", max_results: int = 5) -> list[dict[str, str]]:
    """Fetch fresh headlines or topic news from Google News RSS (100% free, no API key)."""
    if query.strip():
        q = urllib.parse.quote_plus(query.strip())
        url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    else:
        url = "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"

    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=10) as resp:
        xml_bytes = resp.read()

    root = ET.fromstring(xml_bytes)
    results: list[dict[str, str]] = []
    for item in root.findall(".//item")[:max_results]:
        title = _strip_html(item.findtext("title") or "")
        link = (item.findtext("link") or "").strip()
        pub = (item.findtext("pubDate") or "").strip()
        desc = _strip_html(item.findtext("description") or "")
        if title:
            results.append({
                "title": title[:160],
                "snippet": desc[:260] if desc and desc != title else f"Published: {pub}",
                "url": link,
                "date": pub,
                "source": "news",
            })
    return results


def search_duckduckgo_html(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Fetch general web results via DuckDuckGo HTML endpoint (100% free, no API key)."""
    data = urllib.parse.urlencode({"q": query.strip()}).encode("utf-8")
    req = urllib.request.Request(
        "https://html.duckduckgo.com/html/",
        data=data,
        headers={"User-Agent": UA, "Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        page = resp.read().decode("utf-8", errors="ignore")

    results: list[dict[str, str]] = []
    # Match result links and snippets
    blocks = re.findall(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
        page,
        flags=re.DOTALL | re.IGNORECASE,
    )
    for href, raw_title, raw_snip in blocks[:max_results]:
        # Unwrap DDG redirect uddg=...
        m_u = re.search(r"uddg=([^&]+)", href)
        clean_url = urllib.parse.unquote(m_u.group(1)) if m_u else href
        title = _strip_html(raw_title)
        snip = _strip_html(raw_snip)
        if title:
            results.append({
                "title": title[:160],
                "snippet": snip[:280],
                "url": clean_url,
                "date": "",
                "source": "web",
            })
    return results


def fetch_live_context(user_text: str, web_mode: str = "auto", max_results: int = 5) -> tuple[str, list[dict[str, str]]]:
    """Run live web/news lookup if triggered; returns `(formatted_context_block, sources_list)`."""
    kind, query = detect_web_intent(user_text, web_mode=web_mode)
    if not kind:
        return "", []

    results: list[dict[str, str]] = []
    try:
        if kind == "news":
            # Strip filler phrases like "what's in today's news" for cleaner RSS query
            q_clean = re.sub(r"(?i)\b(what('?s| is)|tell me|discuss|about|in|today'?s|latest|the|news|headlines)\b", "", query).strip(" ?.,!")
            results = search_google_news_rss(q_clean, max_results=max_results)
        else:
            results = search_duckduckgo_html(query, max_results=max_results)
            if not results:
                results = search_google_news_rss(query, max_results=max_results)
    except Exception:
        # Graceful fallback to Google News RSS if DDG hiccups
        try:
            results = search_google_news_rss(query, max_results=max_results)
        except Exception:
            results = []

    if not results:
        return "", []

    ts = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")
    lines = [f"[LIVE WEB CONTEXT · {ts} · query={query or 'top headlines'}]"]
    for i, r in enumerate(results, start=1):
        dt = f" ({r['date']})" if r.get("date") else ""
        lines.append(f"{i}. {r['title']}{dt}\n   {r['snippet']}\n   URL: {r['url']}")
    lines.append("[Use these live results naturally if helpful; cite titles/sources honestly.]")
    return "\n".join(lines), results


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "/news AI"
    ctx, src = fetch_live_context(q, web_mode="auto", max_results=4)
    print(f"Found {len(src)} result(s):")
    print(ctx)
