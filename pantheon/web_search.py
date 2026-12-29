#!/usr/bin/env python3
"""
AI CORNER — Copper's $0 Forever Agent-Grade Live Web Research (`web_search.py`)
Zero API keys · Zero subscriptions · Pure Python stdlib (`urllib` + `xml.etree.ElementTree` + `concurrent.futures`).

Upgraded Pipeline:
  1. Direct URL Reader: If the user pastes an `http(s)://...` link, Copper reads the page directly.
  2. Slot-1 Local Query Rewriter (~400ms): Uses the already-loaded `llama-server` on Slot 1
     to resolve conversation pronouns ("this attack", "try search now", "him") into a crisp 3-7 word query.
  3. Parallel Multi-Engine Search (~500ms):
       - Bing News RSS (direct publisher URLs + rich descriptions)
       - Google News RSS (Reuters, NPR, PBS, Guardian, AFP breadth)
       - Bing Web RSS (general web results with clean English/local handling)
       - Wikipedia OpenSearch + Lead Extract API (encyclopedic factual grounding)
  4. Parallel Live Article Reader (~300-800ms): Fetches and extracts clean readable paragraphs
     from the top 2-3 direct article URLs so Copper reads real facts, not just 1-line headlines.
"""

from __future__ import annotations

import concurrent.futures
import html as html_mod
import http.client
import ipaddress
import json
import re
import socket
import ssl
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

_MAX_RSS_BYTES = 512_000


def _resolve_safe_public_ips_host(host: str, port: int) -> list[str]:
    """Validate host & port (80/443 only) and return strictly global public IPs (blocks loopback/private/CGNAT)."""
    h = (host or "").strip().lower().strip("[]")
    if not h or h in ("localhost", "localhost.localdomain") or h.endswith(".local"):
        return []
    if int(port) not in (80, 443):
        return []
    try:
        infos = socket.getaddrinfo(h, int(port), type=socket.SOCK_STREAM)
    except Exception:
        return []
    if not infos:
        return []
    safe_ips: list[str] = []
    for info in infos:
        ip_str = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
            chk = ip_obj.ipv4_mapped if (isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None) else ip_obj
            if (
                not chk.is_global
                or chk.is_private
                or chk.is_loopback
                or chk.is_link_local
                or chk.is_multicast
                or chk.is_reserved
                or chk.is_unspecified
            ):
                return []
            if ip_str not in safe_ips:
                safe_ips.append(ip_str)
        except ValueError:
            return []
    return safe_ips


def _is_safe_public_url(url: str) -> bool:
    """Block non-global addresses and non-(80,443) ports before connecting."""
    try:
        parsed = urllib.parse.urlparse((url or "").strip())
        if parsed.scheme not in ("http", "https"):
            return False
        host = (parsed.hostname or "").strip().lower()
        port = int(parsed.port or (443 if parsed.scheme == "https" else 80))
        return bool(_resolve_safe_public_ips_host(host, port))
    except Exception:
        return False


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """Anti-DNS-rebinding HTTPConnection: resolves, validates is_global, and connects directly to pinned IP."""

    def connect(self) -> None:
        ips = _resolve_safe_public_ips_host(self.host, int(self.port or 80))
        if not ips:
            raise urllib.error.URLError(f"Blocked non-public or disallowed target: {self.host}:{self.port}")
        self.sock = socket.create_connection((ips[0], int(self.port or 80)), self.timeout, self.source_address)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Anti-DNS-rebinding HTTPSConnection: connects directly to validated IP while preserving TLS SNI."""

    def connect(self) -> None:
        ips = _resolve_safe_public_ips_host(self.host, int(self.port or 443))
        if not ips:
            raise urllib.error.URLError(f"Blocked non-public or disallowed target: {self.host}:{self.port}")
        raw_sock = socket.create_connection((ips[0], int(self.port or 443)), self.timeout, self.source_address)
        ctx = self._context if getattr(self, "_context", None) is not None else ssl.create_default_context()
        try:
            self.sock = ctx.wrap_socket(raw_sock, server_hostname=self.host)
        except Exception:
            try:
                raw_sock.close()
            except Exception:
                pass
            raise


class _SafePinnedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_PinnedHTTPConnection, req)


class _SafePinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_PinnedHTTPSConnection, req, context=self._context)


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Pre-redirect SSRF guard: rejects redirects to private/loopback IPs or bad ports BEFORE connecting."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _is_safe_public_url(newurl):
            raise urllib.error.URLError(f"Blocked unsafe redirect target: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_SAFE_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _SafeRedirectHandler(),
    _SafePinnedHTTPHandler(),
    _SafePinnedHTTPSHandler(),
)


def _parse_rss_safe(xml_bytes: bytes) -> ET.Element:
    """Parse RSS XML while rejecting DTD entity expansion payloads across the entire buffer."""
    up = xml_bytes.upper()
    if b"<!ENTITY" in up or b"<!DOCTYPE" in up:
        raise ValueError("Rejected XML with DOCTYPE/ENTITY")
    return ET.fromstring(xml_bytes)

try:
    import pantheon_config as _pcfg_tz
    CET = _pcfg_tz.resolve_timezone()
except Exception:
    CET = ZoneInfo("Europe/Warsaw")
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

AUTO_NEWS_TRIGGERS = (
    "today's news", "todays news", "latest news", "news today", "what happened today",
    "in the news", "current events", "headlines", "breaking news", "what's new in the world",
    "most recent news", "recent news", "any news on", "latest updates on", "what's happening in",
    "what happened in", "what happened to", "any updates on", "update on ",
)
AUTO_WEB_TRIGGERS = (
    "search the web", "look up online", "google ", "check online", "find online",
    "latest release", "latest version", "current price", "weather in", "who won ",
    "did anything happen", "recent paper", "announced today", "this week in",
    "search online", "web search", "look it up", "check the news", "find out if",
)

WIKI_UA = "PantheonOfMind/1.1 (local-personal-research; python-urllib)"

_META_SEARCH_STOPWORDS = frozenset({
    "try", "search", "searching", "now", "your", "you", "should", "work", "working",
    "again", "please", "check", "look", "up", "online", "web", "google", "can",
    "could", "would", "it", "that", "this", "for", "me", "the", "a", "an", "is",
    "are", "was", "were", "be", "do", "does", "did", "find", "see", "tell", "what",
    "who", "where", "when", "how", "about", "available", "have", "has", "need",
    "want", "just", "one", "more", "time", "ok", "okay", "yes", "no", "hey",
    "copper", "my", "reaction", "also", "very", "really", "excited", "with",
    "from", "into", "to", "of", "in", "on", "at", "and", "or", "but", "if",
    "am", "im", "i'm", "his", "her", "their", "our", "its", "they", "them", "we", "us",
    "most", "recent", "latest", "news", "update", "updates", "headline", "headlines",
    "report", "reports", "story", "stories", "happened", "happening", "today", "new",
    "whats", "what's", "any", "some", "give", "show", "info", "information", "details",
})

_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)
_JUNK_LINE_MARKERS = (
    "cookie", "subscribe", "sign up for", "privacy policy", "all rights reserved",
    "enable javascript", "accept all", "terms of service", "log in to", "advertisement",
    "skip to main content", "newsletter", "follow us on",
)


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw or "")
    txt = html_mod.unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


def _extract_content_terms(text: str, max_terms: int = 10) -> list[str]:
    """Extract non-filler search keywords while preserving original order and deduplicating."""
    cleaned = re.sub(r"\[attached image\]", " ", text or "", flags=re.IGNORECASE)
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", cleaned)
    out: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.lower().strip("'-")
        if len(low) < 2 or low in _META_SEARCH_STOPWORDS:
            continue
        if low not in seen:
            seen.add(low)
            out.append(tok)
            if len(out) >= max_terms:
                break
    return out


def _enrich_followup_query(query: str, recent_user_messages: list[str] | None) -> str:
    """Fallback heuristic if Slot-1 LLM query rewriter is unavailable."""
    own_terms = _extract_content_terms(query, max_terms=10)
    if len(own_terms) >= 2 or not recent_user_messages:
        return query

    borrowed: list[str] = []
    seen = {t.lower() for t in own_terms}
    for prev in reversed(recent_user_messages[-3:]):
        prev_terms = _extract_content_terms(prev, max_terms=8)
        if len(prev_terms) < 2:
            continue
        for t in prev_terms:
            if t.lower() not in seen:
                seen.add(t.lower())
                borrowed.append(t)
        if len(borrowed) >= 6:
            break

    if not borrowed:
        return query
    return " ".join((own_terms + borrowed)[:8])


def detect_web_intent(user_text: str, web_mode: str = "auto") -> tuple[str | None, str]:
    """Return `(kind, clean_query)` where kind is `'url'`, `'news'`, `'web'`, or `None`.
    web_mode: `'off'` | `'auto'` | `'on'`
    """
    t = (user_text or "").strip()
    if not t or web_mode == "off":
        return None, ""

    low = t.lower()
    if low == "/news" or low.startswith("/news "):
        return "news", t[5:].strip()
    if low.startswith("/web "):
        return "web", t[5:].strip()
    if low.startswith("/search "):
        return "web", t[8:].strip()

    # If the user pasted a direct URL, read that page!
    urls = _URL_RE.findall(t)
    if urls:
        return "url", urls[0].rstrip(".,;:!?")

    if web_mode == "on":
        if any(k in low for k in ("news", "headline", "today", "attack", "strike", "war", "breaking", "happened")):
            return "news", t
        return "web", t

    # web_mode == "auto": fire on clear news/current-event/lookup intent
    if any(k in low for k in AUTO_NEWS_TRIGGERS):
        return "news", t
    if any(k in low for k in AUTO_WEB_TRIGGERS):
        return "web", t
    return None, ""


def rewrite_query_with_llm(
    user_text: str,
    recent_messages: list[dict[str, Any]] | None,
    llama_url: str | None,
) -> str:
    """Use the already-loaded local llama-server (Slot 1, ~350-450ms, $0) to turn a
    conversational request + recent chat context into a crisp 3-7 word search engine query.
    """
    if not llama_url:
        return ""
    ctx_lines: list[str] = []
    for m in (recent_messages or [])[-5:]:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        raw_c = m.get("content")
        if isinstance(raw_c, list):
            parts = [str(p.get("text") or "") for p in raw_c if isinstance(p, dict) and p.get("type") == "text"]
            txt = " ".join(parts).strip()
        else:
            txt = str(raw_c or "").strip()
        if not txt:
            continue
        label = "User" if role == "user" else "Assistant"
        ctx_lines.append(f"{label}: {txt[:240]}")

    today_str = datetime.now(CET).strftime("%Y-%m-%d")
    prompt = (
        f"Today is {today_str}.\n"
        + ("Recent conversation:\n" + "\n".join(ctx_lines) + "\n\n" if ctx_lines else "")
        + f"Latest user message: {user_text[:300]}"
    )
    body = {
        "model": "copper",
        "id_slot": 1,
        "temperature": 0.0,
        "max_tokens": 24,
        "reasoning_budget": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "system",
                "content": (
                    "Convert the user's latest message into ONE concise 3 to 7 word search engine query "
                    "using the recent conversation context to resolve pronouns like 'this', 'it', 'that', 'he', 'they'. "
                    "Output ONLY the plain search query—no quotes, no bullets, no explanation."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    try:
        req = urllib.request.Request(
            f"{llama_url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        out = out.splitlines()[0].strip().strip('"\'`').rstrip("?.!")
        if 2 <= len(out) <= 90:
            return out
    except Exception:
        pass
    return ""


def fetch_article_text(url: str, max_chars: int = 1000, timeout: int = 5) -> str:
    """Fetch a public webpage and extract clean readable paragraph text (pure Python stdlib, anti-SSRF)."""
    if not _is_safe_public_url(url):
        return ""
    low_u = url.lower()
    if any(skip in low_u for skip in ("news.google.com/rss/articles/", "youtube.com/", "youtu.be/", "x.com/", "twitter.com/", "instagram.com/", "tiktok.com/", ".pdf")):
        return ""
    try:
        ua_use = WIKI_UA if ("wikipedia.org" in low_u or "wikimedia.org" in low_u) else UA
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": ua_use,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        with _SAFE_OPENER.open(req, timeout=timeout) as resp:
            final_u = resp.geturl()
            if final_u and final_u != url and not _is_safe_public_url(final_u):
                return ""
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if ctype and "text" not in ctype and "html" not in ctype and "xml" not in ctype:
                return ""
            raw = resp.read(320_000).decode("utf-8", errors="ignore")
    except Exception:
        return ""

    cleaned = re.sub(r"(?is)<(script|style|noscript|svg|nav|header|footer|aside|form)[^>]*>.*?</\1>", " ", raw)
    paras: list[str] = []
    seen_p: set[str] = set()
    for p in re.findall(r"(?is)<p[^>]*>(.*?)</p>", cleaned):
        txt = _strip_html(p)
        if len(txt) < 55:
            continue
        low_p = txt.lower()
        if any(bad in low_p for bad in _JUNK_LINE_MARKERS):
            continue
        if low_p in seen_p:
            continue
        seen_p.add(low_p)
        paras.append(txt)
        if sum(len(x) for x in paras) >= max_chars + 200:
            break
    if not paras:
        # Fallback: meta description
        m = re.search(r'(?is)<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']+)["\']', raw)
        if m:
            return _strip_html(m.group(1))[:max_chars]
        return ""
    return " ".join(paras)[:max_chars].strip()


def search_bing_news_rss(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Fetch fresh news with DIRECT publisher URLs + rich snippets via Bing News RSS ($0)."""
    q = urllib.parse.quote_plus(query.strip())
    url = f"https://www.bing.com/news/search?q={q}&format=rss&setlang=en&cc=US"
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    with _SAFE_OPENER.open(req, timeout=7) as resp:
        xml_bytes = resp.read(_MAX_RSS_BYTES)

    root = _parse_rss_safe(xml_bytes)
    results: list[dict[str, str]] = []
    for item in root.findall(".//item")[:max_results]:
        title = _strip_html(item.findtext("title") or "")
        raw_link = (item.findtext("link") or "").strip()
        m_u = re.search(r"url=([^&]+)", raw_link)
        clean_url = urllib.parse.unquote(m_u.group(1)) if m_u else raw_link
        pub = (item.findtext("pubDate") or "").strip()
        desc = _strip_html(item.findtext("description") or "")
        if title:
            results.append({
                "title": title[:170],
                "snippet": desc[:320] if desc and desc != title else f"Published: {pub}",
                "url": clean_url,
                "date": pub,
                "source": "bing_news",
            })
    return results


def search_google_news_rss(query: str = "", max_results: int = 5) -> list[dict[str, str]]:
    """Fetch fresh headlines or topic news from Google News RSS ($0, no API key)."""
    if query.strip():
        q = urllib.parse.quote_plus(query.strip())
        url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    else:
        url = "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"

    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with _SAFE_OPENER.open(req, timeout=7) as resp:
        xml_bytes = resp.read(_MAX_RSS_BYTES)

    root = _parse_rss_safe(xml_bytes)
    results: list[dict[str, str]] = []
    for item in root.findall(".//item")[:max_results]:
        title = _strip_html(item.findtext("title") or "")
        link = (item.findtext("link") or "").strip()
        pub = (item.findtext("pubDate") or "").strip()
        desc = _strip_html(item.findtext("description") or "")
        if title:
            results.append({
                "title": title[:170],
                "snippet": desc[:280] if desc and desc != title else f"Published: {pub}",
                "url": link,
                "date": pub,
                "source": "google_news",
            })
    return results


def search_bing_web_rss(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Fetch general web search results via Bing Web RSS ($0, no API key)."""
    q = urllib.parse.quote_plus(query.strip())
    url = f"https://www.bing.com/search?q={q}&format=rss&setlang=en&cc=US"
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    with _SAFE_OPENER.open(req, timeout=7) as resp:
        xml_bytes = resp.read(_MAX_RSS_BYTES)

    root = _parse_rss_safe(xml_bytes)
    results: list[dict[str, str]] = []
    for item in root.findall(".//item")[:max_results]:
        title = _strip_html(item.findtext("title") or "")
        link = (item.findtext("link") or "").strip()
        desc = _strip_html(item.findtext("description") or "")
        if title and link:
            results.append({
                "title": title[:170],
                "snippet": desc[:320],
                "url": link,
                "date": "",
                "source": "bing_web",
            })
    return results


def search_duckduckgo_html(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Optional DuckDuckGo HTML endpoint ($0)."""
    data = urllib.parse.urlencode({"q": query.strip()}).encode("utf-8")
    req = urllib.request.Request(
        "https://html.duckduckgo.com/html/",
        data=data,
        headers={"User-Agent": UA, "Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with _SAFE_OPENER.open(req, timeout=7) as resp:
        page = resp.read(_MAX_RSS_BYTES).decode("utf-8", errors="ignore")

    results: list[dict[str, str]] = []
    blocks = re.findall(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
        page,
        flags=re.DOTALL | re.IGNORECASE,
    )
    for href, raw_title, raw_snip in blocks[:max_results]:
        m_u = re.search(r"uddg=([^&]+)", href)
        clean_url = urllib.parse.unquote(m_u.group(1)) if m_u else href
        title = _strip_html(raw_title)
        snip = _strip_html(raw_snip)
        if title:
            results.append({
                "title": title[:170],
                "snippet": snip[:280],
                "url": clean_url,
                "date": "",
                "source": "ddg",
            })
    return results


# Backwards-compatible alias for older callers
search_duckduckgo = search_duckduckgo_html


def search_wikipedia_summary(query: str) -> list[dict[str, str]]:
    """Fast $0 Wikipedia search + rich lead summary API."""
    q = urllib.parse.quote_plus(query.strip())
    url = f"https://en.wikipedia.org/w/api.php?action=opensearch&search={q}&limit=2&namespace=0&format=json"
    req = urllib.request.Request(url, headers={"User-Agent": WIKI_UA})
    with _SAFE_OPENER.open(req, timeout=6) as resp:
        arr = json.loads(resp.read().decode("utf-8"))
    titles = arr[1] if len(arr) > 1 else []
    descs = arr[2] if len(arr) > 2 else []
    urls = arr[3] if len(arr) > 3 else []
    out: list[dict[str, str]] = []
    for i, title in enumerate(titles[:2]):
        lead = descs[i] if i < len(descs) and descs[i] else ""
        # Pull full intro paragraph from Wikipedia REST Summary for the top match
        if i == 0:
            try:
                slug = urllib.parse.quote(title.replace(" ", "_"))
                s_req = urllib.request.Request(
                    f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
                    headers={"User-Agent": WIKI_UA},
                )
                with _SAFE_OPENER.open(s_req, timeout=5) as s_resp:
                    s_data = json.loads(s_resp.read().decode("utf-8"))
                ext = str(s_data.get("extract") or "").strip()
                if ext:
                    lead = ext[:650]
            except Exception:
                pass
        out.append({
            "title": f"{title} — Wikipedia",
            "snippet": (lead or f"Wikipedia article on {title}")[:650],
            "url": urls[i] if i < len(urls) else "",
            "date": "",
            "source": "wiki",
        })
    return out


def _dedupe_results(items: list[dict[str, str]], max_results: int) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    for r in items:
        u = (r.get("url") or "").strip().lower().rstrip("/")
        t_key = re.sub(r"[^a-z0-9]+", "", (r.get("title") or "").lower())[:48]
        if (u and u in seen_urls) or (t_key and t_key in seen_titles):
            continue
        if u:
            seen_urls.add(u)
        if t_key:
            seen_titles.add(t_key)
        out.append(r)
        if len(out) >= max_results:
            break
    return out


def _multi_engine_search(kind: str, query: str, max_results: int = 6) -> list[dict[str, str]]:
    """Run multiple $0 search engines in parallel and merge cleanly."""
    clean_news_q = re.sub(
        r"(?i)\b(what('?s| is)|tell me|discuss|about|today'?s|latest|most recent|recent|the|news|headlines)\b",
        "",
        query,
    )
    clean_news_q = re.sub(r"\s+", " ", clean_news_q).strip(" ?.,!") or query

    tasks: list[tuple[str, Any]] = []
    if kind == "news":
        tasks = [
            ("bing_news", lambda: search_bing_news_rss(clean_news_q, max_results=5)),
            ("google_news", lambda: search_google_news_rss(clean_news_q, max_results=5)),
        ]
    else:
        tasks = [
            ("bing_news", lambda: search_bing_news_rss(query, max_results=4)),
            ("google_news", lambda: search_google_news_rss(query, max_results=4)),
            ("bing_web", lambda: search_bing_web_rss(query, max_results=4)),
            ("wiki", lambda: search_wikipedia_summary(query)),
        ]

    buckets: dict[str, list[dict[str, str]]] = {}
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks))
    try:
        futs = {pool.submit(fn): name for name, fn in tasks}
        try:
            for fut in concurrent.futures.as_completed(futs, timeout=9):
                name = futs[fut]
                try:
                    buckets[name] = fut.result() or []
                except Exception:
                    buckets[name] = []
        except concurrent.futures.TimeoutError:
            pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    # Interleave sources so Bing News (readable direct URLs!) + Google News (Reuters/NPR/PBS)
    # + Bing Web / Wiki all get represented cleanly
    ordered: list[dict[str, str]] = []
    order_keys = ["bing_news", "google_news", "bing_web", "wiki"] if kind != "news" else ["bing_news", "google_news"]
    for idx in range(5):
        for k in order_keys:
            arr = buckets.get(k) or []
            if idx < len(arr):
                ordered.append(arr[idx])
    return _dedupe_results(ordered, max_results=max_results)


def _enrich_with_article_excerpts(results: list[dict[str, str]], max_articles: int = 3, chars_per_article: int = 950) -> None:
    """Fetch readable article body text in parallel for top direct-URL hits (in-place)."""
    candidates = [
        r for r in results
        if r.get("url") and "news.google.com/rss/articles/" not in r["url"].lower() and r.get("source") != "wiki"
    ][:max_articles + 1]
    if not candidates:
        return

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(candidates))
    try:
        futs = {pool.submit(fetch_article_text, r["url"], chars_per_article, 5): r for r in candidates}
        filled = 0
        try:
            for fut in concurrent.futures.as_completed(futs, timeout=7):
                r = futs[fut]
                try:
                    body = fut.result()
                    if body and len(body) >= 120:
                        r["article_excerpt"] = body
                        filled += 1
                        if filled >= max_articles:
                            break
                except Exception:
                    pass
        except concurrent.futures.TimeoutError:
            pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def fetch_live_context(
    user_text: str,
    web_mode: str = "auto",
    max_results: int = 5,
    recent_user_messages: list[str] | None = None,
    recent_messages: list[dict[str, Any]] | None = None,
    llama_url: str | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Run agent-grade live web research if triggered; returns `(formatted_context_block, sources_list)`."""
    kind, query = detect_web_intent(user_text, web_mode=web_mode)
    if not kind:
        return "", []

    ts = datetime.now(CET).strftime("%Y-%m-%d %H:%M CET")

    # Mode 1: Direct URL pasted in chat -> read the full webpage cleanly (or fall back to web search on skipped domains)!
    if kind == "url":
        body = fetch_article_text(query, max_chars=2400, timeout=7)
        if body:
            src = [{"title": query[:140], "snippet": body[:280], "url": query, "date": "", "source": "direct_url"}]
            ctx = (
                f"[LIVE WEBPAGE CONTENT · {ts} · url={query}]\n"
                f"{body}\n"
                "[Summarize and discuss this webpage calmly and accurately based on its actual text.]"
            )
            return ctx, src
        # Fallback: if URL was on a JS-walled/skipped domain (e.g. x.com/youtube.com) or unreadable, search around the user's text!
        non_url_text = _URL_RE.sub(" ", user_text or "").strip()
        fallback_q = non_url_text if len(non_url_text) >= 6 else re.sub(r"^https?://(?:www\.)?", "", query).replace("/", " ")[:90]
        kind, query = "web", fallback_q.strip()
        if not query:
            return "", []

    # Mode 2: Rewrite conversational queries using Slot-1 LLM + conversation history
    raw_low = (user_text or "").strip().lower()
    is_explicit_cmd = raw_low == "/news" or raw_low.startswith(("/web ", "/search ", "/news "))
    if not is_explicit_cmd:
        rewritten = rewrite_query_with_llm(user_text, recent_messages, llama_url)
        if rewritten:
            query = rewritten
        else:
            fallback_users = list(recent_user_messages or [])
            if not fallback_users and recent_messages:
                fallback_users = [
                    str(m.get("content") or "")
                    for m in recent_messages
                    if m.get("role") == "user" and isinstance(m.get("content"), str)
                ]
            if kind == "web" or (kind == "news" and query):
                query = _enrich_followup_query(query, fallback_users)

    # Mode 3: Parallel multi-engine search + parallel live article reader!
    results = _multi_engine_search(kind, query, max_results=max(max_results, 6))
    if not results:
        return "", []

    try:
        _enrich_with_article_excerpts(results, max_articles=2, chars_per_article=950)
    except Exception:
        pass

    shown = results[:max_results]
    lines = [f"[LIVE WEB RESEARCH · {ts} · query={query or 'top headlines'}]"]
    for i, r in enumerate(shown, start=1):
        dt = f" ({r['date']})" if r.get("date") else ""
        lines.append(f"{i}. {r['title']}{dt}")
        if r.get("snippet"):
            lines.append(f"   Summary: {r['snippet']}")
        if r.get("article_excerpt"):
            lines.append(f"   Article excerpt: {r['article_excerpt']}")
        if r.get("url"):
            lines.append(f"   URL: {r['url']}")
    lines.append(
        "[Synthesize these live sources and article excerpts calmly, clearly, and honestly. "
        "Cite outlets/dates naturally, distinguish confirmed facts from developing reports, "
        "and if a detail is not in the sources, say so plainly without guessing or panicking.]"
    )
    return "\n".join(lines), shown


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "/news AI"
    ctx, src = fetch_live_context(q, web_mode="auto", max_results=5)
    print(f"Found {len(src)} result(s):")
    print(ctx)
