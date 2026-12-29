#!/usr/bin/env python3
"""
AI CORNER — Copper's Modular Tentacles (`tentacles.py`)
Hardened Tier 1 (Read-Only Senses), Tier 2 (Sandboxed Opt-In Hands), & Tier 3 (Agentic Opt-In Hands).

Security Guarantees:
  - Tier 1 MountedFolder strictly jails reads to one user-chosen folder, rejecting path escapes,
    hidden/sensitive directories (.git, .vscode, .venv, etc.), and Windows reserved device names.
  - Tier 2 `python_calc` executes inside an isolated child process with a `sys.addaudithook`
    + safe-builtins + import-whitelist sandbox (zero host filesystem/process/network access).
  - Tier 2 & Tier 3 tools ALWAYS start OFF and are strictly enforced server-side.
  - Tier 3 `browse_live_page` blocks loopback/private/link-local SSRF, cleans up `%TEMP%` Edge
    profiles in `finally:`, and kills full process trees on timeout.
"""

from __future__ import annotations

import base64
import io
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

CET = ZoneInfo("Europe/Warsaw")

_TEXT_EXTS = frozenset({
    ".txt", ".md", ".markdown", ".json", ".jsonl", ".csv", ".tsv", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".htm",
    ".css", ".sql", ".xml", ".sh", ".ps1", ".bat", ".c", ".cpp", ".h", ".hpp",
    ".rs", ".go", ".java", ".kt", ".swift", ".rb", ".php", ".tex", ".rst", ".abc",
})
_SKIP_DIRS = frozenset({
    ".git", ".svn", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
    ".next", ".cache", ".pytest_cache", ".mypy_cache", ".idea", ".vscode",
})
_WIN_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

_SAFE_PY_WRAPPER = r"""
def _bootstrap():
    import builtins as _b
    import os as _os
    import sys as _sys
    # Pre-import safe pure-math/data stdlib modules BEFORE activating audit hook so their
    # internal relative imports (e.g. json.decoder) never touch disk after sandbox lock!
    for _pre in ('math', 'cmath', 'statistics', 'decimal', 'fractions', 'random', 'json', 're', 'datetime', 'time', 'collections', 'itertools', 'functools', 'string', 'operator', 'heapq', 'bisect', 'copy', 'numbers'):
        try:
            __import__(_pre)
        except Exception:
            pass

    _allowed = frozenset({
        'math', 'cmath', 'statistics', 'decimal', 'fractions', 'random', 'json',
        're', 'datetime', 'time', 'collections', 'itertools', 'functools',
        'string', 'operator', 'heapq', 'bisect', 'copy', 'enum', 'dataclasses',
        'typing', 'numbers', 'textwrap', 'difflib', 'calendar', 'unicodedata',
        'struct', 'array', 'zlib', 'hashlib', 'base64', 'binascii', 'abc',
        'types', 'keyword', 'reprlib', 'codecs', '_codecs', 'encodings',
        'encodings.utf_8', 'encodings.ascii', 'encodings.latin_1',
        '_collections', '_collections_abc', '_functools', '_operator', '_sre',
        'sre_compile', 'sre_parse', 'sre_constants', '_decimal', '_datetime',
        '_json', '_random', '_bisect', '_heapq', '_struct', '_string',
        '_sha256', '_sha512', '_md5', '_blake2', '_hashlib', '_abc',
        're._parser', 're._compiler', 're._constants', 're._casefix',
    })
    _blocked_ev = (
        '_winapi.', 'nt.', 'os.', 'subprocess.', 'socket.', 'ctypes.', 'winreg.',
        'urllib.', 'http.', 'shutil.', 'webbrowser.', 'sqlite3.', 'mmap.',
        'msvcrt.', 'ftplib.', 'smtplib.', 'telnetlib.', 'sys._getframe',
        'sys.settrace', 'sys.setprofile', 'sys.addaudithook', 'gc.',
    )
    _realpath = _os.path.realpath
    _sep = _os.sep
    _base = _realpath(_sys.base_prefix).lower().rstrip(_sep) + _sep
    _write_flags = (
        getattr(_os, 'O_WRONLY', 1)
        | getattr(_os, 'O_RDWR', 2)
        | getattr(_os, 'O_APPEND', 8)
        | getattr(_os, 'O_CREAT', 256)
        | getattr(_os, 'O_TRUNC', 512)
    )
    _orig_import = _b.__import__
    _isinstance = _b.isinstance
    _int = _b.int
    _str = _b.str
    _PermissionError = _b.PermissionError
    _ImportError = _b.ImportError

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = (name or '').split('.')[0]
        if name not in _allowed and top not in _allowed:
            raise _ImportError(f"Blocked module in Tier 2 math sandbox: {name!r}")
        return _orig_import(name, globals, locals, fromlist, level)

    def _audit_hook(event, args):
        for p in _blocked_ev:
            if event == p or event.startswith(p):
                raise _PermissionError(f"Blocked operation in Tier 2 sandbox: {event}")
        if event == 'import':
            mod_name = _str(args[0] if args else '')
            top = mod_name.split('.')[0]
            if mod_name not in _allowed and top not in _allowed:
                raise _PermissionError(f"Blocked import in Tier 2 sandbox: {mod_name!r}")
        elif event == 'open':
            raw_path = args[0] if args else ''
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            if _isinstance(flags, _int) and (flags & _write_flags):
                raise _PermissionError("File write flags blocked in Tier 2 sandbox")
            if mode is not None and _str(mode) not in ('r', 'rb'):
                raise _PermissionError("Non-readonly file mode blocked in Tier 2 sandbox")
            if not _isinstance(raw_path, _str):
                raise _PermissionError("Non-string file open blocked in Tier 2 sandbox")
            real_p = _realpath(raw_path).lower()
            if not real_p.startswith(_base):
                raise _PermissionError("Host file access blocked in Tier 2 sandbox")

    _safe_builtins = {
        k: getattr(_b, k) for k in (
            'abs', 'all', 'any', 'ascii', 'bin', 'bool', 'bytearray', 'bytes',
            'callable', 'chr', 'complex', 'dict', 'divmod', 'enumerate', 'filter',
            'float', 'format', 'frozenset', 'hash', 'hex', 'int', 'isinstance',
            'issubclass', 'iter', 'len', 'list', 'map', 'max', 'min', 'next',
            'object', 'oct', 'ord', 'pow', 'print', 'range', 'repr', 'reversed',
            'round', 'set', 'slice', 'sorted', 'str', 'sum', 'tuple', 'type', 'zip',
            'Exception', 'ValueError', 'TypeError', 'KeyError', 'IndexError',
            'ZeroDivisionError', 'RuntimeError', 'StopIteration', 'ArithmeticError',
            'AssertionError', 'OverflowError',
        )
    }
    _safe_builtins['__import__'] = _safe_import
    _code_obj = _b.compile(_sys.stdin.read(), '<copper_sandbox>', 'exec')
    _exec = _b.exec
    _sys.addaudithook(_audit_hook)
    return _exec, _code_obj, {'__builtins__': _safe_builtins}

_r = _bootstrap()
del _bootstrap
__builtins__ = {}
_r[0](_r[1], _r[2])
"""


def _kill_proc_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate a process and all its grandchildren reliably on Windows."""
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_with_tree_timeout(
    args: list[str],
    *,
    cwd: str | None = None,
    stdin_text: str | None = None,
    timeout: int = 15,
) -> tuple[bool, int, str, str, bool]:
    """Run subprocess with reliable full process-tree kill on Windows timeouts."""
    proc = subprocess.Popen(
        args,
        cwd=cwd,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        out, err = proc.communicate(input=stdin_text, timeout=timeout)
        return (proc.returncode == 0), int(proc.returncode or 0), (out or ""), (err or ""), False
    except subprocess.TimeoutExpired:
        _kill_proc_tree(proc)
        try:
            proc.communicate(timeout=2)
        except Exception:
            pass
        return False, -1, "", f"Timed out after {timeout}s.", True


def is_safe_public_url(url: str) -> tuple[bool, str]:
    """Verify URL uses http(s) and resolves only to public non-loopback/non-private IPs (anti-SSRF)."""
    try:
        parsed = urllib.parse.urlparse((url or "").strip())
    except Exception:
        return False, "Malformed URL."
    if parsed.scheme not in ("http", "https"):
        return False, "URL must start with http:// or https://"
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return False, "Blocked local/loopback hostname."
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except Exception as exc:
        return False, f"DNS resolution failed: {exc}"
    if not infos:
        return False, "Hostname resolved to no addresses."
    for info in infos:
        ip_str = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_reserved
                or ip_obj.is_unspecified
            ):
                return False, f"Blocked private/local address ({ip_str})."
        except ValueError:
            return False, f"Invalid resolved IP: {ip_str}"
    return True, ""


def _validate_workspace_path(root: Path, rel_path: str) -> tuple[Path | None, str]:
    """Strictly validate a relative path inside `root` (blocks escapes, hidden/skip dirs, Windows device names)."""
    clean_rel = (rel_path or "").strip().lstrip("/\\")
    if not clean_rel:
        return None, "Empty path."
    # Reject drive letters or UNC prefixes
    if ":" in clean_rel or clean_rel.startswith("\\\\"):
        return None, "Blocked: absolute or drive-qualified path."
    parts = [p for p in re.split(r"[/\\]+", clean_rel) if p]
    if not parts:
        return None, "Empty path."
    for part in parts:
        if part in (".", ".."):
            return None, "Blocked: path traversal component."
        low = part.lower()
        if part.startswith(".") or low in _SKIP_DIRS:
            return None, f"Blocked hidden/protected path component: {part}"
        stem_up = part.split(".")[0].upper()
        if stem_up in _WIN_RESERVED:
            return None, f"Blocked Windows reserved device name: {part}"
    try:
        root_res = root.resolve()
        target = (root_res / Path(*parts)).resolve()
        if not target.is_relative_to(root_res):
            return None, "Blocked: path escapes mounted workspace folder."
        for rpart in target.relative_to(root_res).parts:
            if rpart.startswith(".") or rpart.lower() in _SKIP_DIRS:
                return None, f"Blocked resolved hidden/protected path component: {rpart}"
        return target, ""
    except Exception as exc:
        return None, f"Invalid path: {exc}"


def strip_tool_tags(text: str) -> str:
    """Remove raw `[TOOL:...]` blocks so neither TTS nor sleep consolidation ingests tool syntax.
    Restricts paired `[/TOOL]` stripping strictly to block tools so prose after single-tag tools is preserved.
    """
    if not text:
        return ""
    cleaned = re.sub(
        r"\[TOOL:(?:python|draft|shell|write_file)\b[^\]]*\][\s\S]*?\[/TOOL\]",
        "",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\[TOOL:[a-z_]+[^\]]*\]", "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def capture_screen_data_url(max_dim: int = 1600, quality: int = 84) -> tuple[bool, str, str]:
    """Capture the current desktop screen as a compact JPEG data URL for Native Vision."""
    try:
        from PIL import ImageGrab
    except Exception as exc:
        return False, "", f"Pillow ImageGrab unavailable: {exc}"
    try:
        img = ImageGrab.grab(all_screens=False)
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        ts = datetime.now(CET).strftime("%H%M%S")
        return True, f"data:image/jpeg;base64,{b64}", f"screen_{ts}.jpg"
    except Exception as exc:
        return False, "", f"Screen capture failed: {exc}"


def extract_document_text(filename: str, raw_bytes: bytes, max_chars: int = 12000) -> dict[str, Any]:
    """Extract readable text from an uploaded PDF or plain-text/code file (rejects binary blobs)."""
    name = Path(filename or "document.txt").name
    ext = Path(name).suffix.lower()

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except Exception as exc:
            return {"ok": False, "error": f"pypdf not installed: {exc}"}
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            total_pages = len(reader.pages)
            chunks: list[str] = []
            used = 0
            pages_read = 0
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if not txt:
                    continue
                block = f"[Page {idx}/{total_pages}]\n{txt}"
                if used + len(block) > max_chars:
                    rem = max(0, max_chars - used)
                    if rem > 120:
                        chunks.append(block[:rem] + "\n...[truncated]")
                        pages_read += 1
                    break
                chunks.append(block)
                used += len(block) + 2
                pages_read += 1
            text = "\n\n".join(chunks).strip()
            if not text:
                return {
                    "ok": False,
                    "error": f"{name} has {total_pages} page(s) but appears to be a scanned image PDF (no embedded text). Drop photos/screenshots of its pages instead!",
                }
            return {
                "ok": True,
                "name": name,
                "kind": "pdf",
                "pages_total": total_pages,
                "pages_read": pages_read,
                "chars": len(text),
                "truncated": pages_read < total_pages or len(text) >= max_chars,
                "text": text,
            }
        except Exception as exc:
            return {"ok": False, "error": f"PDF read failed: {exc}"}

    if ext and ext not in _TEXT_EXTS:
        return {"ok": False, "error": f"Unsupported file type ({ext}). Supported: PDF and plain-text/code files."}
    if b"\x00" in raw_bytes[:8192]:
        return {"ok": False, "error": f"{name} appears to be a binary file (contains null bytes) and cannot be read as text."}

    try:
        text = raw_bytes.decode("utf-8", errors="replace").strip()
    except Exception as exc:
        return {"ok": False, "error": f"Decode failed: {exc}"}
    if not text:
        return {"ok": False, "error": f"{name} is empty."}
    truncated = len(text) > max_chars
    text = text[:max_chars]
    return {
        "ok": True,
        "name": name,
        "kind": "text",
        "pages_total": 1,
        "pages_read": 1,
        "chars": len(text),
        "truncated": truncated,
        "text": text,
    }


def pick_folder_dialog(initial_dir: str | None = None) -> str:
    """Open a native Windows folder picker via a tiny child Python process so Tk stays clean."""
    init = str(initial_dir or Path.home() / "Desktop")
    code = (
        "import tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "try:\n"
        "    root.attributes('-topmost', True)\n"
        "except Exception:\n"
        "    pass\n"
        f"p = filedialog.askdirectory(title='Mount Read-Only Folder for Copper', initialdir={init!r})\n"
        "root.destroy()\n"
        "print(p or '')\n"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
        )
        chosen = (res.stdout or "").strip()
        return chosen if chosen and Path(chosen).is_dir() else ""
    except Exception:
        return ""


class MountedFolder:
    """Strict read-only jail around ONE user-selected folder."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._root: Path | None = None

    def mount(self, folder_path: str) -> dict[str, Any]:
        p = Path(folder_path).expanduser().resolve()
        if not p.is_dir():
            return {"ok": False, "error": f"Not a valid folder: {folder_path}"}
        with self._lock:
            self._root = p
        return {"ok": True, **self.info()}

    def unmount(self) -> dict[str, Any]:
        with self._lock:
            self._root = None
        return {"ok": True, **self.info()}

    def info(self) -> dict[str, Any]:
        with self._lock:
            r = self._root
        if r is None or not r.is_dir():
            return {"mounted": False, "name": "", "path": "", "file_count": 0, "files_preview": []}
        files = self.list_files(max_files=80)
        return {
            "mounted": True,
            "name": r.name or str(r),
            "path": str(r),
            "file_count": len(files),
            "files_preview": files[:40],
        }

    def list_files(self, max_files: int = 80) -> list[str]:
        with self._lock:
            r = self._root
        if r is None or not r.is_dir():
            return []
        found: list[str] = []
        try:
            for dirpath, dirnames, filenames in os.walk(r):
                dirnames[:] = sorted(d for d in dirnames if d.lower() not in _SKIP_DIRS and not d.startswith("."))
                for fn in sorted(filenames):
                    if fn.startswith("."):
                        continue
                    full = Path(dirpath) / fn
                    try:
                        rel = full.relative_to(r).as_posix()
                    except Exception:
                        continue
                    found.append(rel)
                    if len(found) >= max_files:
                        return found
        except Exception:
            pass
        return found

    def read_file_safe(self, rel_path: str, max_chars: int = 8000) -> dict[str, Any]:
        """Read a file strictly inside the mounted folder (rejects escapes, .git/.vscode, & binary files)."""
        with self._lock:
            r = self._root
        if r is None or not r.is_dir():
            return {"ok": False, "error": "No folder is currently mounted."}
        target, err = _validate_workspace_path(r, rel_path)
        if err or target is None:
            return {"ok": False, "error": err}
        try:
            if not target.is_file():
                return {"ok": False, "error": f"File not found in mounted folder: {rel_path}"}
            size = target.stat().st_size
            if size > 15 * 1024 * 1024:
                return {"ok": False, "error": f"File too large ({size // 1024} KB > 15 MB limit)."}
            return extract_document_text(target.name, target.read_bytes(), max_chars=max_chars)
        except Exception as exc:
            return {"ok": False, "error": f"Read error: {exc}"}


class TentacleManager:
    """Holds Tier 1 mounted folder + Tier 2 & Tier 3 server-enforced toggles (ALL OFF by default!)."""

    TOOL_DEFS = {
        "python_calc": {
            "tier": 2,
            "label": "Sandboxed Python / Calc",
            "icon": "🐍",
            "desc": "Run math, unit conversions, and quick data checks in an audit-hooked 5s scratchpad.",
        },
        "draft_writer": {
            "tier": 2,
            "label": "Draft-Only Writer",
            "icon": "📝",
            "desc": "Save draft notes/emails/code strictly into Copper/drafts/ for your review.",
        },
        "timers": {
            "tier": 2,
            "label": "Local Timers & Reminders",
            "icon": "⏰",
            "desc": "Set countdown timers that alert you inside Copper Desktop.",
        },
        "shell_exec": {
            "tier": 3,
            "label": "Shell / Terminal",
            "icon": "💻",
            "desc": "Run PowerShell commands in the mounted folder (20s timeout). Power users / big models.",
        },
        "browser_fetch": {
            "tier": 3,
            "label": "Live Browser Inspector",
            "icon": "🌐",
            "desc": "Render live public JS webpages & capture screenshots via headless Edge into the Browser dock.",
        },
        "file_write": {
            "tier": 3,
            "label": "Workspace File Writer",
            "icon": "✍️",
            "desc": "Write/edit files strictly inside the mounted folder (path-jailed). Power users / big models.",
        },
    }

    def __init__(self, bank_root: Path) -> None:
        self.bank_root = Path(bank_root)
        self.drafts_dir = self.bank_root / "drafts"
        self.sandbox_dir = self.bank_root / "sandbox_tmp"
        self.browser_dir = self.bank_root / "browser_snaps"
        self.folder = MountedFolder()
        self._lock = threading.Lock()
        # ALL Tier 2 & Tier 3 tools ALWAYS start OFF for safety!
        self.tier2_enabled: dict[str, bool] = {k: False for k in self.TOOL_DEFS}
        self._timers: list[dict[str, Any]] = []
        self._fired_alerts: list[dict[str, Any]] = []
        self._terminal_log: list[dict[str, Any]] = []
        self._browser_view: dict[str, Any] = {"url": "", "title": "", "text": "", "screenshot_b64": "", "updated_cet": ""}
        self._timer_seq = 0

    def set_toggle(self, tool_name: str, enabled: bool) -> dict[str, Any]:
        if tool_name not in self.TOOL_DEFS:
            return {"ok": False, "error": f"Unknown tool: {tool_name}"}
        with self._lock:
            self.tier2_enabled[tool_name] = bool(enabled)
        return {"ok": True, **self.status()}

    def _append_terminal_log(self, kind: str, cmd: str, output: str, ok: bool) -> None:
        entry = {
            "ts_cet": datetime.now(CET).strftime("%H:%M:%S CET"),
            "kind": kind,
            "cmd": (cmd or "")[:300],
            "output": (output or "")[:2400],
            "ok": bool(ok),
        }
        with self._lock:
            self._terminal_log.append(entry)
            if len(self._terminal_log) > 30:
                self._terminal_log = self._terminal_log[-30:]

    def status(self, consume_alerts: bool = False) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            # Prune old fired timers (>10 min old)
            self._timers = [t for t in self._timers if not t.get("fired") or (now - float(t.get("fired_ts", now))) < 600]
            t2 = {
                k: {"enabled": bool(self.tier2_enabled.get(k, False)), **meta}
                for k, meta in self.TOOL_DEFS.items() if meta.get("tier") == 2
            }
            t3 = {
                k: {"enabled": bool(self.tier2_enabled.get(k, False)), **meta}
                for k, meta in self.TOOL_DEFS.items() if meta.get("tier") == 3
            }
            active_timers = [t for t in self._timers if not t.get("fired")]
            alerts = list(self._fired_alerts)
            if consume_alerts:
                self._fired_alerts.clear()
            term_log = list(self._terminal_log[-15:])
            b_view = dict(self._browser_view)

        drafts: list[dict[str, Any]] = []
        if self.drafts_dir.is_dir():
            for f in sorted(self.drafts_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)[:12]:
                if f.is_file():
                    drafts.append({
                        "name": f.name,
                        "size_kb": round(f.stat().st_size / 1024.0, 1),
                        "mtime_cet": datetime.fromtimestamp(f.stat().st_mtime, CET).strftime("%Y-%m-%d %H:%M CET"),
                    })

        t2_count = sum(1 for k, m in self.TOOL_DEFS.items() if m.get("tier") == 2 and self.tier2_enabled.get(k))
        t3_count = sum(1 for k, m in self.TOOL_DEFS.items() if m.get("tier") == 3 and self.tier2_enabled.get(k))
        return {
            "folder": self.folder.info(),
            "tier2": t2,
            "tier3": t3,
            "tier2_active_count": t2_count,
            "tier3_active_count": t3_count,
            "total_active_count": t2_count + t3_count,
            "active_timers": active_timers,
            "fired_alerts": alerts,
            "drafts": drafts,
            "terminal_log": term_log,
            "browser_view": b_view,
        }

    def run_sandboxed_python(self, code: str) -> dict[str, Any]:
        """Real Tier 2 sandbox: isolated child Python with `sys.addaudithook` + safe-builtins + import whitelist."""
        with self._lock:
            if not self.tier2_enabled.get("python_calc", False):
                return {"ok": False, "error": "BLOCKED: Sandboxed Python toggle is OFF."}
        code = (code or "").strip()
        if not code:
            return {"ok": False, "error": "Empty Python snippet."}
        if len(code) > 16_000:
            return {"ok": False, "error": "Python snippet too large (>16k chars)."}
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        ok, rc, out, err, timed_out = _run_with_tree_timeout(
            [sys.executable, "-I", "-S", "-c", _SAFE_PY_WRAPPER],
            cwd=str(self.sandbox_dir),
            stdin_text=code,
            timeout=5,
        )
        if timed_out:
            self._append_terminal_log("python", code, "Sandbox timed out (5s limit).", False)
            return {"ok": False, "error": "Sandbox execution timed out (5s limit)."}
        out_s = out.strip()
        err_s = err.strip()
        combined = out_s if not err_s else (f"{out_s}\n[stderr]\n{err_s}".strip())
        self._append_terminal_log("python", code, combined or "(no output)", ok)
        return {
            "ok": ok,
            "returncode": rc,
            "output": (combined or "(no output)")[:2200],
        }

    def write_draft(self, filename: str, content: str) -> dict[str, Any]:
        with self._lock:
            if not self.tier2_enabled.get("draft_writer", False):
                return {"ok": False, "error": "BLOCKED: Draft-Only Writer toggle is OFF."}
        raw_name = Path(filename or "draft.md").name
        safe_name = re.sub(r"[^A-Za-z0-9._\-]", "_", raw_name).strip("._") or "draft.md"
        if "." not in safe_name:
            safe_name += ".md"
        if safe_name.split(".")[0].upper() in _WIN_RESERVED:
            safe_name = "draft_" + safe_name
        data = str(content or "")
        if len(data) > 80_000:
            return {"ok": False, "error": "Draft exceeds 80,000 char safety limit."}
        self.drafts_dir.mkdir(parents=True, exist_ok=True)
        dest = (self.drafts_dir / safe_name).resolve()
        if not dest.is_relative_to(self.drafts_dir.resolve()):
            return {"ok": False, "error": "Blocked: invalid draft path."}
        dest.write_text(data, encoding="utf-8")
        return {"ok": True, "name": safe_name, "path": str(dest), "chars": len(data)}

    def set_local_timer(self, seconds: int, label: str = "Timer") -> dict[str, Any]:
        with self._lock:
            if not self.tier2_enabled.get("timers", False):
                return {"ok": False, "error": "BLOCKED: Local Timers toggle is OFF."}
            sec = max(5, min(86400, int(seconds)))
            lbl = (label or "Reminder").strip()[:120]
            self._timer_seq += 1
            tid = self._timer_seq
            due_ts = time.time() + sec
            due_cet = datetime.fromtimestamp(due_ts, CET).strftime("%H:%M:%S CET")
            entry = {
                "id": tid,
                "label": lbl,
                "seconds": sec,
                "due_cet": due_cet,
                "fired": False,
            }
            self._timers.append(entry)

        def _fire() -> None:
            with self._lock:
                entry["fired"] = True
                entry["fired_ts"] = time.time()
                self._fired_alerts.append({
                    "id": tid,
                    "label": lbl,
                    "fired_cet": datetime.now(CET).strftime("%H:%M:%S CET"),
                })

        th = threading.Timer(sec, _fire)
        th.daemon = True
        th.start()
        return {"ok": True, **entry}

    # --- Tier 3 Agentic Hands (Default OFF · Strictly Server-Enforced · Power Users / Big Models) ---

    def run_shell_command(self, command: str) -> dict[str, Any]:
        with self._lock:
            if not self.tier2_enabled.get("shell_exec", False):
                return {"ok": False, "error": "BLOCKED: Tier 3 Shell / Terminal toggle is OFF."}
        cmd = (command or "").strip()
        if not cmd:
            return {"ok": False, "error": "Empty shell command."}
        finfo = self.folder.info()
        cwd = finfo["path"] if finfo.get("mounted") else str(self.sandbox_dir)
        Path(cwd).mkdir(parents=True, exist_ok=True)
        ok, rc, out, err, timed_out = _run_with_tree_timeout(
            ["powershell", "-NoProfile", "-Command", cmd],
            cwd=cwd,
            timeout=20,
        )
        if timed_out:
            self._append_terminal_log("shell", cmd, "Timed out after 20s (process tree killed).", False)
            return {"ok": False, "error": "Shell command timed out (20s limit)."}
        out_s = out.strip()
        err_s = err.strip()
        combined = out_s if not err_s else (f"{out_s}\n[stderr]\n{err_s}".strip())
        self._append_terminal_log("shell", cmd, combined or "(no output)", ok)
        return {
            "ok": ok,
            "cwd": cwd,
            "returncode": rc,
            "output": (combined or "(no output)")[:3000],
        }

    def write_workspace_file(self, rel_path: str, content: str) -> dict[str, Any]:
        with self._lock:
            if not self.tier2_enabled.get("file_write", False):
                return {"ok": False, "error": "BLOCKED: Tier 3 Workspace File Writer toggle is OFF."}
        finfo = self.folder.info()
        if not finfo.get("mounted"):
            return {"ok": False, "error": "No folder mounted. Mount a folder first before writing workspace files."}
        root = Path(finfo["path"]).resolve()
        dest, err = _validate_workspace_path(root, rel_path)
        if err or dest is None:
            return {"ok": False, "error": err}
        data = str(content or "")
        if len(data) > 120_000:
            return {"ok": False, "error": f"Refused write: content ({len(data)} chars) exceeds 120,000 char safety limit."}
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(data, encoding="utf-8")
            self._append_terminal_log("write", rel_path.strip(), f"Wrote {len(data)} chars -> {dest}", True)
            return {"ok": True, "path": rel_path.strip(), "chars": len(data)}
        except Exception as exc:
            return {"ok": False, "error": f"Write failed: {exc}"}

    def browse_live_page(self, url: str) -> dict[str, Any]:
        with self._lock:
            if not self.tier2_enabled.get("browser_fetch", False):
                return {"ok": False, "error": "BLOCKED: Tier 3 Live Browser toggle is OFF."}
        target = (url or "").strip()
        safe_ok, safe_err = is_safe_public_url(target)
        if not safe_ok:
            return {"ok": False, "error": f"BLOCKED URL: {safe_err}"}

        edge_candidates = [
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        ]
        browser_exe = next((p for p in edge_candidates if Path(p).is_file()), "")
        if not browser_exe:
            return {"ok": False, "error": "Headless Edge/Chrome not found on this machine."}

        prof_dir = Path(tempfile.mkdtemp(prefix="copper_t3_browser_"))
        snap_png = prof_dir / "snap.png"
        resolver_rule = "--host-resolver-rules=MAP localhost 0.0.0.0, MAP *.local 0.0.0.0"
        try:
            # 1. Render JS DOM with process-tree timeout guard
            ok_dom, _rc, html_raw, err_dom, timed_out = _run_with_tree_timeout(
                [
                    browser_exe, "--headless=new", "--disable-gpu", resolver_rule,
                    f"--user-data-dir={prof_dir}", "--virtual-time-budget=3000",
                    "--dump-dom", target,
                ],
                timeout=18,
            )
            if timed_out:
                return {"ok": False, "error": "Browser page load timed out (18s)."}
            m_t = re.search(r"(?is)<title[^>]*>(.*?)</title>", html_raw)
            title = re.sub(r"\s+", " ", m_t.group(1)).strip()[:140] if m_t else target
            cleaned = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", html_raw)
            txt = re.sub(r"<[^>]+>", " ", cleaned)
            txt = re.sub(r"\s+", " ", txt).strip()[:5000]

            # 2. Capture fresh screenshot inside prof_dir (never reuses stale image!)
            shot_b64 = ""
            ok_shot, _, _, _, _ = _run_with_tree_timeout(
                [
                    browser_exe, "--headless=new", "--disable-gpu", resolver_rule,
                    "--window-size=1280,760", f"--user-data-dir={prof_dir}",
                    f"--screenshot={snap_png}", target,
                ],
                timeout=15,
            )
            if ok_shot and snap_png.is_file():
                shot_b64 = "data:image/png;base64," + base64.b64encode(snap_png.read_bytes()).decode("ascii")

            ts_cet = datetime.now(CET).strftime("%H:%M:%S CET")
            with self._lock:
                self._browser_view = {
                    "url": target,
                    "title": title,
                    "text": txt[:2500],
                    "screenshot_b64": shot_b64,
                    "updated_cet": ts_cet,
                }
            self._append_terminal_log("browser", target, f"Rendered {title} ({len(txt)} chars)", True)
            return {"ok": True, "url": target, "title": title, "chars": len(txt), "text": txt[:3500], "has_screenshot": bool(shot_b64)}
        except Exception as exc:
            return {"ok": False, "error": f"Browser error: {exc}"}
        finally:
            shutil.rmtree(prof_dir, ignore_errors=True)
            if prof_dir.exists():
                time.sleep(0.35)
                shutil.rmtree(prof_dir, ignore_errors=True)

    def build_system_prompt_block(self) -> str:
        """Build a compact Layer 2 system instruction ONLY for currently mounted/enabled tentacles."""
        parts: list[str] = []
        finfo = self.folder.info()
        if finfo.get("mounted"):
            files_list = ", ".join(finfo["files_preview"][:30]) or "(empty folder)"
            parts.append(
                f"[MOUNTED READ-ONLY FOLDER: {finfo['name']} ({finfo['file_count']} files)]\n"
                f"Files: {files_list}\n"
                "To read a file from this mounted folder, emit `[TOOL:read_file path=\"relative/path\"]` on its own line."
            )

        t2_lines: list[str] = []
        t3_lines: list[str] = []
        with self._lock:
            py_on = self.tier2_enabled.get("python_calc", False)
            dr_on = self.tier2_enabled.get("draft_writer", False)
            tm_on = self.tier2_enabled.get("timers", False)
            sh_on = self.tier2_enabled.get("shell_exec", False)
            br_on = self.tier2_enabled.get("browser_fetch", False)
            fw_on = self.tier2_enabled.get("file_write", False)

        if py_on:
            t2_lines.append('- Sandboxed Python (ON): emit `[TOOL:python]\\n<short python code using print(...)>\\n[/TOOL]` to calculate/verify math or data.')
        if dr_on:
            t2_lines.append('- Draft-Only Writer (ON): emit `[TOOL:draft filename="note.md"]\\n<draft text>\\n[/TOOL]` to save a draft into Copper/drafts/ for G to review.')
        if tm_on:
            t2_lines.append('- Local Timer (ON): emit `[TOOL:timer seconds="300" label="Check tea"]` to set a local countdown alert in Copper Desktop.')

        if sh_on:
            t3_lines.append('- Shell / Terminal (ON): emit `[TOOL:shell]\\n<powershell command>\\n[/TOOL]` to run a command in the mounted workspace (20s timeout).')
        if br_on:
            t3_lines.append('- Live Browser Inspector (ON): emit `[TOOL:browse url="https://..."]` to render a public JS webpage and capture a screenshot into the Browser dock.')
        if fw_on:
            t3_lines.append('- Workspace File Writer (ON): emit `[TOOL:write_file path="relative/file.ext"]\\n<full content>\\n[/TOOL]` strictly inside the mounted folder.')

        if t2_lines or t3_lines:
            parts.append(
                "[ENABLED TOOLS — USE ONLY WHEN ACTUALLY HELPFUL]\n"
                + "\n".join(t2_lines + t3_lines)
                + "\nWhen you emit a `[TOOL:...]` tag, keep your message brief—the host will execute the tool and immediately show you the real result."
            )
        return "\n\n".join(parts)

    def execute_tool_tags(self, assistant_text: str) -> list[dict[str, Any]]:
        """Parse and execute enabled `[TOOL:...]` tags in emission order (ignores fenced markdown code examples)."""
        txt = re.sub(r"```[\s\S]*?```", "", assistant_text or "")
        matches: list[tuple[int, str, Any]] = []

        # 1. Tier 1 Read-Only Folder file read
        for m in re.finditer(r'\[TOOL:read_file\s+path=(["\'])([^"\']+)\1\s*\]', txt, flags=re.IGNORECASE):
            matches.append((m.start(), "read_file", m.group(2).strip()))

        # 2. Tier 2 Sandboxed Python
        for m in re.finditer(r"\[TOOL:python\s*\]\s*([\s\S]*?)\s*\[/TOOL\]", txt, flags=re.IGNORECASE):
            matches.append((m.start(), "python_calc", m.group(1).strip()))

        # 3. Tier 2 Draft Writer
        for m in re.finditer(r'\[TOOL:draft\s+filename=(["\'])([^"\']+)\1\s*\]\s*([\s\S]*?)\s*\[/TOOL\]', txt, flags=re.IGNORECASE):
            matches.append((m.start(), "draft_writer", (m.group(2).strip(), m.group(3))))

        # 4. Tier 2 Local Timer (flexible attribute order + single/double quotes)
        for m in re.finditer(r"\[TOOL:timer\s+([^\]]+)\]", txt, flags=re.IGNORECASE):
            attrs = m.group(1)
            ms = re.search(r'seconds=(["\'])(\d+)\1', attrs, flags=re.IGNORECASE)
            if not ms:
                continue
            ml = re.search(r'label=(["\'])([^"\']*)\1', attrs, flags=re.IGNORECASE)
            matches.append((m.start(), "timers", (int(ms.group(2)), ml.group(2) if ml else "Reminder")))

        # 5. Tier 3 Shell / Terminal
        for m in re.finditer(r"\[TOOL:shell\s*\]\s*([\s\S]*?)\s*\[/TOOL\]", txt, flags=re.IGNORECASE):
            matches.append((m.start(), "shell_exec", m.group(1).strip()))

        # 6. Tier 3 Live Browser Inspector
        for m in re.finditer(r'\[TOOL:browse\s+url=(["\'])([^"\']+)\1\s*\]', txt, flags=re.IGNORECASE):
            matches.append((m.start(), "browser_fetch", m.group(2).strip()))

        # 7. Tier 3 Workspace File Writer
        for m in re.finditer(r'\[TOOL:write_file\s+path=(["\'])([^"\']+)\1\s*\]\s*([\s\S]*?)\s*\[/TOOL\]', txt, flags=re.IGNORECASE):
            matches.append((m.start(), "file_write", (m.group(2).strip(), m.group(3))))

        matches.sort(key=lambda x: x[0])
        results: list[dict[str, Any]] = []
        for _pos, kind, payload in matches[:3]:
            if kind == "read_file":
                results.append({"tool": kind, "arg": payload, "result": self.folder.read_file_safe(payload, max_chars=7000)})
            elif kind == "python_calc":
                results.append({"tool": kind, "arg": payload[:160], "result": self.run_sandboxed_python(payload)})
            elif kind == "draft_writer":
                fn, body = payload
                results.append({"tool": kind, "arg": fn, "result": self.write_draft(fn, body)})
            elif kind == "timers":
                sec, lbl = payload
                results.append({"tool": kind, "arg": f"{sec}s · {lbl}", "result": self.set_local_timer(sec, lbl)})
            elif kind == "shell_exec":
                results.append({"tool": kind, "arg": payload[:160], "result": self.run_shell_command(payload)})
            elif kind == "browser_fetch":
                results.append({"tool": kind, "arg": payload[:160], "result": self.browse_live_page(payload)})
            elif kind == "file_write":
                rel, body = payload
                results.append({"tool": kind, "arg": rel, "result": self.write_workspace_file(rel, body)})
        return results
