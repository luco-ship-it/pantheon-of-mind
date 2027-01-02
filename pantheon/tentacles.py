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
import html as html_mod
import io
import ipaddress
import json
import os
import re
import select
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

try:
    import pantheon_config as _pcfg_tz
    CET = _pcfg_tz.resolve_timezone()
except Exception:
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
    import types as _types

    # Capture raw low-level fd2 write & _exit BEFORE scrubbing `os` so _audit_hook can hard-kill
    # on any violation (100% immune to try/except and Python 3.13+ PEP 667 FrameLocalsProxy!)
    _os_write = _os.write
    _os_exit = _os._exit

    # Scrub ALL inherited environment variables before user code runs (zero secret leakage!)
    try:
        _os.environ.clear()
    except Exception:
        pass

    # Pre-import ALL whitelisted pure-Python stdlib modules BEFORE activating audit hook so
    # zero host file opens or dynamic imports are ever needed afterward!
    _pre_mods = (
        'math', 'cmath', 'statistics', 'decimal', 'fractions', 'random', 'json',
        're', 'datetime', 'time', 'collections', 'itertools', 'functools',
        'string', 'operator', 'heapq', 'bisect', 'copy', 'enum',
        'typing', 'numbers', 'textwrap', 'difflib', 'calendar', 'unicodedata',
        'struct', 'array', 'zlib', 'hashlib', 'base64', 'binascii', 'abc',
        'types', 'keyword', 'reprlib', 'codecs',
    )
    for _pre in _pre_mods:
        try:
            __import__(_pre)
        except Exception:
            pass

    _allowed = frozenset({
        'math', 'cmath', 'statistics', 'decimal', 'fractions', 'random', 'json',
        're', 'datetime', 'time', 'collections', 'itertools', 'functools',
        'string', 'operator', 'heapq', 'bisect', 'copy', 'enum',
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

    _str = _b.str
    _ImportError = _b.ImportError

    # Freeze private preloaded module table BEFORE wiping importlib / non-whitelisted modules!
    _preloaded_map = {}
    for _mname, _mobj in list(_sys.modules.items()):
        _mtop = _mname.split('.')[0]
        if (_mname in _allowed or _mtop in _allowed) and _mobj is not None:
            _preloaded_map[_mname] = _mobj

    # Pure-Python safe import reading ONLY from frozen `_preloaded_map` (ZERO reliance on importlib/_imp!)
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0 or not name:
            raise _ImportError(f"Blocked relative/empty import in Tier 2 sandbox: {name!r}")
        if name not in _preloaded_map:
            raise _ImportError(f"Blocked module in Tier 2 math sandbox: {name!r}")
        if fromlist:
            return _preloaded_map[name]
        top = name.split('.')[0]
        return _preloaded_map.get(top, _preloaded_map[name])

    _safe_builtins = {
        k: getattr(_b, k) for k in (
            'abs', 'all', 'any', 'ascii', 'bin', 'bool', 'bytearray', 'bytes',
            'callable', 'chr', 'classmethod', 'complex', 'dict', 'divmod',
            'enumerate', 'filter', 'float', 'format', 'frozenset', 'hash',
            'hex', 'int', 'isinstance', 'issubclass', 'iter', 'len', 'list',
            'map', 'max', 'min', 'next', 'object', 'oct', 'ord', 'pow', 'print',
            'property', 'range', 'repr', 'reversed', 'round', 'set', 'slice',
            'sorted', 'staticmethod', 'str', 'sum', 'super', 'tuple', 'type', 'zip',
            'Exception', 'ValueError', 'TypeError', 'KeyError', 'IndexError',
            'ZeroDivisionError', 'RuntimeError', 'StopIteration', 'ArithmeticError',
            'AssertionError', 'OverflowError', 'PermissionError', 'ImportError',
            'AttributeError', 'NameError', 'NotImplementedError', 'LookupError',
            '__build_class__',
        )
    }
    _safe_builtins['__import__'] = _safe_import

    # Safe stdlib-internal builtins dict (no open/exec/eval/compile/input/breakpoint/real __import__)
    _stdlib_builtins = dict(_safe_builtins)
    for _k in ('getattr', 'hasattr', 'setattr', 'delattr', 'dir', 'vars', 'id'):
        _stdlib_builtins[_k] = getattr(_b, _k)
    _safe_builtins_ns = _types.SimpleNamespace(**_stdlib_builtins)

    # Minimal read-only sys shim (zero executable/path/argv/_getframe/addaudithook)
    _safe_sys = _types.SimpleNamespace(
        modules=_preloaded_map,
        version_info=_sys.version_info,
        maxsize=_sys.maxsize,
        byteorder=_sys.byteorder,
        float_info=_sys.float_info,
        int_info=_sys.int_info,
        intern=_sys.intern,
    )

    # 1. Scrub EVERY non-whitelisted module's __dict__ BEFORE popping from sys.modules!
    #    Neutralizes `object.__subclasses__()` walks through `os._wrap_close.__init__.__globals__`,
    #    `_frozen_importlib_external.FileLoader.__init__.__globals__`, `io`, `winreg`, `nt`, `_imp`, etc.!
    for _mname, _mod in list(_sys.modules.items()):
        if _mod is None or _mname in _preloaded_map or _mname in ('sys', 'builtins'):
            continue
        _mdict = getattr(_mod, '__dict__', None)
        if isinstance(_mdict, dict):
            for _attr in list(_mdict.keys()):
                if _attr != '__name__':
                    try:
                        _mdict[_attr] = None
                    except Exception:
                        pass
        _sys.modules.pop(_mname, None)

    # Pop sys and builtins from sys.modules (print() & CPython exceptions still work natively)
    _sys.modules.pop('sys', None)
    _sys.modules.pop('builtins', None)

    # 2. Scrub EVERY remaining whitelisted module's __dict__
    for _mod in list(_preloaded_map.values()):
        _mdict = getattr(_mod, '__dict__', None)
        if not isinstance(_mdict, dict):
            continue
        if '__builtins__' in _mdict:
            _mdict['__builtins__'] = _stdlib_builtins
        for _attr, _val in list(_mdict.items()):
            if _val is _sys:
                _mdict[_attr] = _safe_sys
            elif _val is _b:
                _mdict[_attr] = _safe_builtins_ns
            elif isinstance(_val, _types.ModuleType):
                _vn = getattr(_val, '__name__', '')
                if _vn not in _preloaded_map:
                    _mdict[_attr] = None
            elif _attr in ('_os', '_urandom', '_imp', 'importlib', 'subprocess'):
                _mdict[_attr] = None

    # Scrub real sys metadata & import machinery
    try:
        _sys.executable = ''
        _sys.argv[:] = []
        _sys.path[:] = []
        _sys.meta_path[:] = []
        _sys.path_hooks[:] = []
        _sys.path_importer_cache.clear()
        if hasattr(_sys, 'orig_argv'):
            _sys.orig_argv[:] = []
    except Exception:
        pass

    # Strict DEFAULT-DENY PEP 578 audit allowlist:
    # - Unconditionally blocks ALL `import` events (blocks `_imp.create_dynamic('math._ctypes', ...)`!)
    # - Hard-exits via `_os._exit(126)` on any blocked event (immune to try/except & PEP 667!)
    _allowed_events = frozenset({
        'sys._getframemodulename',
        'sys.excepthook',
        'sys.unraisablehook',
        'builtins.id',
        'array.__new__',
    })

    _code_obj = _b.compile(_sys.stdin.read(), '<copper_sandbox>', 'exec')
    _exec = _b.exec
    _stdout = _sys.stdout
    _stderr = _sys.stderr
    _entry_done = [False]

    def _audit_hook(event, args):
        if event == 'exec' and not _entry_done[0] and args and args[0] is _code_obj:
            _entry_done[0] = True
            return
        if event in _allowed_events:
            return
        try:
            _stdout.flush()
        except Exception:
            pass
        try:
            _os_write(2, f"PermissionError: Blocked operation in Tier 2 sandbox: {_str(event)}\n".encode('utf-8', 'replace'))
        except Exception:
            pass
        _os_exit(126)

    def _run_and_exit():
        _rc = 0
        try:
            _exec(_code_obj, {'__builtins__': _safe_builtins, '__name__': '__main__'})
        except _b.BaseException as _exc:
            _rc = 1
            try:
                _stdout.flush()
            except Exception:
                pass
            try:
                _os_write(2, f"{_b.type(_exc).__name__}: {_str(_exc)}\n".encode('utf-8', 'replace'))
            except Exception:
                pass
        try:
            _stdout.flush()
            _stderr.flush()
        except Exception:
            pass
        _os_exit(_rc)

    _sys.addaudithook(_audit_hook)
    return _run_and_exit

_r = _bootstrap()
del _bootstrap
__builtins__ = {}
_r()
"""


def _attach_win32_memory_job(pid: int, max_mb: int = 256, max_processes: int = 1) -> Any:
    """Attach a Windows Job Object with strict per-process memory cap (256 MB), active process limit (1), & kill-on-close."""
    if os.name != "nt" or max_mb <= 0:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        k32 = ctypes.windll.kernel32
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        h_job = k32.CreateJobObjectW(None, None)
        if not h_job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_PROCESS_MEMORY (0x100) | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000)
        flags = 0x00000100 | 0x00002000
        if max_processes > 0:
            # JOB_OBJECT_LIMIT_ACTIVE_PROCESS (0x00000008): blocks child process spawning at kernel level!
            flags |= 0x00000008
            info.BasicLimitInformation.ActiveProcessLimit = int(max_processes)
        info.BasicLimitInformation.LimitFlags = flags
        info.ProcessMemoryLimit = int(max_mb) * 1024 * 1024
        ok_set = k32.SetInformationJobObject(h_job, 9, ctypes.byref(info), ctypes.sizeof(info))
        if not ok_set:
            k32.CloseHandle(h_job)
            return None
        # PROCESS_SET_QUOTA (0x100) | PROCESS_TERMINATE (0x001)
        h_proc = k32.OpenProcess(0x0101, False, int(pid))
        if not h_proc:
            k32.CloseHandle(h_job)
            return None
        try:
            ok_asgn = k32.AssignProcessToJobObject(h_job, h_proc)
            if not ok_asgn:
                k32.CloseHandle(h_job)
                return None
            return h_job
        finally:
            k32.CloseHandle(h_proc)
    except Exception:
        return None


def _close_win32_job(h_job: Any) -> None:
    if h_job and os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.windll.kernel32
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            k32.CloseHandle(h_job)
        except Exception:
            pass


def _kill_proc_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate a process and all its grandchildren reliably on Windows & POSIX."""
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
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
    env: dict[str, str] | None = None,
    memory_limit_mb: int = 0,
    require_win32_job: bool = False,
    max_output_bytes: int = 262_144,
) -> tuple[bool, int, str, str, bool]:
    """Run subprocess with full process-tree kill on timeout, OS memory cap (Win32 Job / POSIX RLIMIT_AS),
    and bounded stdout/stderr streaming (prevents parent-RAM amplification floods!)."""
    popen_kw: dict[str, Any] = {
        "cwd": cwd,
        "env": env,
        "stdin": subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if os.name == "nt":
        popen_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        popen_kw["start_new_session"] = True
        if memory_limit_mb > 0:
            cap_bytes = int(memory_limit_mb) * 1024 * 1024
            def _posix_limits() -> None:
                try:
                    import resource  # type: ignore
                    resource.setrlimit(resource.RLIMIT_AS, (cap_bytes, cap_bytes))
                except Exception:
                    pass
            popen_kw["preexec_fn"] = _posix_limits

    proc = subprocess.Popen(args, **popen_kw)
    h_job = _attach_win32_memory_job(proc.pid, memory_limit_mb, max_processes=1) if memory_limit_mb > 0 else None
    if os.name == "nt" and require_win32_job and memory_limit_mb > 0 and not h_job:
        _kill_proc_tree(proc)
        try:
            proc.wait(timeout=2)
        except Exception:
            pass
        return False, -1, "", "Sandbox aborted: failed to attach Win32 memory/process Job Object.", False

    out_buf = bytearray()
    err_buf = bytearray()
    overflowed = [False]

    def _drain_capped(stream: Any, target: bytearray) -> None:
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    break
                rem = max_output_bytes - len(target)
                if rem > 0:
                    target.extend(chunk[:rem])
                if len(target) >= max_output_bytes and len(chunk) > rem:
                    overflowed[0] = True
                    _kill_proc_tree(proc)
                    break
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    t_out = threading.Thread(target=_drain_capped, args=(proc.stdout, out_buf), daemon=True)
    t_err = threading.Thread(target=_drain_capped, args=(proc.stderr, err_buf), daemon=True)
    t_out.start()
    t_err.start()

    try:
        if stdin_text is not None and proc.stdin is not None:
            try:
                proc.stdin.write(stdin_text.encode("utf-8", errors="replace"))
            except Exception:
                pass
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
        proc.wait(timeout=timeout)
        t_out.join(timeout=1.5)
        t_err.join(timeout=1.5)
        out_str = out_buf.decode("utf-8", errors="replace")
        err_str = err_buf.decode("utf-8", errors="replace")
        if overflowed[0]:
            err_str = (err_str + f"\nOutput exceeded {max_output_bytes // 1024} KB safety cap; process terminated.").strip()
            return False, -1, out_str, err_str, False
        return (proc.returncode == 0), int(proc.returncode or 0), out_str, err_str, False
    except subprocess.TimeoutExpired:
        _kill_proc_tree(proc)
        try:
            proc.wait(timeout=2)
        except Exception:
            pass
        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)
        return False, -1, "", f"Timed out after {timeout}s.", True
    finally:
        _close_win32_job(h_job)


def _resolve_safe_public_ips(host: str, port: int) -> tuple[list[str], str]:
    """Resolve `host` and verify EVERY returned IP is strictly global (blocks loopback, RFC1918, CGNAT/Tailscale 100.64.0.0/10, link-local)."""
    h = (host or "").strip().lower().strip("[]")
    if not h or h in ("localhost", "localhost.localdomain") or h.endswith(".local"):
        return [], "Blocked local/loopback hostname."
    try:
        infos = socket.getaddrinfo(h, int(port), type=socket.SOCK_STREAM)
    except Exception as exc:
        return [], f"DNS resolution failed: {exc}"
    if not infos:
        return [], "Hostname resolved to no addresses."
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
                return [], f"Blocked non-global/private address ({ip_str})."
            if ip_str not in safe_ips:
                safe_ips.append(ip_str)
        except ValueError:
            return [], f"Invalid resolved IP: {ip_str}"
    return safe_ips, ""


def is_safe_public_url(url: str) -> tuple[bool, str]:
    """Verify URL uses http(s) and resolves ONLY to strictly public global IPs (anti-SSRF + anti-CGNAT)."""
    try:
        parsed = urllib.parse.urlparse((url or "").strip())
    except Exception:
        return False, "Malformed URL."
    if parsed.scheme not in ("http", "https"):
        return False, "URL must start with http:// or https://"
    host = (parsed.hostname or "").strip()
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    ips, err = _resolve_safe_public_ips(host, port)
    if err or not ips:
        return False, err or "No safe public IP resolved."
    return True, ""


class _SafeValidatingProxyHandler(socketserver.BaseRequestHandler):
    """Ephemeral localhost HTTP/CONNECT proxy that validates EVERY browser navigation, redirect,
    iframe, JS fetch, and IP literal against `_resolve_safe_public_ips` and pins the validated IP
    without losing any pipelined/buffered bytes."""

    def handle(self) -> None:
        conn = self.request
        conn.settimeout(12.0)
        try:
            # Read raw request header block directly from socket (zero buffered-byte loss, 64 KB cap!)
            raw_buf = bytearray()
            sep_idx = -1
            sep_len = 4
            while len(raw_buf) < 65536:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                raw_buf.extend(chunk)
                sep_idx = raw_buf.find(b"\r\n\r\n")
                if sep_idx >= 0:
                    sep_len = 4
                    break
                sep_idx = raw_buf.find(b"\n\n")
                if sep_idx >= 0:
                    sep_len = 2
                    break
            if sep_idx < 0:
                conn.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
                return

            head_bytes = bytes(raw_buf[:sep_idx])
            extra_body = bytes(raw_buf[sep_idx + sep_len:])
            lines = head_bytes.splitlines()
            if not lines or len(lines) > 128:
                conn.sendall(b"HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Length: 0\r\n\r\n")
                return

            parts = lines[0].decode("latin-1", errors="ignore").strip().split()
            if len(parts) < 3:
                return
            method, target, proto = parts[0].upper(), parts[1], parts[2]
            headers = lines[1:]

            if method == "CONNECT":
                if ":" in target and not target.startswith("["):
                    host, port_s = target.rsplit(":", 1)
                    port = int(port_s)
                else:
                    p_u = urllib.parse.urlsplit(f"//{target}")
                    host, port = (p_u.hostname or ""), int(p_u.port or 443)
                if port not in (80, 443):
                    conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                    return
                ips, err = _resolve_safe_public_ips(host, port)
                if err or not ips:
                    conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                    return
                upstream = socket.create_connection((ips[0], port), timeout=10.0)
                try:
                    conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    if extra_body:
                        upstream.sendall(extra_body)
                    self._relay(conn, upstream)
                finally:
                    try:
                        upstream.close()
                    except Exception:
                        pass
            else:
                parsed = urllib.parse.urlsplit(target)
                if parsed.scheme not in ("http", "https"):
                    conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                    return
                host = parsed.hostname or ""
                port = int(parsed.port or (443 if parsed.scheme == "https" else 80))
                if port not in (80, 443):
                    conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                    return
                ips, err = _resolve_safe_public_ips(host, port)
                if err or not ips:
                    conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                    return
                rel_path = parsed.path or "/"
                if parsed.query:
                    rel_path += "?" + parsed.query
                upstream = socket.create_connection((ips[0], port), timeout=10.0)
                try:
                    req_lines = [f"{method} {rel_path} {proto}\r\n".encode("latin-1")]
                    for h_ln in headers:
                        low_h = h_ln.lower()
                        if low_h.startswith(b"proxy-connection:") or low_h.startswith(b"connection:"):
                            continue
                        req_lines.append(h_ln + b"\r\n")
                    req_lines.append(b"Connection: close\r\n\r\n")
                    upstream.sendall(b"".join(req_lines))
                    if extra_body:
                        upstream.sendall(extra_body)
                    self._relay(conn, upstream)
                finally:
                    try:
                        upstream.close()
                    except Exception:
                        pass
        except Exception:
            try:
                conn.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            except Exception:
                pass

    @staticmethod
    def _relay(a: socket.socket, b: socket.socket) -> None:
        a.setblocking(False)
        b.setblocking(False)
        socks = [a, b]
        t_end = time.monotonic() + 14.0
        while socks and time.monotonic() < t_end:
            try:
                rlist, _, _ = select.select(socks, [], [], 0.5)
            except Exception:
                break
            if not rlist:
                continue
            for s in rlist:
                other = b if s is a else a
                try:
                    chunk = s.recv(16384)
                except Exception:
                    chunk = b""
                if not chunk:
                    return
                try:
                    other.settimeout(5.0)
                    other.sendall(chunk)
                    other.setblocking(False)
                except Exception:
                    return


class _LoopbackProxyTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class _EphemeralSafeProxy:
    def __init__(self) -> None:
        self._srv = _LoopbackProxyTCPServer(("127.0.0.1", 0), _SafeValidatingProxyHandler)
        self.port = int(self._srv.server_address[1])
        self._th = threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.15}, daemon=True)

    def __enter__(self) -> "_EphemeralSafeProxy":
        self._th.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        try:
            self._srv.shutdown()
            self._srv.server_close()
        except Exception:
            pass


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


def _active_monitor_bbox() -> tuple[int, int, int, int] | None:
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _R(ctypes.Structure):
            _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG), ("right", wintypes.LONG), ("bottom", wintypes.LONG)]

        class _MI(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", _R), ("rcWork", _R), ("dwFlags", wintypes.DWORD)]

        u32 = ctypes.windll.user32
        u32.GetForegroundWindow.restype = wintypes.HWND
        fg = u32.GetForegroundWindow()
        if not fg:
            return None
        u32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        u32.MonitorFromWindow.restype = wintypes.HANDLE
        hmon = u32.MonitorFromWindow(fg, 2)
        if not hmon:
            return None
        mi = _MI()
        mi.cbSize = ctypes.sizeof(_MI)
        u32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MI)]
        u32.GetMonitorInfoW.restype = wintypes.BOOL
        if u32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return (mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right, mi.rcMonitor.bottom)
    except Exception:
        pass
    return None


def capture_screen_data_url(max_dim: int = 1600, quality: int = 84) -> tuple[bool, str, str]:
    """Capture the active desktop monitor as a compact JPEG data URL for Native Vision."""
    try:
        from PIL import ImageGrab
    except Exception as exc:
        return False, "", f"Pillow ImageGrab unavailable: {exc}"
    try:
        bbox = _active_monitor_bbox()
        img = ImageGrab.grab(bbox=bbox, all_screens=True) if bbox else ImageGrab.grab(all_screens=False)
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
        p_env = dict(os.environ)
        p_env["PYTHONUTF8"] = "1"
        p_env["PYTHONIOENCODING"] = "utf-8"
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=p_env,
            timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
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
        "comfy_studio": {
            "tier": 2,
            "label": "ComfyUI Image & Video Studio",
            "icon": "🎨",
            "desc": "Let Copper trigger local Flux.1 images & Wan 2.1 videos via ComfyUI (auto-swaps VRAM).",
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
        self._comfy_trigger_fn: Callable[[dict[str, Any]], tuple[bool, str]] | None = None

    def set_comfy_handler(self, fn: Callable[[dict[str, Any]], tuple[bool, str]] | None) -> None:
        with self._lock:
            self._comfy_trigger_fn = fn

    def trigger_comfy_studio(self, mode: str, prompt: str) -> dict[str, Any]:
        with self._lock:
            if not self.tier2_enabled.get("comfy_studio", False):
                return {"ok": False, "error": "BLOCKED: ComfyUI Image & Video Studio toggle is OFF."}
            fn = self._comfy_trigger_fn
        clean_prompt = str(prompt or "").strip()[:1200]
        if not clean_prompt:
            return {"ok": False, "error": "Empty ComfyUI prompt."}
        if fn is None:
            return {"ok": False, "error": "ComfyUI Studio bridge is not wired in this session."}
        m = "video" if str(mode or "").lower() == "video" else "image"
        ok, msg = fn({"mode": m, "prompt": clean_prompt, "post_to_chat": True, "from_tool": True})
        return {"ok": bool(ok), "mode": m, "message": msg, **({} if ok else {"error": msg})}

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
            t2_count = sum(1 for k, m in self.TOOL_DEFS.items() if m.get("tier") == 2 and self.tier2_enabled.get(k))
            t3_count = sum(1 for k, m in self.TOOL_DEFS.items() if m.get("tier") == 3 and self.tier2_enabled.get(k))

        drafts: list[dict[str, Any]] = []
        if self.drafts_dir.is_dir():
            for f in sorted(self.drafts_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)[:12]:
                if f.is_file():
                    drafts.append({
                        "name": f.name,
                        "size_kb": round(f.stat().st_size / 1024.0, 1),
                        "mtime_cet": datetime.fromtimestamp(f.stat().st_mtime, CET).strftime("%Y-%m-%d %H:%M CET"),
                    })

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
        # Resolve real base Python interpreter (avoids Windows .venv shim launcher spawning a 2nd child
        # process, so kernel JOB_OBJECT_LIMIT_ACTIVE_PROCESS=1 strictly locks the actual interpreter!)
        base_py = getattr(sys, "_base_executable", "") or ""
        if not base_py or not Path(base_py).is_file():
            cand_py = Path(sys.base_prefix) / ("python.exe" if os.name == "nt" else "bin/python")
            base_py = str(cand_py) if cand_py.is_file() else sys.executable
        # Minimal scrubbed environment: zero host secrets, API keys, tokens, or user profile paths!
        clean_env: dict[str, str] = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        if os.name == "nt" and os.environ.get("SYSTEMROOT"):
            clean_env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        ok, rc, out, err, timed_out = _run_with_tree_timeout(
            [base_py, "-I", "-S", "-c", _SAFE_PY_WRAPPER],
            cwd=str(self.sandbox_dir),
            stdin_text=code,
            timeout=5,
            env=clean_env,
            memory_limit_mb=256,
            require_win32_job=True,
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
        shell_argv = ["powershell", "-NoProfile", "-Command", cmd] if os.name == "nt" else ["/bin/sh", "-c", cmd]
        ok, rc, out, err, timed_out = _run_with_tree_timeout(
            shell_argv,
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

        local_app = os.environ.get("LOCALAPPDATA") or ""
        edge_candidates = [
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        ]
        if local_app:
            edge_candidates += [
                str(Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe"),
                str(Path(local_app) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
            ]
        browser_exe = next((p for p in edge_candidates if Path(p).is_file()), "")
        if not browser_exe:
            for bin_name in ("msedge", "microsoft-edge", "google-chrome", "chromium", "chromium-browser", "chrome"):
                found_b = shutil.which(bin_name)
                if found_b:
                    browser_exe = found_b
                    break
        if not browser_exe:
            return {"ok": False, "error": "Headless Edge/Chrome/Chromium not found on this machine."}

        prof_dir = Path(tempfile.mkdtemp(prefix="copper_t3_browser_"))
        snap_png = prof_dir / "snap.png"
        try:
            # Route EVERY browser connection (redirects, JS fetches, iframes, IP literals, DNS rebinding)
            # through an ephemeral localhost validating proxy & block WebRTC/QUIC/direct-DNS proxy bypasses!
            with _EphemeralSafeProxy() as sproxy:
                proxy_args = [
                    f"--proxy-server=http://127.0.0.1:{sproxy.port}",
                    "--proxy-bypass-list=<-loopback>",
                    "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
                    "--disable-quic",
                    "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1",
                ]
                # 1. Render JS DOM with process-tree timeout guard
                ok_dom, rc_dom, html_raw, err_dom, timed_out = _run_with_tree_timeout(
                    [
                        browser_exe, "--headless=new", "--disable-gpu",
                        *proxy_args,
                        f"--user-data-dir={prof_dir}", "--virtual-time-budget=3000",
                        "--dump-dom", target,
                    ],
                    timeout=18,
                )
                if timed_out:
                    return {"ok": False, "error": "Browser page load timed out (18s)."}
                if not ok_dom and not html_raw.strip():
                    return {"ok": False, "error": f"Browser failed to load page (rc={rc_dom}): {(err_dom or '')[:220]}"}
                m_t = re.search(r"(?is)<title[^>]*>(.*?)</title>", html_raw)
                title = html_mod.unescape(re.sub(r"\s+", " ", m_t.group(1)).strip())[:140] if m_t else target
                cleaned = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", html_raw)
                txt = re.sub(r"<[^>]+>", " ", cleaned)
                txt = html_mod.unescape(re.sub(r"\s+", " ", txt).strip())[:5000]

                # 2. Capture fresh screenshot inside prof_dir (never reuses stale image!)
                shot_b64 = ""
                ok_shot, _, _, _, _ = _run_with_tree_timeout(
                    [
                        browser_exe, "--headless=new", "--disable-gpu",
                        *proxy_args,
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
            cf_on = self.tier2_enabled.get("comfy_studio", False)
            sh_on = self.tier2_enabled.get("shell_exec", False)
            br_on = self.tier2_enabled.get("browser_fetch", False)
            fw_on = self.tier2_enabled.get("file_write", False)

        if py_on:
            t2_lines.append('- Sandboxed Python (ON): emit `[TOOL:python]\\n<short python code using print(...)>\\n[/TOOL]` to calculate/verify math or data.')
        if dr_on:
            t2_lines.append('- Draft-Only Writer (ON): emit `[TOOL:draft filename="note.md"]\\n<draft text>\\n[/TOOL]` to save a draft into Copper/drafts/ for G to review.')
        if tm_on:
            t2_lines.append('- Local Timer (ON): emit `[TOOL:timer seconds="300" label="Check tea"]` to set a local countdown alert in Copper Desktop.')
        if cf_on:
            t2_lines.append('- ComfyUI Image & Video Studio (ON): emit `[TOOL:comfy_image prompt="<detailed vivid Flux prompt>"]` to generate an image, or `[TOOL:comfy_video prompt="<cinematic motion Wan 2.1 prompt>"]` to generate a short video. Note: rendering temporarily pauses your live brain to use the full GPU, then wakes you right back up.')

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
        """Parse and execute enabled `[TOOL:...]` tags in emission order.
        Single-pass tokenizer ignores markdown ```...``` examples OUTSIDE tool blocks while
        PRESERVING fenced code blocks legitimately written INSIDE `[TOOL:draft]`/`[TOOL:write_file]`/`[TOOL:python]`!"""
        src = assistant_text or ""
        token_re = re.compile(
            r"(?P<fence>```[\s\S]*?```)"
            r"|(?P<read_file>\[TOOL:read_file\s+path=(?P<rf_q>[\"'])(?P<rf_p>[^\"']+)(?P=rf_q)\s*\])"
            r"|(?P<python>\[TOOL:python\s*\]\s*(?P<py_body>[\s\S]*?)\s*\[/TOOL\])"
            r"|(?P<draft>\[TOOL:draft\s+filename=(?P<dr_q>[\"'])(?P<dr_fn>[^\"']+)(?P=dr_q)\s*\]\s*(?P<dr_body>[\s\S]*?)\s*\[/TOOL\])"
            r"|(?P<timer>\[TOOL:timer\s+(?P<tm_attrs>[^\]]+)\])"
            r"|(?P<comfy_img>\[TOOL:comfy_image\s+prompt=(?P<ci_q>[\"'])(?P<ci_p>[^\"']+)(?P=ci_q)\s*\])"
            r"|(?P<comfy_vid>\[TOOL:comfy_video\s+prompt=(?P<cv_q>[\"'])(?P<cv_p>[^\"']+)(?P=cv_q)\s*\])"
            r"|(?P<shell>\[TOOL:shell\s*\]\s*(?P<sh_body>[\s\S]*?)\s*\[/TOOL\])"
            r"|(?P<browse>\[TOOL:browse\s+url=(?P<br_q>[\"'])(?P<br_u>[^\"']+)(?P=br_q)\s*\])"
            r"|(?P<write_file>\[TOOL:write_file\s+path=(?P<wf_q>[\"'])(?P<wf_p>[^\"']+)(?P=wf_q)\s*\]\s*(?P<wf_body>[\s\S]*?)\s*\[/TOOL\])",
            flags=re.IGNORECASE,
        )
        matches: list[tuple[int, str, Any]] = []
        for m in token_re.finditer(src):
            if m.group("fence"):
                continue  # Ignore markdown code examples outside tool blocks
            elif m.group("read_file"):
                matches.append((m.start(), "read_file", m.group("rf_p").strip()))
            elif m.group("python"):
                matches.append((m.start(), "python_calc", m.group("py_body").strip()))
            elif m.group("draft"):
                matches.append((m.start(), "draft_writer", (m.group("dr_fn").strip(), m.group("dr_body"))))
            elif m.group("timer"):
                attrs = m.group("tm_attrs") or ""
                ms = re.search(r'seconds=(["\'])(\d+)\1', attrs, flags=re.IGNORECASE)
                if ms:
                    ml = re.search(r'label=(["\'])([^"\']*)\1', attrs, flags=re.IGNORECASE)
                    matches.append((m.start(), "timers", (int(ms.group(2)), ml.group(2) if ml else "Reminder")))
            elif m.group("comfy_img"):
                matches.append((m.start(), "comfy_image", m.group("ci_p").strip()))
            elif m.group("comfy_vid"):
                matches.append((m.start(), "comfy_video", m.group("cv_p").strip()))
            elif m.group("shell"):
                matches.append((m.start(), "shell_exec", m.group("sh_body").strip()))
            elif m.group("browse"):
                matches.append((m.start(), "browser_fetch", m.group("br_u").strip()))
            elif m.group("write_file"):
                matches.append((m.start(), "file_write", (m.group("wf_p").strip(), m.group("wf_body"))))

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
            elif kind == "comfy_image":
                results.append({"tool": kind, "arg": payload[:160], "result": self.trigger_comfy_studio("image", payload)})
            elif kind == "comfy_video":
                results.append({"tool": kind, "arg": payload[:160], "result": self.trigger_comfy_studio("video", payload)})
            elif kind == "shell_exec":
                results.append({"tool": kind, "arg": payload[:160], "result": self.run_shell_command(payload)})
            elif kind == "browser_fetch":
                results.append({"tool": kind, "arg": payload[:160], "result": self.browse_live_page(payload)})
            elif kind == "file_write":
                rel, body = payload
                results.append({"tool": kind, "arg": rel, "result": self.write_workspace_file(rel, body)})
        return results
