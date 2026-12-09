#!/usr/bin/env python3
"""Cross-run content-addressed Model Output Caching for eval/.

Caches raw provider replies keyed by canonical SHA-256 of request payloads and
audio bytes across all three transports used by `agent-listening`:
  1. `gemini-api` CLI `generate` invocations (CLI shim mode).
  2. `/v1beta/decisions` REST calls (localhost HTTP reverse proxy).
  3. OpenAI-compatible `/v1/chat/completions` endpoints (localhost HTTP reverse proxy).

Auth headers and API keys are never hashed into cache keys or persisted on disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

CACHE_FORMAT_VERSION = 1


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".cache-", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _append_stat(stats_path: Path | None, entry: dict[str, Any]) -> None:
    if stats_path is None:
        return
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n"
    fd = os.open(str(stats_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


def _extract_usage(body: dict[str, Any]) -> dict[str, int]:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return {"input_tokens": 0, "output_tokens": 0, "thought_tokens": 0}
    in_tok = int(usage.get("total_input_tokens") or usage.get("prompt_tokens") or 0)
    out_tok = int(usage.get("total_output_tokens") or usage.get("completion_tokens") or 0)
    th_tok = int(usage.get("total_thought_tokens") or 0)
    details = usage.get("completion_tokens_details")
    if th_tok == 0 and isinstance(details, dict):
        th_tok = int(details.get("reasoning_tokens") or 0)
    return {"input_tokens": in_tok, "output_tokens": out_tok, "thought_tokens": th_tok}


def cli_cache_key(argv: list[str], stdin_text: str) -> str | None:
    """Compute a content-addressed key for `gemini-api generate`, or None if uncacheable."""
    if not argv or argv[0] != "generate":
        return None
    model = ""
    system = ""
    prompt = ""
    inputs: list[str] = []
    flags: list[str] = []
    idx = 1
    while idx < len(argv):
        tok = argv[idx]
        if tok in ("-m", "--model") and idx + 1 < len(argv):
            model = argv[idx + 1]
            idx += 2
        elif tok == "--system" and idx + 1 < len(argv):
            system = argv[idx + 1]
            idx += 2
        elif tok in ("-i", "--input") and idx + 1 < len(argv):
            inputs.append(argv[idx + 1])
            idx += 2
        elif tok == "--body" and idx + 1 < len(argv):
            val = argv[idx + 1]
            if val != "@-":
                flags.append(f"--body={val}")
            idx += 2
        elif tok in ("-o", "--output-format") and idx + 1 < len(argv):
            flags.append(f"-o={argv[idx + 1]}")
            idx += 2
        elif tok.startswith("-"):
            flags.append(tok)
            idx += 1
        elif not prompt:
            prompt = tok
            idx += 1
        else:
            flags.append(tok)
            idx += 1

    hashed_inputs: list[dict[str, str]] = []
    for item in inputs:
        if item.startswith("files/"):
            return None
        p = Path(item)
        if not p.is_file():
            return None
        hashed_inputs.append({"ext": p.suffix.lower(), "sha256": _sha256_file(p)})

    body_norm: Any = stdin_text
    if stdin_text.strip():
        try:
            body_norm = json.loads(stdin_text)
        except json.JSONDecodeError:
            body_norm = stdin_text

    material = {
        "v": CACHE_FORMAT_VERSION,
        "kind": "gemini-cli-generate",
        "model": model,
        "system": system,
        "prompt": prompt,
        "inputs": hashed_inputs,
        "body": body_norm,
        "flags": sorted(flags),
    }
    raw = json.dumps(material, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return _sha256_bytes(raw)


def run_cli_shim(argv: list[str]) -> int:
    """Transparent caching wrapper for `gemini-api` subprocess invocations."""
    real_exe = os.environ.get("AGENT_LISTENING_EVAL_REAL_GEMINI_API", "gemini-api")
    cache_root = Path(os.environ.get("AGENT_LISTENING_EVAL_CACHE_DIR", ""))
    stats_env = os.environ.get("AGENT_LISTENING_EVAL_CACHE_STATS", "")
    stats_path = Path(stats_env) if stats_env else None
    stdin_text = sys.stdin.read() if not sys.stdin.isatty() else ""

    key = cli_cache_key(argv, stdin_text) if str(cache_root) else None
    if key is not None:
        entry_path = cache_root / "cli" / f"{key}.json"
        if entry_path.is_file():
            try:
                cached = json.loads(entry_path.read_text(encoding="utf-8"))
                if cached.get("v") == CACHE_FORMAT_VERSION and isinstance(cached.get("stdout"), str):
                    usage = cached.get("usage") or {}
                    _append_stat(
                        stats_path,
                        {
                            "transport": "gemini-cli",
                            "hit": True,
                            "key": key[:16],
                            "usage": usage,
                            "ts": round(time.time(), 3),
                        },
                    )
                    sys.stdout.write(cached["stdout"])
                    return 0
            except (OSError, json.JSONDecodeError):
                pass

    proc = subprocess.run(
        [real_exe, *argv],
        input=stdin_text if stdin_text else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and key is not None:
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            usage = _extract_usage(parsed)
            _atomic_write_json(
                cache_root / "cli" / f"{key}.json",
                {
                    "v": CACHE_FORMAT_VERSION,
                    "transport": "gemini-cli",
                    "key": key,
                    "stdout": proc.stdout,
                    "usage": usage,
                    "cached_at": round(time.time(), 3),
                },
            )
            _append_stat(
                stats_path,
                {
                    "transport": "gemini-cli",
                    "hit": False,
                    "key": key[:16],
                    "usage": usage,
                    "ts": round(time.time(), 3),
                },
            )
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    return proc.returncode


def http_cache_key(upstream_url: str, body_bytes: bytes) -> str:
    """Content-addressed cache key for JSON POST requests (excludes auth headers)."""
    try:
        parsed = json.loads(body_bytes.decode("utf-8"))
        canonical = json.dumps(parsed, sort_keys=True, ensure_ascii=False).encode("utf-8")
    except (UnicodeDecodeError, json.JSONDecodeError):
        canonical = body_bytes
    material = json.dumps(
        {
            "v": CACHE_FORMAT_VERSION,
            "kind": "http-post",
            "upstream": upstream_url,
            "body_sha256": _sha256_bytes(canonical),
        },
        sort_keys=True,
    ).encode("utf-8")
    return _sha256_bytes(material)


class CacheProxyServer:
    """Background localhost HTTP caching reverse proxy for Decisions & OpenAI endpoints."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        decisions_upstream: str = "https://generativelanguage.googleapis.com/v1beta/decisions",
        openai_upstream: str | None = None,
        stats_path: Path | None = None,
        timeout_s: float = 300.0,
    ) -> None:
        self.cache_dir = cache_dir
        self.decisions_upstream = decisions_upstream.rstrip("/")
        self.openai_upstream = openai_upstream.rstrip("/") if openai_upstream else None
        self.stats_path = stats_path
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._saved_in = 0
        self._saved_out = 0
        self._saved_th = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _record(self, transport: str, hit: bool, key: str, usage: dict[str, int]) -> None:
        with self._lock:
            if hit:
                self._hits += 1
                self._saved_in += int(usage.get("input_tokens") or 0)
                self._saved_out += int(usage.get("output_tokens") or 0)
                self._saved_th += int(usage.get("thought_tokens") or 0)
            else:
                self._misses += 1
        _append_stat(
            self.stats_path,
            {
                "transport": transport,
                "hit": hit,
                "key": key[:16],
                "usage": usage,
                "ts": round(time.time(), 3),
            },
        )

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "http_hits": self._hits,
                "http_misses": self._misses,
                "http_saved_input_tokens": self._saved_in,
                "http_saved_output_tokens": self._saved_out,
                "http_saved_thought_tokens": self._saved_th,
            }

    @property
    def port(self) -> int:
        assert self._server is not None
        return int(self._server.server_address[1])

    @property
    def decisions_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/decisions"

    @property
    def openai_base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/openai"

    def start(self) -> CacheProxyServer:
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def _resolve_upstream(self) -> tuple[str, str] | None:
                if self.path == "/decisions" or self.path.startswith("/decisions?"):
                    return ("decisions-http", outer.decisions_upstream)
                if self.path.startswith("/openai/"):
                    if not outer.openai_upstream:
                        return None
                    suffix = self.path[len("/openai") :]
                    base = outer.openai_upstream
                    if base.endswith("/v1") and suffix.startswith("/v1/"):
                        suffix = suffix[len("/v1") :]
                    return ("openai-http", base + suffix)
                return None

            def do_GET(self) -> None:
                if self.path == "/_cache/stats":
                    body = json.dumps(outer.stats()).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                resolved = self._resolve_upstream()
                if resolved is None:
                    self.send_error(404, "unknown route")
                    return
                _, target = resolved
                headers = {}
                for k in ("Authorization", "x-goog-api-key", "Accept"):
                    v = self.headers.get(k)
                    if v:
                        headers[k] = v
                req = urllib.request.Request(target, headers=headers, method="GET")
                try:
                    with urllib.request.urlopen(req, timeout=outer.timeout_s) as resp:
                        data = resp.read()
                        self.send_response(resp.status)
                        self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                except urllib.error.HTTPError as exc:
                    data = exc.read()
                    self.send_response(exc.code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)

            def do_POST(self) -> None:
                resolved = self._resolve_upstream()
                if resolved is None:
                    self.send_error(404, "unknown route")
                    return
                transport, target = resolved
                length = int(self.headers.get("Content-Length") or 0)
                body_bytes = self.rfile.read(length) if length > 0 else b""
                key = http_cache_key(target, body_bytes)
                entry_path = outer.cache_dir / "http" / f"{key}.json"
                if entry_path.is_file():
                    try:
                        cached = json.loads(entry_path.read_text(encoding="utf-8"))
                        if cached.get("v") == CACHE_FORMAT_VERSION and isinstance(cached.get("body"), str):
                            raw = cached["body"].encode("utf-8")
                            outer._record(transport, True, key, cached.get("usage") or {})
                            self.send_response(200)
                            self.send_header("Content-Type", "application/json")
                            self.send_header("X-Eval-Cache", "HIT")
                            self.send_header("Content-Length", str(len(raw)))
                            self.end_headers()
                            self.wfile.write(raw)
                            return
                    except (OSError, json.JSONDecodeError):
                        pass

                headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
                for k in ("Authorization", "x-goog-api-key", "Accept"):
                    v = self.headers.get(k)
                    if v:
                        headers[k] = v
                req = urllib.request.Request(target, data=body_bytes, headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=outer.timeout_s) as resp:
                        raw = resp.read()
                        status = resp.status
                except urllib.error.HTTPError as exc:
                    raw = exc.read()
                    self.send_response(exc.code)
                    self.send_header("Content-Type", exc.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                if status == 200:
                    try:
                        text = raw.decode("utf-8")
                        parsed = json.loads(text)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        parsed = None
                    if isinstance(parsed, dict):
                        usage = _extract_usage(parsed)
                        _atomic_write_json(
                            entry_path,
                            {
                                "v": CACHE_FORMAT_VERSION,
                                "transport": transport,
                                "key": key,
                                "upstream": target,
                                "body": text,
                                "usage": usage,
                                "cached_at": round(time.time(), 3),
                            },
                        )
                        outer._record(transport, False, key, usage)

                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-Eval-Cache", "MISS")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def summarize_stats_ledger(stats_path: Path) -> dict[str, Any]:
    """Aggregate hits, misses, and saved tokens across CLI and HTTP transports."""
    by_transport: dict[str, dict[str, int]] = {}
    totals = {
        "hits": 0,
        "misses": 0,
        "upstream_calls": 0,
        "saved_input_tokens": 0,
        "saved_output_tokens": 0,
        "saved_thought_tokens": 0,
        "live_input_tokens": 0,
        "live_output_tokens": 0,
        "live_thought_tokens": 0,
    }
    if stats_path.is_file():
        for line in stats_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tr = str(row.get("transport") or "unknown")
            hit = bool(row.get("hit"))
            u = row.get("usage") or {}
            in_t = int(u.get("input_tokens") or 0)
            out_t = int(u.get("output_tokens") or 0)
            th_t = int(u.get("thought_tokens") or 0)
            bucket = by_transport.setdefault(tr, {"hits": 0, "misses": 0})
            if hit:
                bucket["hits"] += 1
                totals["hits"] += 1
                totals["saved_input_tokens"] += in_t
                totals["saved_output_tokens"] += out_t
                totals["saved_thought_tokens"] += th_t
            else:
                bucket["misses"] += 1
                totals["misses"] += 1
                totals["upstream_calls"] += 1
                totals["live_input_tokens"] += in_t
                totals["live_output_tokens"] += out_t
                totals["live_thought_tokens"] += th_t
    return {"totals": totals, "by_transport": by_transport}


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--cli-shim":
        raise SystemExit(run_cli_shim(sys.argv[2:]))
    raise SystemExit(run_cli_shim(sys.argv[1:]))


if __name__ == "__main__":
    main()
