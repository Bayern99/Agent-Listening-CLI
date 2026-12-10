"""Unit tests for cross-run Model Output Caching (`eval/cache_proxy.py`) and 12-case canary."""

from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cache_proxy
import canary
import corpus


def _write_fake_gemini_cli(tmp_path: Path, counter_file: Path) -> Path:
    py_script = tmp_path / "fake-gemini-api.py"
    py_script.write_text(
        f"""import json, pathlib, sys
args = sys.argv[1:]
if args == ["--version"]:
    print("gemini-api 0.4.6")
    raise SystemExit(0)
if args == ["whoami"]:
    print("Credentials:\\n  --api-key [env] AQ****")
    raise SystemExit(0)
counter = pathlib.Path({str(counter_file)!r})
n = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(n + 1))
stdin_txt = sys.stdin.read()
out = {{
    "id": f"v1_call_{{n + 1}}",
    "status": "completed",
    "steps": [{{
        "type": "model_output",
        "content": [{{"type": "text", "text": json.dumps({{"summary": "ok", "claims": []}})}}],
    }}],
    "usage": {{
        "total_input_tokens": 1200,
        "total_output_tokens": 150,
        "total_thought_tokens": 80,
    }},
}}
print(json.dumps(out))
""",
        encoding="utf-8",
    )
    script = tmp_path / "fake-gemini-api"
    script.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(py_script))} "$@"\n',
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def test_cli_cache_replay_zero_upstream_calls(tmp_path: Path) -> None:
    counter_file = tmp_path / "calls.txt"
    fake_cli = _write_fake_gemini_cli(tmp_path, counter_file)
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"FAKE-AUDIO-BYTES-1")
    cache_dir = tmp_path / "cache"
    ledger = tmp_path / "ledger.jsonl"

    env = dict(os.environ)
    env["AGENT_LISTENING_EVAL_REAL_GEMINI_API"] = str(fake_cli)
    env["AGENT_LISTENING_EVAL_CACHE_DIR"] = str(cache_dir)
    env["AGENT_LISTENING_EVAL_CACHE_STATS"] = str(ledger)

    cmd = [
        sys.executable,
        str(Path(__file__).parent / "cache_proxy.py"),
        "--cli-shim",
        "generate",
        "describe",
        "-m",
        "gemini-4-hydrogen",
        "--system",
        "sys",
        "-i",
        str(audio),
        "--body",
        "@-",
        "--stream=false",
        "-o",
        "json",
        "--agent-mode",
    ]
    body = json.dumps({"generation_config": {"thinking_level": "low"}})

    r1 = subprocess.run(cmd, input=body, env=env, capture_output=True, text=True, check=True)
    assert counter_file.read_text() == "1"

    # Second run with identical audio + prompt + body must replay at 0 upstream calls.
    r2 = subprocess.run(cmd, input=body, env=env, capture_output=True, text=True, check=True)
    assert r2.stdout == r1.stdout
    assert counter_file.read_text() == "1"

    # Mutating audio bytes invalidates cache key.
    audio.write_bytes(b"FAKE-AUDIO-BYTES-2")
    r3 = subprocess.run(cmd, input=body, env=env, capture_output=True, text=True, check=True)
    assert counter_file.read_text() == "2"
    assert json.loads(r3.stdout)["id"] == "v1_call_2"

    summary = cache_proxy.summarize_stats_ledger(ledger)
    assert summary["totals"]["hits"] == 1
    assert summary["totals"]["misses"] == 2
    assert summary["totals"]["saved_input_tokens"] == 1200
    assert summary["totals"]["saved_output_tokens"] == 150
    assert summary["totals"]["saved_thought_tokens"] == 80


def test_http_cache_proxy_decisions_and_openai(tmp_path: Path) -> None:
    calls = {"decisions": 0, "openai": 0}

    class _Upstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(n)
            if self.path == "/v1beta/decisions":
                calls["decisions"] += 1
                resp = {
                    "answers": {"q": {"noul": 0.9}},
                    "usage": {"total_input_tokens": 500},
                }
            elif self.path == "/v1/chat/completions":
                calls["openai"] += 1
                resp = {
                    "id": f"chatcmpl-{calls['openai']}",
                    "choices": [{"message": {"role": "assistant", "content": '{"summary":"s","claims":[]}'}}],
                    "usage": {"prompt_tokens": 800, "completion_tokens": 60},
                }
            else:
                self.send_error(404)
                return
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    up = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    up_port = up.server_address[1]
    t = threading.Thread(target=up.serve_forever, daemon=True)
    t.start()

    ledger = tmp_path / "http-ledger.jsonl"
    proxy = cache_proxy.CacheProxyServer(
        cache_dir=tmp_path / "cache",
        decisions_upstream=f"http://127.0.0.1:{up_port}/v1beta/decisions",
        openai_upstream=f"http://127.0.0.1:{up_port}",
        stats_path=ledger,
    ).start()
    try:
        dec_body = json.dumps({"model": "gemini-decision-1", "questions": {"q": {"type": "noul"}}}).encode()
        for api_key in ("KEY-ONE", "KEY-TWO"):
            req = urllib.request.Request(
                proxy.decisions_url,
                data=dec_body,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                assert json.loads(resp.read())["answers"]["q"]["noul"] == 0.9
        # Different API key must still hit the same content-addressed entry.
        assert calls["decisions"] == 1

        oa_body = json.dumps(
            {"model": "gemma-4-12b", "messages": [{"role": "user", "content": "hi"}]}
        ).encode()
        for _ in range(2):
            req = urllib.request.Request(
                f"{proxy.openai_base_url}/v1/chat/completions",
                data=oa_body,
                headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                assert json.loads(resp.read())["id"] == "chatcmpl-1"
        assert calls["openai"] == 1

        summary = cache_proxy.summarize_stats_ledger(ledger)
        assert summary["totals"]["hits"] == 2
        assert summary["totals"]["misses"] == 2
        assert summary["totals"]["saved_input_tokens"] == 1300
    finally:
        proxy.stop()
        up.shutdown()
        up.server_close()


def test_canary_strictly_pilot_and_futility_gate(tmp_path: Path) -> None:
    all_cases = corpus.cases()
    jobs = canary.canary_jobs(all_cases)
    assert len(jobs) == 12
    assert all(case["split"] == "pilot" for case, _ in jobs)

    # Empty run directory must stop for futility immediately.
    rep_empty = canary.evaluate_canary(tmp_path, all_cases)
    assert rep_empty["verdict"] == "stop-futility"
    assert "schema-valid-docs" in rep_empty["failed_bounds"]

    # Real pilot-boost-v2final run (if present locally) must pass Stage-1 canary cleanly.
    pilot_ref = Path.home() / ".cache" / "agent-listening-eval" / "runs" / "pilot-boost-v2final"
    if pilot_ref.is_dir():
        rep_pilot = canary.evaluate_canary(pilot_ref, all_cases)
        assert rep_pilot["verdict"] == "advance", rep_pilot
        assert rep_pilot["valid_docs"] == 12
