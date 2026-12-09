"""Tests for OpenAI-compatible multimodal transport, universal presets, and hybrid cascade."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import soundfile as sf

from agent_listening import gemini

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((ROOT / "src" / "agent_listening" / "evidence-1.schema.json").read_text())
SR = 44100


def _sine(path: Path, freq: float = 440.0, seconds: float = 1.5) -> Path:
    t = np.arange(int(seconds * SR)) / SR
    sig = (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), np.stack([sig, sig], axis=1), SR, subtype="PCM_16")
    return path


def _write_fake_gemini(tmp_path: Path, reply_payload: dict[str, Any], log_path: Path) -> Path:
    py_script = tmp_path / "fake_gemini.py"
    py_script.write_text(
        f"""import json, pathlib, sys
args = sys.argv[1:]
log_p = pathlib.Path({str(log_path)!r})
with log_p.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"argv": args}}) + "\\n")
if args == ["--version"]:
    print("gemini-api 0.4.6")
    raise SystemExit(0)
if args == ["whoami"]:
    print("Credentials:\\n  --api-key [env] AQ****")
    raise SystemExit(0)
_ = sys.stdin.read()
out = {{
    "id": "v1_cloud_1",
    "status": "completed",
    "steps": [{{
        "type": "model_output",
        "content": [{{"type": "text", "text": json.dumps({json.dumps(reply_payload)})}}],
    }}],
    "usage": {{"total_input_tokens": 900, "total_output_tokens": 120, "total_thought_tokens": 40}},
}}
print(json.dumps(out))
""",
        encoding="utf-8",
    )
    exe = tmp_path / "gemini-api"
    exe.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{py_script}" "$@"\n',
        encoding="utf-8",
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return exe


class _MockServer:
    def __init__(
        self,
        *,
        models: list[str] | None = None,
        reply_content: str = '{"summary":"local ok","answer":"A. Violin","claims":[]}',
        reject_input_audio: bool = False,
        reject_json_schema: bool = False,
        reject_all_response_format: bool = False,
        fail_chat: bool = False,
        decision_noul: float = 0.85,
        decision_choice_probs: dict[str, float] | None = None,
        require_bearer: str | None = None,
    ) -> None:
        self.models = models if models is not None else ["gemma-4-12b-it"]
        self.reply_content = reply_content
        self.reject_input_audio = reject_input_audio
        self.reject_json_schema = reject_json_schema
        self.reject_all_response_format = reject_all_response_format
        self.fail_chat = fail_chat
        self.decision_noul = decision_noul
        self.decision_choice_probs = decision_choice_probs
        self.require_bearer = require_bearer
        self.requests: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    @property
    def decisions_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1beta/decisions"

    def __enter__(self) -> _MockServer:
        outer = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    if (
                        outer.require_bearer
                        and self.headers.get("Authorization") != f"Bearer {outer.require_bearer}"
                    ):
                        self.send_error(401)
                        return
                    body = json.dumps({"data": [{"id": m} for m in outer.models]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_error(404)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n).decode("utf-8")
                body = json.loads(raw)
                outer.requests.append(
                    {"path": self.path, "body": body, "auth": self.headers.get("Authorization")}
                )
                if self.path == "/v1beta/decisions":
                    answers: dict[str, Any] = {}
                    for qid, qspec in (body.get("questions") or {}).items():
                        if qspec.get("type") == "choice" and outer.decision_choice_probs is not None:
                            answers[qid] = {"probabilities": outer.decision_choice_probs}
                        else:
                            answers[qid] = {"noul": outer.decision_noul}
                    resp = {"answers": answers, "usage": {"total_input_tokens": 300}}
                    data = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if self.path == "/v1/chat/completions":
                    if (
                        outer.require_bearer
                        and self.headers.get("Authorization") != f"Bearer {outer.require_bearer}"
                    ):
                        self.send_error(401)
                        return
                    if outer.fail_chat:
                        data = json.dumps({"error": "upstream down"}).encode("utf-8")
                        self.send_response(500)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    user_content = body["messages"][1]["content"]
                    if (
                        outer.reject_input_audio
                        and isinstance(user_content, list)
                        and any(p.get("type") == "input_audio" for p in user_content)
                    ):
                        err = json.dumps({"error": "unsupported content part type input_audio"}).encode()
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return
                    if outer.reject_all_response_format and "response_format" in body:
                        msg = "Grammar-based generation is not supported with --grammar-backend none"
                        err = json.dumps({"error": msg}).encode()
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return
                    if (
                        outer.reject_json_schema
                        and (body.get("response_format") or {}).get("type") == "json_schema"
                    ):
                        err = json.dumps({"error": "json_schema not supported"}).encode()
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return
                    resp = {
                        "id": "chatcmpl-local-1",
                        "model": body.get("model") or "gemma-4-12b-it",
                        "choices": [{"message": {"role": "assistant", "content": outer.reply_content}}],
                        "usage": {
                            "prompt_tokens": 420,
                            "completion_tokens": 55,
                            "prompt_tokens_details": {"audio_tokens": 200},
                            "completion_tokens_details": {"reasoning_tokens": 12},
                        },
                    }
                    data = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_error(404)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def _run_cli(argv: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "agent_listening", *argv],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _base_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(ROOT / "src"),
        "AGENT_LISTENING_CACHE": str(tmp_path / "cache"),
    }
    env.update(extra)
    return env


def test_openai_audio_mode_and_schema_negotiation_and_thinking_strip(tmp_path: Path) -> None:
    wav = _sine(tmp_path / "a.wav")
    reply_txt = '<think>internal reasoning</think>\n```json\n{"summary":"heard sine","claims":[]}\n```'
    with _MockServer(
        reply_content=reply_txt,
        reject_input_audio=True,
        reject_json_schema=True,
        require_bearer="secret-tok",
    ) as srv:
        rep = gemini.listen_openai(
            base_url=srv.base_url,
            model=None,
            thinking="low",
            system="sys",
            prompt="describe",
            audio=[wav],
            schema={"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
            api_key="secret-tok",
            audio_mode="auto",
        )
        assert rep.provider == "openai-compatible"
        assert rep.model == "gemma-4-12b-it"
        assert rep.schema_constrained is False
        assert rep.payload == {"summary": "heard sine", "claims": []}
        assert rep.usage == {
            "input_tokens": 420,
            "audio_tokens": 200,
            "output_tokens": 55,
            "thought_tokens": 12,
        }
        # Must have switched from input_audio -> audio_url and from json_schema -> json_object.
        chat_reqs = [r["body"] for r in srv.requests if r["path"] == "/v1/chat/completions"]
        assert chat_reqs[-1]["messages"][1]["content"][0]["type"] == "audio_url"
        assert chat_reqs[-1]["response_format"] == {"type": "json_object"}


def test_preset_local_strictly_zero_cloud_calls_and_doctor(tmp_path: Path) -> None:
    wav = _sine(tmp_path / "a.wav")
    cloud_log = tmp_path / "cloud.log"
    fake_cli = _write_fake_gemini(tmp_path, {"summary": "cloud", "claims": []}, cloud_log)
    local_json = json.dumps(
        {
            "summary": "steady sine tone",
            "claims": [
                {
                    "text": "steady mid-register sine tone",
                    "aspect": "timbre",
                    "scale": "work",
                    "loci": [{"clip": "A", "start": 0.0, "end": 1.5}],
                    "relation": "none",
                    "basis": "audio",
                    "confidence": "high",
                }
            ],
        }
    )
    with _MockServer(reply_content=local_json) as srv:
        env = _base_env(
            tmp_path,
            AGENT_LISTENING_GEMINI_API=str(fake_cli),
            GEMINI_API_KEY="should-not-be-called",
            AGENT_LISTENING_DECISIONS_URL=srv.decisions_url,
        )
        p = _run_cli(["hear", str(wav), "--preset", "local", "--endpoint", srv.base_url], env)
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        jsonschema.validate(ev, SCHEMA)
        assert ev["producer"]["provider"] == "openai-compatible"
        assert ev["producer"]["model"] == "gemma-4-12b-it"
        # Strictly zero cloud calls (neither gemini-api nor /v1beta/decisions).
        assert not cloud_log.exists()
        assert not any(r["path"] == "/v1beta/decisions" for r in srv.requests)

        # doctor --preset local succeeds even when gemini-api is missing.
        env_no_cloud = _base_env(tmp_path, AGENT_LISTENING_GEMINI_API="/nonexistent/gemini-api")
        doc_p = _run_cli(["doctor", "--preset", "local", "--endpoint", srv.base_url], env_no_cloud)
        assert doc_p.returncode == 0, doc_p.stdout + doc_p.stderr
        doc = json.loads(doc_p.stdout)
        assert doc["openai_endpoint"]["reachable"] is True
        assert doc["openai_endpoint"]["models"] == ["gemma-4-12b-it"]


def test_preset_local_requires_endpoint(tmp_path: Path) -> None:
    wav = _sine(tmp_path / "a.wav")
    p = _run_cli(["hear", str(wav), "--preset", "local"], _base_env(tmp_path))
    assert p.returncode == 2
    assert "endpoint" in p.stderr.lower()


def test_preset_hybrid_accepts_verified_local_and_escalates_on_verifier_reject(tmp_path: Path) -> None:
    wav = _sine(tmp_path / "a.wav")
    cloud_log = tmp_path / "cloud.log"
    cloud_payload = {
        "summary": "cloud escalated answer",
        "answer": "B. Clarinet",
        "claims": [
            {
                "text": "clarinet line",
                "aspect": "timbre",
                "scale": "work",
                "loci": [{"clip": "A", "start": 0.0, "end": 1.5}],
                "relation": "none",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    fake_cli = _write_fake_gemini(tmp_path, cloud_payload, cloud_log)
    local_payload = json.dumps(
        {
            "summary": "local draft",
            "answer": "A. Violin",
            "claims": [
                {
                    "text": "high bowed tone",
                    "aspect": "timbre",
                    "scale": "work",
                    "loci": [{"clip": "A", "start": 0.0, "end": 1.5}],
                    "relation": "none",
                    "basis": "audio",
                    "confidence": "high",
                }
            ],
        }
    )

    # Case 1: High verifier support + non-conflicting choice probs -> accept local at $0 Tier 2.
    with _MockServer(
        reply_content=local_payload,
        decision_noul=0.85,
        decision_choice_probs={"A": 0.45, "B": 0.35, "C": 0.10, "D": 0.10},
    ) as srv:
        env = _base_env(
            tmp_path,
            AGENT_LISTENING_GEMINI_API=str(fake_cli),
            GEMINI_API_KEY="test-key",
            AGENT_LISTENING_DECISIONS_URL=srv.decisions_url,
        )
        p = _run_cli(
            [
                "ask",
                str(wav),
                "Which instrument plays? A. Violin B. Clarinet C. Saxophone D. Bassoon",
                "--preset",
                "hybrid",
                "--endpoint",
                srv.base_url,
            ],
            env,
        )
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        jsonschema.validate(ev, SCHEMA)
        assert ev["answer"] == "A. Violin"
        assert ev["producer"]["provider"] == "hybrid"
        assert "HYBRID_LOCAL_ACCEPTED" in ev["limitations"]
        assert not cloud_log.exists()

    # Case 2: Verifier rejects local claims (noul=0.10 < 0.35) -> escalate to cloud Gemini.
    with _MockServer(
        reply_content=local_payload,
        decision_noul=0.10,
        decision_choice_probs={"A": 0.40, "B": 0.40, "C": 0.10, "D": 0.10},
    ) as srv:
        env = _base_env(
            tmp_path,
            AGENT_LISTENING_GEMINI_API=str(fake_cli),
            GEMINI_API_KEY="test-key",
            AGENT_LISTENING_DECISIONS_URL=srv.decisions_url,
        )
        p = _run_cli(
            [
                "ask",
                str(wav),
                "Which instrument plays? A. Violin B. Clarinet C. Saxophone D. Bassoon",
                "--preset",
                "hybrid",
                "--endpoint",
                srv.base_url,
            ],
            env,
        )
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        jsonschema.validate(ev, SCHEMA)
        assert ev["answer"] == "B. Clarinet"
        assert ev["producer"]["provider"] == "hybrid"
        assert any(lim.startswith("HYBRID_CLOUD_ESCALATED:") for lim in ev["limitations"])
        assert cloud_log.exists()


def test_preset_max_uses_lossless_transport_and_medium_thinking(tmp_path: Path) -> None:
    wav = _sine(tmp_path / "a.wav", seconds=2.0)
    cloud_log = tmp_path / "cloud.log"
    fake_cli = _write_fake_gemini(tmp_path, {"summary": "detailed", "claims": []}, cloud_log)
    env = _base_env(tmp_path, AGENT_LISTENING_GEMINI_API=str(fake_cli))
    p = _run_cli(["hear", str(wav), "--preset", "max"], env)
    assert p.returncode == 0, p.stderr
    ev = json.loads(p.stdout)
    jsonschema.validate(ev, SCHEMA)
    assert ev["producer"]["thinking"] == "medium"
    assert ev["transport"][0]["path"].endswith(".flac")
    assert ev["transport"][0]["sample_rate"] == SR


def test_investigate_dry_run_exposes_lossless_band_modulation(tmp_path: Path) -> None:
    t = np.arange(int(3.0 * SR)) / SR
    pulse = np.exp(-4.0 * ((t * 2.0) % 1.0))
    sig = (0.12 * pulse * np.sin(2 * np.pi * 60.0 * t) + 0.25 * np.sin(2 * np.pi * 180.0 * t)).astype(
        np.float32
    )
    wav = tmp_path / "sub.wav"
    sf.write(str(wav), np.stack([sig, sig], axis=1), SR, subtype="PCM_16")
    p = _run_cli(["investigate", str(wav), "--focus", "0-3", "--dry-run"], _base_env(tmp_path))
    assert p.returncode == 0, p.stderr
    assert "masked" not in p.stdout.lower()
    ev = json.loads(p.stdout)
    jsonschema.validate(ev, SCHEMA)
    spec = next(m for m in ev["measurements"] if m["kind"] == "spectrum")
    assert spec["result"]["band_voice_clarity"]["sub_bass"] == "articulated"
    assert any(c["id"] == "m_mod" and c["origin"] == "measurement" for c in ev["claims"])


def test_preset_hybrid_escalates_on_local_server_failure(tmp_path: Path) -> None:
    wav = _sine(tmp_path / "a.wav")
    cloud_log = tmp_path / "cloud.log"
    fake_cli = _write_fake_gemini(tmp_path, {"summary": "cloud fallback", "claims": []}, cloud_log)
    with _MockServer(fail_chat=True) as srv:
        env = _base_env(tmp_path, AGENT_LISTENING_GEMINI_API=str(fake_cli))
        p = _run_cli(["hear", str(wav), "--preset", "hybrid", "--endpoint", srv.base_url], env)
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        jsonschema.validate(ev, SCHEMA)
        assert ev["summary"] == "cloud fallback"
        assert any(lim.startswith("HYBRID_CLOUD_ESCALATED:") for lim in ev["limitations"])
        assert cloud_log.exists()


def test_preset_hybrid_cloud_only_skips_redundant_working_memory(tmp_path: Path) -> None:
    wav = _sine(tmp_path / "a.wav")
    cloud_log = tmp_path / "cloud.log"
    fake_cli = _write_fake_gemini(tmp_path, {"summary": "frugal cloud", "claims": []}, cloud_log)
    with _MockServer(decision_noul=0.9) as srv:
        env = _base_env(
            tmp_path,
            AGENT_LISTENING_GEMINI_API=str(fake_cli),
            GEMINI_API_KEY="test-key",
            AGENT_LISTENING_DECISIONS_URL=srv.decisions_url,
        )
        p = _run_cli(["hear", str(wav), "--preset", "hybrid"], env)
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        jsonschema.validate(ev, SCHEMA)
        assert ev["producer"]["thinking"] == "low"
        # Skipped redundant Tier 1-Pre working-memory call because acoustic_profile was available.
        assert not any(r["path"] == "/v1beta/decisions" for r in srv.requests)


def test_openai_falls_back_to_omitted_response_format_when_grammar_disabled(tmp_path: Path) -> None:
    wav = _sine(tmp_path / "a.wav")
    with _MockServer(
        reply_content='{"summary":"grammarless ok","claims":[]}',
        reject_all_response_format=True,
    ) as srv:
        rep = gemini.listen_openai(
            base_url=srv.base_url,
            model=None,
            thinking="low",
            system="sys",
            prompt="describe",
            audio=[wav],
            schema={"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
            audio_mode="auto",
        )
        assert rep.schema_constrained is False
        assert rep.payload == {"summary": "grammarless ok", "claims": []}
        chat_reqs = [r["body"] for r in srv.requests if r["path"] == "/v1/chat/completions"]
        assert "response_format" not in chat_reqs[-1]
