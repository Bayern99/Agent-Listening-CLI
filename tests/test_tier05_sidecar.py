"""Tests for decoupled Tier 0.5 HTTP sidecar integration and CRC selective routing."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import soundfile as sf

from agent_listening import cli, evidence, gemini, tasks

SCHEMA = json.loads(
    (Path(__file__).resolve().parents[1] / "src/agent_listening/evidence-1.schema.json").read_text()
)


def _write_tone(path: Path, freq: float = 440.0, dur_s: float = 2.0, sr: int = 16000) -> Path:
    t = np.linspace(0.0, dur_s, int(dur_s * sr), endpoint=False, dtype=np.float32)
    y = 0.2 * np.sin(2.0 * np.pi * freq * t)
    sf.write(str(path), y, sr, subtype="PCM_16")
    return path


class _MockSidecar:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.requests: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _MockSidecar:
        outer = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps(
                        {"ok": True, "engine_version": "tier05-test", "commercial_ok": True}
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_error(404)

            def do_POST(self) -> None:
                if self.path == "/v1/analyze":
                    n = int(self.headers.get("Content-Length") or 0)
                    req = json.loads(self.rfile.read(n).decode("utf-8"))
                    outer.requests.append(req)
                    body = json.dumps(outer.payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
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

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}"


def test_sidecar_probe_and_crc_accept_ask(tmp_path: Path) -> None:
    wav = _write_tone(tmp_path / "tone.wav")
    payload = {
        "latency_s": 0.12,
        "physical": {
            "engine_version": "tier05-ns-v1.0",
            "license": "Apache-2.0+MIT",
            "commercial_ok": True,
            "duration_s": 2.0,
            "pitch_contour": {"available": True, "net_delta_cents": 700.0},
            "western_key_forbidden": "C major",
        },
        "choice_decision": {
            "task_family": "pitch_contour",
            "aspect": "pitch",
            "probs": {"A": 0.02, "B": 0.01, "C": 0.95, "D": 0.02},
            "min_confidence": 0.70,
            "min_margin": 0.35,
            "detail": "Measured ascending pitch trajectory (+700 cents).",
        },
    }
    with _MockSidecar(payload) as srv:
        ok, info, detail = gemini.probe_sidecar(srv.url)
        assert ok and detail == "ok" and info["commercial_ok"] is True

        opts = tasks.Options(preset="hybrid", sidecar=srv.url, cache_dir=tmp_path / "cache")
        ev, code = tasks.ask(
            str(wav),
            "Which contour? A. Arch B. Inverted arch C. Ascending D. Descending",
            focus=None,
            contexts=(),
            options=opts,
        )
        assert code == 0
        assert ev.status == "complete"
        assert ev.answer == "C. Ascending"
        assert ev.producer is not None
        assert ev.producer.provider == "tier05-sidecar"
        assert ev.producer.usage == {
            "input_tokens": 0,
            "audio_tokens": 0,
            "output_tokens": 0,
            "thought_tokens": 0,
        }
        assert tasks.LIM_TIER05 in ev.limitations
        assert tasks.LIM_CONFORMAL_SELECTIVE in ev.limitations
        t05_m = [m for m in ev.measurements if m.kind == "tier05-events"]
        assert len(t05_m) == 1
        assert "western_key_forbidden" not in t05_m[0].result
        jsonschema.validate(evidence.to_json(ev), SCHEMA)


def test_sidecar_local_hear_and_doctor(tmp_path: Path) -> None:
    wav = _write_tone(tmp_path / "tone.wav")
    payload = {
        "latency_s": 0.15,
        "physical": {
            "engine_version": "tier05-ns-v1.0",
            "license": "Apache-2.0+MIT",
            "commercial_ok": True,
            "duration_s": 2.0,
            "beats": {"available": True, "pulse_regularity_score": 0.85},
            "tuning_physics": {"available": True, "circular_resultant_r": 0.32},
        },
        "hear_summary": "Steady pulse with non-100c tuning grid concentration.",
        "hear_claims": [
            {
                "text": "Beat regularity score 0.85 indicates steady pulse.",
                "aspect": "rhythm",
                "scale": "work",
                "loci": [{"start": 0.0, "end": 2.0}],
            },
            {
                "text": "Circular 100-cent resultant R=0.32 departs from equal 100-cent grid.",
                "aspect": "tuning",
                "scale": "work",
                "loci": [{"start": 0.0, "end": 2.0}],
            },
        ],
    }
    with _MockSidecar(payload) as srv:
        opts = tasks.Options(preset="local", sidecar=srv.url, cache_dir=tmp_path / "cache")
        ev, code = tasks.hear(str(wav), focus=None, contexts=(), options=opts)
        assert code == 0
        assert ev.status == "complete"
        assert ev.producer is not None and ev.producer.provider == "tier05-sidecar"
        assert len(ev.claims) >= 2
        assert all(c.status != "ungrounded" for c in ev.claims)
        jsonschema.validate(evidence.to_json(ev), SCHEMA)

        rc = cli.main(["doctor", "--preset", "local", "--sidecar", srv.url])
        assert rc == 0


def test_sidecar_unreachable_returns_none(tmp_path: Path) -> None:
    wav = _write_tone(tmp_path / "tone.wav")
    ok, _, _ = gemini.probe_sidecar("http://127.0.0.1:1", timeout_s=0.5)
    assert not ok
    res = gemini.extract_sidecar(base_url="http://127.0.0.1:1", audio_path=wav, task="ask", timeout_s=0.5)
    assert res is None


def test_local_sidecar_abstention_never_calls_cloud(tmp_path: Path) -> None:
    wav = _write_tone(tmp_path / "tone.wav")
    payload = {
        "latency_s": 0.05,
        "physical": {"engine_version": "tier05-ns-v1.0", "commercial_ok": True, "duration_s": 2.0},
        "choice_decision": None,
    }
    with _MockSidecar(payload) as srv:
        opts = tasks.Options(preset="local", sidecar=srv.url, cache_dir=tmp_path / "cache")
        ev, code = tasks.ask(
            str(wav),
            "Which sound source? A. Zither B. Flute C. Gongs D. Double reed",
            focus=None,
            contexts=(),
            options=opts,
        )
        assert code == 0
        assert ev.producer is None
        assert ev.status == "partial"
        assert tasks.LIM_TIER05 in ev.limitations
        jsonschema.validate(evidence.to_json(ev), SCHEMA)
