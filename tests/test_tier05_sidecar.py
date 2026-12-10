"""Tests for decoupled Tier 0.5 HTTP sidecar integration and CRC selective routing."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pytest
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


def _load_tier05_server(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Import sidecar/tier05_server.py pure decision/claim helpers without requiring GPU/torch."""
    stub = types.ModuleType("tier05_engine")
    stub.ENGINE_VERSION = "tier05-ns-v1.0"  # type: ignore[attr-defined]
    stub.LICENSE_TAG = "commercial-safe"  # type: ignore[attr-defined]
    stub.Tier05Engine = object  # type: ignore[attr-defined]

    def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
        x = np.asarray(logits, dtype=np.float64) / max(temp, 1e-4)
        x = x - np.max(x)
        e = np.exp(x)
        return e / np.sum(e)

    stub._softmax = _softmax  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tier05_engine", stub)
    srv_path = Path(__file__).resolve().parents[1] / "sidecar" / "tier05_server.py"
    spec = importlib.util.spec_from_file_location("_tier05_server_testmod", srv_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sidecar_decision_abstains_on_missing_registers_and_separates_chord_polyphony(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    srv = _load_tier05_server(monkeypatch)
    crc = json.loads((Path(__file__).resolve().parents[1] / "sidecar" / "crc_calibration.json").read_text())
    assert crc["risk_guarantee"] is False
    assert crc["threshold_basis"] == "heuristic_pilot_checked"
    assert crc["calibrated_on_serving_planner"] is False
    assert set(crc["unobserved_families"]) == {"entry_order", "texture", "motif_return"}

    # 1. Single 440 Hz register (low/high missing) must abstain on 3-register entry order
    q_entry = (
        "What is the register order of the entries? "
        "A. Low, middle, high. B. High, middle, low. C. All three together."
    )
    phys_one_reg = {
        "duration_s": 8.0,
        "offset_s": 0.0,
        "polyphony": {
            "available": True,
            "local_start_s": 0.0,
            "local_end_s": 8.0,
            "n_notes": 13,
            "register_entries_s": {"low": None, "mid": 0.25, "high": None},
            "register_entry_order": ["mid"],
            "entry_spread_s": None,
            "pitch_span_cents": 0.0,
        },
    }
    assert srv._build_choice_decision(q_entry, phys_one_reg, crc) is None

    # 2. Single chordal synth (1 grouped track, 3 concurrent chord pitches):
    #    - "How many instruments?" selects A (1 instrument), never C (3 instruments)
    #    - "How many voices?" abstains (chord polyphony != independent voices)
    q_inst = (
        "How many instruments are playing in the fullest texture? "
        "A. 1 instrument. B. 2 instruments. C. 3 instruments. D. 4 instruments."
    )
    q_voice = (
        "How many voices are playing in the fullest texture? "
        "A. 1 voice. B. 2 voices. C. 3 voices. D. 4 voices."
    )
    phys_chord = {
        "duration_s": 8.0,
        "offset_s": 0.0,
        "polyphony": {
            "available": True,
            "local_start_s": 0.0,
            "local_end_s": 8.0,
            "grouper_used": True,
            "n_notes": 39,
            "max_concurrent": 3,
            "p95_concurrent": 3.0,
            "p90_concurrent": 3.0,
            "distinct_tracks": 1,
            "source_count": 1,
            "p95_concurrent_tracks": 1.0,
            "p90_concurrent_tracks": 1.0,
            "chord_synchrony_frac": 1.0,
            "pitch_span_cents": 700.0,
        },
    }
    dec_inst = srv._build_choice_decision(q_inst, phys_chord, crc)
    assert dec_inst is not None
    assert max(dec_inst["probs"], key=dec_inst["probs"].get) == "A"
    assert dec_inst["risk_guarantee"] is False
    assert dec_inst["threshold_basis"] == "heuristic_pilot_checked"
    assert dec_inst["start_s"] == 0.0 and dec_inst["end_s"] == 8.0
    assert srv._build_choice_decision(q_voice, phys_chord, crc) is None

    # 3. Four grouped tracks matching 4-note polyphony selects D (4 instruments);
    #    conflicting grouped count vs non-chordal polyphony abstains.
    phys_quartet = {
        "duration_s": 30.0,
        "offset_s": 0.0,
        "polyphony": {
            "available": True,
            "local_start_s": 0.0,
            "local_end_s": 30.0,
            "grouper_used": True,
            "n_notes": 200,
            "max_concurrent": 4,
            "p95_concurrent": 4.0,
            "p90_concurrent": 4.0,
            "distinct_tracks": 4,
            "source_count": 4,
            "p95_concurrent_tracks": 4.0,
            "p90_concurrent_tracks": 4.0,
            "chord_synchrony_frac": 0.2,
            "pitch_span_cents": 2800.0,
        },
    }
    dec_q = srv._build_choice_decision(q_inst, phys_quartet, crc)
    assert dec_q is not None and max(dec_q["probs"], key=dec_q["probs"].get) == "D"

    phys_conflict = {
        "duration_s": 30.0,
        "offset_s": 0.0,
        "polyphony": {**phys_quartet["polyphony"], "source_count": 3, "p95_concurrent_tracks": 3.0},
    }
    assert srv._build_choice_decision(q_inst, phys_conflict, crc) is None

    # 4. Silence produces unavailable beats -> abstains on pulse and emits zero hear claims
    q_pulse = "Does this clip have a steady pulse? A. Yes, steady pulse. B. No, free rhythm."
    phys_sil = {
        "duration_s": 8.0,
        "offset_s": 0.0,
        "polyphony": {"available": False},
        "beats": {"available": False, "has_signal": False, "beat_count": 0},
        "tuning_physics": {"available": False},
        "motif_recurrence": {"available": False},
    }
    assert srv._build_choice_decision(q_pulse, phys_sil, crc) is None
    assert srv._build_hear_claims(phys_sil) == ([], "")


def test_sidecar_per_extractor_coverage_and_focus_single_shift(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    srv = _load_tier05_server(monkeypatch)
    # 75 s recording: AMT covered 0-60 s, beats/tuning covered active window 11.25-56.25 s
    phys_long = {
        "engine_version": "tier05-ns-v1.0",
        "license": "Apache-2.0+MIT",
        "commercial_ok": True,
        "duration_s": 75.0,
        "offset_s": 0.0,
        "polyphony": {
            "available": True,
            "local_start_s": 0.0,
            "local_end_s": 60.0,
            "analyzed_start_s": 0.0,
            "analyzed_end_s": 60.0,
            "n_notes": 36,
            "p90_concurrent": 1.0,
            "max_concurrent": 1,
            "register_entries_s": {"low": 0.25, "mid": 0.8, "high": 1.35},
            "tracks": [
                {
                    "median_pitch_hz": 440.0,
                    "p10_pitch_hz": 220.0,
                    "p90_pitch_hz": 660.0,
                    "first_onset_s": 0.25,
                    "median_duration_s": 0.4,
                }
            ],
        },
        "beats": {
            "available": True,
            "has_signal": True,
            "local_start_s": 11.25,
            "local_end_s": 56.25,
            "analyzed_start_s": 11.25,
            "analyzed_end_s": 56.25,
            "pulse_regularity_score": 1.0,
            "ioi_median_s": 0.5,
            "ioi_cv": 0.0,
            "autocorr_periodicity": 0.88,
        },
        "tuning_physics": {
            "available": True,
            "local_start_s": 11.25,
            "local_end_s": 56.25,
            "analyzed_start_s": 11.25,
            "analyzed_end_s": 56.25,
            "circular_resultant_r": 0.94,
            "median_grid_dev_cents": 3.4,
            "ref_offset_cents": -1.4,
        },
        "motif_recurrence": {
            "available": True,
            "local_start_s": 0.0,
            "local_end_s": 60.0,
            "analyzed_start_s": 0.0,
            "analyzed_end_s": 60.0,
            "opening_window_s": [0.25, 5.55],
            "motif_returns": [
                {
                    "start_s": 0.2,
                    "end_s": 5.5,
                    "transform": "opening",
                    "normal_corr": 1.0,
                    "inverted_corr": -1.0,
                },
                {
                    "start_s": 44.3,
                    "end_s": 49.6,
                    "transform": "transposed",
                    "normal_corr": 0.79,
                    "inverted_corr": -0.79,
                },
            ],
        },
    }
    claims_long, _summary_long = srv._build_hear_claims(phys_long)
    by_aspect = {c["aspect"]: c for c in claims_long}
    assert by_aspect["texture"]["loci"] == [{"start": 0.0, "end": 60.0}]
    assert by_aspect["rhythm"]["loci"] == [{"start": 11.25, "end": 56.25}]
    assert by_aspect["tuning"]["loci"] == [{"start": 11.25, "end": 56.25}]
    assert by_aspect["motif"]["loci"] == [{"start": 0.25, "end": 5.55}, {"start": 44.3, "end": 49.6}]

    # Non-zero focus (92-125 s): sidecar emits excerpt-relative [0..33], tasks.hear shifts once to [92..125]
    phys_foc = {
        "engine_version": "tier05-ns-v1.0",
        "license": "Apache-2.0+MIT",
        "commercial_ok": True,
        "duration_s": 33.0,
        "offset_s": 92.0,
        "motif_recurrence": {
            "available": True,
            "local_start_s": 0.0,
            "local_end_s": 33.0,
            "analyzed_start_s": 92.0,
            "analyzed_end_s": 125.0,
            "opening_window_s": [92.0, 100.0],
            "motif_returns": [
                {
                    "start_s": 92.1,
                    "end_s": 100.1,
                    "transform": "opening",
                    "normal_corr": 0.93,
                    "inverted_corr": -0.93,
                },
                {
                    "start_s": 103.0,
                    "end_s": 111.0,
                    "transform": "inverted",
                    "normal_corr": -0.75,
                    "inverted_corr": 0.75,
                },
            ],
        },
    }
    claims_foc, summary_foc = srv._build_hear_claims(phys_foc)
    assert claims_foc[0]["loci"] == [{"start": 0.0, "end": 8.0}, {"start": 11.0, "end": 19.0}]

    wav130 = _write_tone(tmp_path / "long130.wav", dur_s=130.0, sr=8000)
    payload_foc = {
        "latency_s": 0.1,
        "physical": phys_foc,
        "hear_claims": claims_foc,
        "hear_summary": summary_foc,
    }
    with _MockSidecar(payload_foc) as mock_srv:
        opts = tasks.Options(preset="host", sidecar=mock_srv.url, cache_dir=tmp_path / "cache")
        ev, code = tasks.hear(str(wav130), focus=(92.0, 125.0), contexts=(), options=opts)
        assert code == 0 and ev.status == "complete"
        t05_c = next(c for c in ev.claims if c.id == "t05_h0")
        assert [(loc.start, loc.end) for loc in t05_c.loci] == [(92.0, 100.0), (103.0, 111.0)]
        jsonschema.validate(evidence.to_json(ev), SCHEMA)

    # Degraded host path: digital silence with sidecar returning empty claims defers (never completes falsely)
    sil_wav = tmp_path / "sil8.wav"
    sf.write(str(sil_wav), np.zeros(8 * 8000, dtype=np.float32), 8000, subtype="PCM_16")
    payload_sil = {
        "latency_s": 0.05,
        "physical": {
            "engine_version": "tier05-ns-v1.0",
            "commercial_ok": True,
            "duration_s": 8.0,
            "offset_s": 0.0,
        },
        "hear_claims": [],
        "hear_summary": "",
    }
    with _MockSidecar(payload_sil) as mock_sil:
        opts_h = tasks.Options(preset="host", sidecar=mock_sil.url, cache_dir=tmp_path / "cache_sil")
        ev_sil, code_sil = tasks.hear(str(sil_wav), focus=None, contexts=(), options=opts_h)
        assert code_sil == 0 and ev_sil.status == "partial"
        assert not ev_sil.claims
        jsonschema.validate(evidence.to_json(ev_sil), SCHEMA)

    # No sidecar degraded path remains valid
    opts_none = tasks.Options(preset="host", sidecar=None, cache_dir=tmp_path / "cache_none")
    ev_none, code_none = tasks.hear(str(wav130), focus=(2.0, 4.0), contexts=(), options=opts_none)
    assert code_none == 0 and ev_none.status == "partial"
    assert not any(m.kind == "tier05-events" for m in ev_none.measurements)
    jsonschema.validate(evidence.to_json(ev_none), SCHEMA)


def test_sidecar_motif_without_opening_and_upper_stream_locus_coverage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Motif hear claims keep first recurrence without opening; upper stream cites full supporting span."""
    srv = _load_tier05_server(monkeypatch)

    # 1. Motif returns WITHOUT opening entry (e.g. motif starts at 0.0 s and recurs at 13.0 s)
    phys_no_open = {
        "duration_s": 24.0,
        "offset_s": 0.0,
        "motif_recurrence": {
            "available": True,
            "local_start_s": 0.0,
            "local_end_s": 24.0,
            "opening_window_s": [0.0, 6.35],
            "total_occurrences": 2,
            "motif_returns": [
                {
                    "start_s": 13.0,
                    "end_s": 19.35,
                    "transform": "unchanged",
                    "normal_corr": 0.965,
                    "inverted_corr": -0.965,
                }
            ],
        },
    }
    claims_no_open, _ = srv._build_hear_claims(phys_no_open)
    assert len(claims_no_open) == 1
    assert claims_no_open[0]["aspect"] == "motif"
    assert claims_no_open[0]["loci"] == [{"start": 0.0, "end": 6.35}, {"start": 13.0, "end": 19.35}]

    # Legacy profile with untagged opening entry at opening_window_s[0] skips opening, keeps return
    phys_legacy_open = {
        "duration_s": 24.0,
        "offset_s": 0.0,
        "motif_recurrence": {
            "available": True,
            "local_start_s": 0.0,
            "local_end_s": 24.0,
            "opening_window_s": [0.0, 6.35],
            "motif_returns": [
                {"start_s": 0.0, "end_s": 6.35, "normal_corr": 1.0, "inverted_corr": -1.0},
                {"start_s": 13.0, "end_s": 19.35, "normal_corr": 0.95, "inverted_corr": -0.95},
            ],
        },
    }
    claims_leg, _ = srv._build_hear_claims(phys_legacy_open)
    assert len(claims_leg) == 1 and claims_leg[0]["start_s"] == 13.0

    # 2. Upper active stream median pitch locus spans [0.0, 14.2], NOT truncated to [0.0, 5.0];
    #    and under non-zero focus (92-107 s), tasks.hear shifts exactly once to [92.0, 106.2].
    phys_stream = {
        "duration_s": 15.0,
        "offset_s": 0.0,
        "polyphony": {
            "available": True,
            "local_start_s": 0.0,
            "local_end_s": 15.0,
            "n_notes": 8,
            "p90_concurrent": 1.0,
            "max_concurrent": 1,
            "register_entries_s": {"low": 0.0, "mid": 10.0, "high": 10.0},
            "tracks": [
                {
                    "median_pitch_hz": 880.0,
                    "p10_pitch_hz": 220.0,
                    "p90_pitch_hz": 880.0,
                    "first_onset_s": 0.0,
                    "last_offset_s": 14.2,
                    "median_duration_s": 0.4,
                }
            ],
        },
    }
    claims_st, _ = srv._build_hear_claims(phys_stream)
    art_c = next(c for c in claims_st if c["aspect"] == "articulation")
    assert art_c["loci"] == [{"start": 0.0, "end": 14.2}]

    # Legacy track without last_offset_s uses full analyzed polyphony end p_hi (never +5.0 truncation)
    phys_stream_leg = json.loads(json.dumps(phys_stream))
    del phys_stream_leg["polyphony"]["tracks"][0]["last_offset_s"]
    claims_st_leg, _ = srv._build_hear_claims(phys_stream_leg)
    art_leg = next(c for c in claims_st_leg if c["aspect"] == "articulation")
    assert art_leg["loci"] == [{"start": 0.0, "end": 15.0}]

    # Non-zero focus single-shift verification
    phys_stream_foc = json.loads(json.dumps(phys_stream))
    phys_stream_foc["offset_s"] = 92.0
    phys_stream_foc["polyphony"]["analyzed_start_s"] = 92.0
    phys_stream_foc["polyphony"]["analyzed_end_s"] = 107.0
    phys_stream_foc["polyphony"]["tracks"][0]["first_onset_s"] = 92.0
    phys_stream_foc["polyphony"]["tracks"][0]["last_offset_s"] = 106.2
    claims_foc, sum_foc = srv._build_hear_claims(phys_stream_foc)
    art_foc = next(c for c in claims_foc if c["aspect"] == "articulation")
    assert art_foc["loci"] == [{"start": 0.0, "end": 14.2}]

    wav120 = _write_tone(tmp_path / "stream120.wav", dur_s=120.0, sr=8000)
    with _MockSidecar(
        {
            "latency_s": 0.05,
            "physical": {"engine_version": "tier05-ns-v1.0", "commercial_ok": True, **phys_stream_foc},
            "hear_claims": claims_foc,
            "hear_summary": sum_foc,
        }
    ) as mock_srv:
        opts = tasks.Options(preset="host", sidecar=mock_srv.url, cache_dir=tmp_path / "cache_st")
        ev, code = tasks.hear(str(wav120), focus=(92.0, 107.0), contexts=(), options=opts)
        assert code == 0 and ev.status == "complete"
        art_ev = next(c for c in ev.claims if c.aspect == "articulation")
        assert [(loc.start, loc.end) for loc in art_ev.loci] == [(92.0, 106.2)]
        jsonschema.validate(evidence.to_json(ev), SCHEMA)


def test_sidecar_coverage_abstention_count_options_and_beat_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Abstain on uncovered whole-scope queries, missing/duplicate count options, and 0-beat pulse."""
    srv = _load_tier05_server(monkeypatch)
    crc = json.loads((Path(__file__).resolve().parents[1] / "sidecar" / "crc_calibration.json").read_text())

    # 1. Motif return truncated coverage [0, 210] on 400 s audio:
    #    - No return in [0, 210] must abstain (never pick D. Never!)
    #    - Verifiable positive first return at 0:48 inside [0, 210] still picks A. 0:48
    #    - "last time" and "how many times" abstain when truncated, succeed when full focus is covered
    q_when = "When does the opening theme come back? A. 0:48 B. 1:38 C. 3:50 D. Never"
    q_last = "When does the opening theme return for the last time? A. 0:48 B. 1:38 C. 3:50 D. Never"
    q_cnt = "How many times does the theme appear? A. 1 time B. 2 times C. 3 times D. 4 times"
    phys_trunc_none = {
        "duration_s": 400.0,
        "offset_s": 0.0,
        "motif_recurrence": {
            "available": True,
            "motif_returns": [],
            "total_occurrences": 0,
            "local_start_s": 0.0,
            "local_end_s": 210.0,
            "analyzed_start_s": 0.0,
            "analyzed_end_s": 210.0,
        },
    }
    assert srv._build_choice_decision(q_when, phys_trunc_none, crc) is None
    assert srv._build_choice_decision(q_cnt, phys_trunc_none, crc) is None

    phys_trunc_pos = json.loads(json.dumps(phys_trunc_none))
    phys_trunc_pos["motif_recurrence"]["motif_returns"] = [
        {
            "start_s": 48.0,
            "end_s": 54.0,
            "transform": "unchanged",
            "normal_corr": 0.92,
            "inverted_corr": -0.92,
        }
    ]
    phys_trunc_pos["motif_recurrence"]["total_occurrences"] = 2
    dec_pos = srv._build_choice_decision(q_when, phys_trunc_pos, crc)
    assert dec_pos is not None and max(dec_pos["probs"], key=dec_pos["probs"].get) == "A"
    assert srv._build_choice_decision(q_last, phys_trunc_pos, crc) is None
    assert srv._build_choice_decision(q_cnt, phys_trunc_pos, crc) is None

    # Full non-zero focus [100, 250] (duration_s=150, local [0, 150]) allows Never / last / count
    phys_foc_full = {
        "duration_s": 150.0,
        "offset_s": 100.0,
        "motif_recurrence": {
            "available": True,
            "motif_returns": [],
            "total_occurrences": 0,
            "local_start_s": 0.0,
            "local_end_s": 150.0,
            "analyzed_start_s": 100.0,
            "analyzed_end_s": 250.0,
        },
    }
    dec_never = srv._build_choice_decision(q_when, phys_foc_full, crc)
    assert dec_never is not None and max(dec_never["probs"], key=dec_never["probs"].get) == "D"
    # Motif count with missing exact count (0 not in {1,2,3,4}) still abstains even when covered
    assert srv._build_choice_decision(q_cnt, phys_foc_full, crc) is None

    phys_foc_two = json.loads(json.dumps(phys_foc_full))
    phys_foc_two["motif_recurrence"]["total_occurrences"] = 2
    phys_foc_two["motif_recurrence"]["motif_returns"] = [
        {"start_s": 100.0, "end_s": 106.0, "transform": "opening"},
        {"start_s": 148.0, "end_s": 154.0, "transform": "unchanged"},
    ]
    dec_mc = srv._build_choice_decision(q_cnt, phys_foc_two, crc)
    assert dec_mc is not None and max(dec_mc["probs"], key=dec_mc["probs"].get) == "B"
    q_cnt_dup = "How many times does the theme appear? A. 2 times B. 2 times C. 3 times"
    assert srv._build_choice_decision(q_cnt_dup, phys_foc_two, crc) is None

    # 2. Voice/instrument count: reordered positive picks C; missing/duplicate/truncated abstain
    chord_poly = {
        "available": True,
        "local_start_s": 0.0,
        "local_end_s": 8.0,
        "n_notes": 39,
        "p95_concurrent": 3.0,
        "p90_concurrent": 3.0,
        "source_count": 1,
        "grouper_used": True,
        "p95_concurrent_tracks": 1.0,
        "p90_concurrent_tracks": 1.0,
        "chord_synchrony_frac": 1.0,
    }
    phys_chord = {"duration_s": 8.0, "offset_s": 0.0, "polyphony": chord_poly}
    q_reord = (
        "How many instruments are playing in the fullest texture? "
        "A. 3 instruments. B. 4 instruments. C. 1 instrument. D. 2 instruments."
    )
    q_missing = (
        "How many instruments are playing in the fullest texture? "
        "A. 2 instruments. B. 3 instruments. C. 4 instruments."
    )
    q_dup = (
        "How many instruments are playing in the fullest texture? "
        "A. 1 instrument. B. 1 instrument. C. 2 instruments."
    )
    dec_reord = srv._build_choice_decision(q_reord, phys_chord, crc)
    assert dec_reord is not None and max(dec_reord["probs"], key=dec_reord["probs"].get) == "C"
    assert srv._build_choice_decision(q_missing, phys_chord, crc) is None
    assert srv._build_choice_decision(q_dup, phys_chord, crc) is None

    # Truncated polyphony coverage (only 40 s of 120 s) abstains on total instrument count
    phys_vc_trunc = {"duration_s": 120.0, "offset_s": 0.0, "polyphony": {**chord_poly, "local_end_s": 40.0}}
    assert srv._build_choice_decision(q_reord, phys_vc_trunc, crc) is None
    # Non-zero focus fully covered (duration_s=30, offset_s=50, local [0, 30]) answers C
    phys_vc_foc = {
        "duration_s": 30.0,
        "offset_s": 50.0,
        "polyphony": {**chord_poly, "local_start_s": 0.0, "local_end_s": 30.0},
    }
    dec_vc_foc = srv._build_choice_decision(q_reord, phys_vc_foc, crc)
    assert dec_vc_foc is not None and max(dec_vc_foc["probs"], key=dec_vc_foc["probs"].get) == "C"

    # 3. Beat / pulse evidence: 0 or <3 beats with None IOI/CV must abstain and emit no rhythm claim;
    #    both regular and irregular clips with sufficient beats still work.
    q_pulse = "Does this recording have a steady pulse? A. Yes, steady pulse. B. No, free rhythm."
    for beats_no_ev in (
        {
            "available": True,
            "has_signal": True,
            "beat_count": 0,
            "ioi_median_s": None,
            "ioi_cv": None,
            "beat_prob_p98": 0.0001,
            "autocorr_periodicity": 0.0036,
            "pulse_regularity_score": 0.0029,
        },
        {
            "available": True,
            "has_signal": True,
            "beat_count": 0,
            "ioi_median_s": None,
            "ioi_cv": None,
            "beat_prob_p98": 0.0836,
            "autocorr_periodicity": 0.1268,
            "pulse_regularity_score": 0.1565,
        },
        {
            "available": True,
            "has_signal": True,
            "beat_count": 2,
            "ioi_median_s": 0.5,
            "ioi_cv": None,
            "pulse_regularity_score": 0.25,
        },
    ):
        phys_b = {"duration_s": 8.0, "offset_s": 0.0, "beats": beats_no_ev}
        assert srv._build_choice_decision(q_pulse, phys_b, crc) is None
        assert srv._build_hear_claims(phys_b) == ([], "")

    phys_reg = {
        "duration_s": 8.0,
        "offset_s": 0.0,
        "beats": {
            "available": True,
            "has_signal": True,
            "has_beat_evidence": True,
            "beat_count": 8,
            "ioi_median_s": 0.5,
            "ioi_cv": 0.02,
            "autocorr_periodicity": 0.85,
            "pulse_regularity_score": 0.92,
        },
    }
    dec_reg = srv._build_choice_decision(q_pulse, phys_reg, crc)
    assert dec_reg is not None and max(dec_reg["probs"], key=dec_reg["probs"].get) == "A"
    claims_reg, _ = srv._build_hear_claims(phys_reg)
    assert len(claims_reg) == 1 and "regular steady pulse" in claims_reg[0]["text"]

    phys_irreg = {
        "duration_s": 8.0,
        "offset_s": 0.0,
        "beats": {
            "available": True,
            "has_signal": True,
            "has_beat_evidence": True,
            "beat_count": 7,
            "ioi_median_s": 0.68,
            "ioi_cv": 0.48,
            "autocorr_periodicity": 0.14,
            "pulse_regularity_score": 0.22,
        },
    }
    dec_irreg = srv._build_choice_decision(q_pulse, phys_irreg, crc)
    assert dec_irreg is not None and max(dec_irreg["probs"], key=dec_irreg["probs"].get) == "B"
    claims_irreg, _ = srv._build_hear_claims(phys_irreg)
    assert len(claims_irreg) == 1 and "free or irregular pulse" in claims_irreg[0]["text"]
