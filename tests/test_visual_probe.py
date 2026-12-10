"""Tests for pure-NumPy SPEC / SPEC_DIFF visual diagnostic probes and cost-aware routing."""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pytest
import soundfile as sf

from agent_listening import audio, evidence, gemini, prompts, tasks
from conftest import FAKE_GEMINI, read_log

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SCHEMA = json.loads((SRC / "agent_listening" / "evidence-1.schema.json").read_text())
SR = 48000


def _write_wav(path: Path, data: np.ndarray, sr: int = SR) -> Path:
    sf.write(str(path), data, sr, subtype="PCM_16", format="WAV")
    return path


def _tone(path: Path, *, freq: float = 440.0, seconds: float = 1.5, amp: float = 0.2, sr: int = SR) -> Path:
    t = np.arange(int(seconds * sr)) / sr
    sig = amp * np.sin(2.0 * np.pi * freq * t)
    return _write_wav(path, np.stack([sig, sig], axis=1), sr=sr)


def _decode_png_rgb(path: Path) -> tuple[int, int, np.ndarray]:
    """Decode and validate an 8-bit RGB PNG using stdlib struct and zlib only."""
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    width = height = 0
    idat_parts: list[bytes] = []
    seen_iend = False
    while pos < len(raw):
        length = struct.unpack("!I", raw[pos : pos + 4])[0]
        tag = raw[pos + 4 : pos + 8]
        chunk_data = raw[pos + 8 : pos + 8 + length]
        crc_expected = struct.unpack("!I", raw[pos + 8 + length : pos + 12 + length])[0]
        crc_actual = zlib.crc32(tag + chunk_data) & 0xFFFFFFFF
        assert crc_actual == crc_expected, f"CRC mismatch on chunk {tag!r}"
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                "!IIBBBBB", chunk_data
            )
            assert (bit_depth, color_type, comp, filt, interlace) == (8, 2, 0, 0, 0)
        elif tag == b"IDAT":
            idat_parts.append(chunk_data)
        elif tag == b"IEND":
            seen_iend = True
            break
    assert seen_iend
    assert width > 0 and height > 0
    decompressed = zlib.decompress(b"".join(idat_parts))
    stride = width * 3 + 1
    assert len(decompressed) == height * stride
    rows = np.frombuffer(decompressed, dtype=np.uint8).reshape(height, stride)
    assert np.all(rows[:, 0] == 0)
    rgb = rows[:, 1:].reshape(height, width, 3)
    return width, height, rgb


def _run_cli(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "agent_listening", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=SRC,
        check=False,
    )


def _env(tmp_path: Path, **extra: str) -> tuple[dict[str, str], Path]:
    log = tmp_path / "fake-gemini.log"
    env = dict(os.environ)
    env["FAKE_GEMINI_LOG"] = str(log)
    env["AGENT_LISTENING_GEMINI_API"] = str(FAKE_GEMINI)
    env["AGENT_LISTENING_CACHE"] = str(tmp_path / "cache")
    for k in (
        "FAKE_GEMINI_EXIT",
        "FAKE_GEMINI_REPLY",
        "FAKE_GEMINI_REPLIES",
        "FAKE_GEMINI_NO_CREDENTIAL",
        "AGENT_LISTENING_PRESET",
        "AGENT_LISTENING_VISUAL_PROBE",
        "AGENT_LISTENING_ENDPOINT",
        "AGENT_LISTENING_SIDECAR",
        "AGENT_LISTENING_DECISIONS_URL",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ):
        env.pop(k, None)
    env.update({k: str(v) for k, v in extra.items()})
    return env, log


def _reply(tmp_path: Path, payload: dict[str, Any], name: str = "reply.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def test_visual_spec_png_validity_caching_and_subbass_contrast(tmp_path: Path) -> None:
    t = np.arange(int(2.0 * SR)) / SR
    sig = 0.25 * np.sin(2.0 * np.pi * 55.0 * t) + 0.15 * (
        np.sin(2.0 * np.pi * 880.0 * t) + np.sin(2.0 * np.pi * 886.0 * t)
    )
    wav = _write_wav(tmp_path / "sub_beat.wav", np.stack([sig, sig], axis=1))
    inp = audio.identify(wav, "A", "subject")
    cache = tmp_path / "cache"

    m1 = audio.diagnostic_visual_spec(inp, None, cache)
    assert m1.kind == "visual-probe"
    assert m1.method == "dual-stft-log-spec-v1"
    res = m1.result
    assert res["probe_type"] == "SPEC"
    assert res["format"] == "png"
    png_path = Path(res["path"])
    assert png_path.is_file()
    assert res["sha256"] == hashlib.sha256(png_path.read_bytes()).hexdigest()

    w, h, rgb = _decode_png_rgb(png_path)
    assert (w, h) == (res["width"], res["height"]) == (1092, 604)
    plot = rgb[:576, 68:, :]
    assert int(plot.max()) > 200
    assert int(plot.min()) < 20

    # Deterministic cache reuse
    m2 = audio.diagnostic_visual_spec(inp, None, cache)
    assert m2.result["path"] == m1.result["path"]
    assert m2.result["sha256"] == m1.result["sha256"]

    # Tampered cache regenerates cleanly
    png_path.write_bytes(b"corrupted-not-a-png")
    m3 = audio.diagnostic_visual_spec(inp, None, cache)
    assert m3.result["sha256"] == m1.result["sha256"]
    _decode_png_rgb(png_path)


def test_visual_spec_edge_cases_silence_short_low_sr_and_identity(tmp_path: Path) -> None:
    cache = tmp_path / "cache"

    # 1. Pure digital silence stays dark (not bright yellow)
    sil_wav = _write_wav(tmp_path / "silence.wav", np.zeros((SR, 2), dtype=np.float64))
    m_sil = audio.diagnostic_visual_spec(audio.identify(sil_wav, "A", "subject"), None, cache)
    _, _, rgb_sil = _decode_png_rgb(Path(m_sil.result["path"]))
    # Plot interior (excluding thin dashed reference hairlines) must stay dark
    plot_sil = rgb_sil[:576, 68:, :]
    assert float(np.median(plot_sil)) < 10.0
    assert int(plot_sil.max()) <= 65

    # 2. Very short clip (0.05 s < n_fft // 2)
    short_wav = _tone(tmp_path / "short.wav", seconds=0.05)
    m_short = audio.diagnostic_visual_spec(audio.identify(short_wav, "A", "subject"), None, cache)
    _decode_png_rgb(Path(m_short.result["path"]))

    # 3. Low sample rate (8000 Hz -> Nyquist 4000 Hz < 6400 Hz)
    low_sr_wav = _tone(tmp_path / "low_sr.wav", freq=440.0, seconds=1.0, sr=8000)
    m_low = audio.diagnostic_visual_spec(audio.identify(low_sr_wav, "A", "subject"), None, cache)
    assert m_low.result["f_max_hz"] == 4000.0
    _decode_png_rgb(Path(m_low.result["path"]))

    # 4. Modified source triggers IdentityError
    inp_mod = audio.identify(short_wav, "A", "subject")
    _tone(short_wav, freq=880.0, seconds=0.05)
    with pytest.raises(audio.IdentityError):
        audio.diagnostic_visual_spec(inp_mod, None, cache)

    # 5. Empty span triggers AudioError
    with pytest.raises(audio.AudioError):
        audio.diagnostic_visual_spec(audio.identify(sil_wav, "A", "subject"), (5.0, 6.0), cache)


def test_visual_diff_identical_neutral_and_signed_channel_separation(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    t = np.arange(int(1.5 * SR)) / SR
    base = 0.20 * np.sin(2.0 * np.pi * 440.0 * t)
    b_boost_60 = base + 0.25 * np.sin(2.0 * np.pi * 60.0 * t)
    a_boost_2k = base + 0.25 * np.sin(2.0 * np.pi * 2000.0 * t)

    wa = _write_wav(tmp_path / "base.wav", np.stack([base, base], axis=1))
    wb_60 = _write_wav(tmp_path / "boost60.wav", np.stack([b_boost_60, b_boost_60], axis=1))
    wa_2k = _write_wav(tmp_path / "boost2k.wav", np.stack([a_boost_2k, a_boost_2k], axis=1))

    ia = audio.identify(wa, "A", "before")
    ib_same = audio.identify(wa, "B", "after")
    ib_60 = audio.identify(wb_60, "B", "after")
    ia_2k = audio.identify(wa_2k, "A", "before")

    # Identical inputs -> zero chromatic (R-B) separation anywhere in the plot
    m_same = audio.diagnostic_visual_diff(ia, ib_same, None, cache)
    assert m_same.result["probe_type"] == "SPEC_DIFF"
    _, _, rgb_same = _decode_png_rgb(Path(m_same.result["path"]))
    plot_same = rgb_same[:576, 68:, :].astype(np.int16)
    assert int(np.abs(plot_same[:, :, 0] - plot_same[:, :, 2]).max()) == 0

    # B boosts 60 Hz -> strong red (R > B) in lower sub-bass region, neutral at 440 Hz
    m_60 = audio.diagnostic_visual_diff(ia, ib_60, None, cache)
    _, _, rgb_60 = _decode_png_rgb(Path(m_60.result["path"]))
    plot_60 = rgb_60[:576, 68:, :].astype(np.int16)
    low_band = plot_60[474:494, 100:900, :]  # centered on 60 Hz (row 484)
    mid_band = plot_60[272:284, 100:900, :]  # centered on unchanged 440 Hz (row 278)
    assert int((low_band[:, :, 0] - low_band[:, :, 2]).max()) > 150
    assert int((low_band[:, :, 2] - low_band[:, :, 0]).max()) <= 0
    assert int(np.abs(mid_band[:, :, 0] - mid_band[:, :, 2]).max()) == 0

    # A boosts 2 kHz -> strong blue (B > R) in upper band
    m_2k = audio.diagnostic_visual_diff(ia_2k, ib_same, None, cache)
    _, _, rgb_2k = _decode_png_rgb(Path(m_2k.result["path"]))
    plot_2k = rgb_2k[:576, 68:, :].astype(np.int16)
    hi_band = plot_2k[111:131, 100:900, :]  # centered on 2 kHz (row 121)
    assert int((hi_band[:, :, 2] - hi_band[:, :, 0]).max()) > 150
    assert int((hi_band[:, :, 0] - hi_band[:, :, 2]).max()) <= 0


def test_visual_diff_lag_alignment_and_mixed_sr(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    rng = np.random.default_rng(7)
    sig = 0.2 * rng.standard_normal((int(1.5 * SR), 2))
    pad = np.zeros((int(0.25 * SR), 2))
    wa = _write_wav(tmp_path / "a.wav", sig)
    wb = _write_wav(tmp_path / "b.wav", np.concatenate([pad, sig]))
    ia = audio.identify(wa, "A", "before")
    ib = audio.identify(wb, "B", "after")
    m = audio.diagnostic_visual_diff(ia, ib, (0.1, 1.3), cache, lag_s=0.25)
    _, _, rgb = _decode_png_rgb(Path(m.result["path"]))
    plot = rgb[:576, 68:, :].astype(np.int16)
    assert int(np.abs(plot[:, :, 0] - plot[:, :, 2]).max()) == 0

    # Mixed sample rates (48 kHz vs 16 kHz)
    w16 = _tone(tmp_path / "sr16.wav", freq=440.0, seconds=1.0, sr=16000)
    m_mix = audio.diagnostic_visual_diff(ia, audio.identify(w16, "B", "after"), (0.0, 1.0), cache)
    assert m_mix.result["f_max_hz"] <= 6400.0
    _decode_png_rgb(Path(m_mix.result["path"]))


def test_evidence_with_visual_probe_validates_schema(tmp_path: Path) -> None:
    wav = _tone(tmp_path / "a.wav", seconds=1.5)
    env, _ = _env(tmp_path)
    p = _run_cli(["investigate", str(wav), "--focus", "0-1.5", "--preset", "host"], env)
    assert p.returncode == 0, p.stderr
    ev = json.loads(p.stdout)
    jsonschema.validate(ev, SCHEMA)
    parsed = evidence.from_json(ev)
    vp = [m for m in parsed.measurements if m.kind == "visual-probe"]
    assert len(vp) == 1
    assert Path(vp[0].result["path"]).is_file()


def test_preset_host_three_stage_zero_api_routing_and_doctor(tmp_path: Path) -> None:
    t = np.arange(int(3.0 * SR)) / SR
    rng = np.random.default_rng(11)
    base = 0.15 * np.sin(2.0 * np.pi * 220.0 * t) + 0.10 * np.sin(2.0 * np.pi * 330.0 * t)
    mod = base.copy()
    mod[int(1.0 * SR) : int(2.0 * SR)] = 0.18 * rng.standard_normal(SR)
    wa = _write_wav(tmp_path / "a.wav", np.stack([base, base], axis=1))
    wb = _write_wav(tmp_path / "b.wav", np.stack([mod, mod], axis=1))

    # 1. doctor --preset host exits 0 even without gemini-api installed
    env_no_cli, _ = _env(tmp_path, AGENT_LISTENING_GEMINI_API="/nonexistent/gemini-api")
    doc_p = _run_cli(["doctor", "--preset", "host"], env_no_cli)
    assert doc_p.returncode == 0, doc_p.stdout + doc_p.stderr
    doc = json.loads(doc_p.stdout)
    assert doc["preset"] == "host"
    assert doc["ready"] is True
    assert doc["visual_probe"] == "pure-numpy-stdlib-png"
    assert doc["external_api_required"] is False

    # 2. compare identical --preset host -> status=complete, 0 PNGs, 0 provider calls
    env, log = _env(tmp_path, GEMINI_API_KEY="must-not-be-used")
    p_id = _run_cli(["compare", str(wa), str(wa), "--preset", "host"], env)
    assert p_id.returncode == 0, p_id.stderr
    ev_id = json.loads(p_id.stdout)
    jsonschema.validate(ev_id, SCHEMA)
    assert ev_id["status"] == "complete"
    assert not any(m["kind"] == "visual-probe" for m in ev_id["measurements"])
    assert not log.exists()

    # 3. compare VoI > 0 --preset host -> status=partial, SPEC_DIFF PNG, HOST_MULTIMODAL_DEFERRED, 0 calls
    p_cmp = _run_cli(["compare", str(wa), str(wb), "--preset", "host"], env)
    assert p_cmp.returncode == 0, p_cmp.stderr
    ev_cmp = json.loads(p_cmp.stdout)
    jsonschema.validate(ev_cmp, SCHEMA)
    assert ev_cmp["status"] == "partial"
    assert "HOST_MULTIMODAL_DEFERRED" in ev_cmp["limitations"]
    assert "VISUAL_PROBE_ATTACHED" in ev_cmp["limitations"]
    assert "DRY_RUN_NO_MODEL_CALL" not in ev_cmp["limitations"]
    vp_cmp = [m for m in ev_cmp["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_cmp) == 1
    assert vp_cmp[0]["result"]["probe_type"] == "SPEC_DIFF"
    assert Path(vp_cmp[0]["result"]["path"]).is_file()
    assert not log.exists()

    # 4. investigate --preset host -> status=partial, SPEC PNG + sha256, 0 calls
    p_inv = _run_cli(["investigate", str(wa), "--focus", "0-2", "--preset", "host"], env)
    assert p_inv.returncode == 0, p_inv.stderr
    ev_inv = json.loads(p_inv.stdout)
    jsonschema.validate(ev_inv, SCHEMA)
    assert ev_inv["status"] == "partial"
    assert "HOST_MULTIMODAL_DEFERRED" in ev_inv["limitations"]
    assert "VISUAL_PROBE_ATTACHED" in ev_inv["limitations"]
    vp_inv = [m for m in ev_inv["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_inv) == 1
    assert vp_inv[0]["result"]["probe_type"] == "SPEC"
    assert (
        vp_inv[0]["result"]["sha256"]
        == hashlib.sha256(Path(vp_inv[0]["result"]["path"]).read_bytes()).hexdigest()
    )
    assert not log.exists()

    # 5. review --before --preset host -> SPEC_DIFF + HOST_MULTIMODAL_DEFERRED, 0 calls
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps({"goals": ["keep harmony steady"]}), encoding="utf-8")
    p_rev = _run_cli(["review", str(wb), "--brief", str(brief), "--before", str(wa), "--preset", "host"], env)
    assert p_rev.returncode == 0, p_rev.stderr
    ev_rev = json.loads(p_rev.stdout)
    jsonschema.validate(ev_rev, SCHEMA)
    assert ev_rev["status"] == "partial"
    assert "HOST_MULTIMODAL_DEFERRED" in ev_rev["limitations"]
    vp_rev = [m for m in ev_rev["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_rev) == 1 and vp_rev[0]["result"]["probe_type"] == "SPEC_DIFF"
    assert not log.exists()

    # 6. AGENT_LISTENING_PRESET=host env var works on hear
    env_host_var, log2 = _env(tmp_path, AGENT_LISTENING_PRESET="host")
    p_hear = _run_cli(["hear", str(wa)], env_host_var)
    assert p_hear.returncode == 0, p_hear.stderr
    ev_hear = json.loads(p_hear.stdout)
    assert ev_hear["status"] == "partial"
    assert "HOST_MULTIMODAL_DEFERRED" in ev_hear["limitations"]
    assert any(m["kind"] == "visual-probe" for m in ev_hear["measurements"])
    assert not log2.exists()


def test_visual_probe_policy_auto_always_never_and_dry_run(tmp_path: Path) -> None:
    wav = _tone(tmp_path / "a.wav", freq=440.0, seconds=2.0)
    reply_p = _reply(tmp_path, {"summary": "ok", "answer": "yes", "claims": []})

    # 1. plain hear under cloud + auto -> 0 PNGs
    env, log = _env(tmp_path, FAKE_GEMINI_REPLY=str(reply_p))
    p_hear = _run_cli(["hear", str(wav)], env)
    assert p_hear.returncode == 0, p_hear.stderr
    ev_hear = json.loads(p_hear.stdout)
    assert not any(m["kind"] == "visual-probe" for m in ev_hear["measurements"])
    assert "VISUAL_PROBE_ATTACHED" not in ev_hear["limitations"]
    gen_hear = next(e for e in read_log(log) if e["argv"][:1] == ["generate"])["argv"]
    i_args = [gen_hear[i + 1] for i, tok in enumerate(gen_hear) if tok == "-i"]
    assert all(not a.endswith(".png") for a in i_args)

    # 2. ask with masking cue under cloud + auto -> attaches SPEC PNG via -i
    log2 = tmp_path / "ask_cue.log"
    p_ask_cue = _run_cli(
        ["ask", str(wav), "Is the sub-bass masked by beating?"],
        {**env, "FAKE_GEMINI_LOG": str(log2)},
    )
    assert p_ask_cue.returncode == 0, p_ask_cue.stderr
    ev_ask_cue = json.loads(p_ask_cue.stdout)
    vp = [m for m in ev_ask_cue["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp) == 1
    assert "VISUAL_PROBE_ATTACHED" in ev_ask_cue["limitations"]
    gen_ask = next(e for e in read_log(log2) if e["argv"][:1] == ["generate"])["argv"]
    i_ask = [gen_ask[i + 1] for i, tok in enumerate(gen_ask) if tok == "-i"]
    assert vp[0]["result"]["path"] in i_ask
    assert "SPEC legend" in gen_ask[1]

    # 3. ask with --visual-probe never -> 0 PNGs even with masking cue
    log3 = tmp_path / "ask_never.log"
    p_never = _run_cli(
        ["ask", str(wav), "Is the sub-bass masked by beating?", "--visual-probe", "never"],
        {**env, "FAKE_GEMINI_LOG": str(log3)},
    )
    assert p_never.returncode == 0, p_never.stderr
    ev_never = json.loads(p_never.stdout)
    assert not any(m["kind"] == "visual-probe" for m in ev_never["measurements"])
    gen_never = next(e for e in read_log(log3) if e["argv"][:1] == ["generate"])["argv"]
    i_never = [gen_never[i + 1] for i, tok in enumerate(gen_never) if tok == "-i"]
    assert all(not a.endswith(".png") for a in i_never)

    # 4. --dry-run --visual-probe always emits deterministic PNG artifact at $0
    log4 = tmp_path / "dry_always.log"
    p_dry = _run_cli(
        ["hear", str(wav), "--dry-run", "--visual-probe", "always"],
        {**env, "FAKE_GEMINI_LOG": str(log4)},
    )
    assert p_dry.returncode == 0, p_dry.stderr
    ev_dry = json.loads(p_dry.stdout)
    assert ev_dry["status"] == "partial"
    assert "DRY_RUN_NO_MODEL_CALL" in ev_dry["limitations"]
    assert "VISUAL_PROBE_ATTACHED" in ev_dry["limitations"]
    assert any(m["kind"] == "visual-probe" for m in ev_dry["measurements"])
    assert not log4.exists()

    # 5. invalid AGENT_LISTENING_VISUAL_PROBE returns usage error 2
    p_bad = _run_cli(["hear", str(wav)], {**env, "AGENT_LISTENING_VISUAL_PROBE": "bogus"})
    assert p_bad.returncode == 2

    # 6. short hear (<= 15s) with active <80 Hz sub-bass attaches SPEC under cloud + auto,
    #    while >15s sub-bass clip stays audio-only under auto
    def _make_sub_bass(dest: Path, seconds: float) -> Path:
        t = np.arange(int(SR * seconds), dtype=np.float64) / SR
        env_pulse = 0.5 * (1.0 + np.sin(2.0 * np.pi * 1.5 * t))
        sig = 0.25 * env_pulse * np.sin(2.0 * np.pi * 60.0 * t) + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
        return _write_wav(dest, sig)

    sub_short = _make_sub_bass(tmp_path / "sub_short.wav", seconds=4.0)
    log6 = tmp_path / "hear_sub_short.log"
    p_sub = _run_cli(["hear", str(sub_short)], {**env, "FAKE_GEMINI_LOG": str(log6)})
    assert p_sub.returncode == 0, p_sub.stderr
    ev_sub = json.loads(p_sub.stdout)
    assert any(m["kind"] == "visual-probe" for m in ev_sub["measurements"])
    assert "VISUAL_PROBE_ATTACHED" in ev_sub["limitations"]
    gen_sub = next(e for e in read_log(log6) if e["argv"][:1] == ["generate"])["argv"]
    assert any(gen_sub[i + 1].endswith(".png") for i, tok in enumerate(gen_sub) if tok == "-i")

    sub_long = _make_sub_bass(tmp_path / "sub_long.wav", seconds=16.5)
    log7 = tmp_path / "hear_sub_long.log"
    p_sub_long = _run_cli(["hear", str(sub_long)], {**env, "FAKE_GEMINI_LOG": str(log7)})
    assert p_sub_long.returncode == 0, p_sub_long.stderr
    ev_sub_long = json.loads(p_sub_long.stdout)
    assert not any(m["kind"] == "visual-probe" for m in ev_sub_long["measurements"])
    assert "VISUAL_PROBE_ATTACHED" not in ev_sub_long["limitations"]


def test_calibrated_tier1_pre_piggyback_gates_visual_probe(tmp_path: Path) -> None:
    """Tier 1-Pre piggybacks needs_spectral_visual_probe on its single pass with 0 extra HTTP calls."""
    wav = _tone(tmp_path / "a.wav", freq=440.0, seconds=2.0)
    reply_p = _reply(tmp_path, {"summary": "ok", "answer": "steady", "claims": []})
    state: dict[str, Any] = {
        "needs_vis": 0.80,
        "all_distinct": 0.85,
        "non_12tet": 0.10,
        "calls": [],
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            state["calls"].append(body)
            qs = body.get("questions") or {}
            answers: dict[str, Any] = {}
            for qk in qs:
                if qk == "needs_spectral_visual_probe":
                    p = state["needs_vis"]
                elif qk == "all_voices_distinct":
                    p = state["all_distinct"]
                elif qk == "non_12tet_or_detuned":
                    p = state["non_12tet"]
                else:
                    p = 0.70
                answers[qk] = {"type": "noul", "noul": p, "confidence": max(p, 1.0 - p)}
            resp = json.dumps({"answers": answers, "usage": {"total_input_tokens": 80}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1beta/decisions"
        # Case A: needs_spectral_visual_probe = 0.80 -> attaches PNG despite neutral question
        env1, log1 = _env(
            tmp_path,
            GEMINI_API_KEY="k-test",
            AGENT_LISTENING_DECISIONS_URL=url,
            FAKE_GEMINI_REPLY=str(reply_p),
        )
        p1 = _run_cli(["ask", str(wav), "How does this passage sound?"], env1)
        assert p1.returncode == 0, p1.stderr
        ev1 = json.loads(p1.stdout)
        assert len(state["calls"]) == 1
        assert "needs_spectral_visual_probe" in state["calls"][0]["questions"]
        assert any(m["kind"] == "visual-probe" for m in ev1["measurements"])
        gen1 = next(e for e in read_log(log1) if e["argv"][:1] == ["generate"])["argv"]
        assert any(a.endswith(".png") for a in gen1)

        # Case B: needs_spectral_visual_probe = 0.15, all_voices_distinct = 0.90 -> skips PNG
        state["calls"].clear()
        state["needs_vis"] = 0.15
        state["all_distinct"] = 0.90
        log2 = tmp_path / "cal_no.log"
        p2 = _run_cli(
            ["ask", str(wav), "How does the voice balance sound?"],
            {**env1, "FAKE_GEMINI_LOG": str(log2)},
        )
        assert p2.returncode == 0, p2.stderr
        ev2 = json.loads(p2.stdout)
        assert len(state["calls"]) == 1
        assert not any(m["kind"] == "visual-probe" for m in ev2["measurements"])
        gen2 = next(e for e in read_log(log2) if e["argv"][:1] == ["generate"])["argv"]
        assert all(not a.endswith(".png") for a in gen2)
    finally:
        srv.shutdown()
        srv.server_close()


def test_gemini_multimodal_images_cli_openai_and_decisions(tmp_path: Path, monkeypatch: Any) -> None:
    wav = _tone(tmp_path / "a.wav", seconds=1.0)
    inp = audio.identify(wav, "A", "subject")
    spec = audio.diagnostic_visual_spec(inp, None, tmp_path / "cache")
    png = Path(spec.result["path"])

    # 1. gemini.listen passes -i <png> alongside -i <audio>
    log = tmp_path / "cli_img.log"
    monkeypatch.setenv("FAKE_GEMINI_LOG", str(log))
    reply = gemini.listen(
        executable=str(FAKE_GEMINI),
        model="gemini-4-hydrogen",
        thinking="low",
        system="sys",
        prompt="prompt",
        audio=[wav],
        images=[png],
        schema={"type": "object"},
    )
    assert reply.payload
    gen = next(e for e in read_log(log) if e["argv"][:1] == ["generate"])["argv"]
    i_vals = [gen[i + 1] for i, tok in enumerate(gen) if tok == "-i"]
    assert i_vals == [str(wav), str(png)]

    # 2. gemini.listen_openai emits image_url part alongside audio part, and decide encodes image_path
    seen: list[tuple[str, dict[str, Any]]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            seen.append((self.path, body))
            if self.path == "/v1/chat/completions":
                msg_content = '{"summary":"ok","claims":[]}'
                resp: dict[str, Any] = {
                    "id": "cmpl-img",
                    "model": "vlm-local",
                    "choices": [{"message": {"role": "assistant", "content": msg_content}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                }
            else:
                resp = {
                    "answers": {"q1": {"type": "noul", "noul": 0.91}},
                    "usage": {"total_input_tokens": 90},
                }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        dec_url = f"http://127.0.0.1:{srv.server_address[1]}/v1beta/decisions"

        rep_oai = gemini.listen_openai(
            base_url=base,
            model="vlm-local",
            thinking="low",
            system="sys",
            prompt="inspect",
            audio=[wav],
            images=[png],
            schema={"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
        )
        assert rep_oai.payload["summary"] == "ok"
        oai_content = seen[0][1]["messages"][1]["content"]
        assert [p["type"] for p in oai_content] == ["input_audio", "image_url", "text"]
        assert oai_content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        decoded_png = base64.b64decode(oai_content[1]["image_url"]["url"].split(",", 1)[1])
        assert decoded_png == png.read_bytes()

        rep_dec = gemini.decide(
            input_blocks=[
                {"type": "audio_path", "path": wav},
                {"type": "image_path", "path": png},
                {"type": "text", "text": "check sub-bass"},
            ],
            questions={"q1": {"type": "noul", "instructions": "is 60 Hz present?"}},
            api_key="test-key",
            url=dec_url,
        )
        assert rep_dec.answers["q1"]["noul"] == 0.91
        dec_inputs = seen[1][1]["input"]
        assert [b["type"] for b in dec_inputs] == ["audio", "image", "text"]
        assert dec_inputs[1]["mime_type"] == "image/png"
        assert base64.b64decode(dec_inputs[1]["data"]) == png.read_bytes()
    finally:
        srv.shutdown()
        srv.server_close()


def test_prompts_visual_probe_legends_and_backward_compat() -> None:
    clip = prompts.ClipView("A", "subject", 4.0, 0.0, 4.0, 1)
    p_plain = prompts.build("hear", [clip])
    assert "SPEC legend" not in p_plain.prompt
    assert "SPEC_DIFF legend" not in p_plain.prompt

    vp_spec = prompts.VisualProbeView("SPEC_A", "SPEC", 0.0, 4.0, 25.0, 6400.0, "test spec")
    vp_diff = prompts.VisualProbeView("SPEC_DIFF", "SPEC_DIFF", 0.0, 4.0, 25.0, 6400.0, "test diff")
    p_vis = prompts.build("hear", [clip], visual_probes=[vp_spec, vp_diff])
    assert "SPEC legend" in p_vis.prompt
    assert "SPEC_DIFF legend" in p_vis.prompt
    assert "SPEC_A (SPEC)" in p_vis.prompt
    assert "SPEC_DIFF (SPEC_DIFF)" in p_vis.prompt


def test_compare_voi_and_investigate_attach_visual_probes_under_cloud_auto(tmp_path: Path) -> None:
    t = np.arange(int(3.0 * SR)) / SR
    rng = np.random.default_rng(19)
    base = 0.15 * np.sin(2.0 * np.pi * 220.0 * t) + 0.10 * np.sin(2.0 * np.pi * 330.0 * t)
    mod = base.copy()
    mod[int(1.0 * SR) : int(2.0 * SR)] = 0.18 * rng.standard_normal(SR)
    wa = _write_wav(tmp_path / "va.wav", np.stack([base, base], axis=1))
    wb = _write_wav(tmp_path / "vb.wav", np.stack([mod, mod], axis=1))

    # 1. compare VoI > 0 under cloud + auto attaches SPEC_DIFF PNG
    cmp_reply = _reply(tmp_path, {"summary": "noise replaces tone", "claims": []}, "cmp_reply.json")
    env, log = _env(tmp_path, FAKE_GEMINI_REPLY=str(cmp_reply))
    p_cmp = _run_cli(["compare", str(wa), str(wb)], env)
    assert p_cmp.returncode == 0, p_cmp.stderr
    ev_cmp = json.loads(p_cmp.stdout)
    jsonschema.validate(ev_cmp, SCHEMA)
    vp_cmp = [m for m in ev_cmp["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_cmp) == 1
    assert vp_cmp[0]["result"]["probe_type"] == "SPEC_DIFF"
    assert "VISUAL_PROBE_ATTACHED" in ev_cmp["limitations"]
    gen_cmp = next(e for e in read_log(log) if e["argv"][:1] == ["generate"])["argv"]
    i_cmp = [gen_cmp[i + 1] for i, tok in enumerate(gen_cmp) if tok == "-i"]
    assert vp_cmp[0]["result"]["path"] in i_cmp
    assert "SPEC_DIFF legend" in gen_cmp[1]

    # 2. compare VoI > 0 with --visual-probe never skips PNG
    log_never = tmp_path / "cmp_never.log"
    p_cmp_never = _run_cli(
        ["compare", str(wa), str(wb), "--visual-probe", "never"],
        {**env, "FAKE_GEMINI_LOG": str(log_never)},
    )
    assert p_cmp_never.returncode == 0, p_cmp_never.stderr
    ev_cmp_never = json.loads(p_cmp_never.stdout)
    assert not any(m["kind"] == "visual-probe" for m in ev_cmp_never["measurements"])

    # 3. investigate (default measures) under cloud + auto attaches SPEC PNG
    inv_reply = _reply(tmp_path, {"summary": "tone", "answer": "two tones", "claims": []}, "inv_reply.json")
    log_inv = tmp_path / "inv_auto.log"
    p_inv = _run_cli(
        ["investigate", str(wa), "--focus", "0-2"],
        {**env, "FAKE_GEMINI_LOG": str(log_inv), "FAKE_GEMINI_REPLY": str(inv_reply)},
    )
    assert p_inv.returncode == 0, p_inv.stderr
    ev_inv = json.loads(p_inv.stdout)
    vp_inv = [m for m in ev_inv["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_inv) == 1
    assert vp_inv[0]["result"]["probe_type"] == "SPEC"
    gen_inv = next(e for e in read_log(log_inv) if e["argv"][:1] == ["generate"])["argv"]
    i_inv = [gen_inv[i + 1] for i, tok in enumerate(gen_inv) if tok == "-i"]
    assert vp_inv[0]["result"]["path"] in i_inv


def test_preset_host_with_tier05_sidecar_accept_vs_abstain_and_local_vlm_image(tmp_path: Path) -> None:
    wav = _tone(tmp_path / "a.wav", freq=440.0, seconds=1.5)
    mode = {"accept": True}
    oai_seen: list[dict[str, Any]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"ok": True, "engine": "mock-tier05"}).encode("utf-8")
            elif self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "gemma-4-12b-it"}]}).encode("utf-8")
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/v1/analyze":
                probs = {"A": 0.92, "B": 0.08} if mode["accept"] else {"A": 0.52, "B": 0.48}
                resp: dict[str, Any] = {
                    "physical": {"engine_version": "mock-t05", "duration_s": 1.5},
                    "choice_decision": {
                        "task_family": "tuning",
                        "probs": probs,
                        "min_confidence": 0.72,
                        "min_margin": 0.35,
                        "aspect": "tuning",
                        "detail": "Mock sidecar tuning result.",
                    },
                }
            elif self.path == "/v1/chat/completions":
                oai_seen.append(body)
                resp = {
                    "id": "cmpl-local-vlm",
                    "model": "gemma-4-12b-it",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '{"summary":"local vlm","answer":"A. Steady","claims":[]}',
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 15},
                }
            else:
                self.send_error(404)
                return
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        root_url = f"http://127.0.0.1:{srv.server_address[1]}"
        env, log = _env(tmp_path)

        # 1. doctor --preset host --sidecar reports sidecar health and exits 0
        doc_p = _run_cli(["doctor", "--preset", "host", "--sidecar", root_url], env)
        assert doc_p.returncode == 0, doc_p.stdout + doc_p.stderr
        doc = json.loads(doc_p.stdout)
        assert doc["ready"] is True
        assert doc["tier05_sidecar"]["reachable"] is True

        # 2. ask --preset host --sidecar CRC accept -> status=complete, 0 PNGs, 0 cloud calls
        p_acc = _run_cli(
            ["ask", str(wav), "Steady? A. Steady B. Free", "--preset", "host", "--sidecar", root_url],
            env,
        )
        assert p_acc.returncode == 0, p_acc.stderr
        ev_acc = json.loads(p_acc.stdout)
        assert ev_acc["status"] == "complete"
        assert ev_acc["answer"].startswith("A.")
        assert not any(m["kind"] == "visual-probe" for m in ev_acc["measurements"])
        assert not log.exists()

        # 3. ask --preset host --sidecar CRC abstain -> status=partial, SPEC PNG, HOST_MULTIMODAL_DEFERRED
        mode["accept"] = False
        p_abs = _run_cli(
            ["ask", str(wav), "Steady? A. Steady B. Free", "--preset", "host", "--sidecar", root_url],
            env,
        )
        assert p_abs.returncode == 0, p_abs.stderr
        ev_abs = json.loads(p_abs.stdout)
        assert ev_abs["status"] == "partial"
        assert "HOST_MULTIMODAL_DEFERRED" in ev_abs["limitations"]
        assert any(m["kind"] == "visual-probe" for m in ev_abs["measurements"])
        assert not log.exists()

        # 4. ask --preset local --endpoint attaches SPEC PNG via OpenAI image_url at $0 cloud cost
        p_loc = _run_cli(
            [
                "ask",
                str(wav),
                "Describe the tone",
                "--preset",
                "local",
                "--endpoint",
                f"{root_url}/v1",
            ],
            env,
        )
        assert p_loc.returncode == 0, p_loc.stderr
        ev_loc = json.loads(p_loc.stdout)
        assert ev_loc["status"] == "complete"
        assert any(m["kind"] == "visual-probe" for m in ev_loc["measurements"])
        assert len(oai_seen) == 1
        part_types = [part["type"] for part in oai_seen[0]["messages"][1]["content"]]
        assert "image_url" in part_types
        assert not log.exists()
    finally:
        srv.shutdown()
        srv.server_close()


def test_visual_probe_cache_truncation_crc_nan_spans_and_ticks(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    wav = _tone(tmp_path / "base.wav", freq=440.0, seconds=1.5)
    inp = audio.identify(wav, "A", "subject")

    # 1. Truncated cache PNG (valid 24-byte magic+IHDR, missing IDAT/IEND) regenerates cleanly
    m1 = audio.diagnostic_visual_spec(inp, None, cache)
    png_p = Path(m1.result["path"])
    orig_bytes = png_p.read_bytes()
    png_p.write_bytes(orig_bytes[:32])
    m_regen_trunc = audio.diagnostic_visual_spec(inp, None, cache)
    assert m_regen_trunc.result["sha256"] == m1.result["sha256"]
    assert png_p.read_bytes() == orig_bytes
    _decode_png_rgb(png_p)

    # 2. Single-bit CRC corruption inside IDAT also triggers regeneration
    corrupted = bytearray(orig_bytes)
    corrupted[-20] ^= 0xFF
    png_p.write_bytes(bytes(corrupted))
    m_regen_crc = audio.diagnostic_visual_spec(inp, None, cache)
    assert m_regen_crc.result["sha256"] == m1.result["sha256"]
    _decode_png_rgb(png_p)

    # 3. Negative span start clamps cleanly to 0.0 instead of failing with LibsndfileError
    m_neg = audio.diagnostic_visual_spec(inp, (-1.0, 0.5), cache)
    assert m_neg.result["offset_s"] == 0.0
    assert m_neg.result["duration_s"] == 0.5
    _decode_png_rgb(Path(m_neg.result["path"]))

    # 4. 32-bit float WAV with NaN/Inf sanitizes cleanly with valid contrast
    t = np.arange(SR) / SR
    sig_nan = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    sig_nan[100] = np.nan
    sig_nan[200] = np.inf
    nan_wav = tmp_path / "nan.wav"
    sf.write(str(nan_wav), sig_nan[:, None], SR, subtype="FLOAT", format="WAV")
    m_nan = audio.diagnostic_visual_spec(audio.identify(nan_wav, "A", "subject"), None, cache)
    _, _, rgb_nan = _decode_png_rgb(Path(m_nan.result["path"]))
    assert int(rgb_nan[:576, 68:, :].max()) > 200

    # 5. Mono 1-channel and 24-bit FLAC inputs succeed
    mono_wav = _write_wav(tmp_path / "mono.wav", 0.2 * np.sin(2.0 * np.pi * 220.0 * t))
    m_mono = audio.diagnostic_visual_spec(audio.identify(mono_wav, "A", "subject"), None, cache)
    _decode_png_rgb(Path(m_mono.result["path"]))
    flac_p = tmp_path / "stereo.flac"
    sf.write(str(flac_p), np.stack([0.2 * np.sin(2.0 * np.pi * 330.0 * t)] * 2, axis=1), SR, subtype="PCM_24")
    m_flac = audio.diagnostic_visual_spec(audio.identify(flac_p, "A", "subject"), None, cache)
    _decode_png_rgb(Path(m_flac.result["path"]))

    # 6. Invalid numeric parameters raise AudioError (never ZeroDivisionError / NaN division)
    for bad_kw in ({"target_width": 0}, {"n_log_bins": 1}, {"max_duration_s": 0.0}):
        with pytest.raises(audio.AudioError):
            audio.diagnostic_visual_spec(inp, None, cache, **bad_kw)
    with pytest.raises(audio.AudioError):
        audio.diagnostic_visual_diff(inp, inp, None, cache, max_diff_db=0.0)
    with pytest.raises(audio.AudioError):
        audio.diagnostic_visual_diff(inp, inp, None, cache, lag_s=10.0)
    with pytest.raises(audio.AudioError):
        audio.diagnostic_visual_diff(inp, inp, None, cache, lag_s=-10.0)

    # 7. Sub-second span draws time ticks and large-offset (>100 s) label is not clipped at right edge
    sr_lo = 8000
    long_sig = 0.2 * np.sin(2.0 * np.pi * 440.0 * np.arange(130 * sr_lo) / sr_lo)
    long_wav = _write_wav(tmp_path / "long130.wav", long_sig[:, None], sr=sr_lo)
    inp_long = audio.identify(long_wav, "A", "subject")

    m_sub = audio.diagnostic_visual_spec(inp_long, (0.1, 0.4), cache)
    _, _, rgb_sub = _decode_png_rgb(Path(m_sub.result["path"]))
    assert int(np.sum(rgb_sub[576:, 68:, :] > 100)) > 0

    m_off = audio.diagnostic_visual_spec(inp_long, (120.0, 128.0), cache)
    _, _, rgb_off = _decode_png_rgb(Path(m_off.result["path"]))
    right_band = rgb_off[576 + 9 : 576 + 19, -36:, 0]
    lit_cols = np.where(np.any(right_band > 150, axis=0))[0]
    # '128s' is 30 px wide; verify 4 distinct glyph columns fit inside the right margin
    assert lit_cols.size >= 20
    assert int(lit_cols.max()) <= 33

    # 8. Clips > 60 s clamp cleanly to max_duration_s=60.0
    m_cap = audio.diagnostic_visual_spec(inp_long, None, cache)
    assert m_cap.result["duration_s"] == 60.0


def test_sub_bass_gate_clamped_focus_and_long_clip_diff_localization(tmp_path: Path) -> None:
    # 1. Faint articulated sub-bass floor (-50 dB in -15 dB mix) must NOT trigger active sub-bass
    faint_prof = evidence.Measurement(
        id="m0",
        kind="acoustic-profile",
        inputs=("A",),
        method="test",
        params={},
        result={
            "available": True,
            "overall_level_db": -14.9,
            "band_voice_clarity": {"sub_bass": "articulated"},
            "band_level_db": {"sub_bass": -52.4},
        },
    )
    assert tasks._profile_has_active_sub_bass(faint_prof) is False

    # Genuine articulated 55 Hz bass (-31.6 dB, 15.5 dB below overall) and steady 60 Hz masker (-19.5 dB) DO
    real_art_prof = evidence.Measurement(
        id="m0",
        kind="acoustic-profile",
        inputs=("A",),
        method="test",
        params={},
        result={
            "available": True,
            "overall_level_db": -16.1,
            "band_voice_clarity": {"sub_bass": "articulated"},
            "band_level_db": {"sub_bass": -31.6},
        },
    )
    real_steady_prof = evidence.Measurement(
        id="m0",
        kind="acoustic-profile",
        inputs=("A",),
        method="test",
        params={},
        result={
            "available": True,
            "overall_level_db": -16.0,
            "band_voice_clarity": {"sub_bass": "steady"},
            "band_level_db": {"sub_bass": -19.5},
        },
    )
    assert tasks._profile_has_active_sub_bass(real_art_prof) is True
    assert tasks._profile_has_active_sub_bass(real_steady_prof) is True

    # 2. Clamped focus duration: --focus 0-30 / 0-60 on a 3 s clip still attaches SPEC under cloud auto
    wav3 = _tone(tmp_path / "three.wav", freq=440.0, seconds=3.0)
    reply_p = _reply(tmp_path, {"summary": "ok", "answer": "yes", "claims": []})
    env, _ = _env(tmp_path, FAKE_GEMINI_REPLY=str(reply_p))

    p_inv = _run_cli(["investigate", str(wav3), "--focus", "0-30"], env)
    assert p_inv.returncode == 0, p_inv.stderr
    ev_inv = json.loads(p_inv.stdout)
    assert any(m["kind"] == "visual-probe" for m in ev_inv["measurements"])

    p_ask = _run_cli(["ask", str(wav3), "Is the sub-bass masked?", "--focus", "0-60"], env)
    assert p_ask.returncode == 0, p_ask.stderr
    ev_ask = json.loads(p_ask.stdout)
    assert any(m["kind"] == "visual-probe" for m in ev_ask["measurements"])

    # 3. Long 40 s clip with defect at 35-37 s localizes SPEC_DIFF to the defect window in compare & review
    sr16 = 16000
    t40 = np.arange(40 * sr16) / sr16
    a40 = 0.15 * np.sin(2.0 * np.pi * 220.0 * t40)
    b40 = a40.copy()
    b40[35 * sr16 : 37 * sr16] += 0.25 * np.sin(2.0 * np.pi * 60.0 * t40[35 * sr16 : 37 * sr16])
    wa40 = _write_wav(tmp_path / "a40.wav", a40[:, None], sr=sr16)
    wb40 = _write_wav(tmp_path / "b40.wav", b40[:, None], sr=sr16)

    p_cmp = _run_cli(["compare", str(wa40), str(wb40), "--preset", "host", "--probe-mode", "always"], env)
    assert p_cmp.returncode == 0, p_cmp.stderr
    ev_cmp = json.loads(p_cmp.stdout)
    vp_cmp = [m for m in ev_cmp["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_cmp) == 1
    assert vp_cmp[0]["result"]["offset_s"] <= 35.0
    assert vp_cmp[0]["result"]["offset_s"] + vp_cmp[0]["result"]["duration_s"] >= 37.0

    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps({"goals": ["keep low end clean"]}), encoding="utf-8")
    p_rev = _run_cli(
        ["review", str(wb40), "--brief", str(brief), "--before", str(wa40), "--preset", "host"], env
    )
    assert p_rev.returncode == 0, p_rev.stderr
    ev_rev = json.loads(p_rev.stdout)
    vp_rev = [m for m in ev_rev["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_rev) == 1
    assert vp_rev[0]["result"]["offset_s"] <= 35.0
    assert vp_rev[0]["result"]["offset_s"] + vp_rev[0]["result"]["duration_s"] >= 37.0


def test_host_counterbalance_mushra_mixed_sr_local_sidecar_and_doctor_env(tmp_path: Path) -> None:
    t = np.arange(int(3.0 * SR)) / SR
    rng = np.random.default_rng(29)
    base = 0.15 * np.sin(2.0 * np.pi * 220.0 * t) + 0.10 * np.sin(2.0 * np.pi * 330.0 * t)
    mod = base.copy()
    mod[SR : 2 * SR] = 0.18 * rng.standard_normal(SR)
    wa = _write_wav(tmp_path / "ha.wav", np.stack([base, base], axis=1))
    wb = _write_wav(tmp_path / "hb.wav", np.stack([mod, mod], axis=1))
    w16 = _tone(tmp_path / "h16.wav", freq=220.0, seconds=3.0, sr=16000)

    env, log = _env(tmp_path)

    # 1. compare --preset host --counterbalance, --mushra, and both -> partial, 1 SPEC_DIFF, 0 calls
    for extra_flags in (["--counterbalance"], ["--mushra"], ["--counterbalance", "--mushra"]):
        log.unlink(missing_ok=True)
        p = _run_cli(["compare", str(wa), str(wb), "--preset", "host", *extra_flags], env)
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        jsonschema.validate(ev, SCHEMA)
        assert ev["status"] == "partial"
        assert "HOST_MULTIMODAL_DEFERRED" in ev["limitations"]
        vp = [m for m in ev["measurements"] if m["kind"] == "visual-probe"]
        assert len(vp) == 1 and vp[0]["result"]["probe_type"] == "SPEC_DIFF"
        assert not log.exists()

    # 2. compare --preset host with mixed sample rates (diff.available == False) still emits SPEC_DIFF
    p_mix = _run_cli(["compare", str(wa), str(w16), "--preset", "host"], env)
    assert p_mix.returncode == 0, p_mix.stderr
    ev_mix = json.loads(p_mix.stdout)
    jsonschema.validate(ev_mix, SCHEMA)
    assert ev_mix["status"] == "partial"
    assert "DIFFERENCE_CHECK_UNAVAILABLE" in ev_mix["limitations"]
    assert any(m["kind"] == "visual-probe" for m in ev_mix["measurements"])

    # 3. compare --preset local --sidecar (no --endpoint) returns partial (never false complete)
    p_loc_sc = _run_cli(
        ["compare", str(wa), str(wb), "--preset", "local", "--sidecar", "http://127.0.0.1:1"], env
    )
    assert p_loc_sc.returncode == 0, p_loc_sc.stderr
    ev_loc_sc = json.loads(p_loc_sc.stdout)
    assert ev_loc_sc["status"] == "partial"
    assert ev_loc_sc["producer"] is None

    # 4. doctor respects AGENT_LISTENING_PRESET=host and rejects invalid AGENT_LISTENING_PRESET
    p_doc_ok = _run_cli(
        ["doctor"], {**env, "AGENT_LISTENING_PRESET": "host", "AGENT_LISTENING_GEMINI_API": "/nonexistent"}
    )
    assert p_doc_ok.returncode == 0, p_doc_ok.stderr
    assert json.loads(p_doc_ok.stdout)["ready"] is True

    p_doc_bad = _run_cli(["doctor"], {**env, "AGENT_LISTENING_PRESET": "bogus"})
    assert p_doc_bad.returncode == 2


def test_gemini_image_upload_cleanup_and_openai_image_reject_fast_fail(
    tmp_path: Path, monkeypatch: Any
) -> None:
    wav = _tone(tmp_path / "up.wav", seconds=1.0)
    inp = audio.identify(wav, "A", "subject")
    spec = audio.diagnostic_visual_spec(inp, None, tmp_path / "cache")
    png = Path(spec.result["path"])

    # 1. inline_limit_bytes=1 uploads and cleans up BOTH audio and PNG
    log = tmp_path / "upload_img.log"
    monkeypatch.setenv("FAKE_GEMINI_LOG", str(log))
    reply = gemini.listen(
        executable=str(FAKE_GEMINI),
        model="gemini-4-hydrogen",
        thinking="low",
        system="sys",
        prompt="prompt",
        audio=[wav],
        images=[png],
        schema={"type": "object"},
        inline_limit_bytes=1,
    )
    assert reply.payload
    cmds = [e["argv"][:2] for e in read_log(log)]
    assert cmds.count(["files", "upload"]) == 2
    assert cmds.count(["files", "delete"]) == 2

    # 2. OpenAI server rejecting image_url limit fails fast in 1 HTTP call (not 6 retries)
    attempts: list[dict[str, Any]] = []

    class RejectImgHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            attempts.append(json.loads(self.rfile.read(n).decode("utf-8")))
            err = b'{"error":{"message":"At most 0 image(s) allowed per prompt"}}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)

    srv = http.server.HTTPServer(("127.0.0.1", 0), RejectImgHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with pytest.raises(gemini.ProviderError) as exc_info:
            gemini.listen_openai(
                base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
                model="audio-only-local",
                thinking="low",
                system="sys",
                prompt="prompt",
                audio=[wav],
                images=[png],
                schema={"type": "object"},
            )
        assert exc_info.value.code == "OPENAI_IMAGE_UNSUPPORTED"
        assert len(attempts) == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_openai_audio_only_endpoint_auto_fallback_and_always_error(tmp_path: Path) -> None:
    """P1-1: audio-only local OpenAI endpoints strip images and retry cleanly under auto."""
    wav = _tone(tmp_path / "a2s.wav", freq=440.0, seconds=2.0)
    seen: list[dict[str, Any]] = []

    class AudioOnlyHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "audio-only-local"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            seen.append(body)
            content = body["messages"][1]["content"]
            if any(isinstance(p, dict) and p.get("type") == "image_url" for p in content):
                err = b'{"error":{"message":"image_url is not supported by this audio-only model"}}'
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            resp = {
                "id": "cmpl-audio-only",
                "model": "audio-only-local",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"summary":"Steady 440 Hz tone.","answer":"Steady tone","claims":[]}',
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12},
            }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.HTTPServer(("127.0.0.1", 0), AudioOnlyHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        endpoint = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        env, log = _env(tmp_path)

        # 1. local + auto retries same endpoint without image_url or SPEC legend and completes
        p_loc = _run_cli(
            ["ask", str(wav), "How does it sound?", "--preset", "local", "--endpoint", endpoint],
            env,
        )
        assert p_loc.returncode == 0, p_loc.stderr
        ev_loc = json.loads(p_loc.stdout)
        jsonschema.validate(ev_loc, SCHEMA)
        assert ev_loc["status"] == "complete"
        assert ev_loc["answer"] == "Steady tone"
        assert "VISUAL_PROBE_ATTACHED" not in ev_loc["limitations"]
        assert not any(m["kind"] == "visual-probe" for m in ev_loc["measurements"])
        assert len(seen) == 2
        first_types = [p["type"] for p in seen[0]["messages"][1]["content"]]
        second_types = [p["type"] for p in seen[1]["messages"][1]["content"]]
        assert "image_url" in first_types
        assert "image_url" not in second_types
        second_text = next(p["text"] for p in seen[1]["messages"][1]["content"] if p["type"] == "text")
        assert "SPEC legend" not in second_text
        assert not log.exists()

        # 2. hybrid + auto retries local audio-only BEFORE cloud escalation -> 0 cloud calls
        seen.clear()
        p_hyb = _run_cli(
            [
                "ask",
                str(wav),
                "Is the sub-bass masked?",
                "--preset",
                "hybrid",
                "--endpoint",
                endpoint,
            ],
            env,
        )
        assert p_hyb.returncode == 0, p_hyb.stderr
        ev_hyb = json.loads(p_hyb.stdout)
        jsonschema.validate(ev_hyb, SCHEMA)
        assert ev_hyb["status"] == "complete"
        assert "HYBRID_LOCAL_ACCEPTED" in ev_hyb["limitations"]
        assert "VISUAL_PROBE_ATTACHED" not in ev_hyb["limitations"]
        assert not any(m["kind"] == "visual-probe" for m in ev_hyb["measurements"])
        assert len(seen) == 2
        assert not log.exists()

        # 3. local + --visual-probe always fails fast with OPENAI_IMAGE_UNSUPPORTED (exit 3)
        seen.clear()
        p_always = _run_cli(
            [
                "ask",
                str(wav),
                "How does it sound?",
                "--preset",
                "local",
                "--endpoint",
                endpoint,
                "--visual-probe",
                "always",
            ],
            env,
        )
        assert p_always.returncode == 3
        ev_always = json.loads(p_always.stdout)
        assert ev_always["status"] == "failed"
        assert ev_always["error"]["code"] == "OPENAI_IMAGE_UNSUPPORTED"
        assert len(seen) == 1
    finally:
        srv.shutdown()
        srv.server_close()


def _vclaim(text: str, source: str | None, basis: str = "audio") -> dict[str, Any]:
    item: dict[str, Any] = {
        "text": text,
        "aspect": "pitch",
        "scale": "phrase",
        "loci": [{"clip": "A", "start": 0.1, "end": 0.6}],
        "relation": "none",
        "basis": basis,
        "confidence": "medium",
    }
    if source is not None:
        item["evidence_source"] = source
    return item


def test_hearing_provenance_is_structured_not_textual(tmp_path: Path) -> None:
    """Claim provenance comes from the structured `evidence_source`, never from claim wording."""
    wav = _tone(tmp_path / "tone.wav", freq=440.0, seconds=2.0)

    clip = prompts.ClipView("A", "subject", 2.0, 0.0, 2.0, 1)
    vp = prompts.VisualProbeView("SPEC_A", "SPEC", 0.0, 2.0, 25.0, 6400.0, "test")
    built = prompts.build("ask", [clip], question="Check 55 Hz", visual_probes=[vp])
    claim_schema = built.schema["properties"]["claims"]["items"]  # type: ignore[index]
    assert claim_schema["properties"]["evidence_source"]["enum"] == list(evidence.HEARING_SOURCES)
    assert "evidence_source" in claim_schema["required"]
    plain = prompts.build("ask", [clip], question="Check 55 Hz")
    assert "evidence_source" not in plain.schema["properties"]["claims"]["items"]["properties"]  # type: ignore[index]

    reply_payload = {
        "summary": "Spectrogram shows a 55 Hz trace that listening does not confirm.",
        "answer": "440 Hz is heard; 55 Hz only appears on the spectrogram.",
        "claims": [
            _vclaim(
                "This observation comes exclusively from the spectrogram; listening supplied no "
                "evidence for the 55 Hz trace.",
                "seen-only",
            ),
            _vclaim("The bass is only present in the second half and is clearly audible there.", "heard"),
            _vclaim("A steady 440 Hz tone, matching SPEC_A.", "heard+seen"),
            _vclaim("The brief says the tone should be steady.", "text-only"),
            _vclaim("Something at 55 Hz.", None),
            _vclaim("Maybe a hum.", "unknown"),
            _vclaim("Context note without confirmation.", None, basis="context"),
        ],
    }
    reply_p = _reply(tmp_path, reply_payload, "vis_only_reply.json")
    env, log = _env(tmp_path, FAKE_GEMINI_REPLY=str(reply_p))
    p = _run_cli(["ask", str(wav), "Is 55 Hz present?", "--visual-probe", "always"], env)
    assert p.returncode == 0, p.stderr
    ev = json.loads(p.stdout)
    jsonschema.validate(ev, SCHEMA)
    assert "VISUAL_ONLY_CLAIM_INTERCEPTED: 1" in ev["limitations"]
    assert "HEARING_UNCONFIRMED_WITHHELD: 2" in ev["limitations"]
    by_id = {c["id"]: c for c in ev["claims"] if c["origin"] == "model"}
    assert set(by_id) == {"c1", "c2", "c3", "c6"}
    assert by_id["c1"]["basis"] == "audio"
    assert by_id["c2"]["basis"] == "audio"
    assert by_id["c3"]["basis"] == "context"
    assert by_id["c6"]["basis"] == "context"
    gen = next(e for e in read_log(log) if e["argv"][:1] == ["generate"])["argv"]
    assert "evidence_source" in " ".join(gen)

    # Without an attached image, the same wording is untouched (no textual heuristics)
    p_nv = _run_cli(["ask", str(wav), "Is 55 Hz present?", "--visual-probe", "never"], env)
    ev_nv = json.loads(p_nv.stdout)
    assert len([c for c in ev_nv["claims"] if c["origin"] == "model"]) == 7
    assert not any(lim.startswith("VISUAL_ONLY") for lim in ev_nv["limitations"])


def test_visual_diff_mixed_sr_identical_tone_stays_neutral(tmp_path: Path) -> None:
    """P1-3: identical 440 Hz tone at 48 kHz vs 16 kHz produces a neutral SPEC_DIFF."""
    cache = tmp_path / "cache"
    w48 = _tone(tmp_path / "t48.wav", freq=440.0, seconds=2.0, sr=48000)
    w16 = _tone(tmp_path / "t16.wav", freq=440.0, seconds=2.0, sr=16000)
    ia = audio.identify(w48, "A", "before")
    ib = audio.identify(w16, "B", "after")
    m = audio.diagnostic_visual_diff(ia, ib, None, cache)
    _, _, rgb = _decode_png_rgb(Path(m.result["path"]))
    plot = rgb[:576, 68:, :].astype(np.int16)
    colored_frac = float(np.mean(np.abs(plot[:, :, 0] - plot[:, :, 2]) > 10))
    assert colored_frac < 0.005, f"spurious mixed-SR diff pixels: {colored_frac:.4%}"


def test_visual_spec_192khz_30s_transient_preserved_between_columns(tmp_path: Path) -> None:
    """P1-4: 4 ms 3 kHz impulse on 192 kHz 30 s audio never falls into inter-frame gaps."""
    cache = tmp_path / "cache"
    sr_hi = 192000
    n_tot = 30 * sr_hi
    n_burst = int(0.004 * sr_hi)
    tb = np.arange(n_burst, dtype=np.float64) / sr_hi
    burst = 0.8 * np.hanning(n_burst) * np.sin(2.0 * np.pi * 3000.0 * tb)

    responses: list[tuple[int, int]] = []
    for idx, t0 in enumerate((15.0, 15.01465)):
        sig = np.zeros(n_tot, dtype=np.float32)
        s0 = round(t0 * sr_hi)
        sig[s0 : s0 + n_burst] = burst.astype(np.float32)
        p_wav = tmp_path / f"hi192_{idx}.wav"
        sf.write(str(p_wav), sig[:, None], sr_hi, subtype="PCM_16", format="WAV")
        m = audio.diagnostic_visual_spec(audio.identify(p_wav, "A", "subject"), None, cache)
        _, _, rgb = _decode_png_rgb(Path(m.result["path"]))
        # > 1 kHz region near 15 s (center of 1024-wide plot)
        hi_slice = rgb[:200, 68 + 480 : 68 + 544, :]
        responses.append((int(hi_slice.max()), int(np.sum(hi_slice[:, :, 0] > 100))))

    for max_rgb, bright_px in responses:
        assert max_rgb >= 200
        assert bright_px >= 80


def test_visual_spec_antiphase_stereo_not_silent(tmp_path: Path) -> None:
    """P2-1: out-of-phase stereo L=-R preserves channel energy instead of canceling to silence."""
    cache = tmp_path / "cache"
    t = np.arange(SR, dtype=np.float64) / SR
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    anti_wav = _write_wav(tmp_path / "anti.wav", np.stack([sig, -sig], axis=1))
    sil_wav = _write_wav(tmp_path / "sil.wav", np.zeros((SR, 2), dtype=np.float64))

    m_anti = audio.diagnostic_visual_spec(audio.identify(anti_wav, "A", "subject"), None, cache)
    m_sil = audio.diagnostic_visual_spec(audio.identify(sil_wav, "A", "subject"), None, cache)
    assert m_anti.result["sha256"] != m_sil.result["sha256"]
    _, _, rgb_anti = _decode_png_rgb(Path(m_anti.result["path"]))
    plot_anti = rgb_anti[:576, 68:, :]
    assert int(plot_anti.max()) >= 200


def test_multichannel_10ch_wav_host_full_and_focus_succeed(tmp_path: Path) -> None:
    """P2-2: 10-channel WAV succeeds on host full-file (direct path) and focused excerpt (WAV)."""
    sr_lo = 16000
    t = np.arange(int(1.5 * sr_lo), dtype=np.float64) / sr_lo
    data10 = np.stack([0.1 * np.sin(2.0 * np.pi * (220.0 + 30.0 * k) * t) for k in range(10)], axis=1)
    wav10 = tmp_path / "ten_ch.wav"
    sf.write(str(wav10), data10, sr_lo, subtype="PCM_16", format="WAV")

    env, _ = _env(tmp_path)
    p_hear = _run_cli(["hear", str(wav10), "--preset", "host"], env)
    assert p_hear.returncode == 0, p_hear.stderr
    ev_hear = json.loads(p_hear.stdout)
    jsonschema.validate(ev_hear, SCHEMA)
    assert ev_hear["status"] == "partial"
    assert "HOST_MULTIMODAL_DEFERRED" in ev_hear["limitations"]
    assert "VISUAL_PROBE_ATTACHED" in ev_hear["limitations"]
    assert ev_hear["transport"][0]["path"] == str(wav10)
    assert ev_hear["transport"][0]["channels"] == 10
    assert ev_hear["transport"][0]["operation"] == "full"
    vp_h = [m for m in ev_hear["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_h) == 1 and Path(vp_h[0]["result"]["path"]).is_file()

    p_inv = _run_cli(["investigate", str(wav10), "--focus", "0-1", "--preset", "host"], env)
    assert p_inv.returncode == 0, p_inv.stderr
    ev_inv = json.loads(p_inv.stdout)
    jsonschema.validate(ev_inv, SCHEMA)
    assert ev_inv["status"] == "partial"
    assert ev_inv["transport"][0]["path"].endswith(".wav")
    assert ev_inv["transport"][0]["channels"] == 10
    assert Path(ev_inv["transport"][0]["path"]).is_file()
    vp_i = [m for m in ev_inv["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_i) == 1 and Path(vp_i[0]["result"]["path"]).is_file()


def test_long_recording_hear_visual_probe_always_matches_roi_spans(tmp_path: Path) -> None:
    """P2-3: long hear --visual-probe always renders SPEC matching sent RoI excerpts, not 0-30 s."""
    sr_lo = 8000
    n_tot = 120 * sr_lo
    sig = np.zeros(n_tot, dtype=np.float32)
    for center_s in (30.0, 70.0, 110.0):
        s0 = int((center_s - 4.0) * sr_lo)
        s1 = int((center_s + 4.0) * sr_lo)
        t_seg = np.arange(s1 - s0, dtype=np.float64) / sr_lo
        sig[s0:s1] = (0.3 * np.sin(2.0 * np.pi * 440.0 * t_seg)).astype(np.float32)
    long_wav = _write_wav(tmp_path / "long120.wav", sig[:, None], sr=sr_lo)

    class SidecarHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(n)
            body = json.dumps({"physical": {"engine_version": "mock-t05", "duration_s": 120.0}}).encode(
                "utf-8"
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.HTTPServer(("127.0.0.1", 0), SidecarHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        sidecar_url = f"http://127.0.0.1:{srv.server_address[1]}"
        reply_p = _reply(tmp_path, {"summary": "Three active passages.", "claims": []}, "long_reply.json")
        env, log = _env(tmp_path, FAKE_GEMINI_REPLY=str(reply_p))
        p = _run_cli(
            ["hear", str(long_wav), "--sidecar", sidecar_url, "--visual-probe", "always"],
            env,
        )
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        jsonschema.validate(ev, SCHEMA)
        tr_spans = [(round(tr["offset_s"], 2), round(tr["duration_s"], 2)) for tr in ev["transport"]]
        assert len(tr_spans) == 3
        assert tr_spans[0][0] > 0.0
        vp = [m for m in ev["measurements"] if m["kind"] == "visual-probe"]
        vp_spans = [(round(m["result"]["offset_s"], 2), round(m["result"]["duration_s"], 2)) for m in vp]
        assert vp_spans == tr_spans
        gen = next(e for e in read_log(log) if e["argv"][:1] == ["generate"])["argv"]
        i_args = [gen[i + 1] for i, tok in enumerate(gen) if tok == "-i"]
        for m in vp:
            assert m["result"]["path"] in i_args
    finally:
        srv.shutdown()
        srv.server_close()


def test_visual_diff_lag_propagated_into_prompt(tmp_path: Path) -> None:
    """P2-4: non-zero lag_s is preserved in VisualProbeView and stated in the prompt."""
    sr_lo = 16000
    rng = np.random.default_rng(42)
    t = np.arange(int(3.0 * sr_lo), dtype=np.float64) / sr_lo
    a = 0.2 * np.sin(2.0 * np.pi * 220.0 * t) + 0.1 * rng.standard_normal(t.size)
    b_core = a.copy()
    b_core[int(1.2 * sr_lo) : int(1.8 * sr_lo)] += 0.25 * np.sin(
        2.0 * np.pi * 880.0 * t[int(1.2 * sr_lo) : int(1.8 * sr_lo)]
    )
    b = np.concatenate([np.zeros(int(0.5 * sr_lo)), b_core])
    wa = _write_wav(tmp_path / "lag_a.wav", a[:, None], sr=sr_lo)
    wb = _write_wav(tmp_path / "lag_b.wav", b[:, None], sr=sr_lo)

    ia = audio.identify(wa, "A", "before")
    ib = audio.identify(wb, "B", "after")
    meas = audio.diagnostic_visual_diff(ia, ib, (0.0, 2.5), tmp_path / "cache", lag_s=0.5)
    view = tasks._visual_view_from_measurement(meas, "SPEC_DIFF", "lag test")
    assert abs(view.lag_s - 0.5) < 1e-4
    built = prompts.build(
        "compare",
        [
            prompts.ClipView("A", "before", 3.0, 0.0, 3.0, 1),
            prompts.ClipView("B", "after", 3.5, 0.0, 3.5, 1),
        ],
        visual_probes=[view],
    )
    assert "lag_s=+0.500 s" in built.prompt
    assert "t_B = t_A +0.500 s" in built.prompt

    # End-to-end CLI compare propagates lag_s into the prompt sent to the model
    reply_p = _reply(tmp_path, {"summary": "880 Hz tone added in B.", "claims": []}, "lag_reply.json")
    env, log = _env(tmp_path, FAKE_GEMINI_REPLY=str(reply_p))
    p = _run_cli(["compare", str(wa), str(wb), "--visual-probe", "always", "--probe-mode", "always"], env)
    assert p.returncode == 0, p.stderr
    gen = next(e for e in read_log(log) if e["argv"][:1] == ["generate"])["argv"]
    assert "t_B = t_A +0.5" in gen[1]


def test_added_ending_only_emits_spec_for_non_overlapping_tail(tmp_path: Path) -> None:
    """P2-5: when only a 3-6 s ending is added in B, emit SPEC_B for 3-6 s (not identical 0-3 s)."""
    sr_lo = 16000
    t3 = np.arange(3 * sr_lo, dtype=np.float64) / sr_lo
    a = 0.2 * np.sin(2.0 * np.pi * 440.0 * t3)
    tail = 0.25 * np.sin(2.0 * np.pi * 660.0 * t3)
    b_tail_only = np.concatenate([a, tail])
    b_both = np.concatenate([a + 0.15 * np.sin(2.0 * np.pi * 110.0 * t3), tail])

    wa = _write_wav(tmp_path / "end_a.wav", a[:, None], sr=sr_lo)
    wb_tail = _write_wav(tmp_path / "end_b_tail.wav", b_tail_only[:, None], sr=sr_lo)
    wb_both = _write_wav(tmp_path / "end_b_both.wav", b_both[:, None], sr=sr_lo)
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps({"goals": ["add a 3 s coda"]}), encoding="utf-8")
    env, _ = _env(tmp_path)

    # 1. review --before --preset host on tail-only addition -> SPEC covering 3.0-6.0 s of B
    p_rev = _run_cli(
        ["review", str(wb_tail), "--brief", str(brief), "--before", str(wa), "--preset", "host"],
        env,
    )
    assert p_rev.returncode == 0, p_rev.stderr
    ev_rev = json.loads(p_rev.stdout)
    jsonschema.validate(ev_rev, SCHEMA)
    vp_rev = [m for m in ev_rev["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_rev) == 1
    assert vp_rev[0]["result"]["probe_type"] == "SPEC"
    assert vp_rev[0]["inputs"] == ["B"]
    assert vp_rev[0]["result"]["offset_s"] == 3.0
    assert vp_rev[0]["result"]["duration_s"] == 3.0

    # 2. compare --preset host --probe-mode always on tail-only addition -> SPEC covering 3.0-6.0 s of B
    p_cmp = _run_cli(
        ["compare", str(wa), str(wb_tail), "--preset", "host", "--probe-mode", "always"],
        env,
    )
    assert p_cmp.returncode == 0, p_cmp.stderr
    ev_cmp = json.loads(p_cmp.stdout)
    vp_cmp = [m for m in ev_cmp["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_cmp) == 1
    assert vp_cmp[0]["result"]["probe_type"] == "SPEC"
    assert vp_cmp[0]["result"]["offset_s"] == 3.0

    # 3. overlap changed + added ending -> emits BOTH SPEC_DIFF (0-3 s) and SPEC_B (3-6 s)
    p_both = _run_cli(
        ["review", str(wb_both), "--brief", str(brief), "--before", str(wa), "--preset", "host"],
        env,
    )
    assert p_both.returncode == 0, p_both.stderr
    ev_both = json.loads(p_both.stdout)
    vp_both = [m for m in ev_both["measurements"] if m["kind"] == "visual-probe"]
    assert [m["result"]["probe_type"] for m in vp_both] == ["SPEC_DIFF", "SPEC"]
    assert vp_both[1]["inputs"] == ["B"]
    assert vp_both[1]["result"]["offset_s"] == 3.0


def test_compare_with_question_attaches_spec_diff_on_voi_region(tmp_path: Path) -> None:
    """P2-6: compare --question attaches SPEC_DIFF on main and follow-up calls for voi=True regions."""
    t = np.arange(int(3.0 * SR)) / SR
    rng = np.random.default_rng(19)
    base = 0.15 * np.sin(2.0 * np.pi * 220.0 * t) + 0.10 * np.sin(2.0 * np.pi * 330.0 * t)
    mod = base.copy()
    mod[int(1.0 * SR) : int(2.0 * SR)] = 0.18 * rng.standard_normal(SR)
    wa = _write_wav(tmp_path / "qa.wav", np.stack([base, base], axis=1))
    wb = _write_wav(tmp_path / "qb.wav", np.stack([mod, mod], axis=1))

    # Empty claims in main reply force follow-up on the uncovered 1-2 s voi=True region
    reply_p = _reply(tmp_path, {"summary": "checked", "claims": []}, "q_cmp_reply.json")
    env, log = _env(tmp_path, FAKE_GEMINI_REPLY=str(reply_p))
    p = _run_cli(["compare", str(wa), str(wb), "--question", "第 1 秒附近改了什么\uff1f"], env)
    assert p.returncode == 0, p.stderr
    ev = json.loads(p.stdout)
    jsonschema.validate(ev, SCHEMA)
    assert "VISUAL_PROBE_ATTACHED" in ev["limitations"]
    vp = [m for m in ev["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp) >= 1 and vp[0]["result"]["probe_type"] == "SPEC_DIFF"

    gens = [e["argv"] for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gens) == 2
    for argv in gens:
        i_args = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-i"]
        assert any(a.endswith(".png") for a in i_args)
        assert "SPEC_DIFF legend" in argv[1]


def test_recheck_claims_preserves_visual_probe_measurements(tmp_path: Path) -> None:
    """P2-7: recheck_claims keeps visual-probe PNG paths/hashes alongside VISUAL_PROBE_ATTACHED."""
    t = np.arange(int(3.0 * SR)) / SR
    rng = np.random.default_rng(17)
    base = 0.15 * np.sin(2.0 * np.pi * 220.0 * t)
    mod = base.copy()
    mod[SR : 2 * SR] = 0.2 * rng.standard_normal(SR)
    wa = _write_wav(tmp_path / "ra.wav", np.stack([base, base], axis=1))
    wb = _write_wav(tmp_path / "rb.wav", np.stack([mod, mod], axis=1))
    env, _ = _env(tmp_path)

    p = _run_cli(["compare", str(wa), str(wb), "--preset", "host"], env)
    assert p.returncode == 0, p.stderr
    ev = json.loads(p.stdout)
    vp_orig = [m for m in ev["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_orig) == 1

    rechecked = tasks.recheck_claims(ev)
    jsonschema.validate(rechecked, SCHEMA)
    assert "VISUAL_PROBE_ATTACHED" in rechecked["limitations"]
    vp_after = [m for m in rechecked["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp_after) == 1
    assert vp_after[0]["result"]["path"] == vp_orig[0]["result"]["path"]
    assert vp_after[0]["result"]["sha256"] == vp_orig[0]["result"]["sha256"]

    # Also verify identical review --before with SPEC visual-probe does not fail in recheck_claims
    brief = tmp_path / "b.json"
    brief.write_text(json.dumps({"goals": ["steady"]}), encoding="utf-8")
    p_id_rev = _run_cli(
        ["review", str(wa), "--brief", str(brief), "--before", str(wa), "--preset", "host"],
        env,
    )
    assert p_id_rev.returncode == 0, p_id_rev.stderr
    ev_id_rev = json.loads(p_id_rev.stdout)
    rechecked_id = tasks.recheck_claims(ev_id_rev)
    jsonschema.validate(rechecked_id, SCHEMA)
    assert any(m["kind"] == "visual-probe" for m in rechecked_id["measurements"])


def test_hear_host_with_valid_sidecar_completes_like_local(tmp_path: Path) -> None:
    """P3-1: hear --preset host --sidecar completes with valid sidecar claims/summary like local."""
    wav = _tone(tmp_path / "sc_hear.wav", freq=440.0, seconds=2.0)
    mode = {"with_claims": True}

    class HearSidecarHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(n)
            if mode["with_claims"]:
                payload: dict[str, Any] = {
                    "physical": {"engine_version": "mock-t05", "duration_s": 2.0},
                    "hear_summary": "Steady 440 Hz tone from Tier 0.5 sidecar.",
                    "hear_claims": [
                        {
                            "text": "Continuous 440 Hz pitch center over 0-2 s.",
                            "aspect": "pitch",
                            "scale": "work",
                            "loci": [{"start": 0.0, "end": 2.0}],
                        }
                    ],
                }
            else:
                payload = {"physical": {"engine_version": "mock-t05", "duration_s": 2.0}}
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.HTTPServer(("127.0.0.1", 0), HearSidecarHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        sidecar_url = f"http://127.0.0.1:{srv.server_address[1]}"
        env, _ = _env(tmp_path)

        p_loc = _run_cli(["hear", str(wav), "--preset", "local", "--sidecar", sidecar_url], env)
        p_host = _run_cli(["hear", str(wav), "--preset", "host", "--sidecar", sidecar_url], env)
        assert p_loc.returncode == 0, p_loc.stderr
        assert p_host.returncode == 0, p_host.stderr
        ev_loc = json.loads(p_loc.stdout)
        ev_host = json.loads(p_host.stdout)
        jsonschema.validate(ev_host, SCHEMA)
        assert ev_loc["status"] == ev_host["status"] == "complete"
        assert ev_host["summary"] == ev_loc["summary"] == "Steady 440 Hz tone from Tier 0.5 sidecar."
        assert [c["text"] for c in ev_host["claims"]] == [c["text"] for c in ev_loc["claims"]]
        assert not any(m["kind"] == "visual-probe" for m in ev_host["measurements"])
        assert "HOST_MULTIMODAL_DEFERRED" not in ev_host["limitations"]

        # When sidecar has no hear_claims / hear_summary, host still defers cleanly with SPEC PNG
        mode["with_claims"] = False
        p_defer = _run_cli(["hear", str(wav), "--preset", "host", "--sidecar", sidecar_url], env)
        assert p_defer.returncode == 0, p_defer.stderr
        ev_defer = json.loads(p_defer.stdout)
        jsonschema.validate(ev_defer, SCHEMA)
        assert ev_defer["status"] == "partial"
        assert "HOST_MULTIMODAL_DEFERRED" in ev_defer["limitations"]
        assert any(m["kind"] == "visual-probe" for m in ev_defer["measurements"])
    finally:
        srv.shutdown()
        srv.server_close()
