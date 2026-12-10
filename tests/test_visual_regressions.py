"""Regressions: hearing provenance, measurement references, mixed-rate SPEC_DIFF, OpenAI fallbacks,
host sidecar abstention, per-call visual evidence, added-ending probes and lagged focus coordinates."""

from __future__ import annotations

import hashlib
import http.server
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import soundfile as sf

from agent_listening import audio, gemini, prompts, tasks
from conftest import read_log
from test_visual_probe import SCHEMA, _decode_png_rgb, _env, _reply, _run_cli


def _refs_resolve(ev: dict[str, Any]) -> None:
    ids = {m["id"] for m in ev["measurements"]}
    dangling = [
        (c["id"], k["measurement"])
        for c in ev["claims"]
        for k in c["checks"]
        if k.get("measurement") is not None and k["measurement"] not in ids
    ]
    assert not dangling, dangling


@contextmanager
def _json_server(handler: Callable[[str, dict[str, Any]], tuple[int, dict[str, Any]]]) -> Iterator[str]:
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._send(*handler(self.path, {}))

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            self._send(*handler(self.path, json.loads(self.rfile.read(n).decode("utf-8") or "{}")))

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def _colored_pixels(meas: Any) -> int:
    _, _, rgb = _decode_png_rgb(Path(meas.result["path"]))
    plot = rgb[:576, 68:, :].astype(np.int16)
    return int(np.sum(np.abs(plot[:, :, 0] - plot[:, :, 2]) > 10))


def test_mixed_rate_spec_diff_has_no_resampling_or_crop_artifacts(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    sr = 48000
    t = np.arange(3 * sr) / sr
    x = 0.3 * np.cos(2 * np.pi * 3900 * t) + 0.2 * np.cos(2 * np.pi * 250 * t)
    sf.write(tmp_path / "a48.wav", x, 48000, subtype="FLOAT")
    sf.write(tmp_path / "b8.wav", x[::6], 8000, subtype="FLOAT")
    ia = audio.identify(tmp_path / "a48.wav", "A", "before")
    ib = audio.identify(tmp_path / "b8.wav", "B", "after")
    assert _colored_pixels(audio.diagnostic_visual_diff(ia, ib, None, cache)) == 0

    y = sum(0.1 * np.cos(2 * np.pi * f * t) for f in (129, 997, 3008, 5025, 6251))
    sf.write(tmp_path / "c48.wav", y, 48000, subtype="FLOAT")
    sf.write(tmp_path / "d16.wav", y[::3], 16000, subtype="FLOAT")
    ic = audio.identify(tmp_path / "c48.wav", "A", "before")
    idd = audio.identify(tmp_path / "d16.wav", "B", "after")
    for span in (None, (0.1234, 2.8765)):
        assert _colored_pixels(audio.diagnostic_visual_diff(ic, idd, span, cache)) == 0
        assert _colored_pixels(audio.diagnostic_visual_diff(idd, ic, span, cache)) == 0
    lagged = np.concatenate([np.zeros(8000), y[::3]])
    sf.write(tmp_path / "lag16.wav", lagged, 16000, subtype="FLOAT")
    il = audio.identify(tmp_path / "lag16.wav", "B", "after")
    assert _colored_pixels(audio.diagnostic_visual_diff(ic, il, None, cache, lag_s=0.5)) == 0

    # Real changes stay visible across rates: a 4 ms transient and a -3 dB partial
    z = y.copy()
    n = int(0.004 * sr)
    s0 = int(1.5 * sr)
    z[s0 : s0 + n] += 0.6 * np.hanning(n) * np.sin(2 * np.pi * 2000 * t[:n])
    sf.write(tmp_path / "tr16.wav", z[::3], 16000, subtype="FLOAT")
    it = audio.identify(tmp_path / "tr16.wav", "B", "after")
    assert _colored_pixels(audio.diagnostic_visual_diff(ic, it, (0.1234, 2.8765), cache)) > 500
    w = y.copy()
    m = (t >= 1) & (t < 2)
    w[m] -= 0.1 * (1 - 10 ** (-3 / 20)) * np.cos(2 * np.pi * 997 * t[m])
    sf.write(tmp_path / "ch16.wav", w[::3], 16000, subtype="FLOAT")
    iw = audio.identify(tmp_path / "ch16.wav", "B", "after")
    assert _colored_pixels(audio.diagnostic_visual_diff(ic, iw, None, cache)) > 500


def _colored_by_time(meas: Any) -> tuple[np.ndarray, np.ndarray]:
    _, _, rgb = _decode_png_rgb(Path(meas.result["path"]))
    plot = rgb[:576, 68:, :].astype(np.int16)
    cols = np.sum(np.abs(plot[:, :, 0] - plot[:, :, 2]) > 10, axis=0)
    res = meas.result
    return res["offset_s"] + np.arange(cols.size) / (cols.size - 1) * res["duration_s"], cols


def test_spec_diff_covers_physical_span_at_any_rate_pair(tmp_path: Path) -> None:
    cache = tmp_path / "cache"

    def tone(sr: int, lead_s: float = 0.0, events: tuple[tuple[float, float], ...] = ()) -> np.ndarray:
        t = np.arange(int(2.0 * sr)) / sr
        x = 0.3 * np.sin(2 * np.pi * 440 * t)
        for lo, hi in events:
            m = (t >= lo) & (t < hi)
            x[m] += 0.2 * np.sin(2 * np.pi * 2000 * t[m])
        return np.concatenate([np.zeros(round(lead_s * sr)), x])

    def ident(name: str, x: np.ndarray, sr: int, label: str) -> audio.Input:
        sf.write(tmp_path / name, x, sr, subtype="FLOAT")
        return audio.identify(tmp_path / name, label, "before" if label == "A" else "after")

    for sr_a, sr_b, lead in (
        (48000, 47999, 0.0),
        (16000, 11025, 0.0),
        (48000, 44100, 0.0),
        (48000, 16000, 0.0),
        (44100, 44100, 0.0),
        (48000, 47999, 0.25),
        (16000, 11025, 0.25),
    ):
        tag = f"{sr_a}_{sr_b}_{lead}"
        ia = ident(f"a{tag}.wav", tone(sr_a), sr_a, "A")
        same = ident(f"z{tag}.wav", tone(sr_b, lead), sr_b, "B")
        ending = ident(f"e{tag}.wav", tone(sr_b, lead, ((1.85, 2.0),)), sr_b, "B")
        short = ident(f"s{tag}.wav", tone(sr_b, lead, ((0.13, 0.145),)), sr_b, "B")
        for span in (None, (0.1234, 0.149), (0.1234, 0.8765), (1.7, 2.0)):
            lo, hi = span if span is not None else (0.0, 2.0)
            z = audio.diagnostic_visual_diff(ia, same, span, cache, lag_s=lead)
            assert z.result["offset_s"] == round(lo, 3), (tag, span)
            assert z.result["duration_s"] == round(hi - lo, 3), (tag, span, z.result["duration_s"])
            assert _colored_pixels(z) == 0, (tag, span)
            t_e, c_e = _colored_by_time(audio.diagnostic_visual_diff(ia, ending, span, cache, lag_s=lead))
            if hi >= 1.95:
                assert (c_e[(t_e >= 1.88) & (t_e <= 1.995)] > 0).all(), (tag, span)
                assert c_e[t_e < 1.78].sum() == 0, (tag, span)
            else:
                assert c_e.sum() == 0, (tag, span)
            t_s, c_s = _colored_by_time(audio.diagnostic_visual_diff(ia, short, span, cache, lag_s=lead))
            if lo <= 0.13 and hi >= 0.145:
                assert (c_s[(t_s >= 0.13) & (t_s <= 0.145)] > 0).all(), (tag, span)
                assert c_s[t_s > 0.25].sum() == 0, (tag, span)
            else:
                assert c_s.sum() == 0, (tag, span)


def test_resampler_keeps_exact_time_grid() -> None:
    sr = 48000
    t = np.arange(3 * sr) / sr
    x = 0.3 * np.cos(2 * np.pi * 1900 * t) + 0.2 * np.cos(2 * np.pi * 250 * t)
    out = audio._resample_bandlimited(x, 48000, 8000)
    assert out.size == x[::6].size
    assert float(np.max(np.abs(out[2000:-2000] - x[::6][2000:-2000]))) < 1e-3
    up = audio._resample_bandlimited(x[::6], 8000, 44100)
    assert up.size == round(x[::6].size * 44100 / 8000)


def test_openai_rejection_classifier_names_refused_item() -> None:
    c = gemini.classify_openai_rejection
    assert c("OPENAI_HTTP_400", "At most 0 image(s) allowed per prompt for this audio-only model") == "image"
    assert c("OPENAI_HTTP_400", "At most 1 audio(s) allowed per prompt") == "audio-limit"
    assert (
        c(
            "OPENAI_HTTP_400",
            "Invalid value: 'input_audio'. Supported values are: 'text', 'image_url', 'audio_url'.",
        )
        == "audio-format"
    )
    assert c(
        "OPENAI_HTTP_400", "Invalid value: 'image_url'. Supported values are: 'text', 'input_audio'."
    ) == ("image")
    assert c("OPENAI_HTTP_415", "Unsupported image format: image/png") == "image"
    assert c("OPENAI_HTTP_400", "response_format json_schema is not supported") == "other"


def _chat_ok(content: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    return 200, {
        "id": "cmpl-1",
        "model": "local",
        "choices": [{"message": {"role": "assistant", "content": json.dumps(content)}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def _tone_wav(path: Path, seconds: float = 2.0, sr: int = 16000) -> Path:
    t = np.arange(int(seconds * sr)) / sr
    sf.write(path, 0.2 * np.sin(2 * np.pi * 440 * t), sr, subtype="PCM_16")
    return path


def test_openai_audio_only_image_limit_and_audio_format_switch(tmp_path: Path) -> None:
    wav = _tone_wav(tmp_path / "t.wav")
    answer = {"summary": "Steady tone.", "answer": "Steady", "claims": []}
    seen: list[list[str]] = []

    def audio_only(path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if path.endswith("/models"):
            return 200, {"data": [{"id": "audio-only"}]}
        types = [p["type"] for p in body["messages"][1]["content"]]
        seen.append(types)
        if "image_url" in types:
            msg = "At most 0 image(s) allowed per prompt for this audio-only model"
            return 400, {"error": {"message": msg}}
        return _chat_ok(answer)

    env, log = _env(tmp_path)
    with _json_server(audio_only) as url:
        args = ["ask", str(wav), "How does it sound?", "--endpoint", f"{url}/v1"]
        p = _run_cli([*args, "--preset", "local"], env)
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        assert ev["status"] == "complete" and ev["answer"] == "Steady"
        assert "image_url" in seen[0] and "image_url" not in seen[1]
        assert not any(m["kind"] == "visual-probe" for m in ev["measurements"])
        seen.clear()
        p_h = _run_cli([*args, "--preset", "hybrid"], env)
        assert p_h.returncode == 0, p_h.stderr
        assert "HYBRID_LOCAL_ACCEPTED" in json.loads(p_h.stdout)["limitations"]
        assert not log.exists()
        p_always = _run_cli([*args, "--preset", "local", "--visual-probe", "always"], env)
        assert p_always.returncode == 3
        assert json.loads(p_always.stdout)["error"]["code"] == "OPENAI_IMAGE_UNSUPPORTED"

    seen.clear()

    def audio_url_only(path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if path.endswith("/models"):
            return 200, {"data": [{"id": "vlm"}]}
        types = [p["type"] for p in body["messages"][1]["content"]]
        seen.append(types)
        if "input_audio" in types:
            msg = "Invalid value: 'input_audio'. Supported values are: 'text', 'image_url', 'audio_url'."
            return 400, {"error": {"message": msg}}
        return _chat_ok(answer)

    with _json_server(audio_url_only) as url:
        p2 = _run_cli(
            [
                "ask",
                str(wav),
                "Q?",
                "--endpoint",
                f"{url}/v1",
                "--preset",
                "local",
                "--visual-probe",
                "always",
            ],
            env,
        )
        assert p2.returncode == 0, p2.stderr
        ev2 = json.loads(p2.stdout)
        assert seen[-1].count("image_url") == 1 and "audio_url" in seen[-1]
        assert "VISUAL_PROBE_ATTACHED" in ev2["limitations"]
        assert any(m["kind"] == "visual-probe" for m in ev2["measurements"])

    def png_415(path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if path.endswith("/models"):
            return 200, {"data": [{"id": "vlm"}]}
        types = [p["type"] for p in body["messages"][1]["content"]]
        if "image_url" in types:
            return 415, {"error": {"message": "Unsupported image format: image/png"}}
        return _chat_ok(answer)

    with _json_server(png_415) as url:
        p3 = _run_cli(["ask", str(wav), "Q?", "--endpoint", f"{url}/v1", "--preset", "local"], env)
        assert p3.returncode == 0, p3.stderr
        assert json.loads(p3.stdout)["status"] == "complete"


def _sidecar(claims: list[dict[str, Any]], summary: str, offset: float, dur: float):  # type: ignore[no-untyped-def]
    def handler(path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, {
            "physical": {"engine_version": "mock-t05", "duration_s": dur, "offset_s": offset},
            "hear_claims": claims,
            "hear_summary": summary,
        }

    return handler


def test_host_sidecar_placeholder_defers_and_focus_maps_to_recording_time(tmp_path: Path) -> None:
    wav = _tone_wav(tmp_path / "four.wav", seconds=4.0)
    env, _ = _env(tmp_path)
    placeholder = _sidecar([], "Culture-neutral physical event analysis completed.", 0.0, 4.0)
    with _json_server(placeholder) as url:
        p = _run_cli(["hear", str(wav), "--preset", "host", "--sidecar", url], env)
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        assert ev["status"] == "partial"
        assert "HOST_MULTIMODAL_DEFERRED" in ev["limitations"]
        assert any(m["kind"] == "visual-probe" for m in ev["measurements"])
        _refs_resolve(ev)

    claim = {
        "text": "Steady pitch.",
        "aspect": "pitch",
        "scale": "phrase",
        "loci": [{"start": 0.0, "end": 1.0}],
    }
    with _json_server(_sidecar([claim], "", 2.0, 1.0)) as url:
        p = _run_cli(["hear", str(wav), "--preset", "host", "--sidecar", url, "--focus", "2-3"], env)
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        jsonschema.validate(ev, SCHEMA)
        assert ev["status"] == "complete"
        _refs_resolve(ev)
        by_id = {c["id"]: c for c in ev["claims"]}
        assert by_id["t05_h0"]["loci"][0]["start"] == 2.0 and by_id["t05_h0"]["loci"][0]["end"] == 3.0
        for c in ev["claims"]:
            for loc in c["loci"]:
                assert 2.0 <= loc["start"] <= loc["end"] <= 3.0, c


def test_recheck_preserves_measurement_ids_and_references(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(3 * sr) / sr
    a = 0.2 * np.sin(2 * np.pi * 220 * t)
    b = a.copy()
    b[sr : 2 * sr] += 0.2 * np.sin(2 * np.pi * 660 * t[sr : 2 * sr])
    wa = tmp_path / "a.wav"
    wb = tmp_path / "b.wav"
    sf.write(wa, a, sr, subtype="PCM_16")
    sf.write(wb, b, sr, subtype="PCM_16")
    brief = tmp_path / "brief.json"
    brief.write_text(
        json.dumps(
            {
                "goals": ["steady"],
                "protect": [{"id": "p1", "text": "intro", "loci": [{"start": 0, "end": 0.7}]}],
            }
        ),
        encoding="utf-8",
    )
    env, _ = _env(tmp_path)
    p = _run_cli(
        [
            "review",
            str(wb),
            "--brief",
            str(brief),
            "--before",
            str(wa),
            "--preset",
            "host",
            "--visual-probe",
            "always",
        ],
        env,
    )
    assert p.returncode == 0, p.stderr
    ev = json.loads(p.stdout)
    kinds = [m["kind"] for m in ev["measurements"]]
    assert "visual-probe" in kinds and "stl-protect" in kinds
    _refs_resolve(ev)
    after = tasks.recheck_claims(ev)
    jsonschema.validate(after, SCHEMA)
    assert [(m["id"], m["kind"]) for m in after["measurements"]] == [
        (m["id"], m["kind"]) for m in ev["measurements"]
    ]
    assert after["measurements"] == ev["measurements"]
    _refs_resolve(after)
    before_refs = {c["id"]: [(k["name"], k.get("measurement")) for k in c["checks"]] for c in ev["claims"]}
    after_refs = {c["id"]: [(k["name"], k.get("measurement")) for k in c["checks"]] for c in after["claims"]}
    assert before_refs == after_refs

    # Legacy documents without measured identity/difference get them appended under fresh IDs
    legacy = dict(ev)
    legacy["measurements"] = [
        m for m in ev["measurements"] if m["kind"] not in ("pcm-identity", "signal-difference")
    ]
    legacy["claims"] = [c for c in ev["claims"] if c["origin"] != "measurement" or c["id"] != "d0"]
    out = tasks.recheck_claims(legacy)
    new_ids = [m["id"] for m in out["measurements"]]
    assert len(new_ids) == len(set(new_ids))
    assert new_ids[: len(legacy["measurements"])] == [m["id"] for m in legacy["measurements"]]


def test_prompt_states_per_clip_locus_origin_for_lagged_focus() -> None:
    views = [
        prompts.ClipView("A", "before", 3.2, 5.9, 20.0, 1),
        prompts.ClipView("B", "after", 3.2, 6.4, 20.5, 1),
    ]
    vp = prompts.VisualProbeView("SPEC_DIFF", "SPEC_DIFF", 5.9, 3.2, 25.0, 6400.0, "diff", lag_s=0.5)
    built = prompts.build("compare-focus", views, region=(2.0, 3.2), visual_probes=[vp])
    assert "5.90 s into" in built.prompt and "6.40 s into" in built.prompt
    assert "clip A recording time" in built.prompt
    assert "subtract 5.90 s" in built.prompt
    zero = prompts.VisualProbeView("SPEC_DIFF", "SPEC_DIFF", 0.0, 3.0, 25.0, 6400.0, "diff")
    plain = prompts.build("compare", [views[0], views[1]], visual_probes=[zero])
    assert "lag_s" not in plain.prompt


def _two(tmp_path: Path, a: np.ndarray, b: np.ndarray, sr: int) -> tuple[Path, Path]:
    wa = tmp_path / "ca.wav"
    wb = tmp_path / "cb.wav"
    sf.write(wa, a, sr, subtype="PCM_16")
    sf.write(wb, b, sr, subtype="PCM_16")
    return wa, wb


def test_counterbalanced_direct_probe_includes_added_ending(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(3)
    t4 = np.arange(4 * sr) / sr
    a = 0.15 * np.sin(2 * np.pi * 220 * t4)
    b_core = a.copy()
    b_core[sr : 2 * sr] = 0.2 * rng.standard_normal(sr)
    tail = 0.2 * np.sin(2 * np.pi * 660 * np.arange(sr) / sr)
    wa, wb = _two(tmp_path, a, np.concatenate([b_core, tail]), sr)
    reply = _reply(tmp_path, {"summary": "checked", "claims": []}, "r.json")
    env, log = _env(tmp_path, FAKE_GEMINI_REPLY=str(reply))
    p = _run_cli(["compare", str(wa), str(wb), "--visual-probe", "always", "--counterbalance"], env)
    assert p.returncode == 0, p.stderr
    ev = json.loads(p.stdout)
    jsonschema.validate(ev, SCHEMA)
    vp = [m for m in ev["measurements"] if m["kind"] == "visual-probe"]
    tails = [m for m in vp if m["result"]["probe_type"] == "SPEC" and m["inputs"] == ["B"]]
    assert tails and tails[0]["result"]["offset_s"] == 4.0
    gens = [e["argv"] for e in read_log(log) if e["argv"][:1] == ["generate"]]
    sent = {argv[i + 1] for argv in gens for i, tok in enumerate(argv) if tok == "-i"}
    assert tails[0]["result"]["path"] in sent
    for argv in gens:
        if tails[0]["result"]["path"] in argv:
            assert "SPEC_B" in argv[1]


def _sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_default_compare_probes_added_ending_with_image_and_matching_audio(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(3)
    t4 = np.arange(4 * sr) / sr
    a = 0.15 * np.sin(2 * np.pi * 220 * t4)
    b_core = a.copy()
    b_core[sr : 2 * sr] = 0.2 * rng.standard_normal(sr)
    tail = 0.2 * np.sin(2 * np.pi * 660 * np.arange(sr) / sr)
    wa, wb = _two(tmp_path, a, np.concatenate([b_core, tail]), sr)
    reply = _reply(tmp_path, {"summary": "checked", "claims": []}, "r.json")
    for extra, n_tail_calls in (([], 1), (["--counterbalance"], 2)):
        run = tmp_path / ("cb" if extra else "plain")
        run.mkdir()
        env, log = _env(run, FAKE_GEMINI_REPLY=str(reply))
        p = _run_cli(["compare", str(wa), str(wb), *extra], env)
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        jsonschema.validate(ev, SCHEMA)
        tails = [
            m
            for m in ev["measurements"]
            if m["kind"] == "visual-probe" and m["result"]["probe_type"] == "SPEC" and m["inputs"] == ["B"]
        ]
        assert len(tails) == 1, extra
        res = tails[0]["result"]
        assert res["offset_s"] == 4.0 and res["duration_s"] == 1.0
        assert res["sha256"] == _sha(res["path"])
        trs = {t["path"]: t for t in ev["transport"]}
        tail_calls = []
        for e in read_log(log):
            argv = e["argv"]
            if argv[:1] != ["generate"]:
                continue
            ins = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-i"]
            if res["path"] in ins:
                assert "SPEC_B" in argv[1]
                tail_calls.append([trs[x] for x in ins if x in trs])
        assert len(tail_calls) == n_tail_calls, extra
        orders = set()
        for audio_in in tail_calls:
            b_main = next(t for t in audio_in if t["input"] == "B")
            assert b_main["offset_s"] <= 4.0 and b_main["offset_s"] + b_main["duration_s"] >= 5.0 - 1e-6
            assert b_main["sha256"] == _sha(b_main["path"])
            sent, sent_sr = sf.read(b_main["path"], always_2d=True)
            seg = sent[round((4.0 - b_main["offset_s"]) * sent_sr) :, 0]
            spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
            assert abs(np.argmax(spec) * sent_sr / seg.size - 660.0) < 5.0
            orders.add(tuple(t["input"] for t in audio_in[:2]))
        assert len(orders) == n_tail_calls

    run = tmp_path / "never"
    run.mkdir()
    env, log = _env(run, FAKE_GEMINI_REPLY=str(reply))
    p = _run_cli(["compare", str(wa), str(wb), "--counterbalance", "--visual-probe", "never"], env)
    assert p.returncode == 0, p.stderr
    ev = json.loads(p.stdout)
    assert not any(m["kind"] == "visual-probe" for m in ev["measurements"])
    gens = [e["argv"] for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert gens and not any(tok.endswith(".png") for argv in gens for tok in argv)


def test_visual_evidence_follows_each_call_that_used_the_png(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(5)
    t = np.arange(12 * sr) / sr
    a = 0.15 * np.sin(2 * np.pi * 220 * t)
    b = a.copy()
    b[5 * sr : int(6.2 * sr)] = 0.2 * rng.standard_normal(int(1.2 * sr))
    wa, wb = _two(tmp_path, a, b, sr)
    calls: list[tuple[bool, bool, str]] = []

    def endpoint(path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if path.endswith("/models"):
            return 200, {"data": [{"id": "local"}]}
        content = body["messages"][1]["content"]
        text = next(p["text"] for p in content if p["type"] == "text")
        images = [p["image_url"]["url"] for p in content if p["type"] == "image_url"]
        main = "earlier or reference version" in text
        calls.append((main, bool(images), text))
        if main and images:
            return 400, {"error": {"message": "At most 0 image(s) allowed per prompt for audio over 10 s"}}
        return _chat_ok({"summary": "checked", "claims": []})

    env, _ = _env(tmp_path)
    with _json_server(endpoint) as url:
        p = _run_cli(
            [
                "compare",
                str(wa),
                str(wb),
                "--question",
                "What changed?",
                "--preset",
                "local",
                "--endpoint",
                f"{url}/v1",
            ],
            env,
        )
    assert p.returncode == 0, p.stderr
    ev = json.loads(p.stdout)
    jsonschema.validate(ev, SCHEMA)
    assert [(m, i) for m, i, _ in calls[:2]] == [(True, True), (True, False)]
    follow = [c for c in calls if not c[0]]
    assert follow and follow[0][1]
    vp = [m for m in ev["measurements"] if m["kind"] == "visual-probe"]
    assert len(vp) == 1 and vp[0]["result"]["probe_type"] == "SPEC_DIFF"
    assert vp[0]["result"]["sha256"] and Path(vp[0]["result"]["path"]).is_file()
    assert (
        f"{vp[0]['result']['duration_s']:.2f} s starting at {vp[0]['result']['offset_s']:.2f} s"
        in follow[0][2]
    )
    assert ev["limitations"].count("VISUAL_PROBE_ATTACHED") == 1
    _refs_resolve(ev)


def test_host_full_multichannel_float_reports_no_untaken_transforms(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(int(1.5 * sr)) / sr
    data = np.stack([0.1 * np.sin(2 * np.pi * f * t) for f in (220, 330, 440)], axis=1)
    wav = tmp_path / "three.wav"
    sf.write(wav, data, sr, subtype="FLOAT")
    env, _ = _env(tmp_path)
    ev = json.loads(_run_cli(["hear", str(wav), "--preset", "host"], env).stdout)
    assert ev["transport"][0]["path"] == str(wav)
    assert "MODEL_INPUT_MONO" not in ev["limitations"]
    assert not any(lim.startswith("TRANSPORT_QUANTIZED") for lim in ev["limitations"])
    ev_f = json.loads(_run_cli(["hear", str(wav), "--preset", "host", "--focus", "0.2-1.2"], env).stdout)
    assert "MODEL_INPUT_MONO" not in ev_f["limitations"]
    assert "TRANSPORT_QUANTIZED_TO_PCM24: A" in ev_f["limitations"]
    ev_d = json.loads(_run_cli(["hear", str(wav), "--dry-run"], env).stdout)
    assert "MODEL_INPUT_MONO" in ev_d["limitations"]


def test_lagged_focus_probe_prompt_gives_same_clip_time_for_both_excerpts(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(9)
    t = np.arange(20 * sr) / sr
    a = 0.15 * np.sin(2 * np.pi * 220 * t) + 0.02 * rng.standard_normal(t.size)
    b_core = a.copy()
    b_core[int(7.9 * sr) : int(9.1 * sr)] += 0.25 * np.sin(2 * np.pi * 880 * t[: int(1.2 * sr)])
    b = np.concatenate([np.zeros(sr // 2), b_core])
    wa, wb = _two(tmp_path, a, b, sr)
    reply = _reply(tmp_path, {"summary": "checked", "claims": []}, "r.json")
    env, log = _env(tmp_path, FAKE_GEMINI_REPLY=str(reply))
    p = _run_cli(["compare", str(wa), str(wb), "--visual-probe", "always", "--probe-mode", "always"], env)
    assert p.returncode == 0, p.stderr
    prompts_sent = [e["argv"][1] for e in read_log(log) if e["argv"][:1] == ["generate"]]
    focus = [txt for txt in prompts_sent if "matching excerpts" in txt and "SPEC_DIFF (SPEC_DIFF)" in txt]
    assert focus
    txt = focus[0]
    assert "lag_s=+0.500 s" in txt
    import re

    a_off = float(re.search(r"Clip A \(before\): [\d.]+ s, an excerpt starting ([\d.]+) s", txt).group(1))  # type: ignore[union-attr]
    b_off = float(re.search(r"Clip B \(after\): [\d.]+ s, an excerpt starting ([\d.]+) s", txt).group(1))  # type: ignore[union-attr]
    assert abs(b_off - a_off - 0.5) < 0.01
    assert f"subtract {a_off:.2f} s from the axis time for clip A and subtract {a_off:.2f} s" in txt


def _colored_band_by_time(meas: Any, f_lo: float, f_hi: float) -> tuple[np.ndarray, np.ndarray, int]:
    _, _, rgb = _decode_png_rgb(Path(meas.result["path"]))
    plot = rgb[:576, 68:, :].astype(np.int16)
    diff = np.abs(plot[:, :, 0] - plot[:, :, 2]) > 10
    res = meas.result
    freqs = np.geomspace(res["f_min_hz"], res["f_max_hz"], 576)[::-1]
    band = diff[(freqs > f_lo) & (freqs < f_hi)]
    times = res["offset_s"] + np.linspace(0.0, res["duration_s"], plot.shape[1])
    return times, np.sum(band, axis=0), int(np.sum(diff))


def test_spec_diff_preserves_physical_boundary_transients_and_invalidates_v4_cache(tmp_path: Path) -> None:
    cache = tmp_path / "cache"

    def chirp_with_burst(sr: int, onset_s: float | None = None, *, continuous: bool = False) -> np.ndarray:
        t = np.arange(2 * sr) / sr
        x = (
            0.22
            * np.sin(2.0 * np.pi * (270.0 * t + 35.0 * t * t))
            * (0.8 + 0.17 * np.cos(2.0 * np.pi * 2.7 * t))
        )
        if onset_s is not None:
            if continuous:
                u = (t - onset_s) / 0.004
                m = (u >= 0.0) & (u <= 1.0)
                x[m] += (
                    0.75
                    * (0.5 - 0.5 * np.cos(2.0 * np.pi * u[m]))
                    * np.sin(2.0 * np.pi * 2200.0 * (t[m] - onset_s))
                )
            else:
                i0 = round(sr * onset_s)
                n = round(sr * 0.004)
                x[i0 : i0 + n] += 0.75 * np.hanning(n) * np.sin(2.0 * np.pi * 2200.0 * np.arange(n) / sr)
        return x

    def ident(name: str, x: np.ndarray, sr: int, label: str) -> audio.Input:
        p = tmp_path / name
        sf.write(p, x, sr, subtype="FLOAT")
        return audio.identify(p, label, "before" if label == "A" else "after")

    for sa, sb in ((48000, 16000), (44100, 16000), (48000, 47999), (48000, 8000)):
        ia = ident(f"a_{sa}_{sb}.wav", chirp_with_burst(sa), sa, "A")
        ib_same = ident(f"same_{sa}_{sb}.wav", chirp_with_burst(sb), sb, "B")
        assert _colored_pixels(audio.diagnostic_visual_diff(ia, ib_same, None, cache)) == 0

        # Identical boundary transient on both sides produces zero false positives
        ia_tr = ident(f"atr_{sa}_{sb}.wav", chirp_with_burst(sa, 0.0, continuous=True), sa, "A")
        ib_tr = ident(f"btr_{sa}_{sb}.wav", chirp_with_burst(sb, 0.0, continuous=True), sb, "B")
        assert _colored_pixels(audio.diagnostic_visual_diff(ia_tr, ib_tr, None, cache)) == 0

        for kind, onset_s, lo_t, hi_t in (
            ("beginning", 0.0, 0.0, 0.06),
            ("center", 0.953, 0.90, 1.01),
            ("ending", 1.996, 1.94, 2.0),
        ):
            ib = ident(f"{kind}_{sa}_{sb}.wav", chirp_with_burst(sb, onset_s), sb, "B")
            m = audio.diagnostic_visual_diff(ia, ib, None, cache)
            times, band_cols, all_pix = _colored_band_by_time(m, 1850.0, 2500.0)
            assert int(np.sum(band_cols)) > 200, (sa, sb, kind, all_pix)
            peak_t = float(times[int(np.argmax(band_cols))])
            assert lo_t <= peak_t <= hi_t, (sa, sb, kind, peak_t)
            far_mask = (times < lo_t - 0.15) | (times > hi_t + 0.15)
            assert int(np.sum(band_cols[far_mask])) == 0, (sa, sb, kind)

    # Stale v4 cache artifact must not shadow v5 boundary-transient rendering
    ia = audio.identify(tmp_path / "a_48000_16000.wav", "A", "before")
    ib_beg = audio.identify(tmp_path / "beginning_48000_16000.wav", "B", "after")
    upgrade_cache = tmp_path / "upgrade_cache"
    t1 = min((ia.format.frames - 1) / 48000, (ib_beg.format.frames - 1) / 16000)
    v4_key = f"spec_diff:v4:48000:16000:{0.0:.9f}:{t1:.9f}:{0.0:.9f}:25.00:6400.00:576:1024:18.0".encode()
    v4_hash = hashlib.sha256(v4_key).hexdigest()[:16]
    v4_png = upgrade_cache / "derived" / f"{ia.sha256[:16]}_{ib_beg.sha256[:16]}-spec_diff-{v4_hash}.png"
    v4_png.parent.mkdir(parents=True, exist_ok=True)
    v4_png.write_bytes(
        Path(
            audio.diagnostic_visual_diff(
                ia, audio.identify(tmp_path / "same_48000_16000.wav", "B", "after"), None, cache
            ).result["path"]
        ).read_bytes()
    )
    m_v5 = audio.diagnostic_visual_diff(ia, ib_beg, None, upgrade_cache)
    assert Path(m_v5.result["path"]) != v4_png
    assert _colored_pixels(m_v5) > 500

    # Public CLI host path preserves physical-boundary transient and stays blank on unchanged pair
    env, _ = _env(tmp_path)
    for target_wav, expect_colored in (
        (tmp_path / "beginning_48000_16000.wav", True),
        (tmp_path / "ending_48000_16000.wav", True),
        (tmp_path / "same_48000_16000.wav", False),
    ):
        p = _run_cli(
            [
                "compare",
                str(tmp_path / "a_48000_16000.wav"),
                str(target_wav),
                "--preset",
                "host",
                "--visual-probe",
                "always",
                "--probe-mode",
                "always",
                "--follow-up",
                "0",
            ],
            env,
        )
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        jsonschema.validate(ev, SCHEMA)
        vis = [m for m in ev["measurements"] if m["kind"] == "visual-probe"]
        assert len(vis) == 1 and vis[0]["result"]["probe_type"] == "SPEC_DIFF"
        _, band_cols, all_pix = _colored_band_by_time(
            type("M", (), {"result": vis[0]["result"]})(), 1850.0, 2500.0
        )
        if expect_colored:
            assert int(np.sum(band_cols)) > 400 and all_pix > 1000
        else:
            assert all_pix == 0
