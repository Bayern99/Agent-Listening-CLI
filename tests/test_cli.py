from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from conftest import FAKE_GEMINI, read_log

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SR = 48000


def _run(args, env, cwd=None):
    return subprocess.run(
        [sys.executable, "-m", "agent_listening", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd or SRC,
    )


def _env(tmp_path, **extra):
    log = tmp_path / "fake-gemini.log"
    env = dict(os.environ)
    env["FAKE_GEMINI_LOG"] = str(log)
    env["AGENT_LISTENING_GEMINI_API"] = str(FAKE_GEMINI)
    env["AGENT_LISTENING_CACHE"] = str(tmp_path / "cache")
    env.pop("FAKE_GEMINI_EXIT", None)
    env.pop("FAKE_GEMINI_REPLY", None)
    env.pop("FAKE_GEMINI_NO_CREDENTIAL", None)
    env.update({k: str(v) for k, v in extra.items()})
    return env, log


def _sine(path, freq=440.0, seconds=1.0, amp=0.2, sr=SR):
    t = np.arange(int(sr * seconds)) / sr
    data = np.repeat((amp * np.sin(2 * np.pi * freq * t))[:, None], 2, axis=1)
    sf.write(str(path), data, sr, subtype="PCM_16", format="WAV")
    return path


def _reply(tmp_path, payload):
    p = tmp_path / "reply.json"
    p.write_text(json.dumps(payload))
    return p


def test_version():
    env, _ = _env(Path.cwd())
    proc = _run(["--version"], env)
    assert proc.returncode == 0
    assert proc.stdout.strip() == "agent-listening 1.0.0"


def test_hear_emits_valid_evidence(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    env, log = _env(tmp_path)
    proc = _run(["hear", str(wav)], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["schema"] == "agent-listening/evidence"
    assert ev["task"] == "hear"
    assert ev["status"] == "complete"
    assert ev["inputs"][0]["sha256"]
    assert ev["transport"][0]["operation"] == "full"
    assert ev["producer"]["model"] == "gemini-4-hydrogen"
    assert "MODEL_INPUT_REDUCED_RESOLUTION" in ev["limitations"]
    gen = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gen) == 1
    assert gen[0]["argv"][gen[0]["argv"].index("-i") + 1] == ev["transport"][0]["path"]
    assert str(wav) not in gen[0]["argv"]


def test_ask_answer_and_focus(tmp_path):
    wav = _sine(tmp_path / "a.wav", seconds=3.0)
    env, _log = _env(
        tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, {"summary": "s", "answer": "a sine", "claims": []})
    )
    proc = _run(["ask", str(wav), "what is it?", "--focus", "0.5-2.0"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["answer"] == "a sine"
    assert ev["transport"][0]["operation"] == "excerpt"
    assert ev["request"]["focus"] == {"start": 0.5, "end": 2.0}


def test_compare_identical_no_model_call(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    env, log = _env(tmp_path)
    proc = _run(["compare", str(wav), str(wav)], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["status"] == "complete"
    assert ev["claims"] == []
    assert ev["summary"] == "Inputs are PCM-identical; no perceptible difference is possible."
    assert [e for e in read_log(log) if e["argv"][:1] == ["generate"]] == []


def test_compare_difference_contradicts_fake_claim(tmp_path):
    rng = np.random.default_rng(1)
    a = _sine(tmp_path / "a.wav", seconds=2.0)
    data = np.repeat((0.2 * np.sin(2 * np.pi * 440 * np.arange(2 * SR) / SR))[:, None], 2, axis=1)
    b_data = data + rng.normal(0, 1e-6, data.shape)
    b = tmp_path / "b.wav"
    sf.write(str(b), b_data, SR, subtype="PCM_16", format="WAV")
    payload = {
        "summary": "s",
        "claims": [
            {
                "text": "something changed",
                "aspect": "timbre",
                "scale": "event",
                "loci": [{"clip": "A", "start": 0.5, "end": 1.0}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    env, _log = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, payload))
    proc = _run(["compare", str(a), str(b), "--probe-mode", "always"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["claims"][0]["status"] == "contradicted"
    assert ev["claims"][0]["relation"] == "differs"


def test_compare_counterbalance(tmp_path):
    a = _sine(tmp_path / "a.wav", seconds=1.0)
    b = _sine(tmp_path / "b.wav", freq=660.0, seconds=1.0)
    payload = {
        "summary": "s",
        "claims": [
            {
                "text": "pitch differs",
                "aspect": "pitch",
                "scale": "work",
                "loci": [],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    env, log = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, payload))
    proc = _run(["compare", str(a), str(b), "--counterbalance", "--probe-mode", "always"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gens) == 2
    ids = {c["id"] for c in ev["claims"]}
    assert any(i.startswith("c") for i in ids) and any(i.startswith("k") for i in ids)

    def inputs_of(argv):
        return [argv[i + 1] for i, arg in enumerate(argv) if arg == "-i"]

    a_path, b_path = ev["transport"][0]["path"], ev["transport"][1]["path"]
    by_inputs = {tuple(inputs_of(g["argv"])): g["argv"][1] for g in gens}
    assert set(by_inputs) == {(a_path, b_path), (b_path, a_path)}
    second_prompt = by_inputs[(b_path, a_path)]
    assert second_prompt.index("Clip B") < second_prompt.index("Clip A")


def test_investigate_with_measure(tmp_path):
    wav = _sine(tmp_path / "a.wav", seconds=2.0)
    env, _ = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, {"summary": "s", "answer": "x", "claims": []}))
    proc = _run(
        ["investigate", str(wav), "--focus", "0.2-1.2", "--measure", "level,spectrum"],
        env,
    )
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["task"] == "investigate"
    kinds = {m["kind"] for m in ev["measurements"]}
    assert kinds == {"level", "spectrum"}
    assert ev["request"]["focus"] == {"start": 0.2, "end": 1.2}


def _review_pass1(**claim_over):
    claim = {
        "text": "quiet sine",
        "aspect": "dynamics",
        "scale": "work",
        "loci": [],
        "relation": "none",
        "basis": "audio",
        "confidence": "high",
    }
    claim.update(claim_over)
    return {"summary": "listening summary", "claims": [claim]}


def _review_pass2(items, summary="assessment summary"):
    return {"summary": summary, "assessments": items}


def test_review_assessments(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps({"goals": ["keep it quiet"], "protect": [{"text": "bass stays"}]}))
    pass2 = _review_pass2(
        [
            {"target": "g1", "verdict": "met", "claims": [0], "note": "quiet throughout"},
            {"target": "p1", "verdict": "unclear", "claims": [7], "note": "n/a"},
        ]
    )
    env, _ = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [_review_pass1(), pass2]))
    proc = _run(["review", str(wav), "--brief", str(brief)], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["task"] == "review"
    assert ev["brief"]["goals"][0]["id"] == "g1"
    assert ev["summary"] == "assessment summary"
    assert "GOAL_BLIND_LISTENING" in ev["limitations"]
    assert ev["producer"]["attempts"] == 2
    assert len(ev["producer"]["interaction_ids"]) == 2
    by_target = {a["target"]: a for a in ev["assessments"]}
    assert by_target["g1"]["verdict"] == "met"
    assert by_target["g1"]["claims"] == ["c0"]
    assert by_target["p1"]["verdict"] == "unclear"
    assert by_target["p1"]["claims"] == []


def test_review_pass1_is_goal_blind(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    brief = tmp_path / "brief.json"
    brief.write_text(
        json.dumps({"goals": ["GOALTEXTXYZ audible bells"], "protect": [{"text": "PROTECTXYZ bass stays"}]})
    )
    pass2 = _review_pass2(
        [
            {"target": "g1", "verdict": "met", "claims": [0], "note": "n"},
            {"target": "p1", "verdict": "met", "claims": [0], "note": "n"},
        ]
    )
    env, log = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [_review_pass1(), pass2]))
    proc = _run(["review", str(wav), "--brief", str(brief)], env)
    assert proc.returncode == 0, proc.stderr
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gens) == 2
    first, second = gens[0]["argv"], gens[1]["argv"]
    assert "-i" in first  # listening pass gets the audio
    assert "GOALTEXTXYZ" not in first[1] and "PROTECTXYZ" not in first[1]
    assert "-i" not in second  # assessment pass is text-only
    assert "GOALTEXTXYZ" in second[1] and "PROTECTXYZ" in second[1]
    assert "quiet sine" in second[1]  # pass-1 claims listed for assessment


def test_review_before_is_compare_with_before_first(tmp_path):
    before_wav = _sine(tmp_path / "before.wav", freq=330.0)
    wav = _sine(tmp_path / "a.wav", freq=550.0)
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps({"goals": ["keep it quiet"]}))
    pass1 = {
        "summary": "s",
        "claims": [
            {
                "text": "the lead got brighter",
                "aspect": "timbre",
                "scale": "work",
                "loci": [{"clip": "B", "start": 0.0, "end": 1.0}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    pass2 = _review_pass2([{"target": "g1", "verdict": "met", "claims": [0], "note": "n"}])
    env, log = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [pass1, pass2]))
    proc = _run(["review", str(wav), "--brief", str(brief), "--before", str(before_wav)], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    roles = {i["label"]: i["role"] for i in ev["inputs"]}
    assert roles == {"A": "before", "B": "subject"}
    assert any(m["kind"] == "signal-difference" for m in ev["measurements"])
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    first_inputs = [gens[0]["argv"][i + 1] for i, v in enumerate(gens[0]["argv"]) if v == "-i"]
    assert first_inputs == [ev["transport"][0]["path"], ev["transport"][1]["path"]]
    assert "Clip A is the earlier" in gens[0]["argv"][1]


def test_review_contradicted_claims_not_assessed(tmp_path):
    before_wav, wav = _compare_pair(tmp_path, [(0.3, 0.6, 3.0)])
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps({"goals": ["keep it quiet"]}))
    pass1 = {
        "summary": "s",
        "claims": [
            {
                "text": "imaginary drums at 4.5s",
                "aspect": "rhythm",
                "scale": "event",
                "loci": [{"clip": "B", "start": 4.0, "end": 5.0}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            },
            {
                "text": "the lead got brighter",
                "aspect": "timbre",
                "scale": "event",
                "loci": [{"clip": "B", "start": 0.3, "end": 0.9}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            },
        ],
    }
    pass2 = _review_pass2([{"target": "g1", "verdict": "met", "claims": [0], "note": "n"}])
    env, log = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [pass1, pass2]))
    proc = _run(["review", str(wav), "--brief", str(brief), "--before", str(before_wav)], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["claims"][0]["status"] == "contradicted"
    second_prompt = [e["argv"][1] for e in read_log(log) if e["argv"][:1] == ["generate"]][1]
    assert "imaginary drums at 4.5s" not in second_prompt
    assert "the lead got brighter" in second_prompt
    # index 0 in the assessment prompt is the surviving claim, not the contradicted c0
    assert ev["assessments"][0]["claims"] == ["c1"]


def test_review_missing_target_and_invalid_index(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps({"goals": ["keep it quiet"], "protect": [{"text": "bass stays"}]}))
    pass2 = _review_pass2([{"target": "g1", "verdict": "met", "claims": [9], "note": "n"}])
    env, _ = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [_review_pass1(), pass2]))
    proc = _run(["review", str(wav), "--brief", str(brief)], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    by_target = {a["target"]: a for a in ev["assessments"]}
    assert by_target["p1"]["verdict"] == "unclear"
    assert by_target["p1"]["note"] == "no assessment returned"
    assert by_target["g1"]["claims"] == []
    assert any(lim.startswith("MODEL_OUTPUT_ADJUSTED") and "index" in lim for lim in ev["limitations"])


def test_review_pass2_failure_keeps_measurements(tmp_path):
    before_wav = _sine(tmp_path / "before.wav", freq=330.0)
    wav = _sine(tmp_path / "a.wav", freq=550.0)
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps({"goals": ["keep it quiet"]}))
    env, _ = _env(
        tmp_path,
        FAKE_GEMINI_FAIL_SEQUENCE="ok,server_error,server_error,server_error",
        FAKE_GEMINI_FAIL_MESSAGE="High demand. Please retry in 0s.",
    )
    proc = _run(["review", str(wav), "--brief", str(brief), "--before", str(before_wav)], env)
    assert proc.returncode == 3
    ev = json.loads(proc.stdout)
    assert ev["status"] == "failed"
    assert any(m["kind"] == "signal-difference" for m in ev["measurements"])


def test_review_empty_brief_is_usage_error(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps({"goals": [], "protect": []}))
    env, _ = _env(tmp_path)
    proc = _run(["review", str(wav), "--brief", str(brief)], env)
    assert proc.returncode == 2


def test_identify(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    env, _ = _env(tmp_path)
    proc = _run(["identify", str(wav)], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["task"] == "identify"
    assert len(ev["inputs"]) == 1
    assert ev["inputs"][0]["format"]["sample_rate"] == SR


def test_check_then_tamper(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    env, _ = _env(tmp_path)
    ev_path = tmp_path / "ev.json"
    proc = _run(
        [
            "identify",
            str(wav),
        ],
        env,
    )
    ev_path.write_text(proc.stdout)
    proc2 = _run(["check", str(ev_path)], env)
    assert proc2.returncode == 0, proc2.stderr
    assert json.loads(proc2.stdout)["status"] == "verified"
    _sine(wav, freq=880.0)
    proc3 = _run(["check", str(ev_path)], env)
    assert proc3.returncode == 1
    assert json.loads(proc3.stdout)["status"] == "mismatch"


def test_out_noclobber_and_overwrite(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    out = tmp_path / "ev.json"
    env, log = _env(tmp_path)
    proc = _run(["hear", str(wav), "--out", str(out)], env)
    assert proc.returncode == 0, proc.stderr
    line = json.loads(proc.stdout)
    assert line["evidence"] == str(out)
    ev = json.loads(out.read_text())
    assert ev["schema"] == "agent-listening/evidence"
    log.unlink()
    proc2 = _run(["hear", str(wav), "--out", str(out)], env)
    assert proc2.returncode == 2
    assert not log.exists() or [e for e in read_log(log) if e["argv"][:1] == ["generate"]] == []
    proc3 = _run(["hear", str(wav), "--out", str(out), "--overwrite"], env)
    assert proc3.returncode == 0


def test_out_refuses_audio_ext(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    env, _ = _env(tmp_path)
    proc = _run(["hear", str(wav), "--out", str(tmp_path / "ev.wav")], env)
    assert proc.returncode == 2


def test_out_refuses_input_path(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    env, _ = _env(tmp_path)
    proc = _run(["hear", str(wav), "--out", str(wav)], env)
    assert proc.returncode == 2


def test_provider_failure_emits_failed_evidence(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    env, _ = _env(tmp_path, FAKE_GEMINI_EXIT="3")
    proc = _run(["hear", str(wav)], env)
    assert proc.returncode == 3
    ev = json.loads(proc.stdout)
    assert ev["status"] == "failed"
    assert ev["error"]["code"] == "authentication_error"


def test_dry_run_no_provider_call(tmp_path):
    wav = _sine(tmp_path / "a.wav")
    env, log = _env(tmp_path)
    proc = _run(["hear", str(wav), "--dry-run"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["status"] == "partial"
    assert "DRY_RUN_NO_MODEL_CALL" in ev["limitations"]
    assert [e for e in read_log(log) if e["argv"][:1] == ["generate"]] == []


def test_doctor(tmp_path):
    env, _ = _env(tmp_path)
    proc = _run(["doctor"], env)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["gemini_api"]["version"] == "0.4.5"
    assert out["gemini_api"]["supported"] is True
    assert out["credential"] == "configured"
    env2, _ = _env(tmp_path, FAKE_GEMINI_NO_CREDENTIAL="1")
    proc2 = _run(["doctor"], env2)
    assert proc2.returncode == 3


def test_missing_input_is_failure(tmp_path):
    env, _ = _env(tmp_path)
    proc = _run(["hear", str(tmp_path / "nope.wav")], env)
    assert proc.returncode == 1


def test_cache_dir_expands_home(tmp_path):
    """Default cache dir honours $HOME; a literal ~ must never be created."""
    wav = _sine(tmp_path / "a.wav")
    home = tmp_path / "home"
    home.mkdir()
    env, _ = _env(tmp_path)
    env["HOME"] = str(home)
    del env["AGENT_LISTENING_CACHE"]
    env["PYTHONPATH"] = str(SRC)
    proc = _run(["hear", str(wav), "--dry-run"], env, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    derived = home / ".cache" / "agent-listening" / "derived"
    assert derived.is_dir() and any(derived.glob("*.flac"))
    assert not (tmp_path / "~").exists()


def test_investigate_question_option_any_order(tmp_path):
    wav = _sine(tmp_path / "a.wav", seconds=2.0)
    for argv in (
        ["investigate", "--focus", "0.5-1.5", str(wav), "--question", "what pitch"],
        ["investigate", str(wav), "--question", "what pitch", "--focus", "0.5-1.5"],
    ):
        env, log = _env(tmp_path)
        proc = _run(argv, env)
        assert proc.returncode == 0, proc.stderr
        gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
        assert len(gens) == 1
        assert "what pitch" in gens[0]["argv"][1]
        log.unlink()


def test_producer_attempts_in_evidence(tmp_path, monkeypatch):
    wav = _sine(tmp_path / "a.wav", seconds=1.0)
    env, _ = _env(
        tmp_path,
        FAKE_GEMINI_FAIL_SEQUENCE="rate_limit_error",
        FAKE_GEMINI_FAIL_MESSAGE="Rate limit hit. Please retry in 1s.",
    )
    proc = _run(["hear", str(wav)], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["producer"]["attempts"] == 2


# --- measurement-guided compare follow-up ---


def _compare_pair(tmp_path, changes):
    """Two 5 s stereo WAVs; B = A with (start, end, gain) regions amplified."""
    sr = SR
    rng = np.random.default_rng(3)
    a_data = 0.05 * np.repeat(
        (np.sin(2 * np.pi * 330 * np.arange(5 * sr) / sr))[:, None], 2, axis=1
    ) + 0.2 * rng.standard_normal((5 * sr, 2))
    b_data = a_data.copy()
    for start, end, gain in changes:
        b_data[int(start * sr) : int(end * sr)] *= gain
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    sf.write(str(a), a_data, sr, subtype="PCM_16", format="WAV")
    sf.write(str(b), b_data, sr, subtype="PCM_16", format="WAV")
    return a, b


def _replies_env(tmp_path, payloads):
    paths = []
    for i, payload in enumerate(payloads):
        p = tmp_path / f"reply{i}.json"
        p.write_text(json.dumps(payload))
        paths.append(str(p))
    return json.dumps(paths)


UNCHANGED_REPLY = {
    "summary": "sounds identical",
    "claims": [
        {
            "text": "no audible difference",
            "aspect": "timbre",
            "scale": "work",
            "loci": [],
            "relation": "unchanged",
            "basis": "audio",
            "confidence": "high",
        }
    ],
}


def _follow_reply():
    return {
        "summary": "the bell gains resonance",
        "claims": [
            {
                "text": "the bell sustains longer in B",
                "aspect": "timbre",
                "scale": "event",
                "loci": [{"clip": "A", "start": 2.0, "end": 3.0}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }


def test_compare_follow_up_fires_on_uncovered_region(tmp_path):
    a, b = _compare_pair(tmp_path, [(1.0, 2.0, 3.0)])
    env, log = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [UNCHANGED_REPLY, _follow_reply()]))
    proc = _run(["compare", str(a), str(b), "--probe-mode", "always"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gens) == 2
    assert "deterministic measurement shows" in gens[1]["argv"][1]
    # main unchanged claim is contradicted by the measurement
    assert ev["claims"][0]["status"] == "contradicted"
    # follow-up: two excerpt transports appended after the two full ones
    follow_tr = ev["transport"][2:]
    assert len(follow_tr) == 2
    assert all(t["operation"] == "excerpt" for t in follow_tr)
    window_start = follow_tr[0]["offset_s"]
    assert window_start == pytest.approx(0.0, abs=0.2)
    # two -i args on the follow-up call are the excerpt paths
    follow_inputs = [gens[1]["argv"][i + 1] for i, v in enumerate(gens[1]["argv"]) if v == "-i"]
    assert follow_inputs == [follow_tr[0]["path"], follow_tr[1]["path"]]
    # follow-up claim: clip-time 2.0-3.0 maps back to input time (offset ~0)
    fclaim = next(c for c in ev["claims"] if c["id"].startswith("f0_"))
    assert fclaim["loci"][0]["start"] == pytest.approx(window_start + 2.0, abs=0.01)
    assert fclaim["loci"][0]["end"] == pytest.approx(window_start + 3.0, abs=0.01)
    kinds = {c["name"]: c["result"] for c in fclaim["checks"]}
    assert kinds["signal-difference"] == "pass"
    assert kinds["measurement-guided"] == "pass"
    assert fclaim["status"] == "consistent"
    assert "MEASUREMENT_GUIDED_FOLLOW_UP" in ev["limitations"]
    assert ev["producer"]["attempts"] == 2
    assert ev["request"]["follow_up"] == 2


def test_compare_follow_up_skipped_when_region_covered(tmp_path):
    a, b = _compare_pair(tmp_path, [(1.0, 2.0, 3.0)])
    covered_reply = {
        "summary": "louder middle",
        "claims": [
            {
                "text": "middle section louder",
                "aspect": "dynamics",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.0}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    env, log = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, covered_reply))
    proc = _run(["compare", str(a), str(b), "--probe-mode", "always"], env)
    assert proc.returncode == 0, proc.stderr
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gens) == 1


def test_compare_follow_up_zero_disables(tmp_path):
    a, b = _compare_pair(tmp_path, [(1.0, 2.0, 3.0)])
    env, log = _env(tmp_path)
    proc = _run(["compare", str(a), str(b), "--follow-up", "0", "--probe-mode", "always"], env)
    assert proc.returncode == 0, proc.stderr
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gens) == 1
    assert json.loads(proc.stdout)["request"]["follow_up"] == 0


def test_compare_follow_up_skipped_on_global_change(tmp_path):
    a, b = _compare_pair(tmp_path, [(0.0, 5.0, 4.0)])
    env, log = _env(tmp_path)
    proc = _run(["compare", str(a), str(b), "--probe-mode", "always"], env)
    assert proc.returncode == 0, proc.stderr
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gens) == 1


def test_compare_follow_up_failure_keeps_main_result(tmp_path):
    a, b = _compare_pair(tmp_path, [(1.0, 2.0, 3.0)])
    env, _ = _env(
        tmp_path,
        FAKE_GEMINI_FAIL_SEQUENCE="ok,server_error,server_error,server_error",
        FAKE_GEMINI_FAIL_MESSAGE="High demand. Please retry in 0s.",
    )
    proc = _run(["compare", str(a), str(b), "--probe-mode", "always"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["status"] == "complete"
    assert any(lim.startswith("FOLLOW_UP_FAILED:") for lim in ev["limitations"])


def test_compare_follow_up_picks_highest_peak(tmp_path):
    a, b = _compare_pair(tmp_path, [(1.0, 1.4, 1.5), (3.0, 3.5, 6.0)])
    env, log = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [UNCHANGED_REPLY, _follow_reply()]))
    proc = _run(["compare", str(a), str(b), "--follow-up", "1", "--probe-mode", "always"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gens) == 2
    # the louder (higher peak_db) region near 3s wins: its excerpt window starts ~1.0s
    assert ev["transport"][2]["offset_s"] == pytest.approx(1.0, abs=0.5)


def test_compare_follow_up_dry_run_skips(tmp_path):
    a, b = _compare_pair(tmp_path, [(1.0, 2.0, 3.0)])
    env, log = _env(tmp_path)
    proc = _run(["compare", str(a), str(b), "--dry-run"], env)
    assert proc.returncode == 0, proc.stderr
    assert not log.exists() or not [e for e in read_log(log) if e["argv"][:1] == ["generate"]]


def _tone_mix(seconds=5.0, seed_base=0):
    """Deterministic three-voice multi-partial mix; seed_base varies start phases."""
    t = np.arange(int(SR * seconds)) / SR

    def voice(f0, partials, amp, seed):
        rng = np.random.default_rng(seed)
        sig = np.zeros_like(t)
        for h, a_ in enumerate(partials, start=1):
            sig += a_ * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 2 * np.pi))
        return amp * sig

    mix = (
        voice(110, [1, 0.5, 0.25, 0.12], 0.15, seed_base * 10 + 1)
        + voice(220, [1, 0.4, 0.2], 0.12, seed_base * 10 + 2)
        + voice(375, [1, 0.45, 0.22, 0.35], 0.10, seed_base * 10 + 3)
    )
    return np.repeat(mix[:, None], 2, axis=1)


def _write_pair(tmp_path, a_data, b_data):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    sf.write(str(a), a_data, SR, subtype="PCM_16", format="WAV")
    sf.write(str(b), b_data, SR, subtype="PCM_16", format="WAV")
    return a, b


def _claim(text, relation, clip="A", start=0.0, end=5.0):
    return {
        "text": text,
        "aspect": "timbre",
        "scale": "work",
        "loci": [{"clip": clip, "start": start, "end": end}],
        "relation": relation,
        "basis": "audio",
        "confidence": "high",
    }


def test_compare_phase_only_waveform_global(tmp_path):
    """Phase re-render: waveform diff is global; spectral is clean, so an
    'unchanged' claim is consistent and an unsupported 'differs' is contradicted."""
    a, b = _write_pair(tmp_path, _tone_mix(), _tone_mix(seed_base=1))
    reply = {
        "summary": "identical",
        "claims": [
            _claim("no audible difference", "unchanged"),
            _claim("the bass changed", "differs", start=1.0, end=2.0),
        ],
    }
    env, _ = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, reply))
    proc = _run(["compare", str(a), str(b), "--probe-mode", "always"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    diff = next(m for m in ev["measurements"] if m["kind"] == "signal-difference")
    assert diff["result"]["global_change"] is True  # waveform is phase-sensitive
    assert diff["result"]["spectral"]["regions"] == []
    by_rel = {c["relation"]: c for c in ev["claims"]}
    assert by_rel["unchanged"]["status"] == "consistent"
    assert by_rel["differs"]["status"] == "contradicted"


def test_compare_spectral_global_contradicts_unchanged(tmp_path):
    """Global spectral change (waveshaping): 'unchanged' is contradicted even
    though the waveform check is inapplicable."""
    a_data = _tone_mix()
    a, b = _write_pair(tmp_path, a_data, np.tanh(2.5 * a_data) * 0.8)
    reply = {"summary": "same", "claims": [_claim("no audible difference", "unchanged")]}
    env, _ = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, reply))
    proc = _run(["compare", str(a), str(b), "--probe-mode", "always"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    diff = next(m for m in ev["measurements"] if m["kind"] == "signal-difference")
    assert diff["result"]["spectral"]["global_change"] is True
    assert ev["claims"][0]["status"] == "contradicted"


def test_recheck_claims_reapplies_current_checks(tmp_path):
    from agent_listening import audio, tasks

    a, b = _compare_pair(tmp_path, [(0.3, 0.6, 3.0)])
    payload = {
        "summary": "s",
        "claims": [
            {
                "text": "the tail is quieter",
                "aspect": "dynamics",
                "scale": "work",
                "loci": [{"clip": "B", "start": 4.0, "end": 5.0}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    env, _ = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, payload))
    proc = _run(["compare", str(a), str(b), "--follow-up", "0", "--probe-mode", "always"], env)
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(proc.stdout)
    assert doc["claims"][0]["status"] == "contradicted"

    # tolerates documents written before follow_up/attempts existed
    del doc["request"]["follow_up"]
    del doc["producer"]["attempts"]
    rechecked = tasks.recheck_claims(doc)
    claim = rechecked["claims"][0]
    assert claim["id"] == doc["claims"][0]["id"]
    assert claim["status"] == "contradicted"
    assert [m["kind"] for m in rechecked["measurements"]] == [
        "pcm-identity",
        "signal-difference",
    ]
    diff_checks = [c for c in claim["checks"] if c["name"] == "signal-difference"]
    assert len(diff_checks) == 1 and diff_checks[0]["measurement"] == "m2"

    # positional overrides are verified against the recorded sha256
    rechecked2 = tasks.recheck_claims(doc, audio_paths=[str(a), str(b)])
    assert rechecked2["claims"] == rechecked["claims"]

    b.write_bytes(a.read_bytes())
    with pytest.raises(audio.IdentityError):
        tasks.recheck_claims(doc)

    env, _ = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, payload))
    proc = _run(["hear", str(a)], env)
    assert proc.returncode == 0, proc.stderr
    with pytest.raises(tasks.UsageError):
        tasks.recheck_claims(json.loads(proc.stdout))


# --- VoI gating, spectral follow-up, hard interception, review loci/STL, gray-box stems ---


def test_compare_auto_zero_voi_on_nearnull_and_phase_only(tmp_path):
    """Default auto mode: near-null and phase-only pairs make 0 model calls and 0 differs claims."""
    rng = np.random.default_rng(7)
    a_data = _tone_mix()
    a, b_null = _write_pair(tmp_path, a_data, a_data + rng.normal(0, 1e-5, a_data.shape))
    env, log = _env(tmp_path)
    proc = _run(["compare", str(a), str(b_null)], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["claims"] == []
    assert "DETERMINISTIC_PRE_SCREEN_NO_MODEL_CALL" in ev["limitations"]
    assert not log.exists() or [e for e in read_log(log) if e["argv"][:1] == ["generate"]] == []

    # Pure phase re-render (polarity flip)
    _, b_phase = _write_pair(tmp_path, a_data, -a_data)
    proc2 = _run(["compare", str(a), str(b_phase)], env)
    assert proc2.returncode == 0, proc2.stderr
    ev2 = json.loads(proc2.stdout)
    assert ev2["claims"] == []
    assert not log.exists() or [e for e in read_log(log) if e["argv"][:1] == ["generate"]] == []


def test_compare_auto_deterministic_diagnosis_no_model_call(tmp_path):
    """Default auto mode diagnoses clear gain change deterministically with 0 model calls."""
    a, b = _compare_pair(tmp_path, [(1.5, 3.0, 2.5)])
    env, log = _env(tmp_path)
    proc = _run(["compare", str(a), str(b)], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert ev["status"] == "complete"
    assert any(
        c["origin"] == "measurement" and c["aspect"] == "dynamics" and c["status"] == "consistent"
        for c in ev["claims"]
    )
    assert not log.exists() or [e for e in read_log(log) if e["argv"][:1] == ["generate"]] == []


def test_compare_follow_up_fires_on_spectral_region_under_global_waveform(tmp_path):
    """Goal 5: when waveform diff is global (phase flip) but spectral diff is local, follow-up still fires."""
    a_data = _tone_mix()
    b_data = -a_data.copy()
    lo, hi = int(1.5 * SR), int(3.0 * SR)
    b_data[lo:hi] *= 3.0  # local spectral gain inside global polarity flip
    a, b = _write_pair(tmp_path, a_data, b_data)
    env, log = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [UNCHANGED_REPLY, _follow_reply()]))
    proc = _run(["compare", str(a), str(b), "--probe-mode", "always"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    diff = next(m for m in ev["measurements"] if m["kind"] == "signal-difference")
    assert diff["result"]["global_change"] is True
    assert diff["result"]["spectral"]["regions"]
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gens) == 2


def test_compare_counterbalance_hard_intercepts_inconsistent_model_claim(tmp_path):
    """Goal 2: order-inconsistent model differs-claims are hard-intercepted (zero pass-through)."""
    a, b = _compare_pair(tmp_path, [(1.0, 2.5, 3.0)])
    r1 = {
        "summary": "run1",
        "claims": [
            {
                "text": "hallucinated pitch shift",
                "aspect": "pitch",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.5}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    r2 = {"summary": "run2", "claims": []}
    r1_path = tmp_path / "r1.json"
    r2_path = tmp_path / "r2.json"
    r1_path.write_text(json.dumps(r1))
    r2_path.write_text(json.dumps(r2))
    env, _ = _env(tmp_path, FAKE_GEMINI_REPLY=str(r1_path), FAKE_GEMINI_REPLY_SWAPPED=str(r2_path))
    proc = _run(
        ["compare", str(a), str(b), "--counterbalance", "--probe-mode", "always", "--follow-up", "0"], env
    )
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert not [c for c in ev["claims"] if c["origin"] == "model" and c["relation"] == "differs"]
    assert any(lim.startswith("ORDER_INCONSISTENT_INTERCEPTED") for lim in ev["limitations"])


def test_compare_mushra_hard_intercepts_failed_calibration(tmp_path):
    """Goal 2: MUSHRA hidden-reference/anchor failure hard-intercepts unreliable follow-up claims."""
    a, b = _compare_pair(tmp_path, [(1.0, 2.5, 3.0)])
    bad_mushra = {
        "summary": "bad",
        "hidden_ref_label": "C1",
        "hidden_anchor_label": "C1",  # impossible: same label for ref and anchor -> guaranteed fail
        "claims": [
            {
                "text": "unreliable probe claim",
                "aspect": "dynamics",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.5}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    env, _ = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [UNCHANGED_REPLY, bad_mushra]))
    proc = _run(["compare", str(a), str(b), "--mushra", "--probe-mode", "always", "--follow-up", "1"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert not [c for c in ev["claims"] if c["id"].startswith("f0_")]
    assert any(lim.startswith("MUSHRA_CALIBRATION_FAILED") for lim in ev["limitations"])


def test_review_pass2_preserves_protection_loci_stl_and_claim_fields(tmp_path):
    """Goal 5: Pass 2 receives Protection.loci, STL robustness, and claim origin/relation/basis/loci."""
    before_wav, wav = _compare_pair(tmp_path, [(3.0, 4.0, 3.0)])
    brief = tmp_path / "brief.json"
    brief.write_text(
        json.dumps(
            {
                "goals": ["raise the late section"],
                "protect": [
                    {
                        "id": "p1",
                        "text": "opening stays intact",
                        "loci": [{"start": 0.2, "end": 1.5, "voice": "bass"}],
                    }
                ],
            }
        )
    )
    pass1 = {
        "summary": "s",
        "claims": [
            {
                "text": "opening unchanged",
                "aspect": "dynamics",
                "scale": "phrase",
                "loci": [{"clip": "A", "start": 0.2, "end": 1.5, "voice": "bass"}],
                "relation": "unchanged",
                "basis": "audio+context",
                "confidence": "high",
            }
        ],
    }
    pass2 = _review_pass2(
        [
            {"target": "g1", "verdict": "met", "claims": [0], "note": "n"},
            {"target": "p1", "verdict": "met", "claims": [0], "note": "n"},
        ]
    )
    env, log = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [pass1, pass2]))
    proc = _run(["review", str(wav), "--brief", str(brief), "--before", str(before_wav)], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert any(m["kind"] == "stl-protect" for m in ev["measurements"])
    second_prompt = [e["argv"][1] for e in read_log(log) if e["argv"][:1] == ["generate"]][1]
    assert "0.20-1.50 s (bass)" in second_prompt
    assert "STL monitor:" in second_prompt
    assert "relation=unchanged" in second_prompt
    assert "basis=audio+context" in second_prompt
    assert "origin=measurement" in second_prompt


def test_compare_graybox_stem_delta_debugging(tmp_path):
    """Goal 4: optional --stem gray-box Delta Debugging isolates exact culprit voice."""
    t = np.arange(int(4 * SR)) / SR
    v1 = np.repeat((0.2 * np.sin(2 * np.pi * 220 * t))[:, None], 2, axis=1)
    v2 = np.repeat((0.2 * np.sin(2 * np.pi * 440 * t))[:, None], 2, axis=1)
    v2_mod = v2.copy()
    v2_mod[int(1.0 * SR) : int(3.0 * SR)] = 0.0
    s1a, s1b = tmp_path / "v1a.wav", tmp_path / "v1b.wav"
    s2a, s2b = tmp_path / "v2a.wav", tmp_path / "v2b.wav"
    ma, mb = tmp_path / "ma.wav", tmp_path / "mb.wav"
    for p, d in ((s1a, v1), (s1b, v1), (s2a, v2), (s2b, v2_mod), (ma, v1 + v2), (mb, v1 + v2_mod)):
        sf.write(str(p), d, SR, subtype="PCM_24")
    env, _ = _env(tmp_path)
    proc = _run(
        ["compare", str(ma), str(mb), "--stem", f"low={s1a}:{s1b}", "--stem", f"high={s2a}:{s2b}"],
        env,
    )
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    dd = next(m for m in ev["measurements"] if m["kind"] == "stem-delta-debug")
    assert dd["result"]["culprit_stems"] == ["high"]
    assert dd["result"]["unchanged_stems"] == ["low"]
    assert any(
        c["origin"] == "measurement" and any(loc.get("voice") == "high" for loc in c["loci"])
        for c in ev["claims"]
    )


def test_compare_mushra_hard_intercepts_main_call_and_counterbalanced(tmp_path):
    """MUSHRA calibration failure hard-intercepts unreliable claims on the main compare call too."""
    a, b = _compare_pair(tmp_path, [(1.0, 2.5, 3.0)])
    bad_main = {
        "summary": "unreliable",
        "hidden_ref_label": "C1",
        "hidden_anchor_label": "C1",
        "claims": [
            {
                "text": "unreliable main-call claim",
                "aspect": "dynamics",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.5}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    env, log = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, bad_main))
    proc = _run(["compare", str(a), str(b), "--mushra", "--probe-mode", "always", "--follow-up", "0"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert not [c for c in ev["claims"] if c["origin"] == "model"]
    assert any(lim.startswith("MUSHRA_CALIBRATION_FAILED") for lim in ev["limitations"])
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert "hidden_ref_label" in gens[0]["argv"][1]

    # Counterbalanced + MUSHRA also intercepts unreliable claims on both calls
    proc_cb = _run(
        [
            "compare",
            str(a),
            str(b),
            "--mushra",
            "--counterbalance",
            "--probe-mode",
            "always",
            "--follow-up",
            "0",
        ],
        env,
    )
    assert proc_cb.returncode == 0, proc_cb.stderr
    ev_cb = json.loads(proc_cb.stdout)
    assert not [c for c in ev_cb["claims"] if c["origin"] == "model"]
    assert any(lim.startswith("MUSHRA_CALIBRATION_FAILED") for lim in ev_cb["limitations"])


def test_compare_auto_direct_voi_probe_uses_diagnostic_transforms_and_order_gate(tmp_path):
    """When VoI > 0 in auto mode, compare launches diagnostic RES probe directly and order-gates under CB."""
    t = np.arange(int(3.0 * SR)) / SR
    rng = np.random.default_rng(9)
    # Construct a VoI=True complex timbre/content substitution (noise texture replacing harmonic tones)
    base = 0.15 * np.sin(2 * np.pi * 220 * t) + 0.10 * np.sin(2 * np.pi * 330 * t)
    mod = base.copy()
    lo, hi = int(1.0 * SR), int(2.0 * SR)
    mod[lo:hi] = 0.18 * rng.standard_normal(hi - lo)
    a, b = _write_pair(tmp_path, np.stack([base] * 2, axis=1), np.stack([mod] * 2, axis=1))
    r1 = {
        "summary": "inconsistent",
        "claims": [
            {
                "text": "hallucinated pitch change",
                "aspect": "pitch",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.0}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    r2 = {"summary": "empty", "claims": []}
    r1p, r2p = tmp_path / "v1.json", tmp_path / "v2.json"
    r1p.write_text(json.dumps(r1))
    r2p.write_text(json.dumps(r2))
    env, log = _env(tmp_path, FAKE_GEMINI_REPLY=str(r1p), FAKE_GEMINI_REPLY_SWAPPED=str(r2p))
    proc = _run(["compare", str(a), str(b), "--counterbalance"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gens) == 2
    assert all("Clip RES" in g["argv"][1] for g in gens)
    assert not [c for c in ev["claims"] if c["origin"] == "model" and c["relation"] == "differs"]
    assert any(lim.startswith("ORDER_INCONSISTENT_INTERCEPTED") for lim in ev["limitations"])
