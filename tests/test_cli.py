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
    assert proc.stdout.strip() == "agent-listening 2.2.0"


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
    assert "inconsistent" not in ev["summary"]
    assert "empty" not in ev["summary"]


def _expected_instructions_sha256(gens: list[dict]) -> str:
    """Hash exact (system, prompt, schema) payloads logged by fake_gemini_api in submission order."""
    import hashlib

    def _order_key(entry: dict) -> tuple[int, int]:
        prompt = entry["argv"][1]
        is_fu = 1 if "deterministic measurement shows" in prompt else 0
        pos_a = prompt.find("- Clip A (")
        pos_b = prompt.find("- Clip B (")
        is_swapped = 1 if (pos_b != -1 and (pos_a == -1 or pos_b < pos_a)) else 0
        return (is_fu, is_swapped)

    ordered = sorted(gens, key=_order_key)
    parts: list[str] = []
    for entry in ordered:
        argv = entry["argv"]
        system = argv[argv.index("--system") + 1]
        schema = json.loads(entry["stdin"])["response_format"]["schema"]
        parts.append(system + "\n" + argv[1] + "\n" + json.dumps(schema, sort_keys=True, ensure_ascii=False))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _voi_pair(tmp_path):
    """Stereo pair with a VoI=True complex timbre/content substitution in 1.0-2.0 s."""
    t = np.arange(int(3.0 * SR)) / SR
    rng = np.random.default_rng(9)
    base = 0.15 * np.sin(2 * np.pi * 220 * t) + 0.10 * np.sin(2 * np.pi * 330 * t)
    mod = base.copy()
    lo, hi = int(1.0 * SR), int(2.0 * SR)
    mod[lo:hi] = 0.18 * rng.standard_normal(hi - lo)
    return _write_pair(tmp_path, np.stack([base] * 2, axis=1), np.stack([mod] * 2, axis=1))


def test_compare_mushra_no_model_call_on_zero_voi_and_disjoint_stereo_phase(tmp_path):
    """In auto mode, --mushra never forces model calls on near-null, phase-only, or VoI=0 pairs."""
    rng = np.random.default_rng(17)
    t = np.arange(int(2.5 * SR)) / SR
    # Frequency-disjoint stereo channels with independent random start phases
    l1 = 0.18 * np.sin(2 * np.pi * 220 * t + 0.2) + 0.08 * np.sin(2 * np.pi * 440 * t + 1.1)
    r1 = 0.18 * np.sin(2 * np.pi * 697 * t + 0.7) + 0.08 * np.sin(2 * np.pi * 1394 * t + 2.3)
    l2 = 0.18 * np.sin(2 * np.pi * 220 * t + 2.5) + 0.08 * np.sin(2 * np.pi * 440 * t + 4.0)
    r2 = 0.18 * np.sin(2 * np.pi * 697 * t + 3.9) + 0.08 * np.sin(2 * np.pi * 1394 * t + 5.1)
    st_a = np.stack([l1, r1], axis=1)
    st_phase = np.stack([l2, r2], axis=1)
    st_null = st_a + rng.normal(0, 1e-5, st_a.shape)

    env, log = _env(tmp_path)
    for name, b_arr in (("null", st_null), ("flip", -st_a), ("disjoint_phase", st_phase)):
        pa, pb = _write_pair(tmp_path / name if (tmp_path / name).exists() else tmp_path, st_a, b_arr)
        proc = _run(["compare", str(pa), str(pb), "--mushra"], env)
        assert proc.returncode == 0, proc.stderr
        ev = json.loads(proc.stdout)
        assert ev["claims"] == [], name
        assert "DETERMINISTIC_PRE_SCREEN_NO_MODEL_CALL" in ev["limitations"], name
        assert not log.exists() or [e for e in read_log(log) if e["argv"][:1] == ["generate"]] == []

    # Clear deterministic gain (VoI=0) with --mushra also stays deterministic with 0 model calls
    ga, gb = _compare_pair(tmp_path, [(1.5, 3.0, 2.5)])
    proc_g = _run(["compare", str(ga), str(gb), "--mushra"], env)
    assert proc_g.returncode == 0, proc_g.stderr
    assert not log.exists() or [e for e in read_log(log) if e["argv"][:1] == ["generate"]] == []

    # Explicit --question warrants a model call and engages MUSHRA screening
    pa, pb = _write_pair(tmp_path, st_a, st_null)
    proc_q = _run(["compare", str(pa), str(pb), "--mushra", "--question", "any shimmer?"], env)
    assert proc_q.returncode == 0, proc_q.stderr
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gens) == 1
    assert "hidden_ref_label" in gens[0]["argv"][1]


def test_compare_hard_interception_does_not_leak_unscreened_summary(tmp_path):
    """Rejected MUSHRA or order-inconsistent calls never leak their raw summary strings."""
    a, b = _compare_pair(tmp_path, [(1.0, 2.5, 3.0)])
    bad_mushra_main = {
        "summary": "LEAKED_MUSHRA_MAIN_SUMMARY",
        "hidden_ref_label": "C1",
        "hidden_anchor_label": "C1",
        "claims": [
            {
                "text": "bogus claim",
                "aspect": "dynamics",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.5}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    bad_mushra_fu = {
        "summary": "LEAKED_MUSHRA_FU_SUMMARY",
        "hidden_ref_label": "C2",
        "hidden_anchor_label": "C2",
        "claims": [],
    }
    # 1. Non-CB --mushra main + follow-up both fail MUSHRA -> neither summary leaks
    env, _ = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [bad_mushra_main, bad_mushra_fu]))
    proc = _run(["compare", str(a), str(b), "--mushra", "--probe-mode", "always", "--follow-up", "1"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    assert "LEAKED_MUSHRA_MAIN_SUMMARY" not in ev["summary"]
    assert "LEAKED_MUSHRA_FU_SUMMARY" not in ev["summary"]
    assert "MUSHRA" in ev["summary"]
    (tmp_path / "fake-gemini.log").unlink(missing_ok=True)

    # 2. Counterbalanced main call fails order-consistency -> neither run summary leaks
    r1 = {
        "summary": "LEAKED_CB_RUN1",
        "claims": [
            {
                "text": "hallucinated pitch",
                "aspect": "pitch",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.5}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    r2 = {"summary": "LEAKED_CB_RUN2", "claims": []}
    p1, p2 = tmp_path / "cb1.json", tmp_path / "cb2.json"
    p1.write_text(json.dumps(r1))
    p2.write_text(json.dumps(r2))
    env2, _ = _env(tmp_path, FAKE_GEMINI_REPLY=str(p1), FAKE_GEMINI_REPLY_SWAPPED=str(p2))
    proc2 = _run(
        ["compare", str(a), str(b), "--counterbalance", "--probe-mode", "always", "--follow-up", "0"], env2
    )
    assert proc2.returncode == 0, proc2.stderr
    ev2 = json.loads(proc2.stdout)
    assert "LEAKED_CB_RUN1" not in ev2["summary"]
    assert "LEAKED_CB_RUN2" not in ev2["summary"]
    assert "order-consistency" in ev2["summary"]

    # 3. Counterbalanced + MUSHRA main call fails MUSHRA -> summary does not leak
    env3, _ = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, bad_mushra_main))
    proc3 = _run(
        [
            "compare",
            str(a),
            str(b),
            "--counterbalance",
            "--mushra",
            "--probe-mode",
            "always",
            "--follow-up",
            "0",
        ],
        env3,
    )
    assert proc3.returncode == 0, proc3.stderr
    ev3 = json.loads(proc3.stdout)
    assert "LEAKED_MUSHRA_MAIN_SUMMARY" not in ev3["summary"]

    # 4. Direct VoI probe fast path with failing MUSHRA -> summary falls back to det claims, never leaks
    va, vb = _voi_pair(tmp_path)
    bad_voi = {
        "summary": "LEAKED_VOI_MUSHRA_SUMMARY",
        "hidden_ref_label": "C1",
        "hidden_anchor_label": "C1",
        "claims": [
            {
                "text": "unreliable voi claim",
                "aspect": "timbre",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.0}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    env4, _ = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, bad_voi))
    proc4 = _run(["compare", str(va), str(vb), "--mushra"], env4)
    assert proc4.returncode == 0, proc4.stderr
    ev4 = json.loads(proc4.stdout)
    assert not [c for c in ev4["claims"] if c["origin"] == "model"]
    assert "LEAKED_VOI_MUSHRA_SUMMARY" not in ev4["summary"]
    assert any(lim.startswith("MUSHRA_CALIBRATION_FAILED") for lim in ev4["limitations"])


def test_compare_counterbalance_follow_ups_are_counterbalanced_and_order_gated(tmp_path):
    """Under compare --counterbalance, follow_ups run both A/B and B/A concurrently and order-gate claims."""
    a, b = _compare_pair(tmp_path, [(1.0, 2.5, 3.0)])
    # Case 1: A/B returns a differs-claim while B/A returns none -> main & follow-up both intercepted
    fu_a = {
        "summary": "LEAKED_FU_A",
        "claims": [
            {
                "text": "order-inconsistent follow-up pitch claim",
                "aspect": "pitch",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.5}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    fu_b = {"summary": "LEAKED_FU_B", "claims": []}
    # Main A/B is intercepted by order-consistency (0 surviving differs), leaving [1.0, 2.5] uncovered
    # so follow-up fires and must also run counterbalanced and intercept the inconsistent follow-up.
    p1, p2 = tmp_path / "f1.json", tmp_path / "f2.json"
    p1.write_text(json.dumps(fu_a))
    p2.write_text(json.dumps(fu_b))
    env, log = _env(tmp_path, FAKE_GEMINI_REPLY=str(p1), FAKE_GEMINI_REPLY_SWAPPED=str(p2))
    proc = _run(
        ["compare", str(a), str(b), "--counterbalance", "--probe-mode", "always", "--follow-up", "1"], env
    )
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
    assert len(gens) == 4  # 2 main + 2 counterbalanced follow-up
    fu_gens = [g for g in gens if "deterministic measurement shows" in g["argv"][1]]
    assert len(fu_gens) == 2
    orders = [g["argv"][1].index("- Clip A (") < g["argv"][1].index("- Clip B (") for g in fu_gens]
    assert sorted(orders) == [False, True]
    assert not [c for c in ev["claims"] if c["origin"] == "model" and c["relation"] == "differs"]
    assert "LEAKED_FU_A" not in ev["summary"] and "LEAKED_FU_B" not in ev["summary"]
    assert ev["producer"]["instructions_sha256"] == _expected_instructions_sha256(gens)
    log.unlink()

    # Case 2: consistent follow-up survives with both f0_ and fk0_ order-consistent
    ok_fu = {
        "summary": "consistent dynamics boost",
        "claims": [
            {
                "text": "louder passage",
                "aspect": "dynamics",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.5}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    env2, log2 = _env(
        tmp_path,
        FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [UNCHANGED_REPLY, UNCHANGED_REPLY, ok_fu, ok_fu]),
    )
    proc2 = _run(
        ["compare", str(a), str(b), "--counterbalance", "--probe-mode", "always", "--follow-up", "1"], env2
    )
    assert proc2.returncode == 0, proc2.stderr
    ev2 = json.loads(proc2.stdout)
    gens2 = [e for e in read_log(log2) if e["argv"][:1] == ["generate"]]
    assert len(gens2) == 4
    fu_claims = [c for c in ev2["claims"] if c["id"].startswith(("f0_", "fk0_"))]
    assert len(fu_claims) == 2
    for fc in fu_claims:
        checks = {ch["name"]: ch["result"] for ch in fc["checks"]}
        assert checks["order-consistency"] == "pass"
        assert checks["measurement-guided"] == "pass"
        assert checks["signal-difference"] == "pass"
    assert ev2["producer"]["instructions_sha256"] == _expected_instructions_sha256(gens2)


def test_compare_instructions_sha256_hashes_real_prompts(tmp_path):
    """producer.instructions_sha256 hashes the exact prompts sent in VoI fast path and main follow-ups."""
    # 1. Direct VoI probe fast path (single + counterbalanced)
    va, vb = _voi_pair(tmp_path)
    reply_v = {
        "summary": "noise replaces tone",
        "claims": [
            {
                "text": "broadband noise replaces harmonic tones",
                "aspect": "timbre",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.0}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    for extra_args in ([], ["--counterbalance"]):
        env, log = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, reply_v))
        proc = _run(["compare", str(va), str(vb), *extra_args], env)
        assert proc.returncode == 0, proc.stderr
        ev = json.loads(proc.stdout)
        gens = [e for e in read_log(log) if e["argv"][:1] == ["generate"]]
        assert len(gens) == (2 if extra_args else 1)
        assert ev["producer"]["instructions_sha256"] == _expected_instructions_sha256(gens)
        # Ensure we are NOT hashing a fabricated region=(0.0, 1.0) prompt
        assert "0.00 s to 1.00 s" not in gens[0]["argv"][1]
        log.unlink()

    # 2. Main compare + follow-up (_run_single path)
    a, b = _compare_pair(tmp_path, [(1.0, 2.0, 3.0)])
    env2, log2 = _env(
        tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [UNCHANGED_REPLY, _follow_reply()])
    )
    proc2 = _run(["compare", str(a), str(b), "--probe-mode", "always"], env2)
    assert proc2.returncode == 0, proc2.stderr
    ev2 = json.loads(proc2.stdout)
    gens2 = [e for e in read_log(log2) if e["argv"][:1] == ["generate"]]
    assert len(gens2) == 2
    assert ev2["producer"]["instructions_sha256"] == _expected_instructions_sha256(gens2)


def test_diagnostic_probe_symmetric_pairs_and_slow_time_scale(tmp_path):
    """Diagnostic probes emit symmetric *_A/*_B pairs ordered by swapped and scale SLOW loci by 0.5x."""
    from agent_listening import audio, evidence, tasks

    t = np.arange(int(4.0 * SR)) / SR
    base = 0.2 * np.sin(2 * np.pi * 440 * t)
    a_wav, b_wav = _write_pair(
        tmp_path, np.stack([base, base], axis=1), np.stack([base * 1.2, base * 0.6], axis=1)
    )
    inputs = (audio.identify(a_wav, "A", "before"), audio.identify(b_wav, "B", "after"))
    opts = tasks.Options(cache_dir=tmp_path / "cache")

    for kind, metrics, pair_labels in (
        ("stereo", {}, ("SIDE_A", "SIDE_B")),
        ("articulation", {}, ("SLOW_A", "SLOW_B")),
        ("resonance", {"peak_hz": 1500.0}, ("BAND_A", "BAND_B")),
    ):
        diff = evidence.Measurement(
            id="m2",
            kind="signal-difference",
            inputs=("A", "B"),
            method="test",
            params={},
            result={
                "available": True,
                "lag_s": 0.0,
                "diagnoses": [{"start": 1.5, "end": 2.5, "change_kind": kind, "metrics": metrics}],
            },
        )
        reg = {"start": 1.5, "end": 2.5}
        v_ab, tr_ab, info_ab, _, _ = tasks._build_diagnostic_probe(
            inputs,
            diff,
            (0.5, 3.5),
            (0.5, 3.5),
            reg,
            opts,
            include_transforms=True,
            mushra=False,
            swapped=False,
        )
        v_ba, tr_ba, info_ba, _, _ = tasks._build_diagnostic_probe(
            inputs,
            diff,
            (0.5, 3.5),
            (0.5, 3.5),
            reg,
            opts,
            include_transforms=True,
            mushra=False,
            swapped=True,
        )
        lbl_ab = [v.label for v in v_ab]
        lbl_ba = [v.label for v in v_ba]
        assert pair_labels[0] in lbl_ab and pair_labels[1] in lbl_ab
        assert lbl_ab.index(pair_labels[0]) < lbl_ab.index(pair_labels[1])
        assert lbl_ba.index(pair_labels[1]) < lbl_ba.index(pair_labels[0])
        assert len(v_ab) == len(tr_ab) and len(v_ba) == len(tr_ba)
        assert [tr.input for tr in tr_ab[-2:]] == ["A", "B"]
        assert [tr.input for tr in tr_ba[-2:]] == ["B", "A"]
        if kind == "articulation":
            assert info_ab["SLOW_A"].time_scale == pytest.approx(0.5)
            assert info_ab["SLOW_B"].time_scale == pytest.approx(0.5)
            assert info_ba["SLOW_A"].time_scale == pytest.approx(0.5)
            assert info_ba["SLOW_B"].time_scale == pytest.approx(0.5)
            claims_s, probs_s = evidence.claims_from_model(
                {
                    "summary": "s",
                    "claims": [
                        {
                            "text": "sharper attack",
                            "aspect": "articulation",
                            "scale": "event",
                            "loci": [{"clip": "SLOW_B", "start": 2.0, "end": 4.0}],
                            "relation": "differs",
                            "basis": "audio",
                            "confidence": "high",
                        }
                    ],
                },
                info_ab,
            )
            assert probs_s == ()
            assert claims_s[0].checks[0].result == "pass"
            # offset_s=0.5 + [2.0, 4.0] * 0.5 == [1.5, 2.5] in original input time
            assert claims_s[0].loci[0].input == "B"
            assert claims_s[0].loci[0].start == pytest.approx(1.5, abs=0.01)
            assert claims_s[0].loci[0].end == pytest.approx(2.5, abs=0.01)

    # End-to-end CLI test on a real timing edit: SLOW_A/SLOW_B appear and SLOW_B locus maps by 0.5x
    t4 = np.arange(int(4.0 * SR)) / SR
    step = 0.5
    v1, v2 = np.zeros_like(t4), np.zeros_like(t4)
    for i, f0 in enumerate((110.0, 130.8, 146.8, 130.8, 110.0, 123.5, 130.8, 110.0)):
        loc = t4 - i * step
        on = (loc >= 0) & (loc < step)
        env_n = np.minimum(1.0, loc[on] / 0.015) * np.exp(-3.0 * loc[on] / step)
        v1[on] += 0.18 * env_n * (np.sin(2 * np.pi * f0 * loc[on]) + 0.4 * np.sin(4 * np.pi * f0 * loc[on]))
        v2[on] += 0.16 * env_n * np.sin(2 * np.pi * 3.0 * f0 * loc[on])
    w = ((t4 >= 1.5) & (t4 <= 3.0)).astype(float)
    d_samp = int(0.2 * SR)
    ta, tb = _write_pair(
        tmp_path,
        np.stack([v1 + v2] * 2, axis=1),
        np.stack([v1 * (1 - w) + np.concatenate([np.zeros(d_samp), v1[:-d_samp]]) * w + v2] * 2, axis=1),
    )
    # Determine exact MUSHRA label order so the follow-up claim survives and we verify its scaled locus
    import hashlib

    import jsonschema

    ia_t = audio.identify(ta, "A", "before")
    ib_t = audio.identify(tb, "B", "after")
    diff_t = audio.signal_difference(ia_t, ib_t)
    reg0 = diff_t.result["diagnoses"][0]
    win_lo = max(0.0, float(reg0["start"]) - 2.0)
    win_hi = min(ia_t.format.duration_s, float(reg0["end"]) + 2.0)
    ref_first = (hashlib.sha256(f"{ia_t.sha256}:{win_lo:.2f}:{win_hi:.2f}".encode()).digest()[0] % 2) == 0
    exp_ref, exp_anc = ("C1", "C2") if ref_first else ("C2", "C1")
    slow_reply = {
        "summary": "delayed entry",
        "hidden_ref_label": exp_ref,
        "hidden_anchor_label": exp_anc,
        "claims": [
            {
                "text": "voice delayed on SLOW_B",
                "aspect": "rhythm",
                "scale": "event",
                "loci": [{"clip": "SLOW_B", "start": 3.0, "end": 5.0}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    env_t, log_t = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [UNCHANGED_REPLY, slow_reply]))
    proc_t = _run(
        ["compare", str(ta), str(tb), "--probe-mode", "always", "--mushra", "--follow-up", "1"], env_t
    )
    assert proc_t.returncode == 0, proc_t.stderr
    ev_t = json.loads(proc_t.stdout)
    schema = json.loads((SRC / "agent_listening" / "evidence-1.schema.json").read_text())
    jsonschema.validate(ev_t, schema)
    gens_t = [e for e in read_log(log_t) if e["argv"][:1] == ["generate"]]
    assert len(gens_t) == 2
    fu_prompt = gens_t[1]["argv"][1]
    assert "- Clip SLOW_A (" in fu_prompt and "- Clip SLOW_B (" in fu_prompt
    assert fu_prompt.index("- Clip SLOW_A (") < fu_prompt.index("- Clip SLOW_B (")
    fclaim = next(c for c in ev_t["claims"] if c["id"] == "f0_0")
    assert fclaim["status"] == "consistent"
    assert fclaim["loci"][0]["input"] == "B"
    assert fclaim["loci"][0]["start"] == pytest.approx(win_lo + 1.5, abs=0.05)
    assert fclaim["loci"][0]["end"] == pytest.approx(win_lo + 2.5, abs=0.05)

    # Short windows (< 4096 samples, where phase vocoder cannot produce a genuine 2x stretch) omit SLOW_A/B
    short_arr = np.stack([0.2 * np.sin(2 * np.pi * 440 * np.arange(2200) / SR)] * 2, axis=1)
    short_dir = tmp_path / "short"
    short_dir.mkdir()
    sa_w, sb_w = _write_pair(short_dir, short_arr, short_arr)
    short_inputs = (audio.identify(sa_w, "A", "before"), audio.identify(sb_w, "B", "after"))
    short_diff = evidence.Measurement(
        id="m2",
        kind="signal-difference",
        inputs=("A", "B"),
        method="test",
        params={},
        result={
            "available": True,
            "lag_s": 0.0,
            "diagnoses": [{"start": 0.0, "end": 0.08, "change_kind": "articulation", "metrics": {}}],
        },
    )
    v_sh, _, info_sh, _, _ = tasks._build_diagnostic_probe(
        short_inputs,
        short_diff,
        (0.0, short_inputs[0].format.duration_s),
        (0.0, short_inputs[1].format.duration_s),
        {"start": 0.0, "end": 0.08},
        opts,
        include_transforms=True,
        mushra=False,
    )
    assert "SLOW_A" not in info_sh and "SLOW_B" not in info_sh
    assert all(v.label not in ("SLOW_A", "SLOW_B") for v in v_sh)


def test_compare_voi_delivers_context_and_handles_partial_cb_failure(tmp_path):
    """Direct VoI probes include supplied --context; partial CB failures never fabricate completion."""
    va, vb = _voi_pair(tmp_path)
    ctx = tmp_path / "score.scd"
    ctx.write_text("// VOI_CONTEXT_MARKER_99\n")

    # 1. Direct VoI fast path delivers supplied --context text in prompt
    env_c, log_c = _env(tmp_path)
    proc_c = _run(["compare", str(va), str(vb), "--context", str(ctx)], env_c)
    assert proc_c.returncode == 0, proc_c.stderr
    ev_c = json.loads(proc_c.stdout)
    assert "CONTEXT_SUPPLIED" in ev_c["limitations"]
    gens_c = [e for e in read_log(log_c) if e["argv"][:1] == ["generate"]]
    assert len(gens_c) == 1
    assert "VOI_CONTEXT_MARKER_99" in gens_c[0]["argv"][1]

    # 2. Direct VoI CB fast path where half 1 succeeds and half 2 fails -> exit 3 (failed), no false complete
    ok_reply = {
        "summary": "UNVERIFIED_HALF_SUMMARY",
        "claims": [
            {
                "text": "timbre change",
                "aspect": "timbre",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.0}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    env_f, _ = _env(
        tmp_path,
        FAKE_GEMINI_REPLY=_reply(tmp_path, ok_reply),
        FAKE_GEMINI_FAIL_SWAPPED_SUBSTR="",
    )
    proc_f = _run(["compare", str(va), str(vb), "--counterbalance"], env_f)
    assert proc_f.returncode == 3
    ev_f = json.loads(proc_f.stdout)
    assert ev_f["status"] == "failed"
    assert "UNVERIFIED_HALF_SUMMARY" not in ev_f["summary"]
    assert "MEASUREMENT_GUIDED_FOLLOW_UP" not in ev_f["limitations"]
    assert any(lim.startswith("FOLLOW_UP_FAILED:") for lim in ev_f["limitations"])

    # 3. Main CB succeeds, follow-up half 2 fails -> exit 0, half withheld, no LIM_FOLLOW_UP
    (tmp_path / "fake-gemini.log").unlink(missing_ok=True)
    env_fu, _ = _env(
        tmp_path,
        FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [UNCHANGED_REPLY, UNCHANGED_REPLY, ok_reply]),
        FAKE_GEMINI_FAIL_SWAPPED_SUBSTR="deterministic measurement shows",
    )
    proc_fu = _run(
        ["compare", str(va), str(vb), "--counterbalance", "--probe-mode", "always", "--follow-up", "1"],
        env_fu,
    )
    assert proc_fu.returncode == 0, proc_fu.stderr
    ev_fu = json.loads(proc_fu.stdout)
    assert ev_fu["status"] == "complete"
    assert not [c for c in ev_fu["claims"] if c["id"].startswith(("f", "fk"))]
    assert not [c for c in ev_fu["claims"] if c["origin"] == "model" and c["relation"] == "differs"]
    assert "UNVERIFIED_HALF_SUMMARY" not in ev_fu["summary"]
    assert "MEASUREMENT_GUIDED_FOLLOW_UP" not in ev_fu["limitations"]
    assert any(lim.startswith("FOLLOW_UP_FAILED:") for lim in ev_fu["limitations"])


def test_summary_screening_rejects_contradicted_and_ungrounded_leaks(tmp_path):
    """Summary screening never leaks contradicted/ungrounded claims or empty main MUSHRA summaries."""
    from agent_listening import evidence, tasks

    c_contra = evidence.make_claim(
        id="c0",
        origin="model",
        text="FAKE_CONTRADICTED",
        aspect="dynamics",
        scale="event",
        loci=[evidence.Locus("A", 1.0, 2.0)],
        relation="differs",
        basis="audio",
        confidence="high",
        checks=[evidence.Check(evidence.DIFFERENCE_CHECK, "fail", "no diff")],
    )
    c_drop = evidence.make_claim(
        id="k1",
        origin="model",
        text="DROPPED",
        aspect="pitch",
        scale="event",
        loci=[evidence.Locus("A", 1.0, 2.0)],
        relation="differs",
        basis="audio",
        confidence="high",
        checks=[evidence.Check(evidence.ORDER_CHECK, "fail", "no match")],
    )
    assert (
        tasks._select_cb_summary(
            "LEAKED_CONTRADICTED_SUMMARY",
            "LEAKED_2",
            mushra_ok1=True,
            mushra_ok2=True,
            kept1=(c_contra,),
            drop1=(),
            kept2=(c_contra,),
            drop2=(c_drop,),
        )
        is None
    )

    c_ungrounded = evidence.make_claim(
        id="c1",
        origin="model",
        text="LEAKED_UNGROUNDED_TEXT",
        aspect="timbre",
        scale="event",
        loci=[],
        relation=None,
        basis="audio",
        confidence="low",
        checks=[evidence.Check(evidence.LOCUS_CHECK, "fail", "no locus")],
    )
    fb = tasks._fallback_summary((c_ungrounded,), had_mushra_fail=False, had_order_intercept=True)
    assert "LEAKED_UNGROUNDED_TEXT" not in fb
    assert "order-consistency" in fb

    # Non-CB --mushra with passing empty main summary falls back to trusted follow-up summary
    import hashlib

    from agent_listening import audio

    a, b = _compare_pair(tmp_path, [(1.0, 2.5, 3.0)])
    ia = audio.identify(a, "A", "before")
    ib = audio.identify(b, "B", "after")
    diff = audio.signal_difference(ia, ib)
    first_reg = diff.result["regions"][0]
    m_lo = max(0.0, float(first_reg["start"]) - 1.0)
    m_hi = min(ia.format.duration_s, float(first_reg["start"]) + 9.0)
    ref_main = (hashlib.sha256(f"{ia.sha256}:{m_lo:.2f}:{m_hi:.2f}".encode()).digest()[0] % 2) == 0
    m_ref, m_anc = ("C1", "C2") if ref_main else ("C2", "C1")

    uncovered0 = tasks._collect_uncovered_regions(diff, ())[0]
    fu_lo = max(0.0, float(uncovered0["start"]) - 2.0)
    fu_hi = min(ia.format.duration_s, float(uncovered0["end"]) + 2.0)
    ref_fu = (hashlib.sha256(f"{ia.sha256}:{fu_lo:.2f}:{fu_hi:.2f}".encode()).digest()[0] % 2) == 0
    f_ref, f_anc = ("C1", "C2") if ref_fu else ("C2", "C1")

    empty_main = {"summary": "", "hidden_ref_label": m_ref, "hidden_anchor_label": m_anc, "claims": []}
    good_fu = {
        "summary": "TRUSTED_FOLLOWUP_SUMMARY",
        "hidden_ref_label": f_ref,
        "hidden_anchor_label": f_anc,
        "claims": [
            {
                "text": "louder passage",
                "aspect": "dynamics",
                "scale": "event",
                "loci": [{"clip": "A", "start": 1.0, "end": 2.5}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    env_m, _ = _env(tmp_path, FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [empty_main, good_fu]))
    proc_m = _run(
        ["compare", str(a), str(b), "--mushra", "--probe-mode", "always", "--follow-up", "1"], env_m
    )
    assert proc_m.returncode == 0, proc_m.stderr
    ev_m = json.loads(proc_m.stdout)
    assert ev_m["summary"] == "TRUSTED_FOLLOWUP_SUMMARY"


def test_compare_lagged_res_probe_maps_to_b_time_base(tmp_path):
    """With non-zero lag_s, RES clips map timestamps into B's lagged time base and pass diff checks."""
    t = np.arange(int(5.0 * SR)) / SR
    rng = np.random.default_rng(19)
    base = 0.15 * np.sin(2 * np.pi * 220 * t) + 0.10 * np.sin(2 * np.pi * 330 * t)
    mod = base.copy()
    lo, hi = int(2.0 * SR), int(3.0 * SR)
    mod[lo:hi] = 0.18 * rng.standard_normal(hi - lo)
    # Prepend 0.5 s of silence to B so B lags A by +0.5 s (edit is 2.0-3.0 in A, 2.5-3.5 in B)
    b_lagged = np.concatenate([np.zeros(int(0.5 * SR)), mod])
    pa, pb = _write_pair(tmp_path, np.stack([base, base], axis=1), np.stack([b_lagged, b_lagged], axis=1))
    from agent_listening import audio

    ia, ib = audio.identify(pa, "A", "before"), audio.identify(pb, "B", "after")
    diff = audio.signal_difference(ia, ib)
    lag = float(diff.result["lag_s"])
    assert lag == pytest.approx(0.5, abs=0.05)
    reg0 = diff.result["diagnoses"][0]
    start_a = max(0.0, -lag, float(reg0["start"]) - 2.0)
    # In RES (starting at start_a + lag in B), edit at [2.5, 3.5] in B is at [2.0 - start_a, 3.0 - start_a]
    res_reply = {
        "summary": "noise replaces tone in RES",
        "claims": [
            {
                "text": "noise burst on RES",
                "aspect": "timbre",
                "scale": "event",
                "loci": [{"clip": "RES", "start": 2.0 - start_a, "end": 3.0 - start_a}],
                "relation": "differs",
                "basis": "audio",
                "confidence": "high",
            }
        ],
    }
    env_l, _ = _env(tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, res_reply))
    proc_l = _run(["compare", str(pa), str(pb)], env_l)
    assert proc_l.returncode == 0, proc_l.stderr
    ev_l = json.loads(proc_l.stdout)
    pclaim = next(c for c in ev_l["claims"] if c["id"] == "p0_0")
    assert pclaim["status"] == "consistent"
    assert pclaim["loci"][0]["input"] == "B"
    assert pclaim["loci"][0]["start"] == pytest.approx(2.5, abs=0.1)
    assert pclaim["loci"][0]["end"] == pytest.approx(3.5, abs=0.1)


def test_hear_and_ask_include_octave_bands_and_bitrate_warning(tmp_path):
    """hear/ask emit unambiguous octave-band metrics and warn the model of low-bitrate HF attenuation."""
    wav = _sine(tmp_path / "a.wav", freq=440.0, seconds=1.5)
    env, log = _env(
        tmp_path, FAKE_GEMINI_REPLY=_reply(tmp_path, {"summary": "s", "answer": "ok", "claims": []})
    )
    proc = _run(["ask", str(wav), "describe tone colour"], env)
    assert proc.returncode == 0, proc.stderr
    ev = json.loads(proc.stdout)
    prof = next(m["result"] for m in ev["measurements"] if m["kind"] == "acoustic-profile")
    assert "octave_bands_db" in prof and "spectral_rolloff85_hz" in prof and "register_bands_hz" in prof
    prompt_text = next(e["argv"][1] for e in read_log(log) if e["argv"][:1] == ["generate"])
    assert "octave_bands_db" in prompt_text
    assert "spectral_rolloff85_hz" in prompt_text
    assert "low-bitrate mono" in prompt_text


def test_three_tier_conformal_ask_and_dual_channel_context_attribution(tmp_path):
    """Tier 1 conformal selective prediction resolves high-confidence choices and strips text-only claims."""
    import http.server
    import threading

    mode = {"direct": True}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            qs = body.get("questions", {})
            inputs = body.get("input", [])
            has_audio = any(isinstance(b, dict) and b.get("type") == "audio" for b in inputs)
            answers = {}
            for qk, qspec in qs.items():
                if qspec.get("type") == "choice" and qk == "choice_q":
                    probs = (
                        {"A": 0.82, "B": 0.08, "C": 0.06, "D": 0.04}
                        if mode["direct"]
                        else {"A": 0.32, "B": 0.28, "C": 0.22, "D": 0.18}
                    )
                    answers[qk] = {
                        "type": "choice",
                        "choice": "A",
                        "probabilities": probs,
                        "confidence": probs["A"],
                    }
                elif qspec.get("type") == "choice":
                    # Review Pass 2 conformal verdict
                    probs = {"met": 0.85, "partly": 0.05, "not-met": 0.05, "unclear": 0.05}
                    answers[qk] = {
                        "type": "choice",
                        "choice": "met",
                        "probabilities": probs,
                        "confidence": 0.85,
                    }
                else:
                    # Dual-channel attribution: audio does not support, text-only strongly supports
                    p = 0.15 if has_audio else 0.92
                    answers[qk] = {"type": "noul", "noul": p, "confidence": max(p, 1.0 - p)}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "answers": answers,
                        "usage": {
                            "total_input_tokens": 50,
                            "input_tokens_by_modality": [{"modality": "audio", "tokens": 20}],
                            "total_output_tokens": 0,
                        },
                    }
                ).encode("utf-8")
            )

        def log_message(self, format, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/v1beta/decisions"
        wav = _sine(tmp_path / "a.wav", seconds=2.0)
        ctx = tmp_path / "notes.txt"
        ctx.write_text("The composer intended a detuned bass.", encoding="utf-8")
        reply_file = _reply(
            tmp_path,
            {
                "summary": "heard detuned bass",
                "answer": "A. Violin",
                "claims": [
                    {
                        "text": "detuned bass heard",
                        "aspect": "tuning",
                        "scale": "work",
                        "loci": [{"clip": "A", "start": 0.0, "end": 2.0}],
                        "relation": "none",
                        "basis": "audio",
                        "confidence": "high",
                    }
                ],
            },
        )
        # 1. High-confidence conformal direct choice -> 0 generative calls, 0 output tokens
        env1, log1 = _env(
            tmp_path,
            GEMINI_API_KEY="k-test",
            AGENT_LISTENING_DECISIONS_URL=url,
            FAKE_GEMINI_REPLY=reply_file,
        )
        p1 = _run(["ask", str(wav), "Highest line? A. Violin B. Clarinet C. Sax D. Bassoon"], env1)
        assert p1.returncode == 0, p1.stderr
        ev1 = json.loads(p1.stdout)
        assert ev1["answer"].startswith("A.")
        assert ev1["producer"]["usage"]["output_tokens"] == 0
        assert ev1["producer"]["interaction_ids"] == []
        assert "CONFORMAL_SELECTIVE_PREDICTION" in ev1["limitations"]
        assert [e for e in read_log(log1) if e["argv"][:1] == ["generate"]] == []

        # 2. Low-confidence choice escalates to Tier 2 and Tier 1-Post strips text-only basis to context
        mode["direct"] = False
        log2 = tmp_path / "fake2.log"
        env2 = {**env1, "FAKE_GEMINI_LOG": str(log2)}
        p2 = _run(
            ["ask", str(wav), "Highest line? A. Violin B. Clarinet C. Sax D. Bassoon", "--context", str(ctx)],
            env2,
        )
        assert p2.returncode == 0, p2.stderr
        ev2 = json.loads(p2.stdout)
        assert len([e for e in read_log(log2) if e["argv"][:1] == ["generate"]]) == 1
        assert ev2["claims"][0]["basis"] == "context"
        assert "DECISION_POST_ATOMIC_CHECK" in ev2["limitations"]

        # 3. Review Pass 2 uses Tier 1 conformal assessment (1 generative Pass 1 call, 0 Pass 2 output)
        brief_p = tmp_path / "brief.json"
        brief_p.write_text(json.dumps({"goals": ["Keep tone clean"]}), encoding="utf-8")
        log3 = tmp_path / "fake3.log"
        env3 = {**env1, "FAKE_GEMINI_LOG": str(log3)}
        p3 = _run(["review", str(wav), "--brief", str(brief_p)], env3)
        assert p3.returncode == 0, p3.stderr
        ev3 = json.loads(p3.stdout)
        assert len([e for e in read_log(log3) if e["argv"][:1] == ["generate"]]) == 1
        assert ev3["assessments"][0]["verdict"] == "met"
        assert "CONFORMAL_SELECTIVE_PREDICTION" in ev3["limitations"]

        # 4. Structural choice questions never bypass Tier 2 even when Decision-1 has high confidence
        mode["direct"] = True
        log4 = tmp_path / "fake4.log"
        env4 = {**env1, "FAKE_GEMINI_LOG": str(log4)}
        p4 = _run(
            [
                "ask",
                str(wav),
                "Which best describes the texture? "
                "A. Melody with chords B. Imitative counterpoint C. Solo D. Chords",
            ],
            env4,
        )
        assert p4.returncode == 0, p4.stderr
        ev4 = json.loads(p4.stdout)
        assert len([e for e in read_log(log4) if e["argv"][:1] == ["generate"]]) == 1
        assert "CONFORMAL_SELECTIVE_PREDICTION" not in ev4["limitations"]

        # 5. Non-CB compare --probe-mode always --context runs dual-channel context attribution + symmetry
        wav_b = _sine(tmp_path / "b.wav", freq=660.0, seconds=2.0)
        cmp_dir = tmp_path / "cmp"
        cmp_dir.mkdir()
        cmp_reply = _reply(
            cmp_dir,
            {
                "summary": "detuned bass changed",
                "claims": [
                    {
                        "text": "detuned bass changed",
                        "aspect": "tuning",
                        "scale": "work",
                        "loci": [{"clip": "A", "start": 0.0, "end": 2.0}],
                        "relation": "differs",
                        "basis": "audio",
                        "confidence": "high",
                    }
                ],
            },
        )
        log5 = tmp_path / "fake5.log"
        env5 = {**env1, "FAKE_GEMINI_LOG": str(log5), "FAKE_GEMINI_REPLY": cmp_reply}
        p5 = _run(
            ["compare", str(wav), str(wav_b), "--probe-mode", "always", "--context", str(ctx)],
            env5,
        )
        assert p5.returncode == 0, p5.stderr
        ev5 = json.loads(p5.stdout)
        assert ev5["claims"][0]["basis"] == "context"
        assert "DECISION_POST_ATOMIC_CHECK" in ev5["limitations"]
        assert any(
            ch["name"] == "atomic-decision-check" and "swap=" in ch["detail"]
            for ch in ev5["claims"][0]["checks"]
        )
    finally:
        server.shutdown()
        server.server_close()


def test_hear_band_modulation_metrics_emit_zero_blinding_leak(tmp_path):
    """Band modulation measurements on multi-band audio emit zero 'masked' wording."""
    sr = 48000
    t = np.arange(int(4.0 * sr)) / sr
    env_pulse = np.exp(-3.5 * ((t * 2.0) % 1.0))
    sig = (
        0.10 * env_pulse * np.sin(2 * np.pi * 60.0 * t)
        + 0.25 * np.sin(2 * np.pi * 160.0 * t)
        + 0.05 * env_pulse * np.sin(2 * np.pi * 1000.0 * t)
    )
    wav = tmp_path / "sub.wav"
    sf.write(str(wav), np.stack([sig, sig], axis=1), sr, subtype="PCM_16")
    env, _ = _env(tmp_path)
    p = _run(["hear", str(wav)], env)
    assert p.returncode == 0, p.stderr
    assert "masked" not in p.stdout.lower()
    ev = json.loads(p.stdout)
    prof = next(m["result"] for m in ev["measurements"] if m["kind"] == "acoustic-profile")
    assert prof["band_voice_clarity"]["sub_bass"] == "articulated"
    assert prof["band_voice_clarity"]["low"] == "steady"
    mod_claims = [c for c in ev["claims"] if c["origin"] == "measurement" and c["id"] == "m_mod"]
    assert len(mod_claims) == 1
    assert "sub_bass (40-90 Hz)" in mod_claims[0]["text"]
    assert "articulated" in mod_claims[0]["text"]


def test_structural_choice_skips_pre_choice_and_long_atomic_check_is_bounded(tmp_path):
    """Structural choice questions skip Tier 1-Pre choice; Tier 1-Post caps long audio to RoI excerpts."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    from agent_listening import audio, evidence, tasks

    sr = 16000
    dur_s = 70.0
    t = np.arange(int(dur_s * sr)) / sr
    sig = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    wav = tmp_path / "long.wav"
    sf.write(str(wav), sig, sr, subtype="PCM_16")

    seen_calls: list[dict[str, object]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_calls.append(body)
            qs = body["questions"]
            answers: dict[str, object] = {}
            for qk, qv in qs.items():
                if qv["type"] == "choice":
                    keys = list(qv["criteria"].keys())
                    answers[qk] = {"type": "choice", "probabilities": {k: 1.0 / len(keys) for k in keys}}
                else:
                    answers[qk] = {"type": "noul", "noul": 0.72}
            resp = json.dumps({"answers": answers, "usage": {"total_input_tokens": 120}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env, _ = _env(
            tmp_path,
            GEMINI_API_KEY="test-key",
            AGENT_LISTENING_DECISIONS_URL=f"http://127.0.0.1:{port}/v1beta/decisions",
            FAKE_GEMINI_REPLY=_reply(
                tmp_path,
                {
                    "summary": "Four voices in counterpoint",
                    "answer": "C. 4",
                    "claims": [
                        {
                            "text": "Four contrapuntal voices enter sequentially",
                            "aspect": "texture",
                            "scale": "phrase",
                            "loci": [{"clip": "A", "start": 5.0, "end": 12.0}],
                            "relation": "none",
                            "basis": "audio",
                            "confidence": "high",
                        }
                    ],
                },
            ),
        )
        p = _run(
            ["ask", str(wav), "How many voices sound in this fugue? A. 2 B. 3 C. 4 D. 5"],
            env,
        )
        assert p.returncode == 0, p.stderr
        # Structural choice question must NOT trigger a 'choice' decision call
        assert all(all(qv["type"] != "choice" for qv in call["questions"].values()) for call in seen_calls)
        # Tier 1-Post atomic check must bound audio length to <=35s instead of resending 70s full clip
        inp = audio.identify(wav, "A", "subject")
        full_tr = audio.wire_transport(inp, tmp_path / "cache", None)
        claim = evidence.make_claim(
            id="c0",
            origin="model",
            text="voice enters early",
            aspect="texture",
            scale="phrase",
            loci=(evidence.Locus(input="A", start=5.0, end=12.0),),
            relation=None,
            basis="audio",
            confidence="high",
        )
        bounded = tasks._bounded_atomic_transports(
            [full_tr], [claim], {"A": inp}, tasks.Options(cache_dir=tmp_path / "cache")
        )
        assert bounded
        assert sum(tr.duration_s for tr in bounded) <= 35.0
        assert all(tr.duration_s < 20.0 for tr in bounded)
    finally:
        server.shutdown()
        server.server_close()


def test_hear_focus_scopes_band_modulation_claim(tmp_path):
    """hear --focus scopes the m_mod measurement claim locus and scale to the focused span."""
    sr = 48000
    t = np.arange(int(6.0 * sr)) / sr
    env_pulse = np.exp(-3.5 * ((t * 2.0) % 1.0))
    sig = 0.15 * env_pulse * np.sin(2 * np.pi * 60.0 * t) + 0.2 * np.sin(2 * np.pi * 250.0 * t)
    wav = tmp_path / "focus_mod.wav"
    sf.write(str(wav), np.stack([sig, sig], axis=1), sr, subtype="PCM_16")
    env, _ = _env(tmp_path)
    p = _run(["hear", str(wav), "--focus", "1.0-3.0"], env)
    assert p.returncode == 0, p.stderr
    ev = json.loads(p.stdout)
    mod_claims = [c for c in ev["claims"] if c["origin"] == "measurement" and c["id"] == "m_mod"]
    assert len(mod_claims) == 1
    assert mod_claims[0]["scale"] == "phrase"
    assert mod_claims[0]["loci"] == [{"input": "A", "start": 1.0, "end": 3.0}]


def test_bounded_atomic_transports_aligns_paired_inputs_symmetrically(tmp_path):
    """Long two-input atomic check aligns B to A's localized span identically under A<->B swap."""
    from agent_listening import audio, evidence, tasks

    sr = 8000
    dur_s = 60.0
    t = np.arange(int(dur_s * sr)) / sr
    pa, pb = tmp_path / "a60.wav", tmp_path / "b60.wav"
    sf.write(str(pa), (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(pb), (0.2 * np.sin(2 * np.pi * 442.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    ia = audio.identify(pa, "A", "before")
    ib = audio.identify(pb, "B", "after")
    cache = tmp_path / "cache"
    tra = audio.wire_transport(ia, cache, None)
    trb = audio.wire_transport(ib, cache, None)
    # Claim has a localized locus only on A (no locus on B)
    claim = evidence.make_claim(
        id="c0",
        origin="model",
        text="pitch shift around 40s",
        aspect="pitch",
        scale="event",
        loci=(evidence.Locus(input="A", start=40.0, end=46.0),),
        relation="differs",
        basis="audio",
        confidence="high",
    )
    opts = tasks.Options(cache_dir=cache)
    ab = tasks._bounded_atomic_transports([tra, trb], [claim], {"A": ia, "B": ib}, opts)
    ba = tasks._bounded_atomic_transports([trb, tra], [claim], {"A": ia, "B": ib}, opts)
    assert [tr.input for tr in ab] == ["A", "B"]
    assert [tr.input for tr in ba] == ["B", "A"]
    assert ab[0].offset_s == pytest.approx(39.0, abs=0.1)
    assert ab[1].offset_s == pytest.approx(ab[0].offset_s, abs=0.1)
    assert ba[0].offset_s == pytest.approx(ab[1].offset_s, abs=0.1)
    assert ba[1].offset_s == pytest.approx(ab[0].offset_s, abs=0.1)


def test_compare_mushra_non_cb_screens_follow_up_claims(tmp_path):
    """Failed Tier 1 multi-anchor MUSHRA in non-CB compare intercepts follow-up claims and summaries."""
    import hashlib
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    from agent_listening import audio

    sr = 16000
    t = np.arange(int(6.0 * sr)) / sr
    sig_a = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    sig_b = sig_a.copy()
    sig_b[int(2.0 * sr) : int(3.0 * sr)] *= 0.2
    pa, pb = tmp_path / "ma.wav", tmp_path / "mb.wav"
    sf.write(str(pa), sig_a.astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(pb), sig_b.astype(np.float32), sr, subtype="PCM_16")

    # Compute expected C1/C2 so Tier 2 MUSHRA passes while Tier 1 multi-anchor MUSHRA fails
    inp_a = audio.identify(pa, "A", "before")
    diff = audio.signal_difference(inp_a, audio.identify(pb, "B", "after"))
    reg0 = diff.result["regions"][0]
    lo = max(0.0, float(reg0["start"]) - 1.0)
    hi = min(inp_a.format.duration_s, float(reg0["start"]) + 9.0)
    ref_first = (hashlib.sha256(f"{inp_a.sha256}:{lo:.2f}:{hi:.2f}".encode()).digest()[0] % 2) == 0
    exp_ref, exp_anc = ("C1", "C2") if ref_first else ("C2", "C1")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            answers: dict[str, object] = {}
            for qk, qv in body["questions"].items():
                if qv["type"] == "score":
                    # Flat score (2.0) fails ref-strictly-top and hp_1800-strictly-bottom
                    answers[qk] = {"type": "score", "score": 2.0}
                else:
                    answers[qk] = {"type": "noul", "noul": 0.8}
            resp = json.dumps({"answers": answers, "usage": {"total_input_tokens": 50}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        main_reply = {
            "summary": "main unchanged",
            "claims": [],
            "hidden_ref_label": exp_ref,
            "hidden_anchor_label": exp_anc,
        }
        fu_reply = {
            "summary": "follow-up summary that must be intercepted",
            "claims": [
                {
                    "text": "level dropped at 2-3s",
                    "aspect": "dynamics",
                    "scale": "event",
                    "loci": [{"clip": "A", "start": 0.0, "end": 1.0}],
                    "relation": "differs",
                    "basis": "audio",
                    "confidence": "high",
                }
            ],
            "hidden_ref_label": exp_ref,
            "hidden_anchor_label": exp_anc,
        }
        env, _ = _env(
            tmp_path,
            GEMINI_API_KEY="test-key",
            AGENT_LISTENING_DECISIONS_URL=f"http://127.0.0.1:{port}/v1beta/decisions",
            FAKE_GEMINI_REPLIES=_replies_env(tmp_path, [main_reply, fu_reply]),
        )
        p = _run(["compare", str(pa), str(pb), "--probe-mode", "always", "--mushra"], env)
        assert p.returncode == 0, p.stderr
        ev = json.loads(p.stdout)
        assert ev["claims"] == []
        assert any(lim.startswith("MUSHRA_CALIBRATION_FAILED:") for lim in ev["limitations"])
        assert "MUSHRA calibration failure" in ev["summary"]
    finally:
        server.shutdown()
        server.server_close()


def test_ask_long_perceptual_skips_full_wire_encoding(tmp_path):
    """Long (>90s) perceptual ask uses RoI excerpts directly without encoding an unused full-file MP3."""
    sr = 8000
    t = np.arange(int(100.0 * sr)) / sr
    wav = tmp_path / "long100.wav"
    sf.write(str(wav), (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    env, _ = _env(
        tmp_path,
        FAKE_GEMINI_REPLY=_reply(
            tmp_path,
            {"summary": "steady pulse", "answer": "A. Steady", "claims": []},
        ),
    )
    p = _run(["ask", str(wav), "Does this have a steady pulse? A. Steady B. Free"], env)
    assert p.returncode == 0, p.stderr
    derived = Path(env["AGENT_LISTENING_CACHE"]) / "derived"
    files = [f.name for f in derived.iterdir()]
    assert files
    assert not any("-wire-full-" in name for name in files)
    assert all("-wire-excerpt-" in name for name in files)
