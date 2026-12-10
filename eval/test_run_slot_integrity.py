"""Regression tests for per-slot provenance, receipts, concurrency, and failure signaling in eval/run.py."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

EVAL_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_ROOT))

import run as eval_run  # noqa: E402


def _seed_sources(tmp_path: Path) -> None:
    for name in json.loads((EVAL_ROOT / "source_hashes.json").read_text(encoding="utf-8")):
        p = tmp_path / "sources" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"placeholder source bytes")


def _clean_eval_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "AGENT_LISTENING_EVAL_KEY_FILE",
        "GEMINI_API_KEY",
        "AGENT_LISTENING_PRESET",
        "AGENT_LISTENING_ENDPOINT",
        "AGENT_LISTENING_SIDECAR",
        "AGENT_LISTENING_API_KEY_ENV",
        "AGENT_LISTENING_OPENAI_AUDIO_MODE",
        "AGENT_LISTENING_VISUAL_PROBE",
        "AGENT_LISTENING_DISABLE_DECISIONS",
        "AGENT_LISTENING_DECISIONS_URL",
        "AGENT_LISTENING_GEMINI_API",
        "AGENT_LISTENING_MODEL",
        "AGENT_LISTENING_THINKING",
    ):
        monkeypatch.delenv(key, raising=False)


def _write_wrapper(tmp_path: Path, name: str, py_code: str) -> Path:
    py_path = tmp_path / f"{name}.py"
    py_path.write_text(py_code, encoding="utf-8")
    wrapper = tmp_path / name
    wrapper.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(py_path))} "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return wrapper


def _write_evidence_cli(
    tmp_path: Path,
    name: str = "evidence-cli",
    *,
    counter_path: Path | None = None,
    mode_file: Path | None = None,
) -> Path:
    """Create a local CLI fixture emitting minimal schema-valid evidence JSON."""
    code = f"""import hashlib, json, os, sys, time, uuid
from pathlib import Path

argv = sys.argv[1:]
if "--version" in argv:
    print("agent-listening 2.2.0")
    raise SystemExit(0)

counter_p = Path({str(counter_path)!r}) if {counter_path is not None!r} else None
if counter_p is not None:
    import fcntl
    with counter_p.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        fh.seek(0)
        raw = fh.read().strip()
        n = int(raw) if raw else 0
        fh.seek(0)
        fh.truncate()
        fh.write(str(n + 1))
        fh.flush()

task = argv[0]
out_path = Path(argv[argv.index("--out") + 1])
model = argv[argv.index("--model") + 1] if "--model" in argv else None
preset = argv[argv.index("--preset") + 1] if "--preset" in argv else "cloud"
counterbalance = "--counterbalance" in argv

contexts = []
idx = 0
while idx < len(argv):
    if argv[idx] == "--context" and idx + 1 < len(argv):
        cp = Path(argv[idx + 1])
        cbytes = cp.read_bytes()
        contexts.append({{
            "label": f"S{{len(contexts) + 1}}",
            "kind": "sc-source",
            "path": str(cp),
            "sha256": hashlib.sha256(cbytes).hexdigest(),
            "bytes": len(cbytes),
        }})
        idx += 2
    else:
        idx += 1

audio_paths = [Path(argv[1]), Path(argv[2])] if task == "compare" else [Path(argv[1])]
roles = ["before", "after"] if task == "compare" else ["subject"]
labels = ["A", "B"] if task == "compare" else ["A"]
inputs = []
for lbl, role, ap in zip(labels, roles, audio_paths, strict=True):
    raw = ap.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    inputs.append({{
        "label": lbl,
        "role": role,
        "path": str(ap),
        "sha256": sha,
        "pcm_sha256": sha,
        "format": {{
            "container": "WAV",
            "subtype": "PCM_16",
            "sample_rate": 16000,
            "channels": 1,
            "frames": 1600,
            "duration_s": 0.1,
        }},
    }})

question = None
focus = None
if task == "ask":
    question = argv[2]
elif task == "investigate":
    if "--question" in argv:
        question = argv[argv.index("--question") + 1]
    if "--focus" in argv:
        s, e = argv[argv.index("--focus") + 1].split("-")
        focus = {{"start": float(s), "end": float(e)}}

mode = None
mode_p = Path({str(mode_file)!r}) if {mode_file is not None!r} else None
if mode_p is not None and mode_p.is_file():
    mode = json.loads(mode_p.read_text(encoding="utf-8"))

slot_name = out_path.stem
if isinstance(mode, dict) and slot_name in mode:
    spec = mode[slot_name]
    if spec.get("sleep_s"):
        t_start = time.time()
        time.sleep(float(spec["sleep_s"]))
        t_end = time.time()
        if spec.get("span_log"):
            sp = Path(spec["span_log"])
            import fcntl
            with sp.open("a", encoding="utf-8") as sfh:
                fcntl.flock(sfh.fileno(), fcntl.LOCK_EX)
                sfh.write(json.dumps({{"slot": slot_name, "start": t_start, "end": t_end}}) + "\\n")
                sfh.flush()
    if spec.get("exit_code", 0) != 0:
        print(spec.get("stderr", "forced failure"), file=sys.stderr)
        raise SystemExit(int(spec["exit_code"]))
    if "raw_json" in spec:
        out_path.write_text(json.dumps(spec["raw_json"]), encoding="utf-8")
        raise SystemExit(0)
    if spec.get("swap_inputs"):
        inputs = list(reversed(inputs))
else:
    spec = {{}}

token = f"{{os.getpid()}}-{{uuid.uuid4().hex[:8]}}"
print(f"token={{token}}")
status = spec.get("status", "partial" if preset == "host" else "complete")
limitations = list(spec.get("limitations", ["HOST_MULTIMODAL_DEFERRED"] if preset == "host" else []))
if "producer" in spec:
    producer = spec["producer"]
elif preset == "host":
    producer = None
else:
    producer = {{
        "provider": spec.get("provider", "gemini-api"),
        "cli_version": "2.2.0",
        "model": spec.get("model", model or "gemini-4-hydrogen"),
        "thinking": "low",
        "instructions_sha256": "0" * 64,
        "interaction_ids": [],
        "usage": {{"input_tokens": 10, "audio_tokens": 5, "output_tokens": 5, "thought_tokens": 0}},
        "latency_s": 0.01,
        "attempts": 1,
    }}

doc = {{
    "schema": "agent-listening/evidence",
    "version": 1,
    "task": task,
    "status": status,
    "tool": {{"name": "agent-listening", "version": "2.2.0"}},
    "created_at": "2026-12-10T00:00:00+00:00",
    "inputs": inputs,
    "context": contexts,
    "brief": None,
    "request": {{
        "question": question,
        "focus": focus,
        "measures": [],
        "counterbalance": counterbalance,
        "follow_up": 0,
    }},
    "transport": [],
    "measurements": [],
    "claims": [],
    "assessments": [],
    "answer": None,
    "summary": f"ok {{token}}",
    "producer": producer,
    "limitations": limitations,
    "error": None,
}}
out_path.write_text(json.dumps(doc), encoding="utf-8")
"""
    return _write_wrapper(tmp_path, name, code)


def _make_wav(path: Path, val: float) -> str:
    sf.write(path, np.full(1600, val, dtype=np.float32), 16000)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_slot_tampering_wrong_source_empty_model_and_receipt_mismatch_repaired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_sources(tmp_path)
    _clean_eval_env(monkeypatch)
    counter = tmp_path / "calls.txt"
    cli = _write_evidence_cli(tmp_path, counter_path=counter)

    wav_a = tmp_path / "stim-a.wav"
    wav_b = tmp_path / "stim-b.wav"
    sha_a = _make_wav(wav_a, 0.1)
    sha_b = _make_wav(wav_b, 0.4)
    rec_a = {"op": "stim-a"}
    rec_b = {"op": "stim-b"}
    manifest = {
        eval_run.recipe_key(rec_a): {"path": str(wav_a), "recipe": rec_a, "sha256": sha_a},
        eval_run.recipe_key(rec_b): {"path": str(wav_b), "recipe": rec_b, "sha256": sha_b},
    }
    (tmp_path / "build-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cases = [
        {"id": "trial-one", "split": "holdout", "task": "hear", "inputs": [rec_a], "conditions": ["H"]},
        {"id": "trial-two", "split": "holdout", "task": "hear", "inputs": [rec_b], "conditions": ["H"]},
    ]
    monkeypatch.setattr(eval_run, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(eval_run.corpus, "cases", lambda: cases)

    argv = [
        "eval/run.py",
        "--split",
        "holdout",
        "--run",
        "study",
        "--cli",
        str(cli),
        "--model",
        "study-model",
        "--jobs",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    eval_run.main()
    assert int(counter.read_text(encoding="utf-8")) == 2

    run_dir = tmp_path / "runs" / "study"
    out_one = run_dir / "trial-one__H.json"
    log_one = run_dir / "trial-one__H.log.json"
    out_two = run_dir / "trial-two__H.json"
    log_two = run_dir / "trial-two__H.log.json"
    two_bytes_initial = out_two.read_bytes()

    # Receipt binds slot, run identity, and exact output sha256.
    log_one_doc = json.loads(log_one.read_text(encoding="utf-8"))
    rec = log_one_doc["receipt"]
    assert rec["schema"] == eval_run._SLOT_RECEIPT_SCHEMA
    assert rec["slot"] == "trial-one__H"
    assert rec["output_sha256"] == hashlib.sha256(out_one.read_bytes()).hexdigest()

    # Clean resume reuses both slots with 0 CLI calls.
    eval_run.main()
    assert int(counter.read_text(encoding="utf-8")) == 2
    assert out_two.read_bytes() == two_bytes_initial

    original = json.loads(out_one.read_text(encoding="utf-8"))

    def _assert_repaired(label: str, prev_calls: int) -> int:
        eval_run.main()
        now_calls = int(counter.read_text(encoding="utf-8"))
        assert now_calls == prev_calls + 1, label
        repaired = json.loads(out_one.read_text(encoding="utf-8"))
        assert repaired["inputs"][0]["path"] == str(wav_a), label
        assert repaired["inputs"][0]["sha256"] == sha_a, label
        assert repaired["producer"]["model"] == "study-model", label
        assert repaired["status"] == "complete", label
        repaired_log = json.loads(log_one.read_text(encoding="utf-8"))
        assert repaired_log["receipt"]["output_sha256"] == hashlib.sha256(out_one.read_bytes()).hexdigest(), (
            label
        )
        assert out_two.read_bytes() == two_bytes_initial, label
        return now_calls

    calls = 2
    # 1. Wrong source (another valid manifest WAV with its correct SHA).
    out_one.write_text(
        json.dumps({**original, "inputs": [{**original["inputs"][0], "path": str(wav_b), "sha256": sha_b}]}),
        encoding="utf-8",
    )
    calls = _assert_repaired("wrong-source", calls)

    # 2. Empty JSON object.
    out_one.write_text("{}", encoding="utf-8")
    calls = _assert_repaired("empty-output", calls)

    # 3. Different model.
    out_one.write_text(
        json.dumps({**original, "producer": {**original["producer"], "model": "different"}}),
        encoding="utf-8",
    )
    calls = _assert_repaired("different-model", calls)

    # 4. Failed status.
    out_one.write_text(
        json.dumps({**original, "status": "failed", "error": {"code": "X", "message": "boom"}}),
        encoding="utf-8",
    )
    calls = _assert_repaired("failed-status", calls)

    # 5. Missing companion log.
    log_one.unlink()
    calls = _assert_repaired("missing-log", calls)

    # 6. Cross-slot copy (trial-two output + log copied over trial-one).
    out_one.write_bytes(out_two.read_bytes())
    log_one.write_bytes(log_two.read_bytes())
    calls = _assert_repaired("cross-slot-copy", calls)

    # 7. Receipt run_identity_sha256 mismatch.
    bad_id_log = json.loads(log_one.read_text(encoding="utf-8"))
    bad_id_log["receipt"]["run_identity_sha256"] = "f" * 64
    log_one.write_text(json.dumps(bad_id_log), encoding="utf-8")
    calls = _assert_repaired("cross-run-receipt", calls)

    # 8. Stripped receipt in a non-legacy run directory.
    no_rec_log = json.loads(log_one.read_text(encoding="utf-8"))
    no_rec_log.pop("receipt", None)
    log_one.write_text(json.dumps(no_rec_log), encoding="utf-8")
    _assert_repaired("stripped-receipt", calls)


def test_compare_input_order_and_context_strictly_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_sources(tmp_path)
    _clean_eval_env(monkeypatch)
    counter = tmp_path / "calls.txt"
    mode_file = tmp_path / "mode.json"
    cli = _write_evidence_cli(tmp_path, counter_path=counter, mode_file=mode_file)

    wav_a = tmp_path / "before.wav"
    wav_b = tmp_path / "after.wav"
    sha_a = _make_wav(wav_a, 0.1)
    sha_b = _make_wav(wav_b, 0.25)
    wav_a.with_suffix(".scd").write_text("// before scd\n", encoding="utf-8")
    wav_b.with_suffix(".scd").write_text("// after scd\n", encoding="utf-8")

    rec_a = {"op": "before"}
    rec_b = {"op": "after"}
    manifest = {
        eval_run.recipe_key(rec_a): {"path": str(wav_a), "recipe": rec_a, "sha256": sha_a},
        eval_run.recipe_key(rec_b): {"path": str(wav_b), "recipe": rec_b, "sha256": sha_b},
    }
    (tmp_path / "build-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cases = [
        {
            "id": "pair-1",
            "split": "holdout",
            "task": "compare",
            "inputs": [rec_a, rec_b],
            "conditions": ["H", "CB", "H+C"],
        }
    ]
    monkeypatch.setattr(eval_run, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(eval_run.corpus, "cases", lambda: cases)

    # First attempt: CLI swaps compare A/B inputs on pair-1__H -> must quarantine & fail non-zero!
    mode_file.write_text(json.dumps({"pair-1__H": {"swap_inputs": True}}), encoding="utf-8")
    argv = [
        "eval/run.py",
        "--split",
        "holdout",
        "--run",
        "cmp-run",
        "--cli",
        str(cli),
        "--model",
        "m1",
        "--jobs",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="INCOMPLETE RUN"):
        eval_run.main()

    run_dir = tmp_path / "runs" / "cmp-run"
    assert not (run_dir / "pair-1__H.json").exists()
    assert (run_dir / "pair-1__CB.json").is_file()
    assert (run_dir / "pair-1__H+C.json").is_file()

    # Clear swap bug and resume: only pair-1__H runs; CB and H+C reused.
    mode_file.unlink()
    eval_run.main()
    assert (run_dir / "pair-1__H.json").is_file()
    h_doc = json.loads((run_dir / "pair-1__H.json").read_text(encoding="utf-8"))
    assert [i["path"] for i in h_doc["inputs"]] == [str(wav_a), str(wav_b)]

    # Tamper pair-1__H on disk to swapped [B, A] order -> must repair!
    calls_before = int(counter.read_text(encoding="utf-8"))
    swapped = {**h_doc, "inputs": list(reversed(h_doc["inputs"]))}
    (run_dir / "pair-1__H.json").write_text(json.dumps(swapped), encoding="utf-8")
    eval_run.main()
    assert int(counter.read_text(encoding="utf-8")) == calls_before + 1
    repaired_h = json.loads((run_dir / "pair-1__H.json").read_text(encoding="utf-8"))
    assert [i["path"] for i in repaired_h["inputs"]] == [str(wav_a), str(wav_b)]


def test_hybrid_and_host_dynamic_routing_and_partial_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_sources(tmp_path)
    _clean_eval_env(monkeypatch)
    counter = tmp_path / "calls.txt"
    mode_file = tmp_path / "mode.json"
    cli = _write_evidence_cli(tmp_path, counter_path=counter, mode_file=mode_file)

    wav = tmp_path / "clip.wav"
    sha = _make_wav(wav, 0.2)
    rec = {"op": "clip"}
    manifest = {eval_run.recipe_key(rec): {"path": str(wav), "recipe": rec, "sha256": sha}}
    (tmp_path / "build-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    cases = [
        {"id": cid, "split": "holdout", "task": "hear", "inputs": [rec], "conditions": ["H"]}
        for cid in ("s-local", "s-escalated", "s-decisions", "s-sidecar", "s-det", "s-alias")
    ]
    monkeypatch.setattr(eval_run, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(eval_run.corpus, "cases", lambda: cases)

    mode_file.write_text(
        json.dumps(
            {
                "s-local__H": {
                    "provider": "hybrid",
                    "model": "local-qwen",
                    "limitations": ["HYBRID_LOCAL_ACCEPTED"],
                },
                "s-escalated__H": {
                    "provider": "hybrid",
                    "model": "gemini-4-hydrogen",
                    "limitations": ["HYBRID_CLOUD_ESCALATED: low confidence"],
                },
                "s-decisions__H": {
                    "provider": "gemini-api",
                    "model": "gemini-decision-1",
                    "limitations": ["DECISION_PRE_ACTIVE_PERCEPTION"],
                },
                "s-sidecar__H": {"provider": "tier05-sidecar", "model": "tier05-ns-v1.0"},
                "s-det__H": {"producer": None, "limitations": ["DETERMINISTIC_PRE_SCREEN_NO_MODEL_CALL"]},
                "s-alias__H": {"provider": "openai-compatible", "model": "/served/qwen-canonical"},
            }
        ),
        encoding="utf-8",
    )

    argv_hybrid = [
        "eval/run.py",
        "--split",
        "holdout",
        "--run",
        "hybrid-route",
        "--cli",
        str(cli),
        "--preset",
        "hybrid",
        "--endpoint",
        "http://127.0.0.1:41001/v1",
        "--sidecar",
        "http://127.0.0.1:41002",
        "--model",
        "local-qwen",
        "--jobs",
        "3",
    ]
    monkeypatch.setattr(sys, "argv", argv_hybrid)
    eval_run.main()
    assert int(counter.read_text(encoding="utf-8")) == 6

    # Resume must reuse all 6 routed outputs with 0 CLI calls.
    eval_run.main()
    assert int(counter.read_text(encoding="utf-8")) == 6

    # Tampering the endpoint-aliased slot still fails receipt output_sha256 and repairs.
    alias_path = tmp_path / "runs" / "hybrid-route" / "s-alias__H.json"
    tampered = json.loads(alias_path.read_text(encoding="utf-8"))
    tampered["producer"]["model"] = "tampered-model"
    alias_path.write_text(json.dumps(tampered), encoding="utf-8")
    eval_run.main()
    assert int(counter.read_text(encoding="utf-8")) == 7
    assert json.loads(alias_path.read_text(encoding="utf-8"))["producer"]["model"] == "/served/qwen-canonical"

    # Host preset producing status="partial" + producer=None is valid and cleanly reused.
    mode_file.unlink()
    argv_host = [
        "eval/run.py",
        "--split",
        "holdout",
        "--run",
        "host-partial",
        "--cli",
        str(cli),
        "--preset",
        "host",
        "--match",
        "s-local",
    ]
    monkeypatch.setattr(sys, "argv", argv_host)
    eval_run.main()
    assert int(counter.read_text(encoding="utf-8")) == 8
    host_doc = json.loads(
        (tmp_path / "runs" / "host-partial" / "s-local__H.json").read_text(encoding="utf-8")
    )
    assert host_doc["status"] == "partial"
    assert host_doc["producer"] is None
    eval_run.main()
    assert int(counter.read_text(encoding="utf-8")) == 8


def test_legacy_history_resumes_without_fabricating_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_sources(tmp_path)
    _clean_eval_env(monkeypatch)
    counter = tmp_path / "calls.txt"
    cli = _write_evidence_cli(tmp_path, counter_path=counter)

    wav = tmp_path / "legacy.wav"
    sha = _make_wav(wav, 0.15)
    rec = {"op": "legacy-clip"}
    manifest = {eval_run.recipe_key(rec): {"path": str(wav), "recipe": rec, "sha256": sha}}
    (tmp_path / "build-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cases = [
        {"id": "old-slot", "split": "holdout", "task": "hear", "inputs": [rec], "conditions": ["H"]},
        {"id": "new-slot", "split": "holdout", "task": "hear", "inputs": [rec], "conditions": ["H"]},
    ]
    monkeypatch.setattr(eval_run, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(eval_run.corpus, "cases", lambda: cases)

    before = eval_run.fingerprint(manifest)
    fp = eval_run._fingerprint_digest(before)

    # Seed a legacy run dir: integrity-*.json + old-slot result & log WITHOUT any receipt.
    run_dir = tmp_path / "runs" / "legacy-adopt"
    run_dir.mkdir(parents=True)
    (run_dir / "integrity-0.json").write_text(
        json.dumps({"fingerprint_sha256": fp, "changed": []}), encoding="utf-8"
    )
    legacy_out = {
        "schema": "agent-listening/evidence",
        "version": 1,
        "task": "hear",
        "status": "complete",
        "inputs": [{"label": "A", "role": "subject", "path": str(wav), "sha256": sha}],
        "context": [],
        "request": {"question": None, "focus": None, "measures": [], "counterbalance": False, "follow_up": 0},
        "producer": {"provider": "gemini-api", "model": "legacy-model"},
        "limitations": [],
        "error": None,
    }
    legacy_log = {
        "case": "old-slot",
        "condition": "H",
        "argv": ["hear", str(wav), "--model", "legacy-model", "--out", str(run_dir / "old-slot__H.json")],
        "exit": 0,
        "wall_s": 0.1,
        "stdout": "",
        "stderr": "",
    }
    old_out_p = run_dir / "old-slot__H.json"
    old_log_p = run_dir / "old-slot__H.log.json"
    old_out_p.write_text(json.dumps(legacy_out), encoding="utf-8")
    old_log_p.write_text(json.dumps(legacy_log), encoding="utf-8")
    old_out_bytes = old_out_p.read_bytes()
    old_log_bytes = old_log_p.read_bytes()

    argv = [
        "eval/run.py",
        "--split",
        "holdout",
        "--run",
        "legacy-adopt",
        "--cli",
        str(cli),
        "--model",
        "legacy-model",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    eval_run.main()

    # Only new-slot ran; old-slot was reused without modifying files or fabricating receipts.
    assert int(counter.read_text(encoding="utf-8")) == 1
    assert old_out_p.read_bytes() == old_out_bytes
    assert old_log_p.read_bytes() == old_log_bytes
    assert "receipt" not in json.loads(old_log_p.read_text(encoding="utf-8"))

    # Newly published slot HAS a receipt; adopted identity tracks legacy_slots.
    new_log = json.loads((run_dir / "new-slot__H.log.json").read_text(encoding="utf-8"))
    assert new_log["receipt"]["slot"] == "new-slot__H"
    adopted = json.loads((run_dir / "run-identity.json").read_text(encoding="utf-8"))
    assert adopted["adopted_from_legacy"] is True
    assert adopted["legacy_slots"] == ["old-slot__H"]

    # Second resume reuses both slots with 0 calls.
    eval_run.main()
    assert int(counter.read_text(encoding="utf-8")) == 1

    # Stripping receipt from newly published new-slot must NOT fall back to legacy mode.
    new_log.pop("receipt")
    (run_dir / "new-slot__H.log.json").write_text(json.dumps(new_log), encoding="utf-8")
    eval_run.main()
    assert int(counter.read_text(encoding="utf-8")) == 2
    assert "receipt" in json.loads((run_dir / "new-slot__H.log.json").read_text(encoding="utf-8"))


def test_two_concurrent_processes_same_slot_no_mismatch_no_overwrite_and_parallel_jobs(
    tmp_path: Path,
) -> None:
    _seed_sources(tmp_path)
    counter = tmp_path / "calls.txt"
    mode_file = tmp_path / "mode.json"
    cli = _write_evidence_cli(tmp_path, counter_path=counter, mode_file=mode_file)

    wav = tmp_path / "conc.wav"
    sha = _make_wav(wav, 0.3)
    rec = {"op": "conc-clip"}
    manifest = {eval_run.recipe_key(rec): {"path": str(wav), "recipe": rec, "sha256": sha}}
    (tmp_path / "build-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Slow down trial-one so two OS processes definitely contend on the same slot lock.
    mode_file.write_text(
        json.dumps({"trial-one__H": {"sleep_s": 0.3}, "trial-two__H": {"sleep_s": 0.3}}),
        encoding="utf-8",
    )

    driver = tmp_path / "driver.py"
    driver.write_text(
        f"""import json, sys
from pathlib import Path
sys.path.insert(0, {str(EVAL_ROOT)!r})
import run as eval_run
rec = {rec!r}
cases = [
    {{"id": "trial-one", "split": "holdout", "task": "hear", "inputs": [rec], "conditions": ["H"]}},
    {{"id": "trial-two", "split": "holdout", "task": "hear", "inputs": [rec], "conditions": ["H"]}},
]
eval_run.EVAL_DIR = Path({str(tmp_path)!r})
eval_run.corpus.cases = lambda: cases
sys.argv = sys.argv[1:]
eval_run.main()
""",
        encoding="utf-8",
    )

    env = {
        k: v for k, v in os.environ.items() if not k.startswith("AGENT_LISTENING_") and k != "GEMINI_API_KEY"
    }
    cmd_same = [
        sys.executable,
        str(driver),
        "eval/run.py",
        "--split",
        "holdout",
        "--run",
        "concurrent-same",
        "--cli",
        str(cli),
        "--model",
        "conc-model",
        "--match",
        "trial-one",
    ]
    p1 = subprocess.Popen(cmd_same, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p2 = subprocess.Popen(cmd_same, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out1, err1 = p1.communicate(timeout=30)
    out2, err2 = p2.communicate(timeout=30)
    assert p1.returncode == 0, (out1, err1)
    assert p2.returncode == 0, (out2, err2)

    # Exactly ONE process executed the CLI; the second queued and reused without overwriting.
    assert int(counter.read_text(encoding="utf-8")) == 1
    run_dir = tmp_path / "runs" / "concurrent-same"
    out_p = run_dir / "trial-one__H.json"
    log_p = run_dir / "trial-one__H.log.json"
    ev_doc = json.loads(out_p.read_text(encoding="utf-8"))
    log_doc = json.loads(log_p.read_text(encoding="utf-8"))
    assert log_doc["receipt"]["output_sha256"] == hashlib.sha256(out_p.read_bytes()).hexdigest()
    # Output summary token and companion log stdout token belong to the exact same CLI invocation.
    ev_token = ev_doc["summary"].split()[-1]
    assert f"token={ev_token}" in log_doc["stdout"]

    # Crash recovery: orphan log without output is quarantined and retried cleanly.
    out_p.unlink()
    p3 = subprocess.run(cmd_same, env=env, capture_output=True, text=True, timeout=30, check=False)
    assert p3.returncode == 0, (p3.stdout, p3.stderr)
    assert int(counter.read_text(encoding="utf-8")) == 2
    assert out_p.is_file()
    new_log = json.loads(log_p.read_text(encoding="utf-8"))
    assert new_log["receipt"]["output_sha256"] == hashlib.sha256(out_p.read_bytes()).hexdigest()

    # --jobs 2 runs two distinct slots concurrently (their execution intervals strictly overlap).
    span_log = tmp_path / "parallel-spans.jsonl"
    mode_file.write_text(
        json.dumps(
            {
                "trial-one__H": {"sleep_s": 0.35, "span_log": str(span_log)},
                "trial-two__H": {"sleep_s": 0.35, "span_log": str(span_log)},
            }
        ),
        encoding="utf-8",
    )
    cmd_par = [
        sys.executable,
        str(driver),
        "eval/run.py",
        "--split",
        "holdout",
        "--run",
        "parallel-jobs",
        "--cli",
        str(cli),
        "--model",
        "conc-model",
        "--jobs",
        "2",
    ]
    p_par = subprocess.run(cmd_par, env=env, capture_output=True, text=True, timeout=30, check=False)
    assert p_par.returncode == 0, (p_par.stdout, p_par.stderr)
    spans = [json.loads(line) for line in span_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(spans) == 2
    assert max(spans[0]["start"], spans[1]["start"]) < min(spans[0]["end"], spans[1]["end"]), spans


def test_failed_and_bad_outputs_signal_incomplete_and_retry_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_sources(tmp_path)
    _clean_eval_env(monkeypatch)
    counter = tmp_path / "calls.txt"
    mode_file = tmp_path / "mode.json"
    cli = _write_evidence_cli(tmp_path, counter_path=counter, mode_file=mode_file)

    wav = tmp_path / "retry.wav"
    sha = _make_wav(wav, 0.2)
    rec = {"op": "retry-clip"}
    manifest = {eval_run.recipe_key(rec): {"path": str(wav), "recipe": rec, "sha256": sha}}
    (tmp_path / "build-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cases = [
        {"id": "good-slot", "split": "holdout", "task": "hear", "inputs": [rec], "conditions": ["H"]},
        {"id": "flaky-slot", "split": "holdout", "task": "hear", "inputs": [rec], "conditions": ["H"]},
    ]
    monkeypatch.setattr(eval_run, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(eval_run.corpus, "cases", lambda: cases)

    argv = [
        "eval/run.py",
        "--split",
        "holdout",
        "--run",
        "retry-run",
        "--cli",
        str(cli),
        "--model",
        "m1",
        "--jobs",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    # 1. Subprocess exits non-zero on flaky-slot -> good-slot published, flaky-slot quarantined.
    mode_file.write_text(
        json.dumps({"flaky-slot__H": {"exit_code": 1, "stderr": "provider 503"}}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="INCOMPLETE RUN"):
        eval_run.main()

    run_dir = tmp_path / "runs" / "retry-run"
    assert (run_dir / "good-slot__H.json").is_file()
    assert not (run_dir / "flaky-slot__H.json").exists()
    assert not (run_dir / "flaky-slot__H.log.json").exists()
    good_bytes = (run_dir / "good-slot__H.json").read_bytes()
    integs = sorted(run_dir.glob("integrity-*.json"))
    assert json.loads(integs[-1].read_text(encoding="utf-8"))["incomplete"] is True

    # 2. Subprocess exits 0 with non-evidence dict -> quarantined & non-zero exit.
    mode_file.write_text(
        json.dumps({"flaky-slot__H": {"raw_json": {"model": "m1", "stimulus": str(wav)}}}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="INCOMPLETE RUN"):
        eval_run.main()
    assert not (run_dir / "flaky-slot__H.json").exists()
    assert (run_dir / "good-slot__H.json").read_bytes() == good_bytes

    # 3. Fix flaky-slot and resume -> good-slot reused untouched, flaky-slot succeeds, exit 0!
    before_integs = set(run_dir.glob("integrity-*.json"))
    mode_file.unlink()
    eval_run.main()
    assert (run_dir / "good-slot__H.json").read_bytes() == good_bytes
    assert (run_dir / "flaky-slot__H.json").is_file()
    new_integs = set(run_dir.glob("integrity-*.json")) - before_integs
    assert len(new_integs) == 1
    final_integ = json.loads(next(iter(new_integs)).read_text(encoding="utf-8"))
    assert final_integ["incomplete"] is False
    assert final_integ["published"] == 1
    assert final_integ["reused"] == 1
    assert final_integ["quarantined_jobs"] == 0


def test_real_cli_host_preset_publishes_receipt_and_resumes_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_cli = Path(__file__).resolve().parents[1] / ".venv" / "bin" / "agent-listening"
    if not real_cli.is_file():
        pytest.skip("installed .venv/bin/agent-listening not available")

    _seed_sources(tmp_path)
    _clean_eval_env(monkeypatch)
    monkeypatch.setenv("AGENT_LISTENING_CACHE", str(tmp_path / "transport-cache"))
    monkeypatch.setenv("AGENT_LISTENING_VISUAL_PROBE", "never")

    wav_a = tmp_path / "host-a.wav"
    wav_b = tmp_path / "host-b.wav"
    t = np.arange(16000, dtype=np.float32) / 16000.0
    sf.write(wav_a, 0.2 * np.sin(2 * np.pi * 440.0 * t), 16000, subtype="PCM_24")
    sf.write(wav_b, 0.2 * np.sin(2 * np.pi * 440.0 * t), 16000, subtype="PCM_24")
    sha_a = hashlib.sha256(wav_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(wav_b.read_bytes()).hexdigest()
    rec_a = {"op": "host-a"}
    rec_b = {"op": "host-b"}
    manifest = {
        eval_run.recipe_key(rec_a): {"path": str(wav_a), "recipe": rec_a, "sha256": sha_a},
        eval_run.recipe_key(rec_b): {"path": str(wav_b), "recipe": rec_b, "sha256": sha_b},
    }
    (tmp_path / "build-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cases = [
        {
            "id": "host-cmp",
            "split": "holdout",
            "task": "compare",
            "inputs": [rec_a, rec_b],
            "conditions": ["H"],
        },
        {
            "id": "host-ask",
            "split": "holdout",
            "task": "ask",
            "inputs": [rec_a],
            "question": "Describe the sound.",
            "conditions": ["H"],
        },
    ]
    monkeypatch.setattr(eval_run, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(eval_run.corpus, "cases", lambda: cases)

    argv = [
        "eval/run.py",
        "--split",
        "holdout",
        "--run",
        "real-host",
        "--cli",
        str(real_cli),
        "--preset",
        "host",
        "--jobs",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    eval_run.main()

    run_dir = tmp_path / "runs" / "real-host"
    cmp_out = run_dir / "host-cmp__H.json"
    ask_out = run_dir / "host-ask__H.json"
    assert cmp_out.is_file() and ask_out.is_file()
    cmp_bytes = cmp_out.read_bytes()
    ask_bytes = ask_out.read_bytes()
    assert json.loads(ask_bytes)["status"] == "partial"
    assert json.loads(ask_bytes)["producer"] is None

    # Resume reuses both real CLI outputs cleanly without rewriting.
    before_integs = set(run_dir.glob("integrity-*.json"))
    eval_run.main()
    new_integs = set(run_dir.glob("integrity-*.json")) - before_integs
    res = json.loads(next(iter(new_integs)).read_text(encoding="utf-8"))
    assert res["reused"] == 2 and res["published"] == 0 and res["incomplete"] is False
    assert cmp_out.read_bytes() == cmp_bytes
    assert ask_out.read_bytes() == ask_bytes
