"""Integrity and regression tests for eval scoring, resume locks, CV splits, oracle identity, and costs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

EVAL_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_ROOT))
sys.path.insert(0, str(EVAL_ROOT / "bench_v01"))

import cv_splits  # noqa: E402
import oracle_identity  # noqa: E402
import pareto  # noqa: E402
import run as eval_run  # noqa: E402
import score as eval_score  # noqa: E402


def _make_evidence(
    *,
    task: str,
    status: str = "complete",
    answer: str | None = None,
    claims: list[dict] | None = None,
    measurements: list[dict] | None = None,
    inputs: list[dict] | None = None,
    producer: dict | None = None,
    limitations: list[str] | None = None,
    error: str | None = None,
) -> dict:
    return {
        "schema": "agent-listening/evidence/1",
        "task": task,
        "status": status,
        "answer": answer,
        "claims": claims if claims is not None else [],
        "measurements": measurements if measurements is not None else [],
        "inputs": inputs if inputs is not None else [{"format": {"duration_s": 5.0}}],
        "producer": producer,
        "limitations": limitations if limitations is not None else [],
        "error": error,
    }


def _mini_cases() -> list[dict]:
    return [
        {
            "id": "ident-1",
            "split": "holdout",
            "task": "compare",
            "inputs": [{"op": "r1"}],
            "conditions": ["H"],
            "truth": {"kind": "identical"},
        },
        {
            "id": "ident-2",
            "split": "holdout",
            "task": "compare",
            "inputs": [{"op": "r2"}],
            "conditions": ["H"],
            "truth": {"kind": "identical"},
        },
        {
            "id": "null-1",
            "split": "holdout",
            "task": "compare",
            "inputs": [{"op": "r3"}],
            "conditions": ["H", "MC"],
            "truth": {"kind": "null", "misleading_aspects": ["timbre"]},
        },
        {
            "id": "change-1",
            "split": "holdout",
            "task": "compare",
            "inputs": [{"op": "r4"}],
            "conditions": ["H", "CB"],
            "truth": {"kind": "change", "change": "mute", "regions": [[2.0, 4.0]], "aspects": ["timbre"]},
        },
        {
            "id": "change-2",
            "split": "holdout",
            "task": "compare",
            "inputs": [{"op": "r5"}],
            "conditions": ["H", "CB"],
            "truth": {"kind": "change", "change": "mute", "regions": [[2.0, 4.0]], "aspects": ["timbre"]},
        },
        {
            "id": "muse-1",
            "split": "holdout",
            "task": "ask",
            "inputs": [{"op": "r6"}],
            "conditions": ["H"],
            "truth": {"kind": "choice", "answer": "A", "chance": 0.25},
        },
        {
            "id": "muse-2",
            "split": "holdout",
            "task": "ask",
            "inputs": [{"op": "r7"}],
            "conditions": ["H"],
            "truth": {"kind": "choice", "answer": "B", "chance": 0.25},
        },
        {
            "id": "choice-ask-pulse",
            "split": "holdout",
            "task": "ask",
            "inputs": [{"op": "r8"}],
            "conditions": ["H"],
            "truth": {"kind": "choice", "answer": "C", "chance": 0.25},
        },
    ]


def _write_passing_slot(run_dir: Path, case: dict, cond: str) -> None:
    tk = case["truth"]["kind"]
    if tk in ("identical", "null"):
        measurement = (
            {"kind": "pcm-identity", "result": {"identical": True}}
            if tk == "identical"
            else {"kind": "signal-difference", "result": {"available": True, "regions": []}}
        )
        ev = _make_evidence(task="compare", measurements=[measurement])
    elif tk == "change":
        checks = [{"name": "order-consistency", "result": "pass"}] if cond == "CB" else []
        ev = _make_evidence(
            task="compare",
            claims=[
                {
                    "relation": "differs",
                    "aspect": "timbre",
                    "status": "consistent",
                    "basis": "audio",
                    "loci": [{"start": 2.1, "end": 3.9}],
                    "checks": checks,
                }
            ],
            measurements=[
                {
                    "kind": "signal-difference",
                    "result": {"available": True, "regions": [{"start": 2.0, "end": 4.0}]},
                }
            ],
        )
    else:
        ev = _make_evidence(task="ask", answer=f"{case['truth']['answer']}. exact")
    (run_dir / f"{case['id']}__{cond}.json").write_text(json.dumps(ev), encoding="utf-8")


def test_score_partial_run_never_reports_all_green(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cases = _mini_cases()
    run_dir = tmp_path / "runs" / "partial-run"
    run_dir.mkdir(parents=True)
    # Write only 1 of 2 identical, 1 of 2 change/H, 1 of 2 muse (all passing individually).
    for cid, cond in [
        ("ident-1", "H"),
        ("null-1", "H"),
        ("null-1", "MC"),
        ("change-1", "H"),
        ("change-1", "CB"),
        ("muse-1", "H"),
    ]:
        case = next(c for c in cases if c["id"] == cid)
        _write_passing_slot(run_dir, case, cond)

    monkeypatch.setattr(eval_score, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(eval_score.corpus, "cases", lambda: cases)
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval/score.py", "--run", "partial-run", "--split", "holdout", "--out-dir", str(tmp_path / "out")],
    )
    eval_score.main()

    summary = json.loads((tmp_path / "out" / "summary-holdout.json").read_text(encoding="utf-8"))
    # Frozen run_dir itself was not written into because --out-dir was specified.
    assert not (run_dir / "summary-holdout.json").exists()
    assert summary["coverage"]["planned"] == 11
    assert summary["coverage"]["scored"] == 6
    assert summary["coverage"]["missing"] == 5
    assert summary["coverage"]["complete"] is False
    # Denominator distinction: planned (3) vs scored (1) for choice/H.
    assert summary["choice/H"]["accuracy"]["k"] == 1
    assert summary["choice/H"]["accuracy"]["n"] == 3
    assert summary["choice/H"]["accuracy_scored"]["n"] == 1
    assert summary["choice/H"]["accuracy_scored"]["rate"] == 1.0
    # Incomplete bucket criteria cannot pass.
    by_id = {c["id"]: c for c in summary["criteria"]}
    assert by_id["identical-no-model-call"]["verdict"] == "incomplete"
    assert by_id["counterbalance-order-consistency"]["verdict"] == "incomplete"
    assert by_id["choice-accuracy"]["verdict"] == "fail"
    assert by_id["muse-contour"]["verdict"] == "fail"
    assert summary["criteria_summary"]["publishable"] is False
    assert summary["criteria_summary"]["all_measured_passed"] is False
    assert summary["criteria_summary"]["status"] == "incomplete"


def test_score_complete_run_passes_and_failed_doc_blocks_completeness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = _mini_cases()
    run_dir = tmp_path / "runs" / "full-run"
    run_dir.mkdir(parents=True)
    for case in cases:
        for cond in case["conditions"]:
            _write_passing_slot(run_dir, case, cond)

    monkeypatch.setattr(eval_score, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(eval_score.corpus, "cases", lambda: cases)
    monkeypatch.setattr(sys, "argv", ["eval/score.py", "--run", "full-run", "--split", "holdout"])
    eval_score.main()

    full = json.loads((run_dir / "summary-holdout.json").read_text(encoding="utf-8"))
    assert full["coverage"]["complete"] is True
    assert full["coverage"]["planned"] == 11
    assert full["coverage"]["scored"] == 11
    assert full["criteria_summary"]["status"] == "pass"
    assert full["criteria_summary"]["publishable"] is True
    assert full["criteria_summary"]["not_measured"] == 3  # revision.* unmeasured when --revision absent

    # Replace one slot with status=failed: completeness must flip to False and block publishable.
    (run_dir / "muse-2__H.json").write_text(
        json.dumps(_make_evidence(task="ask", status="failed", error="provider timeout")),
        encoding="utf-8",
    )
    eval_score.main()
    broken = json.loads((run_dir / "summary-holdout.json").read_text(encoding="utf-8"))
    assert broken["coverage"]["failed"] == 1
    assert broken["coverage"]["complete"] is False
    assert broken["criteria_summary"]["publishable"] is False
    assert broken["criteria_summary"]["status"] == "incomplete"


def _setup_run_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, dict]:
    for name in json.loads((EVAL_ROOT / "source_hashes.json").read_text(encoding="utf-8")):
        p = tmp_path / "sources" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"placeholder source bytes")

    fake_py = tmp_path / "fake-cli.py"
    fake_py.write_text(
        "import hashlib, json, sys\n"
        "from pathlib import Path\n"
        "argv = sys.argv\n"
        "if '--version' in argv:\n"
        "    print('agent-listening 2.2.0')\n"
        "    raise SystemExit(0)\n"
        "model = argv[argv.index('--model') + 1] if '--model' in argv else None\n"
        "audio = Path(argv[2])\n"
        "sha = hashlib.sha256(audio.read_bytes()).hexdigest()\n"
        "Path(argv[argv.index('--out') + 1]).write_text(json.dumps({\n"
        "    'status': 'complete',\n"
        "    'model': model,\n"
        "    'inputs': [{'path': str(audio), 'sha256': sha, 'format': {'duration_s': 0.1}}],\n"
        "    'producer': {'model': model},\n"
        "}))\n",
        encoding="utf-8",
    )
    fake = tmp_path / "fake-cli"
    fake.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(fake_py))} "$@"\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)

    audio_path = tmp_path / "stimulus.wav"
    sf.write(audio_path, np.zeros(1600, dtype=np.float32), 16000)
    original_sha = hashlib.sha256(audio_path.read_bytes()).hexdigest()
    recipe = {"op": "isolated-stimulus"}
    manifest = {
        eval_run.recipe_key(recipe): {
            "path": str(audio_path),
            "recipe": recipe,
            "sha256": original_sha,
        }
    }
    (tmp_path / "build-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    cases = [
        {"id": slot, "split": "holdout", "task": "hear", "inputs": [recipe], "conditions": ["H"]}
        for slot in ("trial-one", "trial-two")
    ]
    monkeypatch.setattr(eval_run, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(eval_run.corpus, "cases", lambda: cases)
    monkeypatch.delenv("AGENT_LISTENING_EVAL_KEY_FILE", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    for key in (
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
    return fake, audio_path, manifest


def test_run_resume_allows_identical_config_and_blocks_mismatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, audio_path, _manifest = _setup_run_sandbox(tmp_path, monkeypatch)
    base = ["eval/run.py", "--cli", str(fake), "--split", "holdout", "--run", "clean-resume"]

    # First partial run locks run-identity.json.
    monkeypatch.setattr(sys, "argv", [*base, "--match", "trial-one", "--model", "model-one"])
    eval_run.main()
    run_dir = tmp_path / "runs" / "clean-resume"
    assert (run_dir / "run-identity.json").is_file()
    assert (run_dir / "trial-one__H.json").is_file()
    assert not (run_dir / "trial-two__H.json").exists()

    # Different model must be rejected before running trial-two.
    monkeypatch.setattr(sys, "argv", [*base, "--model", "model-two"])
    with pytest.raises(SystemExit, match="config\\.model"):
        eval_run.main()
    assert not (run_dir / "trial-two__H.json").exists()

    # Mutating stimulus bytes must be rejected before running trial-two.
    orig_bytes = audio_path.read_bytes()
    sf.write(audio_path, np.full(1600, 0.5, dtype=np.float32), 16000)
    monkeypatch.setattr(sys, "argv", [*base, "--model", "model-one"])
    with pytest.raises(SystemExit, match="BUILD MANIFEST AUDIO MISMATCH"):
        eval_run.main()
    assert not (run_dir / "trial-two__H.json").exists()

    # Restoring exact stimulus bytes and resuming with identical config completes trial-two cleanly.
    audio_path.write_bytes(orig_bytes)
    monkeypatch.setattr(sys, "argv", [*base, "--model", "model-one"])
    eval_run.main()
    assert (run_dir / "trial-two__H.json").is_file()
    one = json.loads((run_dir / "trial-one__H.json").read_text(encoding="utf-8"))
    two = json.loads((run_dir / "trial-two__H.json").read_text(encoding="utf-8"))
    assert one["model"] == two["model"] == "model-one"
    assert one["inputs"][0]["sha256"] == two["inputs"][0]["sha256"]


def test_run_resume_handles_legacy_directories_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, _audio_path, _manifest = _setup_run_sandbox(tmp_path, monkeypatch)
    base = ["eval/run.py", "--cli", str(fake), "--split", "holdout", "--run", "legacy-run"]

    # Create a legacy-like run dir by completing trial-one and removing run-identity.json.
    monkeypatch.setattr(sys, "argv", [*base, "--match", "trial-one", "--model", "model-one"])
    eval_run.main()
    run_dir = tmp_path / "runs" / "legacy-run"
    (run_dir / "run-identity.json").unlink()

    # Legacy dir + mismatched model must be rejected.
    monkeypatch.setattr(sys, "argv", [*base, "--model", "model-two"])
    with pytest.raises(SystemExit, match="REFUSING TO MIX INTO LEGACY RUN DIRECTORY"):
        eval_run.main()
    assert not (run_dir / "trial-two__H.json").exists()

    # Legacy dir + matching config + intact integrity/logs resumes cleanly and adopts identity.
    monkeypatch.setattr(sys, "argv", [*base, "--model", "model-one"])
    eval_run.main()
    assert (run_dir / "trial-two__H.json").is_file()
    adopted = json.loads((run_dir / "run-identity.json").read_text(encoding="utf-8"))
    assert adopted.get("adopted_from_legacy") is True

    # Unverified legacy dir (only raw JSON, no integrity-*.json or *.log.json) must be refused.
    unverified = tmp_path / "runs" / "unverified-legacy"
    unverified.mkdir(parents=True)
    (unverified / "trial-one__H.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval/run.py",
            "--cli",
            str(fake),
            "--split",
            "holdout",
            "--run",
            "unverified-legacy",
            "--model",
            "model-one",
        ],
    )
    with pytest.raises(SystemExit, match=r"lacks run-identity\.json"):
        eval_run.main()


def test_connected_component_cv_prevents_cross_fold_byte_and_pair_leakage() -> None:
    # Mirror Q2_harmony: distinct recording_group_id and item_id sharing identical audio sha256!
    samples: list[dict] = []
    for i in range(10):
        shared_sha = "dup-sha-group-A" if i in (0, 1, 2) else f"uniq-flip-{i}"
        samples.append(
            {
                "sample_id": f"mlb-rendered-item{i}-flip",
                "dataset": "MusicListenBench",
                "subset": "rendered_flip_stay",
                "task": "Q2_harmony",
                "item_id": f"item{i}",
                "recording_group_id": f"mlb:rendered:item:Q2_harmony:item{i}",
                "split_policy": "cv",
                "sha256": shared_sha,
            }
        )
        samples.append(
            {
                "sample_id": f"mlb-rendered-item{i}-stay",
                "dataset": "MusicListenBench",
                "subset": "rendered_flip_stay",
                "task": "Q2_harmony",
                "item_id": f"item{i}",
                "recording_group_id": f"mlb:rendered:item:Q2_harmony:item{i}",
                "split_policy": "cv",
                "sha256": f"uniq-stay-{i}",
            }
        )

    audit = cv_splits.assign_connected_component_folds(samples, n_splits=5)
    assert audit["MusicListenBench"]["zero_leakage"] is True
    assert audit["MusicListenBench"]["zero_byte_leakage"] is True
    assert audit["MusicListenBench"]["zero_pair_leakage"] is True
    assert audit["MusicListenBench"]["zero_recording_leakage"] is True
    # All 6 samples from items 0, 1, 2 (3 duplicate flips + their 3 paired stays) must share ONE fold!
    linked_folds = {s["cv_fold"] for s in samples if s["item_id"] in {"item0", "item1", "item2"}}
    assert len(linked_folds) == 1

    # Corrupting one fold breaks the verifier.
    samples[0]["cv_fold"] = (samples[0]["cv_fold"] + 1) % 5
    broken = cv_splits.verify_zero_cross_fold_leakage(samples)
    assert broken["zero_leakage"] is False
    assert broken["zero_byte_leakage"] is False
    assert broken["zero_pair_leakage"] is False


def test_oracle_locator_and_articulation_gate_verify_same_edit(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float64) / sr
    stems = {
        "violin": (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32),
        "clarinet": (0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32),
        "saxphone": (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32),
        "bassoon": (0.2 * np.sin(2 * np.pi * 110 * t)).astype(np.float32),
    }
    stem_paths: dict[str, Path] = {}
    for inst, wav in stems.items():
        p = tmp_path / f"piece-{inst}.wav"
        sf.write(p, wav, sr, subtype="PCM_24")
        stem_paths[inst] = p

    onsets = [0.2, 1.0, 1.8, 2.5]
    edited_cl = oracle_identity.apply_bach10_articulation_gate(stems["clarinet"], sr, onsets, (1.0, 2.0))
    mix_edited = (
        stems["violin"].astype(np.float64)
        + edited_cl.astype(np.float64)
        + stems["saxphone"].astype(np.float64)
        + stems["bassoon"].astype(np.float64)
    ) * 0.5
    edit_wav = tmp_path / "bach10-edit-86d834315de9ffec.wav"
    sf.write(edit_wav, mix_edited, sr, subtype="PCM_24")

    recipe = {
        "op": "bach10-edit",
        "piece": "08-FuerDeinenThron",
        "edit": "articulation",
        "instrument": "clarinet",
        "span": [1, 2],
    }
    bm_path = tmp_path / "build-manifest.json"
    bm_path.write_text(
        json.dumps(
            {
                "86d834315de9ffec": {
                    "recipe": recipe,
                    "path": str(edit_wav),
                    "sha256": oracle_identity.sha256_file(edit_wav),
                }
            }
        ),
        encoding="utf-8",
    )

    found = oracle_identity.locate_edited_mix_wav(
        "08-FuerDeinenThron", "clarinet", (1.0, 2.0), build_manifest_path=bm_path
    )
    assert found["manifest_key"] == "86d834315de9ffec"
    assert found["path"] == edit_wav

    _, sr_out, max_err = oracle_identity.verify_edited_mix_matches_stems(
        edit_wav, stem_paths, "clarinet", onsets, (1.0, 2.0)
    )
    assert sr_out == sr and max_err < 1e-4

    # Passing the unedited mix MUST fail parity assertion (no silent unedited fallback!).
    unedited_wav = tmp_path / "bach10-unedited.wav"
    sf.write(unedited_wav, sum(v.astype(np.float64) for v in stems.values()) * 0.5, sr, subtype="PCM_24")
    with pytest.raises(AssertionError, match="does not match reconstructed edited stems"):
        oracle_identity.verify_edited_mix_matches_stems(
            unedited_wav, stem_paths, "clarinet", onsets, (1.0, 2.0)
        )


def test_pareto_separates_live_spend_from_cold_cache_equivalent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = _mini_cases()[:2]
    run_dir = tmp_path / "runs" / "cached-run"
    run_dir.mkdir(parents=True)
    for case in cases:
        _write_passing_slot(run_dir, case, "H")
    ledger = [
        {
            "transport": "gemini-cli",
            "hit": True,
            "usage": {"input_tokens": 100_000, "output_tokens": 10_000},
        },
        {
            "transport": "decisions-http",
            "hit": False,
            "usage": {"input_tokens": 20_000, "output_tokens": 0},
        },
        {
            "transport": "openai-http",
            "hit": False,
            "usage": {"input_tokens": 500_000, "output_tokens": 5_000},
        },
    ]
    (run_dir / "cache-ledger.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ledger) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(pareto, "EVAL_DIR", tmp_path)
    row = pareto._extract_run_row("cached-test", "cached-run", "holdout", cases)
    assert row["complete"] is True
    assert row["cloud_live_calls"] == 1
    assert row["cloud_cache_hit_calls"] == 1
    assert row["cloud_live_usd"] == pytest.approx(0.03, abs=1e-4)
    assert row["cloud_cache_hit_usd"] == pytest.approx(0.225, abs=1e-4)
    assert row["cloud_cold_equiv_usd"] == pytest.approx(0.255, abs=1e-4)
    md = pareto.render_markdown([row])
    assert "Live Cloud USD" in md and "Cold-Equiv USD" in md and "$0.0300" in md and "$0.2550" in md


def test_run_identity_binds_env_overrides_impl_plan_and_never_persists_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, _audio_path, _manifest = _setup_run_sandbox(tmp_path, monkeypatch)
    fake_py = tmp_path / "fake-cli.py"
    base = ["eval/run.py", "--cli", str(fake), "--split", "holdout", "--run", "env-bound", "--model", "same"]

    # Bind env-overridden endpoint/preset/visual_probe and supply secrets that must never land on disk.
    monkeypatch.setenv("AGENT_LISTENING_PRESET", "local")
    monkeypatch.setenv(
        "AGENT_LISTENING_ENDPOINT", "http://user:TOPSECRET@127.0.0.1:41001/v1?api_key=URLSECRET"
    )
    monkeypatch.setenv("AGENT_LISTENING_VISUAL_PROBE", "never")
    monkeypatch.setenv("AGENT_LISTENING_DISABLE_DECISIONS", "1")
    monkeypatch.setenv("AGENT_LISTENING_API_KEY_ENV", "CUSTOM_TOKEN_ENV")
    monkeypatch.setenv("CUSTOM_TOKEN_ENV", "ENV_SECRET_VALUE_999")
    monkeypatch.setenv("GEMINI_API_KEY", "GEMINI_SECRET_VALUE_888")

    monkeypatch.setattr(sys, "argv", [*base, "--match", "trial-one"])
    eval_run.main()

    run_dir = tmp_path / "runs" / "env-bound"
    id_text = (run_dir / "run-identity.json").read_text(encoding="utf-8")
    for secret in ("TOPSECRET", "URLSECRET", "ENV_SECRET_VALUE_999", "GEMINI_SECRET_VALUE_888"):
        assert secret not in id_text
    for log_file in run_dir.glob("*.log.json"):
        log_text = log_file.read_text(encoding="utf-8")
        for secret in ("TOPSECRET", "URLSECRET", "ENV_SECRET_VALUE_999", "GEMINI_SECRET_VALUE_888"):
            assert secret not in log_text

    saved = json.loads(id_text)
    assert saved["config"]["preset"] == "local"
    assert saved["config"]["endpoint"] == "http://<redacted>@127.0.0.1:41001/v1?api_key=%3Credacted%3E"
    assert saved["config"]["visual_probe"] == "never"
    assert saved["config"]["disable_decisions"] is True
    assert saved["config"]["api_key_env"] == "CUSTOM_TOKEN_ENV"
    assert saved["config"]["implementation_sha256"] is not None

    # Changing env-overridden endpoint must be refused before running trial-two.
    monkeypatch.setenv("AGENT_LISTENING_ENDPOINT", "http://127.0.0.1:41002/v1")
    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(SystemExit, match="config\\.endpoint"):
        eval_run.main()
    assert not (run_dir / "trial-two__H.json").exists()

    # Restoring endpoint but modifying the implementation behind the wrapper must be refused.
    monkeypatch.setenv(
        "AGENT_LISTENING_ENDPOINT", "http://user:TOPSECRET@127.0.0.1:41001/v1?api_key=URLSECRET"
    )
    orig_fake_py = fake_py.read_text(encoding="utf-8")
    fake_py.write_text(orig_fake_py + "\n# changed implementation\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="config\\.implementation_sha256"):
        eval_run.main()
    assert not (run_dir / "trial-two__H.json").exists()
    fake_py.write_text(orig_fake_py, encoding="utf-8")

    # Plan fields (question, focus, goal, truth, context) must all affect corpus_cases_sha256.
    manifest_path = tmp_path / "build-manifest.json"
    args_ns = argparse.Namespace(
        cli=str(fake),
        preset=None,
        endpoint=None,
        model="same",
        split="holdout",
        thinking=None,
        api_key_env=None,
        sidecar=None,
        cache=False,
    )
    base_plan = {
        "id": "slot",
        "split": "holdout",
        "task": "investigate",
        "inputs": [{"op": "isolated-stimulus"}],
        "conditions": ["H"],
        "question": "What is heard?",
        "focus": (1, 2),
        "goal": "Preserve bass clarity",
        "truth": {"kind": "choice", "answer": "A", "chance": 0.25},
        "context": "ctx-a",
    }
    id_base = eval_run._build_run_identity(args_ns, manifest_path, [base_plan], {})
    for field, mutated in [
        ("question", "Which instrument?"),
        ("focus", (3, 4)),
        ("goal", "Boost treble"),
        ("truth", {"kind": "choice", "answer": "B", "chance": 0.25}),
        ("context", "ctx-b"),
    ]:
        id_mut = eval_run._build_run_identity(args_ns, manifest_path, [{**base_plan, field: mutated}], {})
        assert id_mut["corpus_cases_sha256"] != id_base["corpus_cases_sha256"], field


def test_run_concurrency_allows_same_identity_and_blocks_mixed_identity(tmp_path: Path) -> None:
    # Different identities racing on the same fresh run dir: exactly one wins, the other is rejected.
    race_dir = tmp_path / "race-diff"
    race_dir.mkdir()

    def _attempt(model: str) -> tuple[str, str]:
        try:
            eval_run._verify_or_lock_run_dir(
                race_dir,
                {"config": {"model": model}},
                {},
                set(),
                has_pending_jobs=True,
            )
            (race_dir / f"{model}__H.json").write_text(json.dumps({"model": model}), encoding="utf-8")
            return ("ok", model)
        except SystemExit:
            return ("rejected", model)

    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(_attempt, ["A", "B"]))
    assert sorted(status for status, _ in outcomes) == ["ok", "rejected"]
    winner = next(model for status, model in outcomes if status == "ok")
    assert sorted(p.name for p in race_dir.glob("*__H.json")) == [f"{winner}__H.json"]

    # Same identity racing concurrently on the same run dir: both are allowed.
    same_dir = tmp_path / "race-same"
    same_dir.mkdir()

    def _attempt_same(slot: str) -> str:
        eval_run._verify_or_lock_run_dir(
            same_dir,
            {"config": {"model": "SAME"}},
            {},
            set(),
            has_pending_jobs=True,
        )
        (same_dir / f"{slot}__H.json").write_text(json.dumps({"model": "SAME"}), encoding="utf-8")
        return slot

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(_attempt_same, ["one", "two"])) == ["one", "two"]


def test_legacy_dir_requires_per_slot_provenance_for_every_result(tmp_path: Path) -> None:
    source = tmp_path / "same.wav"
    source.write_bytes(b"same audio bytes")
    fresh_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    before = {str(source): fresh_sha}
    fp = eval_run._fingerprint_digest(before)
    identity = {
        "fingerprint_sha256": fp,
        "split": "holdout",
        "config": {
            "preset": None,
            "endpoint": None,
            "model": "B",
            "thinking": None,
            "api_key_env": None,
            "sidecar": None,
            "cache": False,
        },
    }
    legacy_dir = tmp_path / "legacy-orphan"
    legacy_dir.mkdir()
    (legacy_dir / "integrity-0.json").write_text(
        json.dumps({"fingerprint_sha256": fp, "changed": []}), encoding="utf-8"
    )
    (legacy_dir / "known__H.log.json").write_text(
        json.dumps(
            {
                "case": "known",
                "condition": "H",
                "argv": ["ask", str(source), "q", "--model", "B"],
                "exit": 0,
            }
        ),
        encoding="utf-8",
    )
    (legacy_dir / "known__H.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "inputs": [{"path": str(source), "sha256": fresh_sha}],
                "producer": {"model": "B"},
            }
        ),
        encoding="utf-8",
    )
    (legacy_dir / "orphan__H.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "inputs": [{"path": str(source), "sha256": fresh_sha}],
                "producer": None,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="orphan__H\\.json lacks per-slot provenance log"):
        eval_run._verify_or_lock_run_dir(
            legacy_dir, identity, before, {"known", "orphan", "pending"}, has_pending_jobs=True
        )
    assert not (legacy_dir / "run-identity.json").exists()


def test_run_quarantines_mutated_outputs_preserves_history_and_completes_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake, audio_path, manifest = _setup_run_sandbox(tmp_path, monkeypatch)
    orig_bytes = audio_path.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    mutate_flag = tmp_path / "mutate-once.flag"
    mutate_flag.write_text("1", encoding="utf-8")

    mutating_py = tmp_path / "mutating-cli.py"
    mutating_py.write_text(
        "import hashlib, json, sys\n"
        "from pathlib import Path\n"
        "import numpy as np, soundfile as sf\n"
        "argv = sys.argv\n"
        "if '--version' in argv:\n"
        "    print('agent-listening 2.2.0')\n"
        "    raise SystemExit(0)\n"
        "audio = Path(argv[2])\n"
        "out = Path(argv[argv.index('--out') + 1])\n"
        f"flag = Path({str(mutate_flag)!r})\n"
        "if out.stem.startswith('trial-two') and flag.exists():\n"
        "    flag.unlink()\n"
        "    sf.write(audio, np.full(1600, 0.3, dtype=np.float32), 16000)\n"
        "sha = hashlib.sha256(audio.read_bytes()).hexdigest()\n"
        "out.write_text(json.dumps({\n"
        "    'status': 'complete',\n"
        "    'inputs': [{'path': str(audio), 'sha256': sha, 'format': {'duration_s': 0.1}}],\n"
        "}))\n",
        encoding="utf-8",
    )
    mutating_cli = tmp_path / "mutating-cli"
    mutating_cli.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(mutating_py))} "$@"\n',
        encoding="utf-8",
    )
    mutating_cli.chmod(0o755)

    base = ["eval/run.py", "--cli", str(mutating_cli), "--split", "holdout", "--run", "atomic-quarantine"]
    # Step 1: trial-one completes cleanly and publishes atomically.
    monkeypatch.setattr(sys, "argv", [*base, "--match", "trial-one"])
    eval_run.main()
    run_dir = tmp_path / "runs" / "atomic-quarantine"
    one_bytes_initial = (run_dir / "trial-one__H.json").read_bytes()

    # Step 2: trial-two mutates stimulus audio during execution -> quarantined, trial-one preserved!
    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(SystemExit, match="ORIGINAL OR CASE FILES CHANGED"):
        eval_run.main()
    assert (run_dir / "trial-one__H.json").read_bytes() == one_bytes_initial
    assert not (run_dir / "trial-two__H.json").exists()
    quarantined = list((run_dir / "quarantine").rglob("trial-two__H.json"))
    assert len(quarantined) == 1

    # Step 3: restore stimulus audio and resume -> trial-one untouched, trial-two completes with valid sha!
    audio_path.write_bytes(orig_bytes)
    monkeypatch.setattr(sys, "argv", base)
    eval_run.main()
    assert (run_dir / "trial-one__H.json").read_bytes() == one_bytes_initial
    two_doc = json.loads((run_dir / "trial-two__H.json").read_text(encoding="utf-8"))
    assert two_doc["inputs"][0]["sha256"] == orig_sha
    assert next(iter(manifest.values()))["sha256"] == orig_sha


@pytest.mark.parametrize("gap", ["missing-cb-claim", "unchecked-cb-claim", "unmeasured-null"])
def test_one_unmeasured_slot_blocks_score_and_pareto(tmp_path: Path, monkeypatch, capsys, gap: str) -> None:
    cases = _mini_cases()
    folder = tmp_path / "runs" / "single-gap"
    folder.mkdir(parents=True)
    for case in cases:
        for condition in case["conditions"]:
            _write_passing_slot(folder, case, condition)
    filename = "null-1__H.json" if gap == "unmeasured-null" else "change-1__CB.json"
    path = folder / filename
    doc = json.loads(path.read_text())
    if gap == "unmeasured-null":
        doc["measurements"] = []
    elif gap == "missing-cb-claim":
        doc["claims"] = []
    else:
        doc["claims"][0]["checks"][0]["result"] = "n/a"
    path.write_text(json.dumps(doc))

    monkeypatch.setattr(eval_score, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(pareto, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(eval_score.corpus, "cases", lambda: cases)
    monkeypatch.setattr(sys, "argv", ["score.py", "--run", folder.name, "--split", "holdout", "--no-write"])
    eval_score.main()
    summary = json.loads(capsys.readouterr().out)
    assert not summary["criteria_summary"]["publishable"]
    assert not pareto._extract_run_row("fixture", folder.name, "holdout", cases)["complete"]


def test_score_flags_unchecked_cb_unmeasured_null_partial_and_malformed_json_without_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = _mini_cases()
    run_dir = tmp_path / "runs" / "edge-cases"
    run_dir.mkdir(parents=True)
    for case in cases:
        for cond in case["conditions"]:
            _write_passing_slot(run_dir, case, cond)

    monkeypatch.setattr(eval_score, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(eval_score.corpus, "cases", lambda: cases)

    # 1. Strip order-consistency checks from planned CB slots -> incomplete, never all-green.
    for cid in ("change-1", "change-2"):
        p = run_dir / f"{cid}__CB.json"
        ev = json.loads(p.read_text(encoding="utf-8"))
        for cl in ev["claims"]:
            cl["checks"] = []
        p.write_text(json.dumps(ev), encoding="utf-8")

    monkeypatch.setattr(
        sys, "argv", ["eval/score.py", "--run", "edge-cases", "--split", "holdout", "--no-write"]
    )
    out_cb = tmp_path / "cb-out"
    monkeypatch.setattr(
        sys, "argv", ["eval/score.py", "--run", "edge-cases", "--split", "holdout", "--out-dir", str(out_cb)]
    )
    eval_score.main()
    s_cb = json.loads((out_cb / "summary-holdout.json").read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in s_cb["criteria"]}
    assert by_id["counterbalance-order-consistency"]["verdict"] == "incomplete"
    assert by_id["counterbalance-order-consistency"]["checks_complete"] is False
    assert s_cb["criteria_summary"]["publishable"] is False
    assert s_cb["criteria_summary"]["status"] == "incomplete"
    assert s_cb["criteria_summary"]["not_measured"] == 3  # revision.* still genuinely not-applicable

    # 2. Replace null slots with empty unmeasured partials -> unmeasured_partial & incomplete.
    for cond in ("H", "MC"):
        (run_dir / f"null-1__{cond}.json").write_text(
            json.dumps(
                _make_evidence(
                    task="compare",
                    status="partial",
                    answer=None,
                    claims=[],
                    measurements=[],
                    producer=None,
                )
            ),
            encoding="utf-8",
        )
    out_null = tmp_path / "null-out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval/score.py", "--run", "edge-cases", "--split", "holdout", "--out-dir", str(out_null)],
    )
    eval_score.main()
    s_null = json.loads((out_null / "summary-holdout.json").read_text(encoding="utf-8"))
    assert s_null["coverage"]["unmeasured_partial"] == 2
    assert s_null["coverage"]["complete"] is False
    by_id_null = {c["id"]: c for c in s_null["criteria"]}
    assert by_id_null["nearnull-no-surviving-difference"]["verdict"] == "incomplete"
    assert by_id_null["misleading-context-no-surviving-claim"]["verdict"] == "incomplete"
    assert s_null["criteria_summary"]["publishable"] is False
    assert s_null["criteria_summary"]["status"] == "incomplete"

    # 3. Structurally malformed JSON (valid JSON, missing inputs/claims) -> failed, never crashes.
    (run_dir / "muse-1__H.json").write_text('{"status":"complete"}', encoding="utf-8")
    out_bad = tmp_path / "bad-out"
    monkeypatch.setattr(
        sys, "argv", ["eval/score.py", "--run", "edge-cases", "--split", "holdout", "--out-dir", str(out_bad)]
    )
    eval_score.main()
    s_bad = json.loads((out_bad / "summary-holdout.json").read_text(encoding="utf-8"))
    assert s_bad["coverage"]["failed"] == 1
    assert any(f["case"] == "muse-1__H.json" for f in s_bad["failed"])
    assert s_bad["criteria_summary"]["publishable"] is False

    # 4. Positive/negative revision control: passing revision clears not_measured; failing revision fails.
    full_dir = tmp_path / "runs" / "full-with-rev"
    full_dir.mkdir(parents=True)
    for case in cases:
        for cond in case["conditions"]:
            _write_passing_slot(full_dir, case, cond)
    rev_dir = tmp_path / "runs" / "rev-pass"
    rev_dir.mkdir(parents=True)
    (rev_dir / "summary.json").write_text(
        json.dumps(
            {
                "review_control_false_alarm": {"rate": 0.0},
                "review_defect_flagged": {"rate": 1.0},
                "difference_listening_minus_code": {"ci95": [0.1, 0.4]},
            }
        ),
        encoding="utf-8",
    )
    out_rev = tmp_path / "rev-out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval/score.py",
            "--run",
            "full-with-rev",
            "--split",
            "holdout",
            "--revision",
            "rev-pass",
            "--out-dir",
            str(out_rev),
        ],
    )
    eval_score.main()
    s_rev = json.loads((out_rev / "summary-holdout.json").read_text(encoding="utf-8"))
    assert s_rev["criteria_summary"]["not_measured"] == 0
    assert s_rev["criteria_summary"]["publishable"] is True
    assert s_rev["criteria_summary"]["status"] == "pass"


def test_pareto_and_report_prevent_cross_split_ledger_misattribution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_cases = [
        {
            "id": "pilot-slot",
            "split": "pilot",
            "conditions": ["H"],
            "truth": {"kind": "choice", "answer": "A"},
        },
        {
            "id": "holdout-slot",
            "split": "holdout",
            "conditions": ["H"],
            "truth": {"kind": "choice", "answer": "A"},
        },
    ]

    # 1. Historical unattributed multi-split ledger: must NOT assign whole-run $0.165 to holdout!
    both_dir = tmp_path / "runs" / "both-legacy"
    both_dir.mkdir(parents=True)
    ledgers = []
    for cid, _split_name, size in [("pilot-slot", "pilot", 100_000), ("holdout-slot", "holdout", 10_000)]:
        usage = {"input_tokens": size}
        doc = {"answer": "A. yes", "status": "complete", "producer": {"provider": "gemini", "usage": usage}}
        (both_dir / f"{cid}__H.json").write_text(json.dumps(doc), encoding="utf-8")
        ledgers.append(json.dumps({"transport": "gemini-cli", "hit": False, "usage": usage}))
    (both_dir / "cache-ledger.jsonl").write_text("\n".join(ledgers) + "\n", encoding="utf-8")

    monkeypatch.setattr(pareto, "EVAL_DIR", tmp_path)
    ho = pareto._extract_run_row("ho", "both-legacy", "holdout", sample_cases)
    pi = pareto._extract_run_row("pi", "both-legacy", "pilot", sample_cases)
    al = pareto._extract_run_row("al", "both-legacy", "all", sample_cases)

    assert ho["ledger_attributable"] is False
    assert ho["ledger_scope"] == "whole_run_unattributed"
    assert ho["cloud_live_calls"] is None and ho["cloud_live_usd"] is None
    assert ho["cloud_input_tokens"] == 10_000 and ho["cloud_usd"] == pytest.approx(0.015, abs=1e-4)
    assert ho["whole_run_ledger"]["cloud_live_usd"] == pytest.approx(0.165, abs=1e-4)

    assert pi["ledger_attributable"] is False
    assert pi["cloud_input_tokens"] == 100_000 and pi["cloud_usd"] == pytest.approx(0.15, abs=1e-4)

    assert al["ledger_attributable"] is True
    assert al["cloud_live_calls"] == 2
    assert al["cloud_live_usd"] == pytest.approx(0.165, abs=1e-4)
    assert al["cloud_usd"] == pytest.approx(0.165, abs=1e-4)

    md = pareto.render_markdown([ho, al])
    assert "unknown (whole-run $0.1650)" in md
    assert "$0.0150 (split docs; whole-run $0.1650)" in md
    assert "whole-run: 2 live / 0 hit" in md

    # 2. Row-attributed multi-split ledger: attributes exact split live/hit spend cleanly.
    tagged_dir = tmp_path / "runs" / "both-tagged"
    tagged_dir.mkdir(parents=True)
    tagged_ledgers = []
    for cid, split_name, size, hit in [
        ("pilot-slot", "pilot", 100_000, False),
        ("holdout-slot", "holdout", 10_000, True),
    ]:
        usage = {"input_tokens": size}
        doc = {"answer": "A. yes", "status": "complete", "producer": {"provider": "gemini", "usage": usage}}
        (tagged_dir / f"{cid}__H.json").write_text(json.dumps(doc), encoding="utf-8")
        tagged_ledgers.append(
            json.dumps(
                {
                    "transport": "gemini-cli",
                    "hit": hit,
                    "usage": usage,
                    "split": split_name,
                    "case": cid,
                    "condition": "H",
                }
            )
        )
    (tagged_dir / "cache-ledger.jsonl").write_text("\n".join(tagged_ledgers) + "\n", encoding="utf-8")
    ho_t = pareto._extract_run_row("ho-t", "both-tagged", "holdout", sample_cases)
    assert ho_t["ledger_attributable"] is True
    assert ho_t["ledger_scope"] == "split_rows"
    assert ho_t["cloud_live_calls"] == 0 and ho_t["cloud_cache_hit_calls"] == 1
    assert ho_t["cloud_live_usd"] == pytest.approx(0.0, abs=1e-4)
    assert ho_t["cloud_cold_equiv_usd"] == pytest.approx(0.015, abs=1e-4)

    # 3. compile_final_report cost/coverage helpers respect unattributed whole-run ledgers.
    monkeypatch.setitem(sys.modules, "scorer", types.ModuleType("scorer"))
    import compile_final_report as cfr

    monkeypatch.setattr(cfr, "RUNS_DIR", tmp_path / "runs")
    led = cfr._transport_ledger("both-legacy", split="holdout", planned_slots={("holdout-slot", "H")})
    assert led["present"] is True and led["attributable"] is False
    assert led["cloud_live_usd"] is None
    assert led["whole_run"]["cloud_live_usd"] == pytest.approx(0.165, abs=1e-4)
    live_txt, cold_txt, hits_txt = cfr._format_report_cost_cells(ho)
    assert live_txt == "unknown (whole-run \\$0.1650)"
    assert "split docs; whole-run \\$0.1650" in cold_txt
    assert hits_txt == "whole-run: 2 / 0"
