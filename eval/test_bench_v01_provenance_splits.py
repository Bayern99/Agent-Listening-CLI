"""Regression tests for Benchmark v0.1 four-axis splits, cache provenance, and report binding."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

EVAL_ROOT = Path(__file__).resolve().parent
BENCH_ROOT = EVAL_ROOT / "bench_v01"
sys.path.insert(0, str(EVAL_ROOT))
sys.path.insert(0, str(BENCH_ROOT))

import cache_provenance  # noqa: E402
import cv_splits  # noqa: E402
import report_provenance  # noqa: E402


def _write_mlb_wav(path: Path, seg_a: np.ndarray, seg_b: np.ndarray, sr: int = 24000) -> None:
    silence = np.zeros(int(1.0 * sr), dtype=np.float32)
    wav = np.concatenate([seg_a.astype(np.float32), silence, seg_b.astype(np.float32)])
    sf.write(str(path), wav, sr, subtype="FLOAT")


def _tone(freq_hz: float, dur_s: float = 1.5, sr: int = 24000, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(dur_s * sr), dtype=np.float64) / sr
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_constituent_segment_connected_components_link_a_to_b_and_cross_task(tmp_path: Path) -> None:
    sr = 24000
    shared = _tone(440.0, 1.5, sr)
    other_1 = _tone(554.37, 1.5, sr)
    other_2 = _tone(659.25, 1.5, sr)
    other_3 = _tone(783.99, 1.5, sr)

    # Clip 0 (Q1, A=shared) shares segment with Clip 1 (Q3, B=shared: A-matches-B & cross-task!).
    specs = [
        ("mlb-q1-0-flip", "Q1_melody", "item0", "flip", shared, other_1),
        ("mlb-q1-0-stay", "Q1_melody", "item0", "stay", other_2, other_3),
        ("mlb-q3-1-flip", "Q3_timbre", "item1", "flip", _tone(330.0, 1.5, sr), shared),
        ("mlb-q3-1-stay", "Q3_timbre", "item1", "stay", _tone(293.66, 1.5, sr), _tone(349.23, 1.5, sr)),
    ]
    for i in range(2, 10):
        specs.append(
            (
                f"mlb-q1-{i}-flip",
                "Q1_melody",
                f"item{i}",
                "flip",
                _tone(200.0 + 30 * i, 1.5, sr),
                _tone(215.0 + 30 * i, 1.5, sr),
            )
        )
        specs.append(
            (
                f"mlb-q1-{i}-stay",
                "Q1_melody",
                f"item{i}",
                "stay",
                _tone(200.0 + 30 * i, 1.5, sr),
                _tone(220.0 + 30 * i, 1.5, sr),
            )
        )

    samples: list[dict[str, Any]] = []
    for sid, task, item_id, kind, seg_a, seg_b in specs:
        p = tmp_path / f"{sid}.wav"
        _write_mlb_wav(p, seg_a, seg_b, sr=sr)
        ident = cache_provenance.compute_audio_identity(p, is_mlb=True, include_24k=True)
        samples.append(
            {
                "sample_id": sid,
                "dataset": "MusicListenBench",
                "subset": "rendered_flip_stay",
                "task": task,
                "item_id": item_id,
                "kind": kind,
                "gold": "A" if kind == "stay" else "B",
                "recording_group_id": f"mlb:rendered:item:{task}:{item_id}",
                "split_policy": "cv",
                "audio_relpath": p.name,
                **ident,
            }
        )

    audit = cv_splits.assign_connected_component_folds(samples, n_splits=5)
    mlb_audit = audit["MusicListenBench"]
    assert mlb_audit["zero_leakage"] is True
    assert mlb_audit["zero_full_audio_leakage"] is True
    assert mlb_audit["zero_segment_leakage"] is True
    assert mlb_audit["zero_pair_leakage"] is True
    assert mlb_audit["zero_recording_leakage"] is True

    # item0 (Q1) and item1 (Q3) share `shared` (as A in item0-flip and B in item1-flip),
    # so all 4 samples across item0 & item1 must land in ONE connected component and ONE fold.
    linked = [s for s in samples if s["item_id"] in {"item0", "item1"}]
    assert len({s["cv_group_id"] for s in linked}) == 1
    assert len({s["cv_fold"] for s in linked}) == 1

    # Splitting one linked member into another fold must trip segment leakage immediately.
    linked[2]["cv_fold"] = (int(linked[2]["cv_fold"]) + 1) % 5
    broken = cv_splits.verify_zero_cross_fold_leakage(samples)
    assert broken["zero_leakage"] is False
    assert broken["zero_segment_leakage"] is False
    assert broken["leaks"]["segment"] >= 1


def test_silence_guard_prevents_merging_unrelated_recordings(tmp_path: Path) -> None:
    sr = 24000
    silent = np.zeros(int(1.5 * sr), dtype=np.float32)
    p1 = tmp_path / "clip1.wav"
    p2 = tmp_path / "clip2.wav"
    _write_mlb_wav(p1, _tone(440.0, 1.5, sr), silent, sr=sr)
    _write_mlb_wav(p2, _tone(660.0, 1.5, sr), silent, sr=sr)

    id1 = cache_provenance.compute_audio_identity(p1, is_mlb=True, include_24k=True)
    id2 = cache_provenance.compute_audio_identity(p2, is_mlb=True, include_24k=True)
    assert "native_B" in id1["silent_segments_excluded"]
    assert "native_B" in id2["silent_segments_excluded"]

    samples = [
        {
            "sample_id": "s1",
            "dataset": "MusicListenBench",
            "subset": "rendered",
            "task": "Q1_melody",
            "item_id": "item1",
            "recording_group_id": "rec1",
            "split_policy": "cv",
            "gold": "A",
            **id1,
        },
        {
            "sample_id": "s2",
            "dataset": "MusicListenBench",
            "subset": "rendered",
            "task": "Q1_melody",
            "item_id": "item2",
            "recording_group_id": "rec2",
            "split_policy": "cv",
            "gold": "B",
            **id2,
        },
    ]
    comps = cv_splits.build_connected_components(samples)
    assert comps[0] != comps[1]


def test_cv_sufficiency_explicitly_flags_insufficient_components_and_unseen_classes() -> None:
    samples = [
        {
            "sample_id": f"pb-{i}",
            "dataset": "PitchBench",
            "subset": "a1_single_pitch",
            "task": "a1_single_pitch",
            "gold": str(60 + i),
            "recording_group_id": f"rec-{i}",
            "split_policy": "cv",
            "sha256": f"sha-{i}",
        }
        for i in range(4)
    ]
    audit = cv_splits.assign_connected_component_folds(samples, n_splits=5)
    suff = audit["PitchBench"]["sufficiency"]
    assert any("insufficient_components:4<5" in w for w in suff["warnings"])
    assert any("unseen_val_classes:4" in w for w in suff["warnings"])


def test_track_a_cache_validation_rejects_legacy_stale_duplicate_missing_order_and_audio_swap(
    tmp_path: Path,
) -> None:
    sr = 24000
    samples: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    for idx in range(2):
        wav = tmp_path / f"sample_{idx}.wav"
        _write_mlb_wav(wav, _tone(300.0 + idx * 50, 1.5, sr), _tone(400.0 + idx * 50, 1.5, sr), sr=sr)
        ident = cache_provenance.compute_audio_identity(wav, is_mlb=True, include_24k=True)
        s = {
            "sample_id": f"mlb-item-{idx}",
            "dataset": "MusicListenBench",
            "subset": "rendered_flip_stay",
            "task": "Q1_melody",
            "item_id": f"item-{idx}",
            "kind": "flip" if idx == 0 else "stay",
            "factor": "pitch",
            "prompt": "Same melody?",
            "gold": "B" if idx == 0 else "A",
            "cv_fold": idx,
            "cv_group_id": f"cc-{idx}",
            "recording_group_id": f"rec-{idx}",
            "audio_relpath": wav.name,
            **ident,
        }
        samples.append(s)
        valid_rows.append(
            {
                "provenance_schema": cache_provenance.TRACK_A_PROVENANCE_SCHEMA,
                "extractor": {
                    "engine_version": "tier05-v2.0",
                    "device": "cpu",
                    "split_method": cache_provenance.MLB_SPLITTER_VERSION,
                    "enhanced_dsp": True,
                    "enhanced_dsp_version": "v1",
                },
                **s,
                "split": "rendered",
                "features": {"max_shift_resid_st": 0.1, "dtw_interval": 0.2},
            }
        )

    # Positive control: exact match passes.
    ok = cache_provenance.validate_track_a_feature_rows(valid_rows, samples, audio_root=tmp_path)
    assert ok["certified_recomputed"] is True
    assert ok["audio_hash_verified"] is True

    # Negative 1: legacy row without provenance_schema must be rejected (no retroactive stamping).
    legacy = [dict(r) for r in valid_rows]
    legacy[0].pop("provenance_schema")
    with pytest.raises(ValueError, match="provenance_schema"):
        cache_provenance.validate_track_a_feature_rows(legacy, samples, audio_root=tmp_path)

    # Negative 2: duplicate sample_id rejected.
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        cache_provenance.validate_track_a_feature_rows(
            [valid_rows[0], valid_rows[0]], samples, audio_root=tmp_path
        )

    # Negative 3: missing sample_id rejected.
    with pytest.raises(ValueError, match="set mismatch"):
        cache_provenance.validate_track_a_feature_rows([valid_rows[0]], samples, audio_root=tmp_path)

    # Negative 4: reversed order rejected.
    with pytest.raises(ValueError, match="order mismatch"):
        cache_provenance.validate_track_a_feature_rows(
            [valid_rows[1], valid_rows[0]], samples, audio_root=tmp_path
        )

    # Negative 5: replacing on-disk audio bytes (and updating manifest sha256) rejects stale features.
    swapped_wav = tmp_path / "sample_0.wav"
    _write_mlb_wav(swapped_wav, _tone(880.0, 1.5, sr), _tone(990.0, 1.5, sr), sr=sr)
    samples_updated = [dict(s) for s in samples]
    samples_updated[0].update(
        cache_provenance.compute_audio_identity(swapped_wav, is_mlb=True, include_24k=True)
    )
    with pytest.raises(ValueError, match="Audio sha256 mismatch"):
        cache_provenance.validate_track_a_feature_rows(valid_rows, samples_updated, audio_root=tmp_path)


def test_track_b_npz_validation_strict_and_legacy_structural_modes(tmp_path: Path) -> None:
    sr = 24000
    t1, t2, t3 = _tone(440.0, 1.5, sr), _tone(550.0, 1.5, sr), _tone(660.0, 1.5, sr)
    mlb_specs = [("mlb-0", t1, t2), ("mlb-1", t1, t3)]
    mlb_samples: list[dict[str, Any]] = []
    for sid, sa, sb in mlb_specs:
        wav = tmp_path / f"{sid}.wav"
        _write_mlb_wav(wav, sa, sb, sr=sr)
        ident = cache_provenance.compute_audio_identity(wav, is_mlb=True, include_24k=True)
        mlb_samples.append({"sample_id": sid, "audio_relpath": wav.name, **ident})

    muse_wav = tmp_path / "muse-0.wav"
    sf.write(str(muse_wav), t1, sr, subtype="FLOAT")
    muse_samples = [
        {
            "sample_id": "muse-0",
            "audio_relpath": muse_wav.name,
            **cache_provenance.compute_audio_identity(muse_wav),
        }
    ]
    pb_wav = tmp_path / "pb-0.wav"
    sf.write(str(pb_wav), t2, sr, subtype="FLOAT")
    pb_samples = [
        {"sample_id": "pb-0", "audio_relpath": pb_wav.name, **cache_provenance.compute_audio_identity(pb_wav)}
    ]

    # Embeddings matching t1 == t1 (same A for mlb-0 and mlb-1), distinct B vectors.
    e1 = np.ones((2, 4), dtype=np.float16) * 0.5
    e2 = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float16)
    e3 = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float16)
    mlb_a = np.stack([e1, e1], axis=0)
    mlb_b = np.stack([e2, e3], axis=0)
    a32, b32 = mlb_a.astype(np.float32), mlb_b.astype(np.float32)
    mlb_cos = (
        np.sum(a32 * b32, axis=-1) / (np.linalg.norm(a32, axis=-1) * np.linalg.norm(b32, axis=-1) + 1e-12)
    ).astype(np.float32)
    mlb_l2 = np.linalg.norm(a32 - b32, axis=-1).astype(np.float32)

    legacy_npz = tmp_path / "legacy.npz"
    np.savez_compressed(
        legacy_npz,
        model_tag=np.array("mert-v2-30s"),
        mlb_ids=np.array(["mlb-0", "mlb-1"]),
        mlb_a=mlb_a,
        mlb_b=mlb_b,
        mlb_cos=mlb_cos,
        mlb_l2=mlb_l2,
        muse_ids=np.array(["muse-0"]),
        muse_segs=np.ones((1, 2, 3, 4), dtype=np.float16),
        pb_ids=np.array(["pb-0"]),
        pb_vecs=np.ones((1, 2, 4), dtype=np.float16),
    )

    # Strict mode rejects legacy unhashed NPZ.
    with pytest.raises(ValueError, match=r"lacks v0\.2 audio/segment provenance"):
        cache_provenance.validate_track_b_npz(
            legacy_npz,
            expected_model_tag="mert-v2-30s",
            mlb_samples=mlb_samples,
            muse_samples=muse_samples,
            pb_samples=pb_samples,
            audio_root=tmp_path,
            allow_legacy_structural=False,
        )

    # Explicit legacy structural audit passes with certified_recomputed=False when bijection matches.
    leg_ok = cache_provenance.validate_track_b_npz(
        legacy_npz,
        expected_model_tag="mert-v2-30s",
        mlb_samples=mlb_samples,
        muse_samples=muse_samples,
        pb_samples=pb_samples,
        audio_root=tmp_path,
        allow_legacy_structural=True,
    )
    assert leg_ok["certified_recomputed"] is False
    assert leg_ok["audio_hash_verified"] is False
    assert leg_ok["structural_audit"]["mlb_equivalence_bijection_exact"] is True

    # Legacy structural audit MUST fail if embeddings are swapped/corrupted (bijection broken).
    broken_legacy_npz = tmp_path / "broken_legacy.npz"
    np.savez_compressed(
        broken_legacy_npz,
        model_tag=np.array("mert-v2-30s"),
        mlb_ids=np.array(["mlb-0", "mlb-1"]),
        mlb_a=np.stack([e1, e2], axis=0),  # Breaks t1 == t1 equivalence class!
        mlb_b=mlb_b,
        mlb_cos=np.zeros_like(mlb_cos),
        mlb_l2=np.zeros_like(mlb_l2),
        muse_ids=np.array(["muse-0"]),
        muse_segs=np.ones((1, 2, 3, 4), dtype=np.float16),
        pb_ids=np.array(["pb-0"]),
        pb_vecs=np.ones((1, 2, 4), dtype=np.float16),
    )
    with pytest.raises(ValueError, match=r"Internal cos/L2 mismatch|structural equivalence audit FAILED"):
        cache_provenance.validate_track_b_npz(
            broken_legacy_npz,
            expected_model_tag="mert-v2-30s",
            mlb_samples=mlb_samples,
            muse_samples=muse_samples,
            pb_samples=pb_samples,
            audio_root=tmp_path,
            allow_legacy_structural=True,
        )

    # v0.2 audio-hash-bound NPZ passes strict mode with certified_recomputed=True.
    v02_npz = tmp_path / "v02.npz"
    np.savez_compressed(
        v02_npz,
        schema=np.array(cache_provenance.TRACK_B_PROVENANCE_SCHEMA),
        extractor_version=np.array("colab_extract_embeddings/v0.2"),
        model_tag=np.array("mert-v2-30s"),
        model_repo=np.array("m-a-p/MERT-v2-30s"),
        model_revision=np.array("a" * 40),
        preprocess_config=np.array(
            json.dumps(
                {"sample_rate": 24000, "max_s": 30.0, "mlb_splitter": cache_provenance.MLB_SPLITTER_VERSION}
            )
        ),
        mlb_ids=np.array(["mlb-0", "mlb-1"]),
        mlb_audio_sha256=np.array([s["sha256"] for s in mlb_samples]),
        mlb_seg_a_pcm_sha256=np.array([s["segment_24k_a_pcm_sha256"] for s in mlb_samples]),
        mlb_seg_b_pcm_sha256=np.array([s["segment_24k_b_pcm_sha256"] for s in mlb_samples]),
        mlb_a=mlb_a,
        mlb_b=mlb_b,
        mlb_cos=mlb_cos,
        mlb_l2=mlb_l2,
        muse_ids=np.array(["muse-0"]),
        muse_audio_sha256=np.array([muse_samples[0]["sha256"]]),
        muse_segs=np.ones((1, 2, 3, 4), dtype=np.float16),
        pb_ids=np.array(["pb-0"]),
        pb_audio_sha256=np.array([pb_samples[0]["sha256"]]),
        pb_vecs=np.ones((1, 2, 4), dtype=np.float16),
    )
    v02_ok = cache_provenance.validate_track_b_npz(
        v02_npz,
        expected_model_tag="mert-v2-30s",
        mlb_samples=mlb_samples,
        muse_samples=muse_samples,
        pb_samples=pb_samples,
        audio_root=tmp_path,
        allow_legacy_structural=False,
    )
    assert v02_ok["certified_recomputed"] is True
    assert v02_ok["audio_hash_verified"] is True

    # Keep both manifests intact while replacing the on-disk audio.
    sf.write(tmp_path / mlb_samples[0]["audio_relpath"], np.zeros(sr), sr, subtype="FLOAT")
    with pytest.raises(ValueError, match="Audio sha256 mismatch"):
        cache_provenance.validate_track_b_npz(
            v02_npz,
            expected_model_tag="mert-v2-30s",
            mlb_samples=mlb_samples,
            muse_samples=muse_samples,
            pb_samples=pb_samples,
            audio_root=tmp_path,
        )
    with np.load(v02_npz, allow_pickle=False) as z:
        metadata = dict(z)
    metadata["model_revision"] = np.array("")
    np.savez_compressed(v02_npz, **metadata)
    with pytest.raises(ValueError, match="model revision"):
        cache_provenance.validate_track_b_npz(
            v02_npz,
            expected_model_tag="mert-v2-30s",
            mlb_samples=mlb_samples,
            muse_samples=muse_samples,
            pb_samples=pb_samples,
            audio_root=tmp_path,
        )


def test_compile_final_report_rejects_mixed_manifest_and_supports_explicit_historical_mode(
    tmp_path: Path,
) -> None:
    samples = [{"sample_id": "example", "dataset": "MusicListenBench", "cv_fold": 0, "cv_group_id": "g"}]
    man_sha = cv_splits.manifest_digest(samples)
    manifest = {
        "samples": samples,
        "manifest_sha256": man_sha,
        "total_samples": 839,
        "unique_audio_files": 784,
        "group_kfold_verified": True,
        "by_dataset": {
            "MusicListenBench": {
                "n_samples": 640,
                "n_recording_groups": 306,
                "n_groups": 251,
                "cv_audit": {"zero_segment_leakage": True, "zero_full_audio_leakage": True},
            }
        },
    }
    contam = {"datasets": {}, "matrix": {"dettato-v2.0.1": {}}}
    track_a = {
        "muse": {
            "all_24": {"accuracy": {"k": 23, "n": 24, "rate": 23 / 24}},
            "holdout_locked_18": {"accuracy": {"k": 17, "n": 18, "rate": 17 / 18}},
        },
        "pitchbench": {"overall": {"k": 111, "n": 120, "rate": 111 / 120}},
        "musicnet_clean_amt": {
            "mean_onset_f1": 0.71,
            "mean_onset_offset_f1": 0.44,
            "mean_overlap_ratio": 0.75,
        },
        "urmp_contaminated_amt": {
            "mean_onset_f1": 0.87,
            "mean_onset_offset_f1": 0.78,
            "mean_overlap_ratio": 0.89,
        },
    }
    mlb_blk = {
        "overall": {
            "overall": {"k": 590, "n": 640, "rate": 590 / 640},
            "joint_consistency": {"k": 275, "n": 320, "rate": 275 / 320},
            "calibration": {"ece_uniform": 0.03, "brier": 0.12},
        }
    }
    crc_cal = {
        "manifest_sha256": man_sha,
        "provenance": {"certified_recomputed": True, "audio_hash_verified": True},
        "cv_leakage_audit": {"zero_leakage": True, "zero_segment_leakage": True},
        "mlb_enhanced_track_a": {"zero_shot_physics": mlb_blk, "groupkfold_calibrated": mlb_blk},
        "mlb_risk_coverage": {"aurc": 0.031},
    }
    oracle = {
        "manifest_sha256": man_sha,
        "edit_identities": [{"layers_verified_same_edit": True}],
        "levels": {
            "L0_raw_mix_dsp": {
                "amt_onset_f1": 0.269,
                "amt_onset_offset_f1": 0.134,
                "qa_accuracy": {"k": 8, "n": 16, "rate": 0.5},
                "articulation_id": {"k": 0, "n": 4, "rate": 0.0},
                "calibration": {"ece_uniform": 0.739, "brier": 1.114},
            }
        },
        "error_attribution": {"brier_reduction_l1_to_l2": 0.286, "polyphonic_crosstalk_gap_qa": 0.25},
    }
    track_b_valid = {
        "manifest_sha256": man_sha,
        "certified_recomputed": False,
        "provenance_status": "legacy_npz_unverified_audio_hash_structural_audit_only",
        "cv_leakage_audit": {"MusicListenBench": {"zero_leakage": True, "zero_segment_leakage": True}},
        "models": {
            "mert-v2-30s": {
                "musiclistenbench": {"weighted_probe_calibrated": mlb_blk},
                "muse_pilot6_to_holdout18": {"holdout_18_accuracy": {"k": 13, "n": 18, "rate": 13 / 18}},
                "pitchbench": {"overall": {"k": 21, "n": 120, "rate": 21 / 120}},
            },
            "muq-large-msd-iter": {
                "musiclistenbench": {"weighted_probe_calibrated": mlb_blk},
                "muse_pilot6_to_holdout18": {"holdout_18_accuracy": {"k": 8, "n": 18, "rate": 8 / 18}},
                "pitchbench": {"overall": {"k": 19, "n": 120, "rate": 19 / 120}},
            },
        },
        "fusions_nc": {"track_a_plus_mert-v2-30s": mlb_blk},
    }

    for fname, obj in (
        ("manifest.json", manifest),
        ("contamination_matrix.json", contam),
        ("results_track_a.json", track_a),
        ("crc_calibration_report.json", crc_cal),
        ("oracle_ladder_results.json", oracle),
        ("results_track_b.json", track_b_valid),
    ):
        (tmp_path / fname).write_text(json.dumps(obj), encoding="utf-8")

    # Valid run passes and dynamically renders 15.8% (19/120), NOT hardcoded 13.3% (16/120).
    bundle = report_provenance.load_and_validate_bench_artifacts(
        tmp_path, repo_bench_dir=BENCH_ROOT, historical_mode=False
    )
    md = "\n".join(report_provenance.render_benchmark_sections(bundle))
    assert "15.8%" in md and "19/120" in md and "13.3%" not in md
    assert "NOT certified recomputed" in md
    assert "unedited" in md and "articulation ID" in md

    alternate = {**samples[0], "sample_id": "other", "cv_fold": 1}
    changed = dict(manifest, samples=[*samples, alternate])
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="samples do not match"):
        report_provenance.load_and_validate_bench_artifacts(tmp_path, repo_bench_dir=BENCH_ROOT)
    changed["manifest_sha256"] = cv_splits.manifest_digest(changed["samples"])
    manifest_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="cross-fold overlap"):
        report_provenance.load_and_validate_bench_artifacts(tmp_path, repo_bench_dir=BENCH_ROOT)
    manifest_path.write_text(json.dumps(manifest))

    # Swapping results_track_b.json to historical (missing manifest_sha256) MUST fail in default mode!
    tb_hist = dict(track_b_valid)
    tb_hist.pop("manifest_sha256")
    (tmp_path / "results_track_b.json").write_text(json.dumps(tb_hist), encoding="utf-8")
    with pytest.raises(ValueError, match=r"Manifest provenance mismatch in results_track_b\.json"):
        report_provenance.load_and_validate_bench_artifacts(
            tmp_path, repo_bench_dir=BENCH_ROOT, historical_mode=False
        )

    # Explicit historical_mode succeeds and banners HISTORICAL UNVERIFIED (never Stage 1 leak-proof).
    hist_bundle = report_provenance.load_and_validate_bench_artifacts(
        tmp_path, repo_bench_dir=BENCH_ROOT, historical_mode=True
    )
    hist_md = "\n".join(report_provenance.render_benchmark_sections(hist_bundle))
    assert "HISTORICAL / UNVERIFIED LEGACY MODE" in hist_md
    assert "Stage 1, HISTORICAL UNVERIFIED" in hist_md
    assert "Stage 1, leak-proof" not in hist_md
    assert "4-axis zero-leakage verified" not in hist_md
