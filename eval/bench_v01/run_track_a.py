"""Stage 2a: Evaluate Track A Off-the-Shelf Neural-Symbolic Frontend (Dettato 20M + Beat This! + DSP).

Runs on Benchmark v0.1 + Agent Listening pilot (zero Holdout-100 tuning!).
Produces:
  - eval/bench_v01/results_track_a.json
  - eval/bench_v01/track_a_mlb_features.json (for Track A vs Track B fusion & ECE comparison)
  - Per-piece JAMS predictions under $AGENT_LISTENING_EVAL_DIR/bench_v01/pred_jams/

Run with tier05-venv:
  ~/.cache/agent-listening-eval/tier05-venv/bin/python eval/bench_v01/run_track_a.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import jams
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sidecar"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cache_provenance  # noqa: E402
import cv_splits  # noqa: E402
import scorer  # noqa: E402
import tier05_engine  # noqa: E402

EVAL_DIR = Path(
    os.environ.get("AGENT_LISTENING_EVAL_DIR") or (Path.home() / ".cache" / "agent-listening-eval")
)
BENCH_DIR = EVAL_DIR / "bench_v01"
REPO_BENCH_DIR = Path(__file__).resolve().parent

CHORD_TEMPLATES: dict[str, set[int]] = {
    "major": {0, 4, 7},
    "minor": {0, 3, 7},
    "diminished": {0, 3, 6},
    "augmented": {0, 4, 8},
    "sus2": {0, 2, 7},
    "sus4": {0, 5, 7},
    "dom7": {0, 4, 7, 10},
    "maj7": {0, 4, 7, 11},
    "min7": {0, 3, 7, 10},
    "m7b5": {0, 3, 6, 10},
}


def _classify_chord_quality(midis: list[int]) -> tuple[str, float]:
    if not midis:
        return "major", 0.1
    pcs = sorted({m % 12 for m in midis})
    best_q = "major"
    best_score = -1.0
    second_score = -1.0
    # Test every pitch class in chord as candidate root (preferring lowest sounding pitch slightly)
    bass_pc = min(midis) % 12
    for q_name, tmpl in CHORD_TEMPLATES.items():
        q_best = -1.0
        for root in pcs:
            rel = {(p - root) % 12 for p in pcs}
            inter = len(rel & tmpl)
            union = len(rel | tmpl)
            jacc = inter / max(1, union)
            if root == bass_pc:
                jacc += 0.03
            if jacc > q_best:
                q_best = jacc
        if q_best > best_score:
            second_score = best_score
            best_score = q_best
            best_q = q_name
        elif q_best > second_score:
            second_score = q_best
    margin = max(0.0, best_score - second_score)
    conf = min(0.99, max(0.15, 0.5 * best_score + 0.5 * min(1.0, margin * 3.0)))
    return best_q, conf


def eval_muse(engine: tier05_engine.Tier05Engine, samples: list[dict[str, Any]]) -> dict[str, Any]:
    print("==> [Track A] Evaluating MUSE (24 clips: 6 pilot, 18 holdout_locked; zero tuning)...")
    rows = []
    for s in samples:
        wav = BENCH_DIR / s["audio_relpath"]
        t0 = time.monotonic()
        res = engine.analyze_clip(wav, max_amt_s=30.0)
        lat = round(time.monotonic() - t0, 3)
        pc = res["pitch_contour"]
        probs_map = pc.get("contour_probs") or {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}
        probs = [float(probs_map[k]) for k in ("A", "B", "C", "D")]
        pred = ("A", "B", "C", "D")[int(np.argmax(probs))]
        rows.append(
            {
                "sample_id": s["sample_id"],
                "subset": s["subset"],
                "gold": s["gold"],
                "pred": pred,
                "correct": pred == s["gold"],
                "probs": probs,
                "latency_s": lat,
                "source_used": pc.get("source"),
                "n_points": pc.get("n_points"),
            }
        )

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        k = sum(1 for r in sub if r["correct"])
        probs = np.array([r["probs"] for r in sub], dtype=np.float64)
        y = np.array([("A", "B", "C", "D").index(r["gold"]) for r in sub], dtype=np.int64)
        return {
            "accuracy": scorer.wilson_ci(k, len(sub)),
            "calibration": scorer.compute_ece(probs, y, n_bins=5),
            "median_latency_s": round(float(np.median([r["latency_s"] for r in sub])), 3) if sub else 0.0,
        }

    out = {
        "all_24": _agg(rows),
        "pilot_6": _agg([r for r in rows if r["subset"] == "pilot"]),
        "holdout_locked_18": _agg([r for r in rows if r["subset"] == "holdout_locked"]),
        "wrong": [r for r in rows if not r["correct"]],
        "rows": rows,
    }
    print(
        f"    MUSE all_24={out['all_24']['accuracy']['k']}/24 ({out['all_24']['accuracy']['rate']:.1%}), "
        f"pilot_6={out['pilot_6']['accuracy']['k']}/6, "
        f"holdout_18={out['holdout_locked_18']['accuracy']['k']}/18 "
        f"({out['holdout_locked_18']['accuracy']['rate']:.1%}), "
        f"ECE={out['all_24']['calibration']['ece_uniform']}"
    )
    return out


def eval_pitchbench(engine: tier05_engine.Tier05Engine, samples: list[dict[str, Any]]) -> dict[str, Any]:
    print("==> [Track A] Evaluating PitchBench (120 clips, zero-shot symbolic decoding)...")
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        wav = BENCH_DIR / s["audio_relpath"]
        t0 = time.monotonic()
        res = engine.analyze_clip(wav, max_amt_s=15.0, include_raw_notes=True)
        lat = round(time.monotonic() - t0, 3)
        notes = res.get("notes") or []
        sub = s["subset"]
        gold = s["gold"]
        pred: Any = None
        correct = False
        if sub == "a1_single_pitch":
            if notes:
                # Most salient / longest note
                top_n = max(notes, key=lambda x: x["duration_s"] * x["salience"])
                pred = int(top_n["midi_est"])
            else:
                y, sr, _ = tier05_engine._load_mono(wav)
                _, f0s = tier05_engine.continuous_f0_contour(y, sr)
                if len(f0s):
                    pred = round(69.0 + 12.0 * np.log2(float(np.median(f0s)) / 440.0))
            correct = pred is not None and int(pred) == int(gold)
        elif sub == "c1_chord_count":
            # Distinct MIDI pitches sounding with reasonable salience/duration
            if notes:
                max_dur = max(n["duration_s"] for n in notes)
                kept = {n["midi_est"] for n in notes if n["duration_s"] >= max(0.08, 0.2 * max_dur)}
                pred = len(kept)
            else:
                pred = 0
            correct = int(pred) == int(gold)
        elif sub == "c2_dyad_interval":
            if len(notes) >= 2:
                # Top 2 distinct pitches by duration*salience
                by_p: dict[int, float] = defaultdict(float)
                for n in notes:
                    by_p[int(n["midi_est"])] += float(n["duration_s"]) * float(n["salience"])
                top2 = sorted(by_p.items(), key=lambda kv: -kv[1])[:2]
                if len(top2) == 2:
                    pred = abs(top2[0][0] - top2[1][0])
            correct = pred is not None and int(pred) == int(gold)
        elif sub == "c3_chord_quality":
            if notes:
                max_dur = max(n["duration_s"] for n in notes)
                midis = sorted(
                    {int(n["midi_est"]) for n in notes if n["duration_s"] >= max(0.08, 0.2 * max_dur)}
                )
                pred, _ = _classify_chord_quality(midis)
            correct = str(pred) == str(gold)
        by_sub[sub].append(
            {"sample_id": s["sample_id"], "gold": gold, "pred": pred, "correct": correct, "latency_s": lat}
        )

    summary: dict[str, Any] = {"by_subtask": {}}
    tot_k = 0
    tot_n = 0
    for sub, rows in sorted(by_sub.items()):
        k = sum(1 for r in rows if r["correct"])
        tot_k += k
        tot_n += len(rows)
        summary["by_subtask"][sub] = {
            "accuracy": scorer.wilson_ci(k, len(rows)),
            "median_latency_s": round(float(np.median([r["latency_s"] for r in rows])), 3),
        }
        print(f"    PitchBench/{sub}: {k}/{len(rows)} ({k / len(rows):.1%})")
    summary["overall"] = scorer.wilson_ci(tot_k, tot_n)
    print(f"    PitchBench OVERALL: {tot_k}/{tot_n} ({tot_k / max(1, tot_n):.1%})")
    return summary


def eval_amt_dataset(
    engine: tier05_engine.Tier05Engine,
    samples: list[dict[str, Any]],
    *,
    dataset_label: str,
    contaminated: bool,
) -> dict[str, Any]:
    tag = "CONTAMINATED (ISOLATED)" if contaminated else "CLEAN"
    print(
        f"==> [Track A] Evaluating {dataset_label} AMT ({len(samples)} pieces, {tag}) via mir_eval + JAMS..."
    )
    pred_jams_dir = BENCH_DIR / "pred_jams" / dataset_label.lower()
    pred_jams_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in samples:
        wav = BENCH_DIR / s["audio_relpath"]
        ref_jam = jams.load(str(BENCH_DIR / s["jams_relpath"]), strict=False)
        t0 = time.monotonic()
        res = engine.analyze_clip(wav, max_amt_s=60.0, include_raw_notes=True)
        lat = round(time.monotonic() - t0, 3)
        est_notes = [(n["onset_s"], n["offset_s"], n["pitch_hz"]) for n in (res.get("notes") or [])]
        est_jam = scorer.notes_to_jams(est_notes, duration_s=s["duration_s"], source_label="dettato-v2.0.1")
        out_jams = pred_jams_dir / f"{s['sample_id']}.dettato.jams"
        scorer.save_jams(est_jam, out_jams)
        metrics = scorer.eval_amt_jams(ref_jam, est_jam)
        rows.append({"sample_id": s["sample_id"], "latency_s": lat, **metrics})
    agg = {
        "dataset": dataset_label,
        "contaminated_for_dettato": contaminated,
        "n_pieces": len(rows),
        "mean_onset_f1": round(float(np.mean([r["onset_f1"] for r in rows])), 4) if rows else 0.0,
        "mean_onset_precision": round(float(np.mean([r["onset_precision"] for r in rows])), 4)
        if rows
        else 0.0,
        "mean_onset_recall": round(float(np.mean([r["onset_recall"] for r in rows])), 4) if rows else 0.0,
        "mean_onset_offset_f1": round(float(np.mean([r["onset_offset_f1"] for r in rows])), 4)
        if rows
        else 0.0,
        "mean_overlap_ratio": round(float(np.mean([r["avg_overlap_ratio"] for r in rows])), 4)
        if rows
        else 0.0,
        "median_latency_s": round(float(np.median([r["latency_s"] for r in rows])), 3) if rows else 0.0,
        "per_piece": rows,
    }
    print(
        f"    {dataset_label} ({tag}): Onset F1={agg['mean_onset_f1']:.4f}, "
        f"Onset+Offset F1={agg['mean_onset_offset_f1']:.4f}, "
        f"Overlap={agg['mean_overlap_ratio']:.4f}"
    )
    return agg


def _fit_groupkfold_calibrated_mlb(
    feature_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Train GroupKFold(5) fixed-budget logistic head + nested inner-OOF Temperature Scaling."""
    cal_preds: list[dict[str, Any]] = []
    temps_by_task: dict[str, list[float]] = defaultdict(list)
    sufficiency = cv_splits.audit_cv_sufficiency(feature_rows, n_splits=5, require_nested_inner=True)

    for task in sorted({r["task"] for r in feature_rows}):
        t_rows = sorted((r for r in feature_rows if r["task"] == task), key=lambda r: str(r["sample_id"]))
        feat_keys = sorted(
            k
            for k, v in t_rows[0]["features"].items()
            if (isinstance(v, (int, float)) and not isinstance(v, bool)) or v is None
        )
        X = np.array(
            [
                [
                    float(r["features"].get(k) or 0.0) if r["features"].get(k) is not None else 0.0
                    for k in feat_keys
                ]
                for r in t_rows
            ],
            dtype=np.float64,
        )
        y = np.array([0 if r["gold"] == "A" else 1 for r in t_rows], dtype=np.int64)
        folds = np.array([int(r["cv_fold"]) for r in t_rows], dtype=np.int64)
        unique_folds = sorted(set(folds.tolist()))
        if len(unique_folds) < 2:
            raise ValueError(f"[TrackA] Insufficient CV folds for {task}: {unique_folds}")

        for val_f in unique_folds:
            tr_mask = folds != val_f
            va_mask = folds == val_f
            if len(set(y[tr_mask].tolist())) < 2:
                raise ValueError(f"[TrackA] Single-class training fold for {task} fold={val_f}")

            tr_indices = np.where(tr_mask)[0]
            tr_folds = folds[tr_indices]
            inner_folds = sorted(set(tr_folds.tolist()))
            t_star = 1.0
            if len(inner_folds) >= 2:
                inner_logits = np.zeros((len(tr_indices), 2), dtype=np.float64)
                inner_valid = np.zeros(len(tr_indices), dtype=bool)
                for in_f in inner_folds:
                    in_tr = tr_folds != in_f
                    in_cal = tr_folds == in_f
                    if np.sum(in_tr) < 4 or np.sum(in_cal) < 1 or len(set(y[tr_indices[in_tr]].tolist())) < 2:
                        continue
                    sc_in = StandardScaler()
                    clf_in = LogisticRegression(C=0.5, max_iter=500, random_state=val_f * 10 + in_f)
                    clf_in.fit(sc_in.fit_transform(X[tr_indices[in_tr]]), y[tr_indices[in_tr]])
                    dec_cal = clf_in.decision_function(sc_in.transform(X[tr_indices[in_cal]]))
                    inner_logits[in_cal] = np.stack([-dec_cal, dec_cal], axis=1)
                    inner_valid[in_cal] = True
                if int(np.sum(inner_valid)) >= 6:
                    t_star = scorer.fit_temperature(inner_logits[inner_valid], y[tr_indices[inner_valid]])
            temps_by_task[task].append(round(t_star, 3))

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_mask])
            X_va = scaler.transform(X[va_mask])
            clf = LogisticRegression(C=0.5, max_iter=500, random_state=val_f)
            clf.fit(X_tr, y[tr_mask])
            dec_va = clf.decision_function(X_va)
            logits_va = np.stack([-dec_va, dec_va], axis=1)
            probs_va = scorer.softmax(logits_va, temperature=t_star)
            va_indices = np.where(va_mask)[0]
            for pos, idx in enumerate(va_indices):
                r = t_rows[idx]
                p = probs_va[pos]
                cal_preds.append(
                    {
                        "sample_id": r["sample_id"],
                        "item_id": r["item_id"],
                        "split": r["split"],
                        "task": r["task"],
                        "kind": r["kind"],
                        "factor": r["factor"],
                        "gold": r["gold"],
                        "pred": "A" if p[0] >= 0.5 else "B",
                        "probs": [round(float(p[0]), 4), round(float(p[1]), 4)],
                    }
                )
    return cal_preds, {t: round(float(np.median(v)), 3) for t, v in temps_by_task.items()}, sufficiency


def eval_musiclistenbench(
    engine: tier05_engine.Tier05Engine | None,
    samples: list[dict[str, Any]],
    *,
    features_in: Path | None = None,
    audio_root: Path | None = None,
    out_dir: Path | None = None,
    write_repo: bool = False,
) -> dict[str, Any]:
    print(
        f"==> [Track A] Evaluating MusicListenBench ({len(samples)} clips = "
        f"{len(samples) // 2} FLIP/STAY pairs)..."
    )
    a_root = audio_root or BENCH_DIR
    target_dir = out_dir or BENCH_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    cache_out = target_dir / "track_a_mlb_features.json"

    feature_rows: list[dict[str, Any]] = []
    provenance_audit: dict[str, Any]
    if features_in is not None:
        if not features_in.is_file():
            raise FileNotFoundError(f"[TrackA] Missing --features-in file: {features_in}")
        raw_rows = json.loads(features_in.read_text(encoding="utf-8"))
        provenance_audit = cache_provenance.validate_track_a_feature_rows(
            raw_rows,
            samples,
            audio_root=a_root,
            require_enhanced_dsp=False,
            verify_audio_on_disk=True,
            require_exact_order=True,
        )
        by_id = {str(r["sample_id"]): r for r in raw_rows}
        for s in samples:
            row = dict(by_id[str(s["sample_id"])])
            # Sync only CV split assignment after strict audio/segment/metadata verification.
            row["cv_fold"] = s["cv_fold"]
            row["cv_group_id"] = s.get("cv_group_id")
            row["recording_group_id"] = s["recording_group_id"]
            if "constituent_audio_hashes" in s:
                row["constituent_audio_hashes"] = list(s["constituent_audio_hashes"])
            if "silent_segments_excluded" in s:
                row["silent_segments_excluded"] = list(s["silent_segments_excluded"])
            feature_rows.append(row)
    else:
        if engine is None:
            raise ValueError("[TrackA] Tier05Engine is required when extracting features from audio")
        t_start = time.monotonic()
        for idx, s in enumerate(samples):
            sid = s["sample_id"]
            wav = a_root / s["audio_relpath"]
            ident = cache_provenance.compute_audio_identity(wav, is_mlb=True, include_24k=True)
            if s.get("sha256") and ident["sha256"] != s["sha256"]:
                raise ValueError(
                    f"[TrackA] Audio SHA-256 mismatch on disk for {sid}: "
                    f"disk={ident['sha256']} != manifest={s['sha256']}"
                )
            t0 = time.monotonic()
            feat = engine.extract_mlb_pair_features(wav, s["task"])
            lat = round(time.monotonic() - t0, 3)
            row = {
                "provenance_schema": cache_provenance.TRACK_A_PROVENANCE_SCHEMA,
                "extractor": {
                    "engine_version": tier05_engine.ENGINE_VERSION,
                    "device": engine.device,
                    "split_method": cache_provenance.MLB_SPLITTER_VERSION,
                    "enhanced_dsp": False,
                    "enhanced_dsp_version": None,
                },
                "sample_id": sid,
                "item_id": s["item_id"],
                "subset": s["subset"],
                "split": "real" if s["subset"].startswith("real") else "rendered",
                "task": s["task"],
                "kind": s["kind"],
                "factor": s["factor"],
                "prompt": str(s.get("prompt") or ""),
                "gold": s["gold"],
                "cv_fold": s["cv_fold"],
                "cv_group_id": s.get("cv_group_id"),
                "recording_group_id": s["recording_group_id"],
                "audio_relpath": s["audio_relpath"],
                **ident,
                "latency_s": lat,
                "features": feat["features"],
                "zero_shot_probs": feat["zero_shot_probs"],
                "zero_shot_pred": feat["zero_shot_pred"],
            }
            feature_rows.append(row)
            if (idx + 1) % 40 == 0 or (idx + 1) == len(samples):
                elapsed = time.monotonic() - t_start
                print(f"    MLB progress: {idx + 1}/{len(samples)} ({elapsed:.1f}s)", flush=True)
                cache_out.write_text(json.dumps(feature_rows, indent=2), encoding="utf-8")
        provenance_audit = cache_provenance.validate_track_a_feature_rows(
            feature_rows,
            samples,
            audio_root=a_root,
            require_enhanced_dsp=False,
            verify_audio_on_disk=False,
            require_exact_order=True,
        )

    leak_audit = cv_splits.verify_zero_cross_fold_leakage(feature_rows)
    if not leak_audit["zero_leakage"]:
        raise AssertionError(f"MLB cross-fold leakage detected before fitting: {leak_audit['leaks']}")

    cache_out.write_text(json.dumps(feature_rows, indent=2), encoding="utf-8")
    if write_repo:
        (REPO_BENCH_DIR / "track_a_mlb_features.json").write_text(
            json.dumps(feature_rows, indent=2), encoding="utf-8"
        )

    zs_records = [
        {
            "item_id": r["item_id"],
            "split": r["split"],
            "task": r["task"],
            "kind": r["kind"],
            "factor": r["factor"],
            "gold": r["gold"],
            "pred": r["zero_shot_pred"],
            "probs": r["zero_shot_probs"],
        }
        for r in feature_rows
    ]
    zs_scores = scorer.score_musiclistenbench(zs_records)
    cal_records, temps, sufficiency = _fit_groupkfold_calibrated_mlb(feature_rows)
    cal_scores = scorer.score_musiclistenbench(cal_records)

    print(
        f"    MLB Zero-Shot:  Overall={zs_scores['overall']['overall']['rate']:.1%}, "
        f"FLIP={zs_scores['overall']['flip_acc']['rate']:.1%}, "
        f"STAY={zs_scores['overall']['stay_acc']['rate']:.1%}, "
        f"JOINT={zs_scores['overall']['joint_consistency']['rate']:.1%}, "
        f"ECE={zs_scores['overall']['calibration']['ece_uniform']}"
    )
    print(
        f"    MLB Cal-Linear: Overall={cal_scores['overall']['overall']['rate']:.1%}, "
        f"FLIP={cal_scores['overall']['flip_acc']['rate']:.1%}, "
        f"STAY={cal_scores['overall']['stay_acc']['rate']:.1%}, "
        f"JOINT={cal_scores['overall']['joint_consistency']['rate']:.1%}, "
        f"ECE={cal_scores['overall']['calibration']['ece_uniform']} (T={temps})"
    )
    for t in ("Q1_melody", "Q2_harmony", "Q3_timbre", "Q4_rhythm"):
        z_j = zs_scores["by_task"][t]["joint_consistency"]["rate"]
        c_j = cal_scores["by_task"][t]["joint_consistency"]["rate"]
        c_o = cal_scores["by_task"][t]["overall"]["rate"]
        print(f"      {t:12s}: zero_shot_joint={z_j:.1%}  cal_joint={c_j:.1%}  cal_acc={c_o:.1%}")
    return {
        "provenance": provenance_audit,
        "cv_leakage_audit": leak_audit,
        "cv_sufficiency": sufficiency,
        "zero_shot": zs_scores,
        "groupkfold_calibrated": cal_scores,
        "median_temperatures": temps,
        "median_latency_s": round(float(np.median([r["latency_s"] for r in feature_rows])), 3),
    }


def eval_musp_p(engine: tier05_engine.Tier05Engine, samples: list[dict[str, Any]]) -> dict[str, Any]:
    print(
        f"==> [Track A] Auditing MuSP-Bench-P ({len(samples)} audio-only P questions "
        "across bundled pieces)..."
    )
    piece_paths = sorted({s["audio_relpath"] for s in samples})
    piece_stats = {}
    for rel in piece_paths:
        wav = BENCH_DIR / rel
        res = engine.analyze_clip(wav, max_amt_s=45.0)
        piece_stats[rel] = {
            "duration_s": res["duration_s"],
            "latency_s": res["latency_s"],
            "n_notes_45s": res["polyphony"]["n_notes"],
            "p90_concurrent": res["polyphony"]["p90_concurrent"],
            "pulse_regularity": res["beats"]["pulse_regularity_score"],
            "tuning_r": res["tuning_physics"]["circular_resultant_r"],
        }
    by_cat = Counter(s["task"] for s in samples)
    # Classify MuSP-P categories: physical/symbolic Tier 0.5 vs open analytical semantics
    symbolic_cats = {"Pitch", "Melody", "Temporal Organization", "Harmony"}
    n_sym = sum(1 for s in samples if s["task"] in symbolic_cats)
    return {
        "n_questions": len(samples),
        "n_bundled_pieces": len(piece_paths),
        "license": "CC-BY-NC-SA-4.0 (research only)",
        "by_category": dict(by_cat),
        "symbolic_groundable_questions": n_sym,
        "open_semantic_questions": len(samples) - n_sym,
        "piece_extraction_stats": piece_stats,
        "note": (
            "MuSP-Bench-P requires open-ended bar/beat/note-list analytical answers; "
            "Tier 0.5 supplies lossless physical grounding while analytical synthesis stays Tier 2."
        ),
    }


def eval_pilot_world_and_bach10(engine: tier05_engine.Tier05Engine) -> dict[str, Any]:
    """Verify culture-neutral Tier 0.5 metrics on Agent Listening pilot (world-slendro + bach10-01)."""
    print("==> [Track A] Checking Agent Listening pilot (world-slendro + bach10-01)...")
    manifest = json.loads((EVAL_DIR / "build-manifest.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    # Find world-slendro decoded wav and bach10-01 mix + articulation edit wav from manifest
    for k, v in manifest.items():
        p = v.get("path", "")
        rec = v.get("recipe") if isinstance(v.get("recipe"), dict) else {}
        src = str(rec.get("source") or "")
        op = str(rec.get("op") or "")
        piece = str(rec.get("piece") or "")
        edit = str(rec.get("edit") or "")
        if (
            "Ketawang_Sekar_Teja_Slendro" in src
            or (piece == "01-AchGottundHerr" and op == "bach10-edit" and edit == "articulation")
            or (piece == "01-AchGottundHerr" and op == "bach10-mix")
        ):
            res = engine.analyze_clip(p, max_amt_s=45.0)
            out[Path(p).name] = {
                "manifest_key": k,
                "recipe": rec,
                "tuning_physics": res["tuning_physics"],
                "beats": {
                    kk: res["beats"][kk]
                    for kk in (
                        "beat_count",
                        "ioi_median_s",
                        "ioi_cv",
                        "beat_prob_p98",
                        "autocorr_periodicity",
                        "pulse_regularity_score",
                    )
                },
                "polyphony": {
                    "max_concurrent": res["polyphony"]["max_concurrent"],
                    "p90_concurrent": res["polyphony"]["p90_concurrent"],
                    "tracks": res["polyphony"]["tracks"],
                    "pitch_rank_voices": res["polyphony"]["pitch_rank_voices"],
                },
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default="",
        help="Path to manifest.json (default: $BENCH_DIR/manifest.json)",
    )
    parser.add_argument("--features-in", default="", help="Optional cached track_a_mlb_features.json")
    parser.add_argument("--out-dir", default="", help="Directory to write results_track_a.json")
    parser.add_argument("--write-repo", action="store_true", help="Also write into eval/bench_v01/")
    args = parser.parse_args()

    manifest_path = Path(args.manifest) if args.manifest else (BENCH_DIR / "manifest.json")
    out_dir = Path(args.out_dir) if args.out_dir else BENCH_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    features_in = Path(args.features_in) if args.features_in else None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        by_ds[s["dataset"]].append(s)

    engine = tier05_engine.Tier05Engine(device="auto")
    print(f"Loaded Tier05Engine on device={engine.device} ({tier05_engine.LICENSE_TAG})")

    results: dict[str, Any] = {
        "schema": "agent-listening/track-a-results/v0.1",
        "engine_version": tier05_engine.ENGINE_VERSION,
        "device": engine.device,
        "license": tier05_engine.LICENSE_TAG,
        "commercial_ok": True,
        "manifest_sha256": manifest["manifest_sha256"],
        "muscriptor_status": {
            "repo": "MuScriptor/muscriptor-small",
            "license": "CC-BY-NC-4.0 (weights); MIT (code)",
            "gated": True,
            "hf_token_present": bool(os.environ.get("HF_TOKEN")),
            "status": "SKIPPED_GATED_NO_HF_TOKEN",
            "published_reference": (
                "Dettato 28M achieves 59.2 composite F1 vs MuScriptor-1.3B 45.1 "
                "(+14.1 F1, 65x smaller, Apache-2.0)."
            ),
        },
    }

    results["muse"] = eval_muse(engine, by_ds["MUSE"])
    results["pitchbench"] = eval_pitchbench(engine, by_ds["PitchBench"])
    results["musicnet_clean_amt"] = eval_amt_dataset(
        engine, by_ds["MusicNet"], dataset_label="MusicNet", contaminated=False
    )
    results["urmp_contaminated_amt"] = eval_amt_dataset(
        engine, by_ds["URMP"], dataset_label="URMP", contaminated=True
    )
    results["contamination_audit_delta"] = {
        "urmp_contaminated_onset_f1": results["urmp_contaminated_amt"]["mean_onset_f1"],
        "musicnet_clean_onset_f1": results["musicnet_clean_amt"]["mean_onset_f1"],
        "delta_onset_f1": round(
            results["urmp_contaminated_amt"]["mean_onset_f1"]
            - results["musicnet_clean_amt"]["mean_onset_f1"],
            4,
        ),
        "note": (
            "URMP is explicitly isolated due to Dettato x URMP pretraining overlap "
            "and excluded from clean aggregates."
        ),
    }
    results["musiclistenbench"] = eval_musiclistenbench(
        engine,
        by_ds["MusicListenBench"],
        features_in=features_in,
        out_dir=out_dir,
        write_repo=args.write_repo,
    )
    results["musp_bench_p"] = eval_musp_p(engine, by_ds["MuSP-Bench-P"])
    results["pilot_sanity"] = eval_pilot_world_and_bach10(engine)

    out_text = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    (out_dir / "results_track_a.json").write_text(out_text, encoding="utf-8")
    if args.write_repo:
        (REPO_BENCH_DIR / "results_track_a.json").write_text(out_text, encoding="utf-8")
    print("\n=== Track A Evaluation Complete ===")
    print(f"Wrote {out_dir / 'results_track_a.json'}")


if __name__ == "__main__":
    main()
