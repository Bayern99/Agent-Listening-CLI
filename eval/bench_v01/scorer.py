"""Unified Benchmark v0.1 scorer: mir_eval + JAMS, FLIP/STAY, ECE/Brier, Temperature Scaling, and CRC.

Runs inside the isolated `tier05-venv` (mir_eval, jams, scipy, numpy) — never imported by
`src/agent_listening/`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jams
import mir_eval
import numpy as np
from scipy.optimize import minimize_scalar


def wilson_ci(k: int, n: int, z: float = 1.96) -> dict[str, Any]:
    if n <= 0:
        return {"k": 0, "n": 0, "rate": None, "ci95": None}
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n)) / denom
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(p, 4),
        "ci95": [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)],
    }


def notes_to_jams(
    notes: Sequence[tuple[float, float, float]],
    *,
    duration_s: float,
    source_label: str = "reference",
    voice_ids: Sequence[str] | None = None,
) -> jams.JAMS:
    """Wrap (onset_s, offset_s, pitch_hz) tuples into a culture-neutral JAMS note_hz container."""
    jam = jams.JAMS()
    jam.file_metadata.duration = float(max(duration_s, 0.01))
    ann = jams.Annotation(namespace="note_hz")
    ann.annotation_metadata.data_source = source_label
    kept_voices: list[str] = []
    for idx, (onset, offset, pitch_hz) in enumerate(notes):
        dur = max(1e-3, float(offset) - float(onset))
        if pitch_hz <= 0.0:
            continue
        conf = 1.0
        if voice_ids is not None and idx < len(voice_ids):
            kept_voices.append(str(voice_ids[idx]))
        ann.append(time=max(0.0, float(onset)), duration=dur, value=float(pitch_hz), confidence=conf)
    if kept_voices:
        ann.sandbox.voice_ids = kept_voices
    jam.annotations.append(ann)
    return jam


def beats_to_jams(
    beat_times_s: Sequence[float],
    *,
    duration_s: float,
    source_label: str = "reference",
) -> jams.JAMS:
    """Wrap beat onset times (seconds) into a JAMS beat_position/beat container."""
    jam = jams.JAMS()
    jam.file_metadata.duration = float(max(duration_s, 0.01))
    ann = jams.Annotation(namespace="beat")
    ann.annotation_metadata.data_source = source_label
    for t in beat_times_s:
        if t >= 0.0:
            ann.append(time=float(t), duration=0.0, value=1.0, confidence=1.0)
    jam.annotations.append(ann)
    return jam


def jams_to_note_arrays(jam: jams.JAMS) -> tuple[np.ndarray, np.ndarray]:
    """Extract (intervals[N,2], pitches_hz[N]) from a JAMS note_hz or note_midi annotation."""
    anns = jam.search(namespace="note_hz")
    is_midi = False
    if not anns:
        anns = jam.search(namespace="note_midi")
        is_midi = True
    if not anns:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    ann = anns[0]
    intervals = []
    pitches = []
    for obs in ann.data:
        onset = float(obs.time)
        offset = float(obs.time + max(obs.duration, 1e-3))
        val = float(obs.value)
        hz = 440.0 * (2.0 ** ((val - 69.0) / 12.0)) if is_midi else val
        if hz > 0.0 and offset > onset:
            intervals.append([onset, offset])
            pitches.append(hz)
    if not intervals:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.asarray(intervals, dtype=np.float64), np.asarray(pitches, dtype=np.float64)


def eval_amt_jams(ref_jam: jams.JAMS, est_jam: jams.JAMS) -> dict[str, float]:
    """Evaluate note transcription in JAMS using mir_eval.transcription.evaluate."""
    ref_int, ref_pitch = jams_to_note_arrays(ref_jam)
    est_int, est_pitch = jams_to_note_arrays(est_jam)
    if len(ref_pitch) == 0 or len(est_pitch) == 0:
        return {
            "onset_precision": 0.0,
            "onset_recall": 0.0,
            "onset_f1": 0.0,
            "onset_offset_precision": 0.0,
            "onset_offset_recall": 0.0,
            "onset_offset_f1": 0.0,
            "avg_overlap_ratio": 0.0,
            "ref_notes": float(len(ref_pitch)),
            "est_notes": float(len(est_pitch)),
        }
    scores = mir_eval.transcription.evaluate(ref_int, ref_pitch, est_int, est_pitch)
    return {
        "onset_precision": round(float(scores["Precision_no_offset"]), 4),
        "onset_recall": round(float(scores["Recall_no_offset"]), 4),
        "onset_f1": round(float(scores["F-measure_no_offset"]), 4),
        "onset_offset_precision": round(float(scores["Precision"]), 4),
        "onset_offset_recall": round(float(scores["Recall"]), 4),
        "onset_offset_f1": round(float(scores["F-measure"]), 4),
        "avg_overlap_ratio": round(float(scores["Average_Overlap_Ratio"]), 4),
        "ref_notes": float(len(ref_pitch)),
        "est_notes": float(len(est_pitch)),
    }


def eval_beats_array(ref_beats: Sequence[float], est_beats: Sequence[float]) -> dict[str, float]:
    ref_arr = np.asarray(ref_beats, dtype=np.float64)
    est_arr = np.asarray(est_beats, dtype=np.float64)
    if len(ref_arr) < 2 or len(est_arr) < 2:
        return {"f_measure": 0.0, "cmlc": 0.0, "cmlt": 0.0, "amlc": 0.0, "amlt": 0.0}
    scores = mir_eval.beat.evaluate(ref_arr, est_arr)
    return {
        "f_measure": round(float(scores["F-measure"]), 4),
        "cmlc": round(float(scores["CMLc"]), 4),
        "cmlt": round(float(scores["CMLt"]), 4),
        "amlc": round(float(scores["AMLc"]), 4),
        "amlt": round(float(scores["AMLt"]), 4),
    }


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def compute_nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    y = np.asarray(y_true, dtype=np.int64)
    if len(y) == 0:
        return 0.0
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def compute_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if len(y) == 0:
        return 0.0
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - onehot) ** 2, axis=-1)))


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Compute uniform-bin ECE and adaptive equal-mass ECE."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    n = len(y)
    if n == 0:
        return {"ece_uniform": 0.0, "ece_adaptive": 0.0, "brier": 0.0, "nll": 0.0, "accuracy": 0.0}
    conf = np.max(p, axis=-1)
    pred = np.argmax(p, axis=-1)
    acc = (pred == y).astype(np.float64)

    # Uniform bins
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_u = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece_u += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))

    # Adaptive equal-mass bins
    order = np.argsort(conf)
    bins = np.array_split(order, min(n_bins, n))
    ece_a = 0.0
    for idxs in bins:
        if len(idxs) > 0:
            ece_a += (len(idxs) / n) * abs(float(np.mean(acc[idxs])) - float(np.mean(conf[idxs])))

    return {
        "ece_uniform": round(float(ece_u), 4),
        "ece_adaptive": round(float(ece_a), 4),
        "brier": round(compute_brier(p, y), 4),
        "nll": round(compute_nll(p, y), 4),
        "accuracy": round(float(np.mean(acc)), 4),
    }


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Post-hoc Temperature Scaling minimizing NLL strictly on calibration data."""
    arr = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if len(y) < 2:
        return 1.0

    def obj(t: float) -> float:
        return compute_nll(softmax(arr, temperature=t), y)

    res = minimize_scalar(obj, bounds=(0.05, 15.0), method="bounded")
    return float(res.x) if res.success else 1.0


def crc_calibrate(
    confidences: Sequence[float],
    losses: Sequence[float],
    alpha: float,
    *,
    b_max: float = 1.0,
) -> dict[str, Any]:
    """Finite-sample Conformal Risk Control (Angelopoulos et al. 2022).

    Given calibration confidences c_i in [0, 1] and bounded losses l_i in [0, B],
    choose the smallest threshold tau (highest coverage) such that the conservative
    finite-sample risk bound on accepted items (or overall selective risk) satisfies:
        (sum_{i: c_i >= tau} l_i + B) / (n_acc + 1) <= alpha
    Also computes the standard unconditional CRC selective-risk bound:
        (sum_{i: c_i >= tau} l_i + B) / (n + 1) <= alpha
    """
    c = np.asarray(confidences, dtype=np.float64)
    l_arr = np.asarray(losses, dtype=np.float64)
    n = len(c)
    if n == 0:
        return {"tau": 1.0, "alpha": alpha, "coverage": 0.0, "emp_risk": 0.0, "crc_bound": 1.0}
    grid = sorted(set(np.round(c, 4).tolist()) | {0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01})
    best_cond: dict[str, Any] | None = None
    best_uncond: dict[str, Any] | None = None
    for tau in grid:
        mask = c >= tau
        n_acc = int(np.sum(mask))
        sum_loss = float(np.sum(l_arr[mask])) if n_acc > 0 else 0.0
        cov = n_acc / n
        cond_emp = (sum_loss / n_acc) if n_acc > 0 else 0.0
        cond_bound = (sum_loss + b_max) / (n_acc + 1)
        uncond_emp = sum_loss / n
        uncond_bound = (sum_loss + b_max) / (n + 1)
        row = {
            "tau": round(float(tau), 4),
            "alpha": alpha,
            "n_cal": n,
            "n_accepted": n_acc,
            "coverage": round(cov, 4),
            "cond_emp_risk": round(cond_emp, 4),
            "cond_crc_bound": round(cond_bound, 4),
            "uncond_emp_risk": round(uncond_emp, 4),
            "uncond_crc_bound": round(uncond_bound, 4),
        }
        if best_uncond is None and uncond_bound <= alpha:
            best_uncond = row
        if best_cond is None and n_acc > 0 and cond_bound <= alpha:
            best_cond = row
    fallback = {
        "tau": 1.01,
        "alpha": alpha,
        "n_cal": n,
        "n_accepted": 0,
        "coverage": 0.0,
        "cond_emp_risk": 0.0,
        "cond_crc_bound": round(b_max / 1.0, 4),
        "uncond_emp_risk": 0.0,
        "uncond_crc_bound": round(b_max / (n + 1), 4),
    }
    return {
        "conditional_crc": best_cond or fallback,
        "unconditional_crc": best_uncond or fallback,
    }


def risk_coverage_curve(
    confidences: Sequence[float],
    losses: Sequence[float],
) -> dict[str, Any]:
    """Compute exact Risk-Coverage curve and Area Under Risk-Coverage Curve (AURC)."""
    c = np.asarray(confidences, dtype=np.float64)
    l_arr = np.asarray(losses, dtype=np.float64)
    n = len(c)
    if n == 0:
        return {"aurc": 0.0, "e_aurc": 0.0, "points": []}
    order = np.argsort(-c)
    sorted_c = c[order]
    sorted_l = l_arr[order]
    cum_l = np.cumsum(sorted_l)
    k = np.arange(1, n + 1, dtype=np.float64)
    covs = k / n
    risks = cum_l / k
    aurc = float(np.mean(risks))
    # Optimal AURC if all 0-loss items ranked first
    err_rate = float(np.mean(l_arr))
    opt_l = np.sort(l_arr)
    opt_aurc = float(np.mean(np.cumsum(opt_l) / k))
    points = [
        {
            "k": int(i + 1),
            "threshold": round(float(sorted_c[i]), 4),
            "coverage": round(float(covs[i]), 4),
            "selective_risk": round(float(risks[i]), 4),
            "unconditional_risk": round(float(cum_l[i] / n), 4),
        }
        for i in range(n)
    ]
    return {
        "n": n,
        "full_coverage_risk": round(err_rate, 4),
        "aurc": round(aurc, 4),
        "optimal_aurc": round(opt_aurc, 4),
        "excess_aurc": round(aurc - opt_aurc, 4),
        "points": points,
    }


def score_musiclistenbench(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Score MusicListenBench FLIP/STAY predictions including joint consistency rate.

    Each record requires: item_id, split ('real'|'rendered'), task ('Q1_melody'..),
    kind ('flip'|'stay'), factor, gold ('A'|'B'), pred ('A'|'B'), probs ([pA, pB]).
    """
    by_item: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        by_item[(rec["split"], rec["item_id"])][rec["kind"]] = rec

    def _agg(recs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        flips = [r for r in recs if r["kind"] == "flip"]
        stays = [r for r in recs if r["kind"] == "stay"]
        flip_ok = sum(1 for r in flips if r["pred"] == r["gold"])
        stay_ok = sum(1 for r in stays if r["pred"] == r["gold"])
        all_ok = sum(1 for r in recs if r["pred"] == r["gold"])

        # Joint FLIP/STAY consistency over matched pairs
        pairs = defaultdict(dict)
        for r in recs:
            pairs[(r["split"], r["item_id"])][r["kind"]] = r
        matched = [p for p in pairs.values() if "flip" in p and "stay" in p]
        joint_ok = sum(
            1
            for p in matched
            if p["flip"]["pred"] == p["flip"]["gold"] and p["stay"]["pred"] == p["stay"]["gold"]
        )
        probs = np.asarray([r["probs"] for r in recs], dtype=np.float64) if recs else np.zeros((0, 2))
        y_true = np.asarray([0 if r["gold"] == "A" else 1 for r in recs], dtype=np.int64)
        cal = compute_ece(probs, y_true)
        return {
            "overall": wilson_ci(all_ok, len(recs)),
            "flip_acc": wilson_ci(flip_ok, len(flips)),
            "stay_acc": wilson_ci(stay_ok, len(stays)),
            "joint_consistency": wilson_ci(joint_ok, len(matched)),
            "missed_flip_rate": round(1.0 - (flip_ok / len(flips)), 4) if flips else None,
            "false_flip_rate": round(1.0 - (stay_ok / len(stays)), 4) if stays else None,
            "calibration": cal,
        }

    out: dict[str, Any] = {"overall": _agg(records), "by_split": {}, "by_task": {}, "by_split_task": {}}
    for sp in sorted({r["split"] for r in records}):
        out["by_split"][sp] = _agg([r for r in records if r["split"] == sp])
    for t in sorted({r["task"] for r in records}):
        out["by_task"][t] = _agg([r for r in records if r["task"] == t])
    for sp in sorted({r["split"] for r in records}):
        for t in sorted({r["task"] for r in records if r["split"] == sp}):
            out["by_split_task"][f"{sp}/{t}"] = _agg(
                [r for r in records if r["split"] == sp and r["task"] == t]
            )
    return out


def save_jams(jam: jams.JAMS, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    jam.save(str(path), strict=False)
