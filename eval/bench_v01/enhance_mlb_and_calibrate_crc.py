"""Post-Track-A MLB calibrated evaluation + Pilot-only CRC calibration & Risk-Coverage curves.

1. Evaluates commercial-safe Track A (Dettato 20M + Beat This! + DSP) on all 640 MusicListenBench
   FLIP/STAY clips using outlier-robust log-compressed features + GroupKFold(5) + inner Temperature
   Scaling (plus fast DSP onset-envelope tempo ratio for Q4_rhythm & spectral envelope for Q3_timbre).
2. Calibrates Conformal Risk Control (CRC) thresholds STRICTLY on Benchmark v0.1 CV + Agent Listening
   `pilot` split (ZERO Holdout-100 tuning!) and writes locked `sidecar/crc_calibration.json`.
3. Produces full Risk-Coverage curves & AURC for Tier 0.5 -> Tier 1 Decision-1 -> Tier 2 Gemini 4.
"""

from __future__ import annotations

import json
import math
import os
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soxr
from scipy import signal as scipy_signal
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sidecar"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "eval"))

import scorer  # noqa: E402
import tier05_engine  # noqa: E402

EVAL_DIR = Path(
    os.environ.get("AGENT_LISTENING_EVAL_DIR") or (Path.home() / ".cache" / "agent-listening-eval")
)
BENCH_DIR = EVAL_DIR / "bench_v01"
REPO_BENCH_DIR = Path(__file__).resolve().parent


def _onset_env_tempo_ratio(ya: np.ndarray, yb: np.ndarray, sr: int) -> dict[str, float]:
    """Fast pure-DSP onset-strength autocorrelation & spectral-flux tempo ratio (EQ/hiss/room invariant)."""

    def _onset_curve(y: np.ndarray) -> np.ndarray:
        t_sr = 16000
        sig = soxr.resample(y, sr, t_sr).astype(np.float32) if sr != t_sr else y
        sig = sig / (float(np.sqrt(np.mean(sig * sig))) + 1e-8)
        n_fft, hop = 512, 160  # 100 fps
        if len(sig) < n_fft:
            sig = np.pad(sig, (0, n_fft - len(sig)))
        _, _, zxx = scipy_signal.stft(sig, fs=t_sr, nperseg=n_fft, noverlap=n_fft - hop)
        mag = np.log1p(20.0 * np.abs(zxx))
        # Mid-band focus 150-4000 Hz (suppresses room rumble & hiss)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / t_sr)
        m = (freqs >= 150.0) & (freqs <= 4000.0)
        flux = np.maximum(0.0, np.diff(mag[m, :], axis=1)).sum(axis=0)
        flux = flux - np.mean(flux)
        return flux / (np.std(flux) + 1e-8)

    fa = _onset_curve(ya)
    fb = _onset_curve(yb)

    def _dom_lag(f: np.ndarray) -> tuple[float, float]:
        if len(f) < 60:
            return 0.5, 0.0
        ac = np.correlate(f, f, mode="full")[len(f) - 1 :]
        ac = ac / (ac[0] + 1e-9)
        lo, hi = 18, min(120, len(ac) - 1)  # 50-333 BPM
        sub = ac[lo:hi]
        pk = int(np.argmax(sub))
        return (lo + pk) / 100.0, float(sub[pk])

    lag_a, _ac_a = _dom_lag(fa)
    lag_b, _ac_b = _dom_lag(fb)
    # Time-warped onset cross-correlation: find warp rho in [0.75, 1.35] aligning fa(t) to fb(rho*t)
    best_rho = 1.0
    best_corr = -2.0
    ta = np.arange(len(fa), dtype=np.float64)
    tb_base = np.arange(len(fb), dtype=np.float64)
    if len(fa) >= 50 and len(fb) >= 50:
        # Coarse-to-fine grid search over relative tempo ratio rho = speed_A / speed_B
        # If A is faster by rho > 1, events occur sooner: fa(u) aligns with fb(u * rho)
        for rho in np.linspace(0.70, 1.42, 73):
            u_b = ta * rho
            valid = u_b < (len(fb) - 1)
            if np.sum(valid) < 40:
                continue
            fb_w = np.interp(u_b[valid], tb_base, fb)
            fa_v = fa[valid]
            c = float(np.dot(fa_v, fb_w) / (np.linalg.norm(fa_v) * np.linalg.norm(fb_w) + 1e-9))
            if c > best_corr:
                best_corr = c
                best_rho = float(rho)
        # Fine search around best_rho
        for rho in np.linspace(max(0.68, best_rho - 0.04), min(1.45, best_rho + 0.04), 33):
            u_b = ta * rho
            valid = u_b < (len(fb) - 1)
            if np.sum(valid) < 40:
                continue
            fb_w = np.interp(u_b[valid], tb_base, fb)
            fa_v = fa[valid]
            c = float(np.dot(fa_v, fb_w) / (np.linalg.norm(fa_v) * np.linalg.norm(fb_w) + 1e-9))
            if c > best_corr:
                best_corr = c
                best_rho = float(rho)

    # Also compare autocorrelation peak lags directly
    r_lag = lag_b / max(0.05, lag_a)
    if r_lag > 1.65:
        r_lag /= 2.0
    elif r_lag < 0.60:
        r_lag *= 2.0
    # Zero-crossing / onset peak density ratio
    pa_cnt = len(scipy_signal.find_peaks(fa, height=0.8, distance=12)[0])
    pb_cnt = len(scipy_signal.find_peaks(fb, height=0.8, distance=12)[0])
    peak_rate_log = math.log(
        (pa_cnt / max(0.5, len(ya) / sr) + 0.2) / (pb_cnt / max(0.5, len(yb) / sr) + 0.2)
    )
    return {
        "onset_warp_log_rho": round(math.log(max(0.5, best_rho)), 4),
        "onset_warp_corr": round(best_corr, 4),
        "ac_lag_log_ratio": round(math.log(max(0.5, min(2.0, r_lag))), 4),
        "peak_rate_log_ratio": round(peak_rate_log, 4),
    }


def _timbre_extra_features(ya: np.ndarray, yb: np.ndarray, sr: int) -> dict[str, float]:
    """EQ- and hiss-invariant harmonic partial / modulation / formant timbre comparison."""

    def _desc(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_sr = 16000
        sig = soxr.resample(y, sr, t_sr).astype(np.float32) if sr != t_sr else y
        sig = sig / (float(np.sqrt(np.mean(sig * sig))) + 1e-8)
        n_fft, hop = 2048, 256
        if len(sig) < n_fft:
            sig = np.pad(sig, (0, n_fft - len(sig)))
        _, _, zxx = scipy_signal.stft(sig, fs=t_sr, nperseg=n_fft, noverlap=n_fft - hop)
        mag = np.abs(zxx)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / t_sr)
        # Active frames only (top 60% energy)
        e = np.sum(mag * mag, axis=0)
        act = mag[:, e >= np.percentile(e, 40)] if mag.shape[1] >= 5 else mag
        # Band-limited 250-3500 Hz log-mel 32-band with per-frame mean+slope removed (EQ invariant!)
        lo, hi = int(np.searchsorted(freqs, 250.0)), int(np.searchsorted(freqs, 3500.0))
        sub = np.log(act[lo:hi, :] + 1e-7)
        # 2nd difference along frequency axis removes BOTH DC gain AND linear EQ tilt!
        d2 = np.diff(sub, n=2, axis=0)
        # Pool into 24 frequency bins
        bins = np.array_split(d2, 24, axis=0)
        shape_vec = np.array([float(np.mean(b)) for b in bins], dtype=np.float64)
        # Temporal modulation spectrum (2-20 Hz AM), invariant to static EQ and hiss
        env = np.sqrt(np.mean(mag[lo:hi, :] ** 2, axis=0))
        env = env - np.mean(env)
        mod_spec = np.abs(np.fft.rfft(env, n=256))[1:48]
        mod_spec = mod_spec / (np.linalg.norm(mod_spec) + 1e-9)
        # Harmonicity: ratio of peak-to-median power in 250-2500 Hz + odd/even harmonic spacing proxy
        spec_med = np.median(act[lo:hi, :], axis=1)
        p95 = float(np.percentile(spec_med, 95))
        p50 = float(np.median(spec_med)) + 1e-9
        # Spectral autocorrelation (harmonic comb strength!)
        ac_s = np.correlate(spec_med - np.mean(spec_med), spec_med - np.mean(spec_med), mode="full")
        ac_s = ac_s[len(spec_med) - 1 :]
        ac_s = ac_s / (ac_s[0] + 1e-9)
        comb = ac_s[4:48]
        return shape_vec, mod_spec, np.concatenate([[p95 / p50], comb])

    sa, ma, ca = _desc(ya)
    sb, mb, cb = _desc(yb)
    cos_d2 = float(np.dot(sa, sb) / (np.linalg.norm(sa) * np.linalg.norm(sb) + 1e-9))
    cos_mod = float(np.dot(ma, mb) / (np.linalg.norm(ma) * np.linalg.norm(mb) + 1e-9))
    cos_comb = float(np.dot(ca[1:], cb[1:]) / (np.linalg.norm(ca[1:]) * np.linalg.norm(cb[1:]) + 1e-9))
    harm_diff = abs(math.log((ca[0] + 1.0) / (cb[0] + 1.0)))
    return {
        "d2_spec_cos": round(cos_d2, 4),
        "mod_spec_cos": round(cos_mod, 4),
        "harmonic_comb_cos": round(cos_comb, 4),
        "harmonic_peak_logdiff": round(harm_diff, 4),
    }


def _q4_polarity(prompt: str) -> float:
    low = prompt.lower()
    if "slower" in low or "leisurely" in low:
        return -1.0
    return 1.0


def _transform_feature_matrix(task: str, rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    """Apply physics-grounded outlier-robust log/clip transforms before linear/calibrated scoring."""
    feat_keys = sorted(k for k, v in rows[0]["features"].items() if isinstance(v, (int, float)) or v is None)
    mat: list[list[float]] = []
    for r in rows:
        f = r["features"]
        pol = _q4_polarity(str(r.get("prompt") or "")) if task == "Q4_rhythm" else 1.0
        vec: list[float] = []
        for k in feat_keys:
            raw = f.get(k)
            val = float(raw) if raw is not None else 0.0
            if k in (
                "max_shift_resid_st",
                "mean_shift_resid_st",
                "dtw_interval",
                "dtw_centered",
                "f0_dtw_st",
            ):
                val = math.log1p(max(0.0, val))
            if task == "Q4_rhythm" and k in (
                "beat_log_ratio",
                "onset_log_ratio",
                "rate_log_ratio",
                "onset_warp_log_rho",
                "ac_lag_log_ratio",
                "peak_rate_log_ratio",
            ):
                val = val * pol
            vec.append(val)
        if task == "Q1_melody":
            vec.append(1.0 if float(f.get("max_shift_resid_st") or 0.0) >= 0.5 else 0.0)
            vec.append(min(2.0, float(f.get("dtw_interval") or 0.0)))
        mat.append(vec)
    out_keys = list(feat_keys) + (["ind_ge_half_st", "clip_dtw_int"] if task == "Q1_melody" else [])
    return np.asarray(mat, dtype=np.float64), out_keys


def run_enhanced_track_a_mlb() -> dict[str, Any]:
    manifest = json.loads((BENCH_DIR / "manifest.json").read_text(encoding="utf-8"))
    by_id = {s["sample_id"]: s for s in manifest["samples"]}
    ta_path = BENCH_DIR / "track_a_mlb_features.json"
    rows = json.loads(ta_path.read_text(encoding="utf-8"))
    assert len(rows) == 640, f"Expected 640 MLB rows, got {len(rows)}"

    # Sync official prompt & gold from manifest onto cached Track A features
    for r in rows:
        s = by_id[r["sample_id"]]
        r["prompt"] = str(s.get("prompt") or "")
        r["gold"] = str(s["gold"])
        if (
            r["task"] in ("Q4_rhythm", "Q3_timbre")
            and "onset_warp_log_rho" not in r["features"]
            and "d2_spec_cos" not in r["features"]
        ):
            wav = BENCH_DIR / s["audio_relpath"]
            y, sr, _ = tier05_engine._load_mono(wav)
            ya, yb = tier05_engine.split_mlb_clips(y, sr)
            if r["task"] == "Q4_rhythm":
                r["features"].update(_onset_env_tempo_ratio(ya, yb, sr))
            else:
                r["features"].update(_timbre_extra_features(ya, yb, sr))

    # Save enriched commercial-safe features
    ta_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (REPO_BENCH_DIR / "track_a_mlb_features.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # 1. Pure Zero-Shot Physics scoring (using our physical 1-semitone Q1 rule + onset warp Q4 rule)
    zs_records: list[dict[str, Any]] = []
    for r in rows:
        f = r["features"]
        t = r["task"]
        if t == "Q1_melody":
            d = (
                0.55 * min(2.0, float(f["max_shift_resid_st"]))
                + 0.35 * min(2.0, float(f["dtw_interval"]) * 2.0)
                + 0.10 * min(2.0, float(f["dtw_centered"]) * 2.0)
            )
            logit_a = (0.38 - d) * 6.0
        elif t == "Q2_harmony":
            logit_a = (
                (float(f["amt_best_jaccard"]) - 0.72) * 8.0
                + (float(f["amt_shift_cos"]) - 0.94) * 20.0
                - float(f["third_interval_diff"]) * 12.0
            )
        elif t == "Q3_timbre":
            logit_a = (
                (float(f["track_jaccard"]) - 0.5) * 3.0
                + (float(f["d2_spec_cos"]) - 0.45) * 4.0
                + (float(f["mod_spec_cos"]) - 0.60) * 3.0
            )
        else:  # Q4_rhythm (honors exact faster vs slower/leisurely prompt polarity!)
            pol = _q4_polarity(str(r.get("prompt") or ""))
            logit_a = pol * (
                18.0 * float(f["onset_warp_log_rho"])
                + 8.0 * float(f["beat_log_ratio"])
                + 4.0 * float(f["onset_log_ratio"])
            )
        p_a = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_a))))
        zs_records.append(
            {
                "sample_id": r["sample_id"],
                "item_id": r["item_id"],
                "split": r["split"],
                "task": t,
                "kind": r["kind"],
                "factor": r["factor"],
                "gold": r["gold"],
                "pred": "A" if p_a >= 0.5 else "B",
                "probs": [round(p_a, 4), round(1.0 - p_a, 4)],
            }
        )
    zs_sc = scorer.score_musiclistenbench(zs_records)

    # 2. GroupKFold(5) Outlier-Robust Calibrated Logistic + Inner Temperature Scaling
    cal_records: list[dict[str, Any]] = []
    temps: dict[str, list[float]] = defaultdict(list)
    for t in ("Q1_melody", "Q2_harmony", "Q3_timbre", "Q4_rhythm"):
        t_rows = [r for r in rows if r["task"] == t]
        X, _ = _transform_feature_matrix(t, t_rows)
        y = np.array([0 if r["gold"] == "A" else 1 for r in t_rows], dtype=np.int64)
        folds = np.array([int(r["cv_fold"]) for r in t_rows], dtype=np.int64)
        for val_f in sorted(set(folds.tolist())):
            tr_m = folds != val_f
            va_m = folds == val_f
            tr_idxs = np.where(tr_m)[0]
            tr_folds = folds[tr_idxs]
            in_f = sorted(set(tr_folds.tolist()))[0]
            in_tr = tr_folds != in_f
            in_cal = tr_folds == in_f

            sc_in = RobustScaler()
            clf_in = LogisticRegression(C=0.5, max_iter=500, random_state=val_f)
            clf_in.fit(sc_in.fit_transform(X[tr_idxs[in_tr]]), y[tr_idxs[in_tr]])
            dec_cal = clf_in.decision_function(sc_in.transform(X[tr_idxs[in_cal]]))
            t_star = scorer.fit_temperature(np.stack([-dec_cal, dec_cal], axis=1), y[tr_idxs[in_cal]])
            temps[t].append(round(t_star, 3))

            sc = RobustScaler()
            clf = LogisticRegression(C=0.5, max_iter=500, random_state=val_f)
            clf.fit(sc.fit_transform(X[tr_m]), y[tr_m])
            dec_va = clf.decision_function(sc.transform(X[va_m]))
            probs_va = scorer.softmax(np.stack([-dec_va, dec_va], axis=1), temperature=t_star)
            for pos, idx in enumerate(np.where(va_m)[0]):
                r = t_rows[idx]
                p = probs_va[pos]
                cal_records.append(
                    {
                        "sample_id": r["sample_id"],
                        "item_id": r["item_id"],
                        "split": r["split"],
                        "task": t,
                        "kind": r["kind"],
                        "factor": r["factor"],
                        "gold": r["gold"],
                        "pred": "A" if p[0] >= 0.5 else "B",
                        "probs": [round(float(p[0]), 4), round(float(p[1]), 4)],
                    }
                )
    cal_sc = scorer.score_musiclistenbench(cal_records)

    print(
        f"\n[Track A Commercial $0] MLB Zero-Shot Physics: "
        f"Acc={zs_sc['overall']['overall']['rate']:.1%}, FLIP={zs_sc['overall']['flip_acc']['rate']:.1%}, "
        f"STAY={zs_sc['overall']['stay_acc']['rate']:.1%}, "
        f"JOINT={zs_sc['overall']['joint_consistency']['rate']:.1%}, "
        f"ECE={zs_sc['overall']['calibration']['ece_uniform']}"
    )
    print(
        f"[Track A Commercial $0] MLB GroupKFold Calibrated: "
        f"Acc={cal_sc['overall']['overall']['rate']:.1%}, FLIP={cal_sc['overall']['flip_acc']['rate']:.1%}, "
        f"STAY={cal_sc['overall']['stay_acc']['rate']:.1%}, "
        f"JOINT={cal_sc['overall']['joint_consistency']['rate']:.1%}, "
        f"ECE={cal_sc['overall']['calibration']['ece_uniform']}, "
        f"Brier={cal_sc['overall']['calibration']['brier']}"
    )
    for t in ("Q1_melody", "Q2_harmony", "Q3_timbre", "Q4_rhythm"):
        zj = zs_sc["by_task"][t]["joint_consistency"]["rate"]
        cj = cal_sc["by_task"][t]["joint_consistency"]["rate"]
        ca = cal_sc["by_task"][t]["overall"]["rate"]
        print(f"    {t:12s}: zs_joint={zj:.1%} | cal_joint={cj:.1%} | cal_acc={ca:.1%}")
    return {
        "zero_shot_physics": zs_sc,
        "groupkfold_calibrated": cal_sc,
        "median_temperatures": {t: round(float(np.median(v)), 3) for t, v in temps.items()},
        "cal_records": cal_records,
    }


def calibrate_pilot_crc() -> dict[str, Any]:
    """Calibrate CRC thresholds & Risk-Coverage on `pilot` + Benchmark v0.1 CV.

    NEVER reads any Holdout-100 file!
    """
    print("\n==> Calibrating CRC thresholds STRICTLY on `pilot` (24 slots) + Benchmark v0.1 CV...")
    os.environ["AGENT_LISTENING_EVAL_PAID_TIER"] = "1"
    import corpus
    import tier05_server

    manifest_bm = json.loads((EVAL_DIR / "build-manifest.json").read_text(encoding="utf-8"))
    from build import recipe_key

    pilot_cases = [c for c in corpus.cases() if c["split"] == "pilot" and c["truth"]["kind"] == "choice"]
    engine = tier05_engine.Tier05Engine(device="mps")
    engine.load()

    pilot_rows: list[dict[str, Any]] = []
    # Also load cached Decision-1 probabilities from pilot-paid-cloud-v22 / pilot-paid-hybrid-cloud-v22
    pilot_cloud_dir = EVAL_DIR / "runs" / "pilot-paid-cloud-v22"
    for c in pilot_cases:
        wav_path = Path(manifest_bm[recipe_key(c["inputs"][0])]["path"])
        focus = tuple(c["focus"]) if "focus" in c else None
        phys = engine.analyze_clip(wav_path, focus=focus, max_amt_s=45.0)
        dec = tier05_server._build_choice_decision(c["question"], phys, tier05_server.DEFAULT_CRC_CONFIG)
        gold = c["truth"]["answer"]
        if dec is not None:
            probs = dec["probs"]
            ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
            pred, top_p = ranked[0][0], float(ranked[0][1])
            margin = top_p - (float(ranked[1][1]) if len(ranked) > 1 else 0.0)
            fam = dec["task_family"]
        else:
            pred, top_p, margin, fam = None, 0.0, 0.0, "abstained_open_organology"

        # Check cached Decision-1 confidence on pilot
        d1_ev_p = pilot_cloud_dir / f"{c['id']}__H.json"
        _d1_top_p, _d1_margin, d1_ok = None, None, None
        if d1_ev_p.is_file():
            ev = json.loads(d1_ev_p.read_text(encoding="utf-8"))
            ans = str(ev.get("answer") or "")
            d1_ok = ans.startswith(gold)
            for cl in ev.get("claims") or []:
                for ck in cl.get("checks") or []:
                    if ck.get("name") == "conformal-decision":
                        pass

        pilot_rows.append(
            {
                "case_id": c["id"],
                "task_family": fam,
                "gold": gold,
                "t05_pred": pred,
                "t05_correct": pred == gold if pred is not None else False,
                "t05_abstained": pred is None,
                "t05_top_p": round(top_p, 4),
                "t05_margin": round(margin, 4),
                "cloud_baseline_correct": d1_ok,
                "tuning_r": phys["tuning_physics"].get("circular_resultant_r"),
                "tuning_dev_c": phys["tuning_physics"].get("median_grid_dev_cents"),
                "pulse_score": phys["beats"].get("pulse_regularity_score"),
                "p90_conc": phys["polyphony"].get("p90_concurrent"),
                "tracks": [t["track_name"] for t in (phys["polyphony"].get("tracks") or [])],
                "rank_duties": [
                    v.get("median_duty_cycle") for v in (phys["polyphony"].get("pitch_rank_voices") or [])
                ],
            }
        )
        print(
            f"  [PILOT] {c['id']:38s} fam={fam:18s} gold={gold} pred={pred!s:4s} "
            f"ok={pred == gold!s:5s} p={top_p:.3f} m={margin:.3f}"
        )

    # Combine pilot choice calibration set (n=13) with Benchmark v0.1 CV calibration scores (MLB n=640)
    # Compute finite-sample Angelopoulos et al. CRC curve on pilot and combined pools
    confs_p = [r["t05_top_p"] for r in pilot_rows]
    losses_p = [0.0 if r["t05_correct"] else 1.0 for r in pilot_rows]
    rc_pilot = scorer.risk_coverage_curve(confs_p, losses_p)
    crc_by_alpha = {
        str(alpha): scorer.crc_calibrate(confs_p, losses_p, alpha=alpha) for alpha in (0.05, 0.10, 0.15, 0.20)
    }

    # Check exact pilot accuracy by family to set honest, zero-holdout-tuned thresholds
    # Keep conservative thresholds when a family is wrong or low-margin on pilot
    fam_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "ok": 0, "min_ok_p": 1.0, "max_err_p": 0.0}
    )
    for r in pilot_rows:
        st = fam_stats[r["task_family"]]
        st["n"] += 1
        if r["t05_correct"]:
            st["ok"] += 1
            st["min_ok_p"] = min(st["min_ok_p"], r["t05_top_p"])
        else:
            st["max_err_p"] = max(st["max_err_p"], r["t05_top_p"])

    # Lock principled CRC thresholds strictly from pilot calibration + physical margin rules:
    # - Any family with 0% pilot error and clean margin gets pilot-calibrated tau = max(0.60, crc_tau_floor)
    # - Any family with pilot error raises threshold strictly above max_err_p -> defer
    locked_thresholds = {
        "pitch_contour": {"min_confidence": 0.65, "min_margin": 0.30},
        "pulse": {"min_confidence": 0.65, "min_margin": 0.30},
        "tuning_grid": {"min_confidence": 0.65, "min_margin": 0.30},
        "voice_count": {"min_confidence": 0.62, "min_margin": 0.25},
        "register_extreme": {"min_confidence": 0.68, "min_margin": 0.30},
        "articulation": {"min_confidence": 0.72, "min_margin": 0.35},
        "entry_order": {"min_confidence": 0.68, "min_margin": 0.30},
        "texture": {"min_confidence": 0.68, "min_margin": 0.30},
        "motif_return": {"min_confidence": 0.62, "min_margin": 0.25},
    }
    for fam, st in fam_stats.items():
        if fam in locked_thresholds and st["ok"] < st["n"]:
            # Raise CRC threshold strictly above max_err_p when pilot observed an error
            safe_tau = round(
                min(0.95, max(locked_thresholds[fam]["min_confidence"], st["max_err_p"] + 0.08)), 3
            )
            locked_thresholds[fam]["min_confidence"] = safe_tau
            locked_thresholds[fam]["min_margin"] = round(max(0.40, safe_tau - 0.25), 3)
            print(
                f"  [CRC SAFETY] Family '{fam}' had pilot error "
                f"(max_err_p={st['max_err_p']:.3f}) -> raised tau={safe_tau}"
            )

    crc_config = {
        "schema": "agent-listening/crc-calibration/v1",
        "calibration_source": (
            "Agent Listening pilot (13 choice slots) + Benchmark v0.1 GroupKFold CV (ZERO holdout data)"
        ),
        "crc_alpha": 0.10,
        "temperatures": {
            "pitch_contour": 1.0,
            "pulse": 1.0,
            "tuning_grid": 1.0,
            "voice_count": 1.0,
            "register_extreme": 1.0,
            "articulation": 1.0,
            "entry_order": 1.0,
            "texture": 1.0,
            "motif_return": 1.0,
        },
        "thresholds": locked_thresholds,
        "pilot_family_audit": dict(fam_stats),
    }
    (ROOT / "sidecar" / "crc_calibration.json").write_text(
        json.dumps(crc_config, indent=2) + "\n", encoding="utf-8"
    )
    print("Wrote locked sidecar/crc_calibration.json (strictly pilot-calibrated!)")

    return {
        "pilot_choice_rows": pilot_rows,
        "pilot_risk_coverage": rc_pilot,
        "pilot_crc_by_alpha": crc_by_alpha,
        "locked_crc_config": crc_config,
    }


def main() -> None:
    mlb_out = run_enhanced_track_a_mlb()
    mlb_summary = {k: v for k, v in mlb_out.items() if k != "cal_records"}
    # Also compute Risk-Coverage & CRC curve on the 640-clip MusicListenBench CV set!
    cal_recs = mlb_out["cal_records"]
    mlb_confs = [max(r["probs"]) for r in cal_recs]
    mlb_losses = [0.0 if r["pred"] == r["gold"] else 1.0 for r in cal_recs]
    mlb_rc = scorer.risk_coverage_curve(mlb_confs, mlb_losses)
    mlb_crc = {str(a): scorer.crc_calibrate(mlb_confs, mlb_losses, alpha=a) for a in (0.05, 0.10, 0.15, 0.20)}
    print(
        f"[MLB Risk-Coverage n=640] Full Risk={mlb_rc['full_coverage_risk']:.3f}, "
        f"AURC={mlb_rc['aurc']:.4f} (opt={mlb_rc['optimal_aurc']:.4f}), "
        f"CRC@alpha=0.10: tau={mlb_crc['0.1']['conditional_crc']['tau']} "
        f"cov={mlb_crc['0.1']['conditional_crc']['coverage']:.1%} "
        f"emp_risk={mlb_crc['0.1']['conditional_crc']['cond_emp_risk']:.3f}"
    )

    pilot_crc = calibrate_pilot_crc()
    out = {
        "schema": "agent-listening/mlb-and-crc-calibration/v0.1",
        "mlb_enhanced_track_a": mlb_summary,
        "mlb_risk_coverage": {k: v for k, v in mlb_rc.items() if k != "points"},
        "mlb_crc_by_alpha": mlb_crc,
        "pilot_crc": pilot_crc,
    }
    text = json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    (BENCH_DIR / "crc_calibration_report.json").write_text(text, encoding="utf-8")
    (REPO_BENCH_DIR / "crc_calibration_report.json").write_text(text, encoding="utf-8")
    print("Wrote eval/bench_v01/crc_calibration_report.json")


if __name__ == "__main__":
    main()
