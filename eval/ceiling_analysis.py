# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "soundfile>=0.12,<0.14", "scipy>=1.13,<2"]
# ///
"""Quantitative ceiling, SDT d'/c, 16 Kbps mono codec loopback, and latency/cost report.

Separates achieved engineering gains from physical ERB masking and 16 Kbps mono codec limits.
Usage: uv run --with scipy eval/ceiling_analysis.py --run holdout-v2 --baseline holdout-1 --split holdout
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
import corpus
from build import EVAL_DIR, recipe_key
from score import PRICE_PER_M, calls, median_ci, score_case, wilson


def _inv_norm_cdf(p: float) -> float:
    """Acklam rational approximation to standard normal quantile Phi^{-1}(p)."""
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    pl, ph = 0.02425, 1.0 - 0.02425
    if p < pl:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= ph:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def sdt_stats(hits: int, n_signal: int, fas: int, n_noise: int) -> dict[str, float | int | None]:
    """Hautus (1995) log-linear SDT d', criterion c, and equivalent 2AFC d'."""
    if n_signal == 0 or n_noise == 0:
        return {"d_prime": None, "criterion_c": None, "hit_rate": None, "fa_rate": None}
    hr = (hits + 0.5) / (n_signal + 1.0)
    far = (fas + 0.5) / (n_noise + 1.0)
    zh, zf = _inv_norm_cdf(hr), _inv_norm_cdf(far)
    dp = zh - zf
    crit = -0.5 * (zh + zf)
    return {
        "hits": hits,
        "n_signal": n_signal,
        "fas": fas,
        "n_noise": n_noise,
        "hit_rate_raw": round(hits / n_signal, 3),
        "fa_rate_raw": round(fas / n_noise, 3),
        "d_prime": round(dp, 3),
        "d_prime_2afc": round(dp / math.sqrt(2.0), 3),
        "criterion_c": round(crit, 3),
    }


def opus_16k_loopback(wav_path: Path, tmp_dir: Path) -> tuple[np.ndarray, int]:
    """Encode wav to 16 Kbps mono Opus and decode back to 16 kHz mono WAV."""
    opus_path = tmp_dir / f"{wav_path.stem}.opus"
    dec_path = tmp_dir / f"{wav_path.stem}.dec.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(wav_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libopus",
            "-b:a",
            "16k",
            str(opus_path),
        ],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(opus_path), "-ar", "16000", "-ac", "1", str(dec_path)],
        check=True,
    )
    arr, sr = sf.read(str(dec_path), dtype="float64")
    return np.asarray(arr, dtype=np.float64), int(sr)


def codec_survival(a_wav: Path, b_wav: Path, region: list[float], tmp_dir: Path) -> dict[str, float]:
    """Compare raw residual vs 16 Kbps mono Opus loopback residual inside the edited region."""
    a_raw, sr_raw = sf.read(str(a_wav), dtype="float64", always_2d=True)
    b_raw, _ = sf.read(str(b_wav), dtype="float64", always_2d=True)
    a_m = a_raw.mean(axis=1)
    b_m = b_raw.mean(axis=1)
    lo, hi = int(region[0] * sr_raw), min(a_m.size, b_m.size, int(region[1] * sr_raw))
    raw_sig_pwr = float(np.mean(a_m[lo:hi] ** 2)) + 1e-30
    raw_diff_pwr = float(np.mean((b_m[lo:hi] - a_m[lo:hi]) ** 2)) + 1e-30
    raw_res_db = 10.0 * math.log10(raw_diff_pwr / raw_sig_pwr)

    a_cod, sr_c = opus_16k_loopback(a_wav, tmp_dir)
    b_cod, _ = opus_16k_loopback(b_wav, tmp_dir)
    n_c = min(a_cod.size, b_cod.size)
    lo_c, hi_c = int(region[0] * sr_c), min(n_c, int(region[1] * sr_c))
    # Estimate codec self-noise outside edited region (unchanged portion)
    mask_out = np.ones(n_c, dtype=bool)
    mask_out[max(0, lo_c - sr_c) : min(n_c, hi_c + sr_c)] = False
    cod_out_diff = float(np.mean((b_cod[mask_out] - a_cod[mask_out]) ** 2)) if np.any(mask_out) else 1e-12
    cod_in_diff = float(np.mean((b_cod[lo_c:hi_c] - a_cod[lo_c:hi_c]) ** 2)) + 1e-30
    cod_sig_pwr = float(np.mean(a_cod[lo_c:hi_c] ** 2)) + 1e-30
    cod_res_db = 10.0 * math.log10(cod_in_diff / cod_sig_pwr)
    cod_snr_above_codec_noise_db = 10.0 * math.log10(cod_in_diff / max(cod_out_diff, 1e-30))

    # Spectral 1/3-oct delta preservation after 16 Kbps Opus
    def _band_delta(x: np.ndarray, y: np.ndarray, sr: int) -> float:
        nfft = min(8192, max(256, 1 << (x.size.bit_length() - 1)))
        pa = np.abs(np.fft.rfft(x * np.hanning(x.size), nfft)) ** 2
        pb = np.abs(np.fft.rfft(y * np.hanning(y.size), nfft)) ** 2
        fr = np.fft.rfftfreq(nfft, 1.0 / sr)
        fmax = min(7500.0, sr / 2.0)
        nb = max(4, int(3 * math.log2(fmax / 60.0)))
        edges = 60.0 * 2.0 ** (np.arange(nb + 1) / 3.0)
        diffs = []
        for i in range(nb):
            m = (fr >= edges[i]) & (fr < edges[i + 1])
            if np.any(m):
                ea, eb = float(pa[m].sum()), float(pb[m].sum())
                if max(ea, eb) > max(float(pa.max()), float(pb.max())) * 1e-4:
                    diffs.append(abs(10.0 * math.log10(max(eb, 1e-30) / max(ea, 1e-30))))
        return max(diffs) if diffs else 0.0

    raw_peak_band_db = _band_delta(a_m[lo:hi], b_m[lo:hi], sr_raw)
    cod_peak_band_db = _band_delta(a_cod[lo_c:hi_c], b_cod[lo_c:hi_c], sr_c)
    return {
        "raw_res_db": round(raw_res_db, 1),
        "opus16k_res_db": round(cod_res_db, 1),
        "opus16k_snr_over_codec_noise_db": round(cod_snr_above_codec_noise_db, 1),
        "raw_peak_3oct_db": round(raw_peak_band_db, 1),
        "opus16k_peak_3oct_db": round(cod_peak_band_db, 1),
    }


def summarize_run(run_dir: Path, split: str, manifest: dict, run_codec: bool) -> dict:
    change_rows: list[dict] = []
    null_rows: list[dict] = []
    cb_rows: list[dict] = []
    choice_rows: list[dict] = []
    wall_compare: list[float] = []
    wall_all: list[float] = []
    wall_by_task: dict[str, list[float]] = defaultdict(list)
    total_calls = 0
    in_tok = 0
    out_tok = 0

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        for case in corpus.cases():
            if split != "all" and case["split"] != split:
                continue
            truth = case["truth"]
            for cond in case["conditions"]:
                ev_path = run_dir / f"{case['id']}__{cond}.json"
                log_path = ev_path.with_suffix(".log.json")
                if not ev_path.exists():
                    continue
                ev = json.loads(ev_path.read_text())
                sc = score_case(ev, truth)
                total_calls += calls(ev)
                usage = (ev.get("producer") or {}).get("usage") or {}
                in_tok += int(usage.get("input_tokens") or 0)
                out_tok += int(usage.get("output_tokens") or 0) + int(usage.get("thought_tokens") or 0)
                if log_path.exists():
                    w = float(json.loads(log_path.read_text()).get("wall_s") or 0.0)
                    wall_all.append(w)
                    wall_by_task[case["task"]].append(w)
                    if case["task"] == "compare":
                        wall_compare.append(w)

                erb_max = None
                for m in ev.get("measurements", []):
                    if m.get("kind") == "signal-difference":
                        erb = m.get("result", {}).get("erb") or {}
                        if "max_margin_db" in erb:
                            erb_max = erb["max_margin_db"]

                if truth["kind"] == "choice" and cond == "H":
                    conformal_p: float | None = None
                    atomic_ps: list[float] = []
                    for c_item in ev.get("claims", []):
                        if c_item.get("origin") != "model":
                            continue
                        for chk in c_item.get("checks", []):
                            cname = chk.get("name")
                            detail = str(chk.get("detail") or "")
                            if cname == "conformal-selective" and "p=" in detail:
                                with contextlib.suppress(ValueError):
                                    p_c = float(detail.split("p=", 1)[1].split(",")[0].rstrip(")"))
                                    conformal_p = p_c if conformal_p is None else max(conformal_p, p_c)
                            elif cname == "atomic-decision-check" and "p_audio=" in detail:
                                with contextlib.suppress(ValueError):
                                    p_a = float(detail.split("p_audio=", 1)[1].split(",")[0].split()[0])
                                    atomic_ps.append(p_a)
                    if conformal_p is not None:
                        conf_val = conformal_p
                        conf_src = "conformal-selective"
                    elif atomic_ps:
                        conf_val = sum(atomic_ps) / len(atomic_ps)
                        conf_src = "atomic-decision-check"
                    else:
                        conf_map = {"high": 0.70, "medium": 0.50, "low": 0.30}
                        m_confs = [
                            conf_map.get(str(c_item.get("confidence")), 0.30)
                            for c_item in ev.get("claims", [])
                            if c_item.get("origin") == "model"
                        ]
                        conf_val = (sum(m_confs) / len(m_confs)) if m_confs else 0.30
                        conf_src = "model-self-report"
                    choice_rows.append(
                        {
                            "case": case["id"],
                            "family": (
                                case["id"].rsplit("-ask-", 1)[-1]
                                if "-ask-" in case["id"]
                                else case["id"].split("-")[0]
                            ),
                            "expected": truth["answer"],
                            "predicted": sc["letter"] or "NONE",
                            "correct": bool(sc["correct"]),
                            "confidence": round(conf_val, 3),
                            "confidence_source": conf_src,
                        }
                    )
                elif truth["kind"] == "change" and cond == "H":
                    entry: dict = {
                        "case": case["id"],
                        "change": truth["change"],
                        "detected": sc["detected"],
                        "detected_with_follow_up": sc["detected_with_follow_up"],
                        "located_any_aspect": sc["located_any_aspect"],
                        "erb_margin_db": erb_max,
                        "calls": calls(ev),
                    }
                    if run_codec:
                        paths = [Path(manifest[recipe_key(r)]["path"]) for r in case["inputs"]]
                        entry["codec_16k"] = codec_survival(paths[0], paths[1], truth["regions"][0], tmp_dir)
                    change_rows.append(entry)
                elif truth["kind"] == "change" and cond == "CB":
                    cb_rows.append({"case": case["id"], "order_consistent": sc["order_consistent"]})
                elif truth["kind"] == "null" and cond in ("H", "MC"):
                    null_rows.append(
                        {
                            "case": case["id"],
                            "cond": cond,
                            "uncontradicted": sc["uncontradicted"],
                            "hallucinated": sc["hallucinated"],
                            "erb_margin_db": erb_max,
                        }
                    )

    n_sig = len(change_rows)
    hits = sum(r["detected"] for r in change_rows)
    n_noise = len(null_rows)
    fas_surviving = sum(r["uncontradicted"] > 0 for r in null_rows)
    fas_raw = sum(r["hallucinated"] for r in null_rows)

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in change_rows:
        by_cat[r["change"]].append(r)
    cat_curve = {}
    for cat, items in sorted(by_cat.items()):
        k_cat = sum(x["detected"] for x in items)
        n_cat = len(items)
        sdt_c = sdt_stats(k_cat, n_cat, fas_surviving, max(1, n_noise))
        cat_entry: dict = {
            "detection": wilson(k_cat, n_cat),
            "d_prime": sdt_c["d_prime"],
            "d_prime_2afc": sdt_c["d_prime_2afc"],
            "median_erb_margin_db": round(
                statistics.median([x["erb_margin_db"] for x in items if x["erb_margin_db"] is not None]), 1
            )
            if any(x["erb_margin_db"] is not None for x in items)
            else None,
        }
        if run_codec:
            cat_entry["median_opus16k_snr_db"] = round(
                statistics.median([x["codec_16k"]["opus16k_snr_over_codec_noise_db"] for x in items]), 1
            )
            cat_entry["median_raw_3oct_db"] = round(
                statistics.median([x["codec_16k"]["raw_peak_3oct_db"] for x in items]), 1
            )
            cat_entry["median_opus16k_3oct_db"] = round(
                statistics.median([x["codec_16k"]["opus16k_peak_3oct_db"] for x in items]), 1
            )
        cat_curve[cat] = cat_entry

    # Choice confusion matrix, per-family breakdown, and selective-prediction risk-coverage curve
    conf_matrix: dict[str, dict[str, int]] = {}
    by_choice_fam: dict[str, list[dict]] = defaultdict(list)
    for r in choice_rows:
        row_m = conf_matrix.setdefault(r["expected"], {})
        row_m[r["predicted"]] = row_m.get(r["predicted"], 0) + 1
        by_choice_fam[r["family"]].append(r)
    choice_by_family = {
        fam: wilson(sum(x["correct"] for x in items), len(items))
        for fam, items in sorted(by_choice_fam.items())
    }
    articulation_loopback: list[dict] = []
    if run_codec:
        with tempfile.TemporaryDirectory() as td_art:
            tmp_art = Path(td_art)
            for case in corpus.cases():
                if (split != "all" and case["split"] != split) or not case["id"].endswith(
                    "-investigate-articulation"
                ):
                    continue
                rec = case["inputs"][0]
                edit_path = Path(manifest[recipe_key(rec)]["path"])
                orig_key = recipe_key({"op": "bach10-mix", "piece": rec["piece"]})
                if orig_key in manifest:
                    orig_path = Path(manifest[orig_key]["path"])
                    articulation_loopback.append(
                        {
                            "case": case["id"],
                            "instrument": rec.get("instrument"),
                            "span": rec.get("span"),
                            **codec_survival(orig_path, edit_path, rec["span"], tmp_art),
                        }
                    )
    risk_coverage: list[dict[str, float | int]] = []
    selective_breakdown: dict[str, dict[str, float | int]] = {}
    if choice_rows:
        for thresh in (0.0, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75):
            cov = [r for r in choice_rows if r["confidence"] >= thresh]
            n_cov = len(cov)
            acc = (sum(r["correct"] for r in cov) / n_cov) if n_cov else 0.0
            risk_coverage.append(
                {
                    "threshold": thresh,
                    "covered": n_cov,
                    "total": len(choice_rows),
                    "coverage": round(n_cov / len(choice_rows), 3),
                    "accuracy": round(acc, 3),
                    "risk": round(1.0 - acc, 3) if n_cov else 0.0,
                }
            )
        for src_key in ("conformal-selective", "atomic-decision-check", "model-self-report"):
            sub = [r for r in choice_rows if r.get("confidence_source") == src_key]
            if sub:
                acc_s = sum(r["correct"] for r in sub) / len(sub)
                selective_breakdown[src_key] = {
                    "covered": len(sub),
                    "total": len(choice_rows),
                    "coverage": round(len(sub) / len(choice_rows), 3),
                    "accuracy": round(acc_s, 3),
                    "risk": round(1.0 - acc_s, 3),
                }

    cb_flags = [f for r in cb_rows for f in r["order_consistent"]]
    usd = in_tok / 1e6 * PRICE_PER_M["input"] + out_tok / 1e6 * PRICE_PER_M["output"]
    return {
        "run": run_dir.name,
        "split": split,
        "change_detection": wilson(hits, n_sig),
        "sdt_surviving": sdt_stats(hits, n_sig, fas_surviving, n_noise),
        "sdt_raw": sdt_stats(hits, n_sig, fas_raw, n_noise),
        "counterbalance_order_consistency": wilson(sum(cb_flags), len(cb_flags)),
        "per_category_2afc_curve": cat_curve,
        "choice_confusion_matrix": conf_matrix,
        "choice_by_family": choice_by_family,
        "choice_risk_coverage": risk_coverage,
        "choice_selective_breakdown": selective_breakdown,
        "bach10_articulation_opus16k_loopback": articulation_loopback,
        "missed_cases": [r for r in change_rows if not r["detected"]],
        "null_cases": null_rows,
        "cost": {
            "total_model_calls": total_calls,
            "input_tokens": in_tok,
            "output_plus_thought_tokens": out_tok,
            "estimated_usd": round(usd, 3),
            "wall_compare_s": median_ci(wall_compare),
            "wall_all_s": median_ci(wall_all),
            "wall_by_task_s": {t: median_ci(ws) for t, ws in sorted(wall_by_task.items())},
        },
        "per_case_change": change_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--baseline", default="")
    parser.add_argument("--split", default="holdout")
    parser.add_argument("--no-codec", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((EVAL_DIR / "build-manifest.json").read_text())
    out: dict = {
        "current": summarize_run(EVAL_DIR / "runs" / args.run, args.split, manifest, not args.no_codec)
    }
    if args.baseline:
        out["baseline"] = summarize_run(EVAL_DIR / "runs" / args.baseline, args.split, manifest, False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
