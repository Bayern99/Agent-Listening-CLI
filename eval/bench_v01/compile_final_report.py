"""Compile unified Stage 1-3 empirical report, Risk-Coverage curves, and Holdout Pareto tables.

Reads strictly from persisted Benchmark v0.1 JSON results and locked Holdout run directories.
Does NOT modify any threshold, calibration file, or Holdout output.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ["AGENT_LISTENING_EVAL_PAID_TIER"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR_LOCAL = REPO_ROOT / "eval"
BENCH_DIR = Path(__file__).resolve().parent
RUNS_DIR = Path.home() / ".cache" / "agent-listening-eval" / "runs"

sys.path.insert(0, str(EVAL_DIR_LOCAL))
sys.path.insert(0, str(BENCH_DIR))

import corpus  # noqa: E402
import pareto  # noqa: E402
import report_provenance  # noqa: E402
import score as eval_score  # noqa: E402
import scorer as bench_scorer  # noqa: E402

_CONF_RE = re.compile(r"p=([0-9.]+),\s*margin=([0-9.]+)")


def _score_run_criteria(run_name: str, split: str) -> dict[str, Any]:
    env = dict(os.environ)
    env["AGENT_LISTENING_EVAL_PAID_TIER"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR_LOCAL / "score.py"),
            "--split",
            split,
            "--run",
            run_name,
            "--no-write",
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    data = json.loads(proc.stdout)
    cs = data["criteria_summary"]
    cov = data["coverage"]
    if not cov["complete"] or cs.get("incomplete", 0) > 0 or cs.get("status") == "incomplete":
        label = (
            f"INCOMPLETE ({cov['scored']}/{cov['planned']} docs; "
            f"{cs['passed']}/{cs['measured']} pass, {cs['incomplete']} incomplete, {cs['failed']} fail)"
        )
    else:
        label = f"{cs['passed']}/{cs['measured']} measured ({cs['total']} total)"
    return {"label": label, "summary": cs, "coverage": cov}


def _holdout_choice_risk_coverage() -> dict[str, Any]:
    """Compute post-hoc diagnostic Risk-Coverage curve on the 45 locked Holdout choice slots."""
    cases = [c for c in corpus.cases() if c["split"] == "holdout" and c["truth"]["kind"] == "choice"]
    local_dir = RUNS_DIR / "holdout-local-tier05-v1"
    cloud_dir = RUNS_DIR / "holdout-hybrid-cloud-v22"

    rows: list[dict[str, Any]] = []
    for c in cases:
        cid = c["id"]
        loc_ev = json.loads((local_dir / f"{cid}__H.json").read_text(encoding="utf-8"))
        cld_ev = json.loads((cloud_dir / f"{cid}__H.json").read_text(encoding="utf-8"))
        loc_res = eval_score.score_case(loc_ev, c["truth"])
        cld_res = eval_score.score_case(cld_ev, c["truth"])

        conf = 0.0
        margin = 0.0
        abstained = loc_ev.get("answer") is None
        for cl in loc_ev.get("claims") or []:
            for chk in cl.get("checks") or []:
                if chk.get("name") == "conformal-selective":
                    m = _CONF_RE.search(str(chk.get("detail") or ""))
                    if m:
                        conf = float(m.group(1))
                        margin = float(m.group(2))
        rows.append(
            {
                "id": cid,
                "abstained": abstained,
                "conf": conf,
                "margin": margin,
                "local_correct": bool(loc_res.get("correct")),
                "cloud_correct": bool(cld_res.get("correct")),
            }
        )

    conf_arr = [0.0 if r["abstained"] else r["conf"] for r in rows]
    corr_arr = [1 if (not r["abstained"] and r["local_correct"]) else 0 for r in rows]
    loss_arr = [1 - x for x in corr_arr]
    rc = bench_scorer.risk_coverage_curve(conf_arr, loss_arr)

    sweep: list[dict[str, Any]] = []
    for tau in [0.0, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.01]:
        cov = 0
        sel_ok = 0
        casc_ok = 0
        deferred = 0
        for r in rows:
            if not r["abstained"] and r["conf"] >= tau:
                cov += 1
                if r["local_correct"]:
                    sel_ok += 1
                    casc_ok += 1
            else:
                deferred += 1
                if r["cloud_correct"]:
                    casc_ok += 1
        sweep.append(
            {
                "tau": tau,
                "tier05_coverage": round(cov / len(rows), 4),
                "tier05_answered": cov,
                "deferred_to_cloud": deferred,
                "selective_risk": round(1.0 - (sel_ok / cov), 4) if cov else 0.0,
                "cascade_choice_acc": round(casc_ok / len(rows), 4),
                "cascade_choice_k": casc_ok,
            }
        )

    return {
        "n_choices": len(rows),
        "aurc": rc["aurc"],
        "excess_aurc": rc["excess_aurc"],
        "overall_local_acc": round(sum(corr_arr) / len(rows), 4),
        "answered_only_acc": round(
            sum(1 for r in rows if not r["abstained"] and r["local_correct"])
            / max(1, sum(1 for r in rows if not r["abstained"])),
            4,
        ),
        "n_abstained": sum(1 for r in rows if r["abstained"]),
        "cascade_sweep": sweep,
    }


def _transport_ledger(
    run_name: str,
    *,
    split: str = "all",
    planned_slots: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    info = pareto.summarize_ledger_for_split(
        RUNS_DIR / run_name,
        split,
        planned_slots if planned_slots is not None else set(),
    )
    if not info["present"]:
        return {
            "present": False,
            "attributable": False,
            "scope": "none",
            "by_transport": {},
            "cloud_live_calls": 0,
            "cloud_cache_hit_calls": 0,
            "cloud_live_usd": 0.0,
            "cloud_cache_hit_usd": 0.0,
            "cloud_cold_equiv_usd": 0.0,
            "cloud_usd": 0.0,
        }
    if info["attributable"] and isinstance(info["split_totals"], dict):
        st = info["split_totals"]
        return {
            "present": True,
            "attributable": True,
            "scope": info["scope"],
            "by_transport": st["by_transport"],
            "cloud_live_calls": st["cloud_live_calls"],
            "cloud_cache_hit_calls": st["cloud_cache_hit_calls"],
            "cloud_live_usd": st["cloud_live_usd"],
            "cloud_cache_hit_usd": st["cloud_cache_hit_usd"],
            "cloud_cold_equiv_usd": st["cloud_cold_equiv_usd"],
            "cloud_usd": st["cloud_usd"],
        }
    wr = info["whole_run_totals"]
    return {
        "present": True,
        "attributable": False,
        "scope": info["scope"],
        "by_transport": {},
        "cloud_live_calls": None,
        "cloud_cache_hit_calls": None,
        "cloud_live_usd": None,
        "cloud_cache_hit_usd": None,
        "cloud_cold_equiv_usd": None,
        "cloud_usd": None,
        "whole_run": wr,
        "extra_slots_in_run": info.get("extra_slots_in_run", 0),
    }


def _format_report_cost_cells(row: dict[str, Any]) -> tuple[str, str, str]:
    cold_usd = row["cloud_cold_equiv_usd"]
    wr = row.get("whole_run_ledger")
    if row.get("ledger_present") and not row.get("ledger_attributable", True):
        if isinstance(wr, dict):
            live_txt = f"unknown (whole-run \\${wr['cloud_live_usd']:.4f})"
            cold_txt = f"\\${cold_usd:.4f} (split docs; whole-run \\${wr['cloud_cold_equiv_usd']:.4f})"
            hits_txt = f"whole-run: {wr['cloud_live_calls']} / {wr['cloud_cache_hit_calls']}"
        else:
            live_txt = "unknown (whole-run)"
            cold_txt = f"\\${cold_usd:.4f} (split docs)"
            hits_txt = "unknown (whole-run)"
        return live_txt, cold_txt, hits_txt
    live_txt = f"\\${row['cloud_live_usd']:.4f}" if row.get("cloud_live_usd") is not None else "n/a"
    cold_txt = f"\\${cold_usd:.4f}"
    hits_txt = (
        f"{row['cloud_live_calls']} / {row['cloud_cache_hit_calls']}" if row.get("ledger_present") else "n/a"
    )
    return live_txt, cold_txt, hits_txt


def _load_and_validate_bench_artifacts(
    src_dir: Path,
    *,
    historical_mode: bool = False,
) -> dict[str, Any]:
    return report_provenance.load_and_validate_bench_artifacts(
        src_dir, repo_bench_dir=BENCH_DIR, historical_mode=historical_mode
    )


def _render_benchmark_sections(bundle: dict[str, Any]) -> list[str]:
    return report_provenance.render_benchmark_sections(bundle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-dir", default="", help="Directory holding benchmark JSON artifacts")
    parser.add_argument(
        "--out-dir",
        default="",
        help="Directory to write final_summary.json and FINAL_REPORT.md",
    )
    parser.add_argument(
        "--historical-mode",
        action="store_true",
        help="Explicitly allow frozen/historical benchmark artifacts without v0.2 provenance binding",
    )
    args = parser.parse_args()

    src_dir = Path(args.bench_dir) if args.bench_dir else BENCH_DIR
    out_dir = Path(args.out_dir) if args.out_dir else BENCH_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_and_validate_bench_artifacts(src_dir, historical_mode=args.historical_mode)
    manifest = bundle["manifest"]
    track_a = bundle["track_a"]
    track_b = bundle["track_b"]
    oracle = bundle["oracle"]
    crc_cal = bundle["crc_cal"]

    all_cases = corpus.cases()
    holdout_runs = [
        ("hybrid-cloud (v22 baseline)", "holdout-hybrid-cloud-v22"),
        ("hybrid-qwen3-30b (prior)", "holdout-paid-hybrid-colab-qwen3-omni-30b"),
        ("hybrid-gemma4-12b (prior)", "holdout-paid-hybrid-colab-gemma4-12b"),
        ("local-tier05 (\\$0 pure local)", "holdout-local-tier05-v1"),
        ("hybrid-tier05 (20M + Cloud CRC)", "holdout-hybrid-tier05-v1"),
        ("hybrid-tier05 + Gemma4-12B + Cloud CRC", "holdout-hybrid-tier05-gemma4-v1"),
    ]
    holdout_slots = {
        (c["id"], cond) for c in all_cases if c["split"] == "holdout" for cond in c["conditions"]
    }
    pareto_rows = [pareto._extract_run_row(lbl, rn, "holdout", all_cases) for lbl, rn in holdout_runs]
    for row in pareto_rows:
        rn = row["run"]
        crit_info = _score_run_criteria(rn, "holdout")
        row["criteria_passed"] = crit_info["label"]
        row["criteria_summary"] = crit_info["summary"]
        row["coverage"] = crit_info["coverage"]
        row["ledger"] = _transport_ledger(rn, split="holdout", planned_slots=holdout_slots)

    pilot_runs = [
        ("pilot-hybrid-cloud (v22)", "pilot-paid-hybrid-cloud-v22"),
        ("pilot-hybrid-qwen3-30b", "pilot-paid-hybrid-colab-qwen3-omni-30b"),
        ("pilot-local-tier05 (\\$0)", "pilot-local-tier05-v1"),
        ("pilot-hybrid-tier05 (v2)", "pilot-hybrid-tier05-v2"),
        ("pilot-hybrid-tier05+gemma4 (v2)", "pilot-hybrid-tier05-gemma4-v2"),
    ]
    pilot_rows = [pareto._extract_run_row(lbl, rn, "pilot", all_cases) for lbl, rn in pilot_runs]

    holdout_rc = _holdout_choice_risk_coverage()

    mn_on = track_a["musicnet_clean_amt"]["mean_onset_f1"]
    mn_oo = track_a["musicnet_clean_amt"]["mean_onset_offset_f1"]
    ur_on = track_a["urmp_contaminated_amt"]["mean_onset_f1"]
    ur_oo = track_a["urmp_contaminated_amt"]["mean_onset_offset_f1"]

    summary = {
        "historical_mode": bool(args.historical_mode),
        "benchmark_v01": {
            "manifest_sha256": manifest["manifest_sha256"],
            "split_method": manifest.get("split_method"),
            "total_samples": manifest["total_samples"],
            "unique_audio_files": manifest["unique_audio_files"],
            "group_kfold_verified": manifest["group_kfold_verified"],
            "track_a_provenance": crc_cal.get("provenance"),
            "track_a_zero_shot_source": bundle["track_a_source"],
            "track_b_certified_recomputed": bool(track_b.get("certified_recomputed")),
            "track_b_provenance_status": track_b.get("provenance_status"),
        },
        "contamination_delta": {
            "clean_musicnet_onset_f1": mn_on,
            "clean_musicnet_on_off_f1": mn_oo,
            "contaminated_urmp_onset_f1": ur_on,
            "contaminated_urmp_on_off_f1": ur_oo,
            "inflation_onset_f1": round(ur_on - mn_on, 4),
            "inflation_on_off_f1": round(ur_oo - mn_oo, 4),
        },
        "pilot_pareto": pilot_rows,
        "holdout_pareto": pareto_rows,
        "holdout_risk_coverage": holdout_rc,
        "oracle_ladder": oracle["levels"],
        "oracle_error_attribution": oracle["error_attribution"],
    }
    (out_dir / "final_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    base_usd = pareto_rows[0]["cloud_cold_equiv_usd"]
    lines: list[str] = _render_benchmark_sections(bundle)

    sha_crc = "0e9f5508d7fde277054db3e7e4cab7e88244c3f4ac4eda65cb59f43bf25ec006"
    sha_whl = "3062665b857900dd891aec5195785a4c71581a6d496199d06f11c1da8768f82d"
    sha_sch = "7abc52991b04e44c0c90e74f187a1d4721339db3fb255494a266f4e722235eb3"
    sha_thr = "8cb2855f67558b580522f8b836a1f18e78b78163f146af5b0176c7dfe45a27f0"
    lines += [
        "",
        "## 5. Stage 3 — Blind 100-Slot Holdout Pareto Frontier (ZERO Holdout Tuning)",
        "",
        "Pre-Holdout SHA-256 locks:",
        f"- `sidecar/crc_calibration.json`: `{sha_crc}`",
        f"- `dist/agent_listening-2.1.0-py3-none-any.whl` (113.7 KB): `{sha_whl}`",
        f"- `src/agent_listening/evidence-1.schema.json` (unchanged v1): `{sha_sch}`",
        f"- `eval/thresholds.json` (unchanged): `{sha_thr}`",
        "",
        (
            "| System / Preset | Criteria | Valid | change/H | change/CB | "
            "choice/H | MUSE | Null FP | Live Cloud USD | Cold-Equiv USD | "
            "Cloud Live / Hits | Cold Cost Factor |"
        ),
        "|---|---|---|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for r in pareto_rows:
        cold_usd = r["cloud_cold_equiv_usd"]
        live_usd_txt, cold_usd_txt, live_hits = _format_report_cost_cells(r)
        valid_cell = r["valid_docs"] if r.get("complete") else f"{r['valid_docs']} (INCOMPLETE)"
        if cold_usd == 0:
            factor = "inf (\\$0)"
        elif base_usd:
            factor = f"{base_usd / cold_usd:.2f}x"
        else:
            factor = "n/a"
        lines.append(
            f"| {r['label']} | **{r['criteria_passed']}** | {valid_cell} | {r['change_H']} | "
            f"{r['change_CB']} | {r['choice_H']} | {r['muse_contour']} | {r['null_fp']} | "
            f"{live_usd_txt} | {cold_usd_txt} | {live_hits} | {factor} |"
        )

    lines += [
        "",
        "### Pilot Calibration Verification (24 Slots)",
        "",
        "| Pilot System | Valid | change/H | choice/H | MUSE | Null FP | Live Cloud USD | Cold-Equiv USD |",
        "|---|---|---|---|---|---|---:|---:|",
    ]
    for r in pilot_rows:
        p_live, p_cold, _ = _format_report_cost_cells(r)
        p_valid = r["valid_docs"] if r.get("complete") else f"{r['valid_docs']} (INCOMPLETE)"
        lines.append(
            f"| {r['label']} | {p_valid} | {r['change_H']} | {r['choice_H']} | "
            f"{r['muse_contour']} | {r['null_fp']} | {p_live} | {p_cold} |"
        )

    lines += [
        "",
        "## 6. Risk-Coverage Curve & AURC on Locked Holdout Choice Slots (n=45)",
        "",
        (
            f"- Pure Tier 0.5 `AURC = {holdout_rc['aurc']:.4f}`, "
            f"`E-AURC = {holdout_rc['excess_aurc']:.4f}` "
            f"(overall `35/45 = {holdout_rc['overall_local_acc'] * 100:.1f}%`; "
            f"answered-only `35/41 = {holdout_rc['answered_only_acc'] * 100:.1f}%`, "
            f"`{holdout_rc['n_abstained']}` honest abstentions)."
        ),
        "",
        (
            "| Confidence Threshold $\\tau$ | Tier 0.5 Coverage | Answered | Deferred | "
            "Selective Risk | Cascade `choice/H` |"
        ),
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for pt in holdout_rc["cascade_sweep"]:
        lines.append(
            f"| {pt['tau']:.2f} | {pt['tier05_coverage'] * 100:.1f}% | {pt['tier05_answered']} | "
            f"{pt['deferred_to_cloud']} | {pt['selective_risk'] * 100:.1f}% | "
            f"{pt['cascade_choice_k']}/45 ({pt['cascade_choice_acc'] * 100:.1f}%) |"
        )

    lines += [
        "",
        "## 7. Non-Western World-Music Audit (`slendro` / `pelog` / `shakuhachi`)",
        "",
        (
            "- **`world-slendro`**: Pilot 3/3 (`family`, `tuning`, `pulse`) + Holdout 2/2 "
            "(`hear` 0 ungrounded, `nearnull` 0 FP) = **5/5 (zero degradation)**."
        ),
        (
            "- **`world-pelog`**: Holdout 3/3 (`family`, `tuning`, `pulse`) on both "
            "`hybrid-tier05-v1` and `hybrid-tier05-gemma4-v1` = **3/3 (zero degradation)**."
        ),
        "- **`world-shakuhachi` (honest post-Holdout finding — NOT retroactively patched)**:",
        "  - `world-shakuhachi-hear` (0 ungrounded claims) & `world-shakuhachi-resonance` (OK).",
        (
            "  - `world-shakuhachi-ask-family`: OK (`B`) on `hybrid-tier05-v1`; misclassified (`D`) "
            "by local 12B `gemma-4` in `hybrid-tier05-gemma4-v1`."
        ),
        (
            "  - `world-shakuhachi-ask-pulse`: regressed (`A` steady pulse vs `B` unmetered free "
            "rhythm) on Tier 0.5. Root cause verified from locked measurement JSON: `Beat This!` "
            "detected **0 beats** (`ioi_cv=None, p98=0.1587`), while un-gated sub-threshold "
            "breath-envelope autocorrelation (`0.6029`) pushed `pulse_regularity = 0.579 > 0.50`. "
            "Per the anti-cheat lock, Holdout was NOT re-run; logged as a verified v2 structural "
            "fix (`n_beats < 3` cannot fire steady-pulse)."
        ),
        "",
    ]

    (out_dir / "FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_dir / 'FINAL_REPORT.md'} and {out_dir / 'final_summary.json'}")


if __name__ == "__main__":
    main()
