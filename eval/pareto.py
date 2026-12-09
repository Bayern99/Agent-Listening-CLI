# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "soundfile>=0.12,<0.14", "scipy>=1.13,<2"]
# ///
"""Unified Cost x Latency x Accuracy Pareto benchmark comparator across presets/models.

Reads scored run directories under `$AGENT_LISTENING_EVAL_DIR/runs/` (supporting
`canary`, `pilot`, and `holdout` splits) and emits both machine-readable JSON and
a Markdown Pareto frontier table including live vs cached API spend.

Usage:
  uv run eval/pareto.py --split pilot --runs cloud=pilot-cloud hybrid=pilot-hybrid local=pilot-local
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
import canary
import corpus
import score
from build import EVAL_DIR


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, round((pct / 100.0) * (len(s) - 1))))
    return round(s[idx], 2)


def _extract_run_row(
    label: str, run_name: str, split: str, all_cases: list[dict[str, Any]]
) -> dict[str, Any]:
    run_dir = EVAL_DIR / "runs" / run_name
    if not run_dir.is_dir():
        return {"label": label, "run": run_name, "error": f"run dir not found: {run_dir}"}

    if split == "canary":
        jobs = canary.canary_jobs(all_cases)
    else:
        jobs = [
            (c, cond) for c in all_cases if split == "all" or c["split"] == split for cond in c["conditions"]
        ]

    valid = 0
    failed = 0
    missing = 0
    change_ok = 0
    change_n = 0
    cb_ok = 0
    cb_n = 0
    choice_ok = 0
    choice_n = 0
    muse_ok = 0
    muse_n = 0
    null_fp = 0
    ident_calls = 0
    latencies: list[float] = []
    cloud_in = 0
    cloud_out = 0
    local_in = 0
    local_out = 0
    hybrid_local_acc = 0
    hybrid_cloud_esc = 0

    for case, cond in jobs:
        path = run_dir / f"{case['id']}__{cond}.json"
        if not path.is_file():
            missing += 1
            continue
        try:
            ev = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            failed += 1
            continue
        if not isinstance(ev, dict) or ev.get("status") == "failed":
            failed += 1
            continue
        valid += 1
        prod = ev.get("producer") or {}
        usage = prod.get("usage") or {}
        in_t = int(usage.get("input_tokens") or 0)
        out_t = int(usage.get("output_tokens") or 0) + int(usage.get("thought_tokens") or 0)
        provider = str(prod.get("provider") or "")
        lims = list(ev.get("limitations") or [])
        if "HYBRID_LOCAL_ACCEPTED" in lims:
            hybrid_local_acc += 1
        if any(str(x).startswith("HYBRID_CLOUD_ESCALATED:") for x in lims):
            hybrid_cloud_esc += 1

        if provider in ("openai-compatible", "tier05-sidecar"):
            local_in += in_t
            local_out += out_t
        elif provider == "hybrid" and "HYBRID_LOCAL_ACCEPTED" in lims:
            # Local draft accepted; only Tier 1 decision input tokens (0 output tokens) hit cloud.
            local_in += in_t
            local_out += out_t
        else:
            cloud_in += in_t
            cloud_out += out_t

        lat = prod.get("latency_s")
        if isinstance(lat, (int, float)):
            latencies.append(float(lat))

        res = score.score_case(ev, case["truth"])
        tk = case["truth"]["kind"]
        if tk == "change" and cond == "H":
            change_n += 1
            if res.get("detected_after_checks"):
                change_ok += 1
        elif tk == "change" and cond == "CB":
            oc = res.get("order_consistent") or []
            cb_n += len(oc)
            cb_ok += sum(1 for x in oc if x)
        elif tk == "choice" and cond == "H":
            choice_n += 1
            if res.get("correct"):
                choice_ok += 1
            if case["id"].startswith("muse-"):
                muse_n += 1
                if res.get("correct"):
                    muse_ok += 1
        elif tk == "null":
            null_fp += int(res.get("uncontradicted") or 0)
        elif tk == "identical":
            ident_calls += int(res.get("model_calls") or 0)

    cloud_usd = round(
        cloud_in / 1e6 * score.PRICE_PER_M["input"] + cloud_out / 1e6 * score.PRICE_PER_M["output"], 4
    )
    cache_stats_path = run_dir / "cache-stats.json"
    cache_ledger_path = run_dir / "cache-ledger.jsonl"
    cache_totals = (
        json.loads(cache_stats_path.read_text(encoding="utf-8")).get("totals")
        if cache_stats_path.is_file()
        else None
    )
    if cache_ledger_path.is_file():
        # Exact cloud-only spend separated from free local `openai-http` tokens.
        c_in = 0
        c_out = 0
        l_in = 0
        l_out = 0
        for line in cache_ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tr = str(row.get("transport") or "")
            u = row.get("usage") or {}
            ui = int(u.get("input_tokens") or 0)
            uo = int(u.get("output_tokens") or 0) + int(u.get("thought_tokens") or 0)
            if tr == "openai-http":
                l_in += ui
                l_out += uo
            else:
                c_in += ui
                c_out += uo
        cloud_in, cloud_out = c_in, c_out
        local_in, local_out = l_in, l_out
        cloud_usd = round(
            cloud_in / 1e6 * score.PRICE_PER_M["input"] + cloud_out / 1e6 * score.PRICE_PER_M["output"], 4
        )
    return {
        "label": label,
        "run": run_name,
        "split": split,
        "valid_docs": f"{valid}/{len(jobs)}",
        "valid_rate": round(valid / max(1, len(jobs)), 3),
        "failed": failed,
        "missing": missing,
        "change_H": f"{change_ok}/{change_n}" if change_n else "n/a",
        "change_CB": f"{cb_ok}/{cb_n}" if cb_n else "n/a",
        "choice_H": f"{choice_ok}/{choice_n}" if choice_n else "n/a",
        "choice_rate": round(choice_ok / choice_n, 3) if choice_n else None,
        "muse_contour": f"{muse_ok}/{muse_n}" if muse_n else "n/a",
        "null_fp": null_fp,
        "ident_calls": ident_calls,
        "p50_s": round(statistics.median(latencies), 2) if latencies else None,
        "p95_s": _percentile(latencies, 95.0),
        "cloud_input_tokens": cloud_in,
        "cloud_out_plus_thought_tokens": cloud_out,
        "local_input_tokens": local_in,
        "local_out_plus_thought_tokens": local_out,
        "cloud_usd": cloud_usd,
        "hybrid_local_accepted": hybrid_local_acc,
        "hybrid_cloud_escalated": hybrid_cloud_esc,
        "cache_totals": cache_totals,
    }


def render_markdown(rows: list[dict[str, Any]]) -> str:
    hdr = (
        "| Preset / Model | Valid | change/H | change/CB | choice/H | MUSE | Null FP | "
        "p50 / p95 s | Cloud USD | Cache Hits |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [hdr, sep]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['label']} | ERROR: {r['error']} | | | | | | | | |")
            continue
        lat = f"{r['p50_s']} / {r['p95_s']}" if r["p50_s"] is not None else "n/a"
        ct = r.get("cache_totals")
        ch = f"{ct['hits']}/{ct['hits'] + ct['misses']}" if isinstance(ct, dict) else "n/a"
        lines.append(
            f"| {r['label']} | {r['valid_docs']} | {r['change_H']} | {r['change_CB']} | "
            f"{r['choice_H']} | {r['muse_contour']} | {r['null_fp']} | {lat} | "
            f"${r['cloud_usd']:.4f} | {ch} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["canary", "pilot", "holdout", "all"], required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="LABEL=RUN_DIR_NAME entries")
    parser.add_argument("--out-json", default="")
    parser.add_argument("--out-md", default="")
    args = parser.parse_args()

    all_cases = corpus.cases()
    rows = []
    for item in args.runs:
        if "=" in item:
            label, run_name = item.split("=", 1)
        else:
            label, run_name = item, item
        rows.append(_extract_run_row(label, run_name, args.split, all_cases))

    md = render_markdown(rows)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
