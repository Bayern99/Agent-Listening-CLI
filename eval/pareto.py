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


def _usd(in_tok: int, out_tok: int) -> float:
    return in_tok / 1e6 * score.PRICE_PER_M["input"] + out_tok / 1e6 * score.PRICE_PER_M["output"]


def _aggregate_ledger_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_tr: dict[str, dict[str, Any]] = {}
    live_in = live_out = live_n = 0
    hit_in = hit_out = hit_n = 0
    local_in = local_out = 0
    for row in rows:
        tr = str(row.get("transport") or "unknown")
        is_hit = bool(row.get("hit"))
        u = row.get("usage") or {}
        ui = int(u.get("input_tokens") or 0)
        uo = int(u.get("output_tokens") or 0) + int(u.get("thought_tokens") or 0)
        usd = 0.0 if tr == "openai-http" else _usd(ui, uo)
        if tr == "openai-http":
            local_in += ui
            local_out += uo
        elif is_hit:
            hit_n += 1
            hit_in += ui
            hit_out += uo
        else:
            live_n += 1
            live_in += ui
            live_out += uo
        cur = by_tr.setdefault(
            tr,
            {
                "calls": 0,
                "live_calls": 0,
                "cache_hit_calls": 0,
                "input_tokens": 0,
                "output_plus_thought": 0,
                "live_usd": 0.0,
                "cache_hit_usd": 0.0,
                "cold_equiv_usd": 0.0,
                "cloud_usd": 0.0,
            },
        )
        cur["calls"] += 1
        if is_hit:
            cur["cache_hit_calls"] += 1
            cur["cache_hit_usd"] = round(cur["cache_hit_usd"] + usd, 4)
        else:
            cur["live_calls"] += 1
            cur["live_usd"] = round(cur["live_usd"] + usd, 4)
        cur["input_tokens"] += ui
        cur["output_plus_thought"] += uo
        cur["cold_equiv_usd"] = round(cur["live_usd"] + cur["cache_hit_usd"], 4)
        cur["cloud_usd"] = cur["cold_equiv_usd"]

    cloud_in = live_in + hit_in
    cloud_out = live_out + hit_out
    live_usd = round(_usd(live_in, live_out), 4)
    hit_usd = round(_usd(hit_in, hit_out), 4)
    cold_usd = round(_usd(cloud_in, cloud_out), 4)
    return {
        "by_transport": by_tr,
        "cloud_live_calls": live_n,
        "cloud_cache_hit_calls": hit_n,
        "cloud_live_input_tokens": live_in,
        "cloud_live_out_plus_thought_tokens": live_out,
        "cloud_cache_hit_input_tokens": hit_in,
        "cloud_cache_hit_out_plus_thought_tokens": hit_out,
        "cloud_input_tokens": cloud_in,
        "cloud_out_plus_thought_tokens": cloud_out,
        "local_input_tokens": local_in,
        "local_out_plus_thought_tokens": local_out,
        "cloud_live_usd": live_usd,
        "cloud_cache_hit_usd": hit_usd,
        "cloud_cold_equiv_usd": cold_usd,
        "cloud_usd": cold_usd,
    }


def _discover_run_slots(run_dir: Path) -> set[tuple[str, str]]:
    slots: set[tuple[str, str]] = set()
    for p in run_dir.glob("*__*.json"):
        name = p.name
        stem = name[: -len(".log.json")] if name.endswith(".log.json") else p.stem
        if "__" in stem:
            cid, cond = stem.split("__", 1)
            slots.add((cid, cond))
    qroot = run_dir / "quarantine"
    if qroot.is_dir():
        for p in qroot.rglob("*__*.json"):
            name = p.name
            stem = name[: -len(".log.json")] if name.endswith(".log.json") else p.stem
            if "__" in stem:
                cid, cond = stem.split("__", 1)
                slots.add((cid, cond))
    return slots


def summarize_ledger_for_split(
    run_dir: Path,
    split: str,
    planned_slots: set[tuple[str, str]],
) -> dict[str, Any]:
    """Summarize cache-ledger.jsonl with strict split attribution."""
    cache_ledger_path = run_dir / "cache-ledger.jsonl"
    if not cache_ledger_path.is_file():
        return {
            "present": False,
            "attributable": False,
            "scope": "none",
            "split_totals": None,
            "whole_run_totals": None,
            "extra_slots_in_run": 0,
        }

    ledger_rows: list[dict[str, Any]] = []
    for line in cache_ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parsed = json.loads(line)
        if isinstance(parsed, dict):
            ledger_rows.append(parsed)

    whole = _aggregate_ledger_rows(ledger_rows)

    def _row_has_attr(row: dict[str, Any]) -> bool:
        if isinstance(row.get("case"), str) and isinstance(row.get("condition"), str):
            return True
        return split != "canary" and isinstance(row.get("split"), str)

    if ledger_rows and all(_row_has_attr(r) for r in ledger_rows):
        if split == "all":
            matched = ledger_rows
        else:
            matched = []
            for r in ledger_rows:
                if isinstance(r.get("case"), str) and isinstance(r.get("condition"), str):
                    if (r["case"], r["condition"]) in planned_slots:
                        matched.append(r)
                elif r.get("split") == split:
                    matched.append(r)
        return {
            "present": True,
            "attributable": True,
            "scope": "all" if split == "all" else "split_rows",
            "split_totals": _aggregate_ledger_rows(matched),
            "whole_run_totals": whole,
            "extra_slots_in_run": 0,
        }

    identity_split: str | None = None
    id_path = run_dir / "run-identity.json"
    if id_path.is_file():
        try:
            id_data = json.loads(id_path.read_text(encoding="utf-8"))
            if isinstance(id_data, dict) and isinstance(id_data.get("split"), str):
                identity_split = id_data["split"]
        except (OSError, json.JSONDecodeError):
            identity_split = None

    run_slots = _discover_run_slots(run_dir)
    extra_slots = run_slots - planned_slots

    if split == "all":
        return {
            "present": True,
            "attributable": True,
            "scope": "all",
            "split_totals": whole,
            "whole_run_totals": whole,
            "extra_slots_in_run": len(extra_slots),
        }

    split_pure = identity_split in (None, split) and bool(run_slots) and len(extra_slots) == 0
    if split_pure:
        return {
            "present": True,
            "attributable": True,
            "scope": "single_split_run",
            "split_totals": whole,
            "whole_run_totals": whole,
            "extra_slots_in_run": 0,
        }

    return {
        "present": True,
        "attributable": False,
        "scope": "whole_run_unattributed",
        "split_totals": None,
        "whole_run_totals": whole,
        "extra_slots_in_run": len(extra_slots),
        "identity_split": identity_split,
    }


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
    planned_slots = {(c["id"], cond) for c, cond in jobs}

    valid = 0
    failed = 0
    missing = 0
    unmeasured_partial = 0
    change_ok = 0
    change_n = 0
    change_planned = 0
    cb_ok = 0
    cb_n = 0
    cb_planned = 0
    cb_unchecked_claims = 0
    cb_cases_checked = 0
    choice_ok = 0
    choice_n = 0
    choice_planned = 0
    muse_ok = 0
    muse_n = 0
    muse_planned = 0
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
        tk = case["truth"]["kind"]
        if tk == "change" and cond == "H":
            change_planned += 1
        elif tk == "change" and cond == "CB":
            cb_planned += 1
        elif tk == "choice" and cond == "H":
            choice_planned += 1
            if case["id"].startswith("muse-"):
                muse_planned += 1
        path = run_dir / f"{case['id']}__{cond}.json"
        if not path.is_file():
            missing += 1
            continue
        try:
            ev = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            failed += 1
            continue
        if score.validate_evidence(ev, case["truth"], require_inputs=False) is not None:
            failed += 1
            continue
        if score.is_unmeasured_partial(ev, case["truth"]):
            unmeasured_partial += 1
            continue
        try:
            res = score.score_case(ev, case["truth"])
        except (KeyError, TypeError, ValueError, AttributeError):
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
        if isinstance(lat, (int, float)) and not isinstance(lat, bool):
            latencies.append(float(lat))

        if tk == "change" and cond == "H":
            change_n += 1
            if res.get("detected_after_checks"):
                change_ok += 1
        elif tk == "change" and cond == "CB":
            oc = res.get("order_consistent") or []
            cb_n += len(oc)
            cb_ok += sum(1 for x in oc if x)
            cb_cases_checked += int(bool(res["order_consistent"]))
            cb_unchecked_claims += int(res.get("order_consistency_unchecked_claims") or 0)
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

    cold_equiv_usd = round(_usd(cloud_in, cloud_out), 4)
    cloud_live_calls: int | None = None
    cloud_cache_hit_calls: int | None = None
    cloud_live_in: int | None = 0 if (cloud_in == 0 and cloud_out == 0) else None
    cloud_live_out: int | None = 0 if (cloud_in == 0 and cloud_out == 0) else None
    cloud_hit_in: int | None = 0 if (cloud_in == 0 and cloud_out == 0) else None
    cloud_hit_out: int | None = 0 if (cloud_in == 0 and cloud_out == 0) else None
    cloud_live_usd: float | None = 0.0 if (cloud_in == 0 and cloud_out == 0) else None
    cloud_cache_hit_usd: float | None = 0.0 if (cloud_in == 0 and cloud_out == 0) else None

    cache_stats_path = run_dir / "cache-stats.json"
    cache_totals = (
        json.loads(cache_stats_path.read_text(encoding="utf-8")).get("totals")
        if cache_stats_path.is_file()
        else None
    )
    ledger_info = summarize_ledger_for_split(run_dir, split, planned_slots)
    ledger_present = bool(ledger_info["present"])
    ledger_attributable = bool(ledger_info["attributable"])
    ledger_scope = str(ledger_info["scope"])
    whole_run_ledger: dict[str, Any] | None = None
    cost_source = "split_docs"

    if ledger_present:
        if ledger_attributable and isinstance(ledger_info["split_totals"], dict):
            st = ledger_info["split_totals"]
            cloud_live_calls = st["cloud_live_calls"]
            cloud_cache_hit_calls = st["cloud_cache_hit_calls"]
            cloud_live_in = st["cloud_live_input_tokens"]
            cloud_live_out = st["cloud_live_out_plus_thought_tokens"]
            cloud_hit_in = st["cloud_cache_hit_input_tokens"]
            cloud_hit_out = st["cloud_cache_hit_out_plus_thought_tokens"]
            cloud_in = st["cloud_input_tokens"]
            cloud_out = st["cloud_out_plus_thought_tokens"]
            local_in = st["local_input_tokens"]
            local_out = st["local_out_plus_thought_tokens"]
            cloud_live_usd = st["cloud_live_usd"]
            cloud_cache_hit_usd = st["cloud_cache_hit_usd"]
            cold_equiv_usd = st["cloud_cold_equiv_usd"]
            cost_source = f"ledger:{ledger_scope}"
        else:
            # Unattributed whole-run ledger: keep split-doc spend; mark live/hit split spend unknown.
            wr = ledger_info["whole_run_totals"]
            cloud_live_calls = None
            cloud_cache_hit_calls = None
            cloud_live_in = None
            cloud_live_out = None
            cloud_hit_in = None
            cloud_hit_out = None
            cloud_live_usd = None
            cloud_cache_hit_usd = None
            cost_source = "split_docs_unattributed_ledger"
            if isinstance(wr, dict):
                whole_run_ledger = {
                    "scope": "whole_run",
                    "extra_slots_in_run": ledger_info.get("extra_slots_in_run", 0),
                    "cloud_live_calls": wr["cloud_live_calls"],
                    "cloud_cache_hit_calls": wr["cloud_cache_hit_calls"],
                    "cloud_live_usd": wr["cloud_live_usd"],
                    "cloud_cache_hit_usd": wr["cloud_cache_hit_usd"],
                    "cloud_cold_equiv_usd": wr["cloud_cold_equiv_usd"],
                    "cloud_input_tokens": wr["cloud_input_tokens"],
                    "cloud_out_plus_thought_tokens": wr["cloud_out_plus_thought_tokens"],
                }

    cb_checks_complete = (cb_planned == 0) or (cb_cases_checked == cb_planned and cb_unchecked_claims == 0)
    complete = (
        valid == len(jobs) and failed == 0 and missing == 0 and unmeasured_partial == 0 and cb_checks_complete
    )
    if cb_planned == 0:
        cb_cell = "n/a"
    elif cb_n == 0:
        cb_cell = "0/0 (UNCHECKED)"
    elif not cb_checks_complete:
        cb_cell = f"{cb_ok}/{cb_n} (INCOMPLETE)"
    else:
        cb_cell = f"{cb_ok}/{cb_n}"

    return {
        "label": label,
        "run": run_name,
        "split": split,
        "planned_docs": len(jobs),
        "valid_docs": f"{valid}/{len(jobs)}",
        "valid_rate": round(valid / max(1, len(jobs)), 3),
        "complete": complete,
        "failed": failed,
        "missing": missing,
        "unmeasured_partial": unmeasured_partial,
        "change_H": f"{change_ok}/{change_planned}" if change_planned else "n/a",
        "change_H_scored": f"{change_ok}/{change_n}" if change_n else "n/a",
        "change_CB": cb_cell,
        "change_CB_planned_cases": cb_planned,
        "change_CB_checks_complete": cb_checks_complete,
        "choice_H": f"{choice_ok}/{choice_planned}" if choice_planned else "n/a",
        "choice_H_scored": f"{choice_ok}/{choice_n}" if choice_n else "n/a",
        "choice_rate": round(choice_ok / choice_planned, 3) if choice_planned else None,
        "choice_rate_scored": round(choice_ok / choice_n, 3) if choice_n else None,
        "muse_contour": f"{muse_ok}/{muse_planned}" if muse_planned else "n/a",
        "muse_contour_scored": f"{muse_ok}/{muse_n}" if muse_n else "n/a",
        "null_fp": null_fp,
        "ident_calls": ident_calls,
        "p50_s": round(statistics.median(latencies), 2) if latencies else None,
        "p95_s": _percentile(latencies, 95.0),
        "ledger_present": ledger_present,
        "ledger_attributable": ledger_attributable,
        "ledger_scope": ledger_scope,
        "cost_source": cost_source,
        "whole_run_ledger": whole_run_ledger,
        "cloud_live_calls": cloud_live_calls,
        "cloud_cache_hit_calls": cloud_cache_hit_calls,
        "cloud_live_input_tokens": cloud_live_in,
        "cloud_live_out_plus_thought_tokens": cloud_live_out,
        "cloud_cache_hit_input_tokens": cloud_hit_in,
        "cloud_cache_hit_out_plus_thought_tokens": cloud_hit_out,
        "cloud_input_tokens": cloud_in,
        "cloud_out_plus_thought_tokens": cloud_out,
        "local_input_tokens": local_in,
        "local_out_plus_thought_tokens": local_out,
        "cloud_live_usd": cloud_live_usd,
        "cloud_cache_hit_usd": cloud_cache_hit_usd,
        "cloud_cold_equiv_usd": cold_equiv_usd,
        "cloud_usd": cold_equiv_usd,
        "hybrid_local_accepted": hybrid_local_acc,
        "hybrid_cloud_escalated": hybrid_cloud_esc,
        "cache_totals": cache_totals if (not ledger_present or ledger_attributable) else None,
    }


def render_markdown(rows: list[dict[str, Any]]) -> str:
    hdr = (
        "| Preset / Model | Valid | change/H | change/CB | choice/H | MUSE | Null FP | "
        "p50 / p95 s | Live Cloud USD | Cold-Equiv USD | Cloud Live / Hits |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [hdr, sep]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['label']} | ERROR: {r['error']} | | | | | | | | | |")
            continue
        lat = f"{r['p50_s']} / {r['p95_s']}" if r["p50_s"] is not None else "n/a"
        wr = r.get("whole_run_ledger")
        if r.get("ledger_present") and not r.get("ledger_attributable", True):
            live_usd = (
                f"unknown (whole-run ${wr['cloud_live_usd']:.4f})"
                if isinstance(wr, dict)
                else "unknown (whole-run)"
            )
            cold_usd = (
                f"${r['cloud_cold_equiv_usd']:.4f} (split docs; whole-run ${wr['cloud_cold_equiv_usd']:.4f})"
                if isinstance(wr, dict)
                else f"${r['cloud_cold_equiv_usd']:.4f} (split docs)"
            )
            ch = (
                f"whole-run: {wr['cloud_live_calls']} live / {wr['cloud_cache_hit_calls']} hit"
                if isinstance(wr, dict)
                else "unknown (whole-run)"
            )
        else:
            live_usd = f"${r['cloud_live_usd']:.4f}" if r["cloud_live_usd"] is not None else "n/a (no ledger)"
            cold_usd = f"${r['cloud_cold_equiv_usd']:.4f}"
            if r.get("ledger_present"):
                ch = f"{r['cloud_live_calls']} live / {r['cloud_cache_hit_calls']} hit"
            else:
                ct = r.get("cache_totals")
                ch = f"{ct['misses']} live / {ct['hits']} hit" if isinstance(ct, dict) else "n/a"
        valid_cell = r["valid_docs"] if r.get("complete") else f"{r['valid_docs']} (INCOMPLETE)"
        lines.append(
            f"| {r['label']} | {valid_cell} | {r['change_H']} | {r['change_CB']} | "
            f"{r['choice_H']} | {r['muse_contour']} | {r['null_fp']} | {lat} | "
            f"{live_usd} | {cold_usd} | {ch} |"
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
