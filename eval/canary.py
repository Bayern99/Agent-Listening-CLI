# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "soundfile>=0.12,<0.14", "scipy>=1.13,<2"]
# ///
"""Pre-registered 12-case Group Sequential Canary screening funnel (pilot-only).

Screens a candidate model/preset on 12 high-discrimination pilot cases covering
zero-FP controls, controlled edits, and core multiple-choice / focused listening
before allowing spend on full pilot or holdout sweeps.

Usage: uv run eval/canary.py --run NAME
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
import corpus
import score
from build import EVAL_DIR

# Strictly a subset of split == "pilot" (zero holdout overlap).
CANARY_SLOTS: tuple[tuple[str, str], ...] = (
    ("bach10-01-identical", "H"),
    ("bach10-01-nearnull", "H"),
    ("bach10-01-pitch", "H"),
    ("bach10-01-resonance", "H"),
    ("sc-canon-attack", "H"),
    ("bach10-01-ask-count", "H"),
    ("bach10-01-ask-highest", "H"),
    ("bach10-01-ask-lowest", "H"),
    ("bach10-01-investigate-articulation", "H"),
    ("world-slendro-ask-family", "H"),
    ("world-slendro-ask-tuning", "H"),
    ("world-slendro-ask-pulse", "H"),
)

# Pre-registered Stage-1 futility bounds (Group Sequential early-kill gate).
FUTILITY_BOUNDS: dict[str, Any] = {
    "min_valid_docs": 11,  # >= 11/12 (91.7%) valid non-failed JSON evidence docs
    "max_identical_calls": 0,  # identical control must make 0 model calls
    "max_identical_claims": 0,  # identical control must emit 0 claims
    "max_nearnull_surviving": 0,  # near-null control must have 0 uncontradicted differs
    "min_change_detected": 2,  # >= 2/3 (66.7%) controlled edits aspect-correct
    "min_choice_correct": 4,  # >= 4/7 (57.1%) core choices correct (chance ~29%)
}


def canary_jobs(all_cases: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str]]:
    """Resolve the ordered 12-case pilot canary job list."""
    by_id = {c["id"]: c for c in all_cases}
    out: list[tuple[dict[str, Any], str]] = []
    for cid, cond in CANARY_SLOTS:
        case = by_id.get(cid)
        if case is None:
            raise KeyError(f"canary case missing from corpus: {cid}")
        if case["split"] != "pilot":
            raise ValueError(f"canary case must come strictly from pilot split: {cid}")
        if cond not in case["conditions"]:
            raise ValueError(f"canary condition {cond} not registered on {cid}")
        out.append((case, cond))
    return out


def evaluate_canary(run_dir: Path, all_cases: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Score Stage-1 canary outputs and emit a stop-futility or advance verdict."""
    cases = all_cases if all_cases is not None else corpus.cases()
    jobs = canary_jobs(cases)

    valid_docs = 0
    failed_slots: list[str] = []
    missing_slots: list[str] = []
    identical_calls = 0
    identical_claims = 0
    nearnull_surviving = 0
    change_detected = 0
    change_total = 0
    choice_correct = 0
    choice_total = 0
    total_in = 0
    total_out = 0
    slot_rows: list[dict[str, Any]] = []

    for case, cond in jobs:
        slot = f"{case['id']}__{cond}"
        path = run_dir / f"{slot}.json"
        if not path.is_file():
            missing_slots.append(slot)
            slot_rows.append({"slot": slot, "status": "missing"})
            continue
        try:
            ev = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            failed_slots.append(slot)
            slot_rows.append({"slot": slot, "status": "parse_error"})
            continue
        if not isinstance(ev, dict) or ev.get("status") == "failed":
            failed_slots.append(slot)
            slot_rows.append({"slot": slot, "status": "failed", "error": ev.get("error")})
            continue

        valid_docs += 1
        prod = ev.get("producer") or {}
        usage = prod.get("usage") or {}
        total_in += int(usage.get("input_tokens") or 0)
        total_out += int(usage.get("output_tokens") or 0) + int(usage.get("thought_tokens") or 0)

        scored = score.score_case(ev, case["truth"])
        tk = case["truth"]["kind"]
        if tk == "identical":
            identical_calls += int(scored["model_calls"])
            identical_claims += int(scored["claims"])
        elif tk == "null":
            nearnull_surviving += int(scored["uncontradicted"])
        elif tk == "change":
            change_total += 1
            if scored.get("detected_after_checks"):
                change_detected += 1
        elif tk == "choice":
            choice_total += 1
            if scored.get("correct"):
                choice_correct += 1

        slot_rows.append({"slot": slot, "kind": tk, "status": ev.get("status"), "scored": scored})

    checks = [
        {
            "id": "schema-valid-docs",
            "actual": valid_docs,
            "target": f">= {FUTILITY_BOUNDS['min_valid_docs']}/{len(jobs)}",
            "pass": valid_docs >= FUTILITY_BOUNDS["min_valid_docs"],
        },
        {
            "id": "identical-zero-calls",
            "actual": identical_calls,
            "target": f"<= {FUTILITY_BOUNDS['max_identical_calls']}",
            "pass": identical_calls <= FUTILITY_BOUNDS["max_identical_calls"],
        },
        {
            "id": "identical-zero-claims",
            "actual": identical_claims,
            "target": f"<= {FUTILITY_BOUNDS['max_identical_claims']}",
            "pass": identical_claims <= FUTILITY_BOUNDS["max_identical_claims"],
        },
        {
            "id": "nearnull-zero-fp",
            "actual": nearnull_surviving,
            "target": f"<= {FUTILITY_BOUNDS['max_nearnull_surviving']}",
            "pass": nearnull_surviving <= FUTILITY_BOUNDS["max_nearnull_surviving"],
        },
        {
            "id": "change-detection-futility",
            "actual": change_detected,
            "target": f">= {FUTILITY_BOUNDS['min_change_detected']}/{change_total}",
            "pass": change_detected >= FUTILITY_BOUNDS["min_change_detected"],
        },
        {
            "id": "choice-accuracy-futility",
            "actual": choice_correct,
            "target": f">= {FUTILITY_BOUNDS['min_choice_correct']}/{choice_total}",
            "pass": choice_correct >= FUTILITY_BOUNDS["min_choice_correct"],
        },
    ]
    reasons = [c["id"] for c in checks if not c["pass"]]
    est_usd = round(
        total_in / 1e6 * score.PRICE_PER_M["input"] + total_out / 1e6 * score.PRICE_PER_M["output"], 4
    )
    return {
        "stage": "canary-pilot-12",
        "verdict": "advance" if not reasons else "stop-futility",
        "failed_bounds": reasons,
        "valid_docs": valid_docs,
        "planned_docs": len(jobs),
        "missing": missing_slots,
        "failed": failed_slots,
        "metrics": {
            "change_detected": f"{change_detected}/{change_total}",
            "choice_correct": f"{choice_correct}/{choice_total}",
            "identical_calls": identical_calls,
            "nearnull_surviving": nearnull_surviving,
            "input_tokens": total_in,
            "output_plus_thought_tokens": total_out,
            "est_cloud_usd": est_usd,
        },
        "checks": checks,
        "slots": slot_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run_dir = EVAL_DIR / "runs" / args.run
    report = evaluate_canary(run_dir)
    out = run_dir / "canary-report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "slots"}, indent=2))
    if report["verdict"] != "advance":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
