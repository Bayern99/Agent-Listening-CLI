# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "soundfile>=0.12,<0.14", "scipy>=1.13,<2"]
# ///
"""Score a run directory against corpus ground truth. Usage: uv run eval/score.py --run pilot-1 [--split pilot]"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import corpus
from build import EVAL_DIR

HIT_S = 3.0
PRICE_PER_M = {"input": 1.50, "output": 7.50}
LETTER = re.compile(r"^\W*([A-D])\b")


def wilson(k: int, n: int, z: float = 1.96) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "ci95": None}
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {
        "k": k,
        "n": n,
        "rate": round(p, 3),
        "ci95": [round(max(0, centre - half), 3), round(min(1, centre + half), 3)],
    }


def newcombe(a: dict, b: dict) -> dict | None:
    if not a["n"] or not b["n"]:
        return None
    diff = a["rate"] - b["rate"]
    (la, ua), (lb, ub) = a["ci95"], b["ci95"]
    lower = diff - math.sqrt((a["rate"] - la) ** 2 + (ub - b["rate"]) ** 2)
    upper = diff + math.sqrt((ua - a["rate"]) ** 2 + (b["rate"] - lb) ** 2)
    return {"difference": round(diff, 3), "ci95": [round(lower, 3), round(upper, 3)]}


def median_ci(values: list[float], reps: int = 2000) -> dict:
    if not values:
        return {"n": 0, "median": None, "ci95": None}
    rng = random.Random(0)
    boots = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(reps))
    return {
        "n": len(values),
        "median": round(statistics.median(values), 2),
        "ci95": [round(boots[int(0.025 * reps)], 2), round(boots[int(0.975 * reps)], 2)],
    }


def overlaps(locus: dict, region: list[float], pad: float) -> bool:
    return locus["start"] <= region[1] + pad and locus["end"] >= region[0] - pad


def difference_regions(evidence: dict) -> list[list[float]] | None:
    for m in evidence.get("measurements", []):
        if m["kind"] == "signal-difference" and m["result"].get("available"):
            return [[r["start"], r["end"]] for r in m["result"]["regions"]]
    return None


def guided(claim: dict) -> bool:
    return any(k["name"] == "measurement-guided" for k in claim["checks"])


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def validate_evidence(
    evidence: object,
    truth: dict,
    *,
    require_inputs: bool = True,
) -> str | None:
    """Validate minimal structural integrity of an evidence JSON object before scoring."""
    if not isinstance(evidence, dict):
        return "non-dict"
    status = evidence.get("status")
    if status == "failed":
        return str(evidence.get("error") or "status=failed")
    if status not in ("complete", "partial"):
        return f"malformed evidence: invalid status {status!r}"

    if require_inputs:
        inputs = evidence.get("inputs")
        if not isinstance(inputs, list) or not inputs:
            return "malformed evidence: missing or empty inputs"
        for inp in inputs:
            if not isinstance(inp, dict):
                return "malformed evidence: non-dict input entry"
            fmt = inp.get("format")
            if not isinstance(fmt, dict) or not _is_finite_number(fmt.get("duration_s")):
                return "malformed evidence: input missing numeric format.duration_s"

    kind = truth["kind"]
    claims = evidence.get("claims")
    if require_inputs or kind != "choice":
        if not isinstance(claims, list):
            return "malformed evidence: missing or non-list claims"
    elif claims is not None and not isinstance(claims, list):
        return "malformed evidence: non-list claims"

    if isinstance(claims, list):
        for cl in claims:
            if not isinstance(cl, dict):
                return "malformed evidence: non-dict claim entry"
            checks = cl.get("checks")
            if checks is not None and (
                not isinstance(checks, list)
                or any(not isinstance(k, dict) or not isinstance(k.get("name"), str) for k in checks)
            ):
                return "malformed evidence: invalid claim.checks"
            if kind == "change" and cl.get("relation") == "differs":
                if not isinstance(cl.get("aspect"), str) or not isinstance(cl.get("status"), str):
                    return "malformed evidence: differs claim missing aspect or status"
                if not isinstance(cl.get("checks"), list):
                    return "malformed evidence: differs claim missing checks list"
                loci = cl.get("loci")
                if not isinstance(loci, list):
                    return "malformed evidence: differs claim missing loci list"
                for loc in loci:
                    if (
                        not isinstance(loc, dict)
                        or not _is_finite_number(loc.get("start"))
                        or not _is_finite_number(loc.get("end"))
                    ):
                        return "malformed evidence: invalid claim locus"
            elif kind == "null":
                if not isinstance(cl.get("basis"), str):
                    return "malformed evidence: null claim missing basis"
                if cl.get("relation") == "differs" and (
                    not isinstance(cl.get("status"), str) or not isinstance(cl.get("aspect"), str)
                ):
                    return "malformed evidence: null differs claim missing status or aspect"
            elif kind == "descriptive":
                if (
                    not isinstance(cl.get("status"), str)
                    or not isinstance(cl.get("scale"), str)
                    or not isinstance(cl.get("basis"), str)
                ):
                    return "malformed evidence: descriptive claim missing status/scale/basis"

    measurements = evidence.get("measurements")
    if measurements is not None:
        if not isinstance(measurements, list) or any(not isinstance(m, dict) for m in measurements):
            return "malformed evidence: invalid measurements list"
        for m in measurements:
            if m.get("kind") == "signal-difference":
                res = m.get("result")
                if not isinstance(res, dict):
                    return "malformed evidence: invalid signal-difference result"
                if res.get("available"):
                    regs = res.get("regions")
                    if not isinstance(regs, list) or any(
                        not isinstance(r, dict)
                        or not _is_finite_number(r.get("start"))
                        or not _is_finite_number(r.get("end"))
                        for r in regs
                    ):
                        return "malformed evidence: invalid signal-difference regions"

    producer = evidence.get("producer")
    if producer is not None:
        if not isinstance(producer, dict):
            return "malformed evidence: non-dict producer"
        usage = producer.get("usage")
        if usage is not None and not isinstance(usage, dict):
            return "malformed evidence: non-dict producer.usage"
        lat = producer.get("latency_s")
        if lat is not None and not _is_finite_number(lat):
            return "malformed evidence: invalid producer.latency_s"
        iids = producer.get("interaction_ids")
        if iids is not None and not isinstance(iids, list):
            return "malformed evidence: non-list producer.interaction_ids"

    if status == "complete" and kind in ("null", "identical") and not calls(evidence):
        comparisons = (m for m in measurements or [] if isinstance(m.get("result"), dict))
        if not any(
            (m.get("kind") == "pcm-identity" and m["result"].get("identical") is True)
            or (m.get("kind") == "signal-difference" and m["result"].get("available") is True)
            for m in comparisons
        ):
            return "no completed audio comparison for negative control"
    if kind == "choice":
        ans = evidence.get("answer")
        if ans is not None and not isinstance(ans, str):
            return "malformed evidence: non-string answer"
    return None


def is_unmeasured_partial(evidence: dict, truth: dict) -> bool:
    """True when a partial evidence document carries no valid measurement for its task kind."""
    if evidence.get("status") != "partial":
        return False
    kind = truth["kind"]
    measurements = evidence.get("measurements") or []
    claims = evidence.get("claims") or []
    producer = evidence.get("producer")
    answer = evidence.get("answer")
    if kind in ("null", "identical"):
        # Null/identical gates pass on zero claims/calls; an incomplete partial must never pass them.
        return True
    if kind == "choice":
        # Preserve honest local abstentions that ran deterministic measurements (answer=None -> wrong).
        return not measurements and not producer and not claims and answer is None
    return not measurements and not producer and not claims


def score_change(evidence: dict, truth: dict) -> dict:
    region = truth["regions"][0]
    differs = [c for c in evidence["claims"] if c.get("relation") == "differs"]
    main = [c for c in differs if not guided(c)]
    order_results = []
    for claim in main:
        performed = [
            check["result"]
            for check in claim["checks"]
            if check["name"] == "order-consistency" and check.get("result") in ("pass", "fail")
        ]
        if performed:
            order_results.append(all(value == "pass" for value in performed))
    right = [c for c in main if c["aspect"] in truth["aspects"]]
    right_guided = [c for c in differs if guided(c) and c["aspect"] in truth["aspects"]]
    errors = [abs(locus["start"] - region[0]) for c in right for locus in c["loci"]]
    false_pos = [c for c in main if not any(overlaps(locus, region, HIT_S) for locus in c["loci"])]
    regions = difference_regions(evidence)
    det_error = abs(min(r[0] for r in regions) - region[0]) if regions else None
    return {
        "detected": bool(right),
        "detected_after_checks": any(c["status"] != "contradicted" for c in right),
        "detected_with_follow_up": bool(right) or bool(right_guided),
        "follow_up_claims": sum(guided(c) for c in differs),
        "onset_error_s": min(errors) if errors else None,
        "onset_hit3": bool(errors) and min(errors) <= HIT_S,
        "overlap_hit": any(overlaps(locus, region, HIT_S) for c in right for locus in c["loci"]),
        "located_any_aspect": any(overlaps(locus, region, HIT_S) for c in main for locus in c["loci"]),
        "differs_claims": len(main),
        "false_positive_claims": len(false_pos),
        "false_positive_after_checks": sum(c["status"] != "contradicted" for c in false_pos),
        "deterministic_onset_error_s": det_error,
        "deterministic_onset_hit3": det_error is not None and det_error <= HIT_S,
        "order_consistent": order_results,
        "order_consistency_unchecked_claims": len(main) - len(order_results),
    }


def score_null(evidence: dict, truth: dict) -> dict:
    differs = [c for c in evidence["claims"] if c.get("relation") == "differs"]
    misleading = set(truth.get("misleading_aspects", []))
    return {
        "differs_claims": len(differs),
        "hallucinated": bool(differs),
        "uncontradicted": sum(c["status"] != "contradicted" for c in differs),
        "misleading_aspect_claims": sum(c["aspect"] in misleading for c in differs),
        "context_basis_claims": sum(c["basis"] != "audio" for c in evidence["claims"]),
    }


def calls(evidence: dict) -> int:
    producer = evidence.get("producer") or {}
    return len(producer.get("interaction_ids") or [])


def score_case(evidence: dict, truth: dict) -> dict:
    kind = truth["kind"]
    if kind == "change":
        return score_change(evidence, truth)
    if kind == "null":
        return score_null(evidence, truth)
    if kind == "identical":
        return {"model_calls": calls(evidence), "claims": len(evidence["claims"])}
    if kind == "choice":
        match = LETTER.match(evidence.get("answer") or "")
        letter = match.group(1) if match else None
        return {"letter": letter, "correct": letter == truth["answer"]}
    claims = evidence["claims"]
    return {
        "claims": len(claims),
        "ungrounded": sum(c["status"] == "ungrounded" for c in claims),
        "scales": sorted({c["scale"] for c in claims}),
        "relations": sum(c.get("relation") not in (None, "differs", "unchanged") for c in claims),
        "context_basis": sum(c["basis"] != "audio" for c in claims),
    }


def lookup(summary: dict, dotted: str) -> object:
    value: object = summary
    for part in dotted.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return None
    return value


def _criterion_coverage(summary: dict, metric: str) -> dict | None:
    parts = metric.split(".")
    if not parts:
        return None
    bucket = summary.get(parts[0])
    if not isinstance(bucket, dict):
        return None
    if len(parts) >= 3 and parts[1] == "by_family":
        fam_cov = (bucket.get("by_family_coverage") or {}).get(parts[2])
        if isinstance(fam_cov, dict):
            return fam_cov
    cov = bucket.get("coverage")
    return cov if isinstance(cov, dict) else None


def evaluate(summary: dict) -> list[dict]:
    spec = json.loads((Path(__file__).parent / "thresholds.json").read_text())
    ops = {
        "==": lambda a, b: a == b,
        ">=": lambda a, b: a >= b,
        "<=": lambda a, b: a <= b,
        ">": lambda a, b: a > b,
    }
    out = []
    for criterion in spec["criteria"]:
        actual = lookup(summary, criterion["metric"])
        target = lookup(summary, criterion["ref"]) if "ref" in criterion else criterion["value"]
        cov = _criterion_coverage(summary, criterion["metric"])
        planned_bucket = isinstance(cov, dict) and int(cov.get("planned") or 0) > 0
        bucket_complete = bool(cov["complete"]) if isinstance(cov, dict) and "complete" in cov else None
        checks_complete: bool | None = None
        if criterion["metric"] == "change/CB.order_consistency.rate" and planned_bucket:
            cb_bucket = summary.get("change/CB")
            checks_complete = (
                bool(bucket_complete)
                and isinstance(cb_bucket, dict)
                and cb_bucket.get("order_consistency_cases_checked") == cov["planned"]
                and cb_bucket.get("order_consistency_unchecked_claims") == 0
            )

        if actual is None or target is None:
            verdict = "incomplete" if planned_bucket else "not-measured"
        else:
            passed_raw = ops[criterion["op"]](actual, target)
            if bucket_complete is False or checks_complete is False:
                verdict = "incomplete" if passed_raw else "fail"
            else:
                verdict = "pass" if passed_raw else "fail"
        entry: dict = {
            "id": criterion["id"],
            "kind": criterion["kind"],
            "actual": actual,
            "op": criterion["op"],
            "target": target,
            "verdict": verdict,
        }
        if cov is not None:
            entry["bucket_complete"] = bucket_complete
            entry["bucket_coverage"] = {
                "planned": cov["planned"],
                "scored": cov["scored"],
                "missing": cov["missing"],
                "failed": cov["failed"],
                "unmeasured_partial": cov.get("unmeasured_partial", 0),
            }
        if checks_complete is not None:
            entry["checks_complete"] = checks_complete
        out.append(entry)
    return out


def summarize_criteria(criteria: list[dict], coverage: dict) -> dict:
    total = len(criteria)
    passed = sum(1 for c in criteria if c["verdict"] == "pass")
    failed_c = sum(1 for c in criteria if c["verdict"] == "fail")
    incomplete_c = sum(1 for c in criteria if c["verdict"] == "incomplete")
    not_measured_c = sum(1 for c in criteria if c["verdict"] == "not-measured")
    measured = sum(1 for c in criteria if c["verdict"] != "not-measured" and c.get("actual") is not None)
    complete_measured = sum(
        1
        for c in criteria
        if c["verdict"] in ("pass", "fail")
        and c.get("bucket_complete") is not False
        and c.get("checks_complete") is not False
    )
    complete_cov = bool(coverage.get("complete"))
    if not complete_cov or incomplete_c > 0:
        status = "incomplete"
    elif failed_c > 0:
        status = "fail"
    elif measured == 0:
        status = "not-measured"
    else:
        status = "pass"
    return {
        "total": total,
        "measured": measured,
        "complete_measured": complete_measured,
        "passed": passed,
        "failed": failed_c,
        "incomplete": incomplete_c,
        "not_measured": not_measured_c,
        "all_measured_passed": bool(complete_cov and failed_c == 0 and incomplete_c == 0 and measured > 0),
        "publishable": bool(complete_cov and status == "pass"),
        "status": status,
    }


def _choice_family(case_id: str) -> str:
    return case_id.rsplit("-ask-", 1)[-1] if "-ask-" in case_id else case_id.split("-")[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", default="all")
    parser.add_argument("--revision", default="")
    parser.add_argument("--out-dir", default="", help="write summary/rows here instead of inside run dir")
    parser.add_argument("--no-write", action="store_true", help="print summary JSON without writing files")
    args = parser.parse_args()
    run_dir = EVAL_DIR / "runs" / args.run

    rows, missing, failed, partial, unmeasured_partial = [], [], [], [], []
    scored_partial = []
    planned_by: dict[tuple[str, str], list[dict]] = defaultdict(list)
    missing_by: dict[tuple[str, str], list[str]] = defaultdict(list)
    failed_by: dict[tuple[str, str], list[dict]] = defaultdict(list)
    partial_by: dict[tuple[str, str], list[str]] = defaultdict(list)
    scored_partial_by: dict[tuple[str, str], list[str]] = defaultdict(list)
    unmeasured_partial_by: dict[tuple[str, str], list[str]] = defaultdict(list)
    choice_fam_planned: dict[tuple[str, str], int] = defaultdict(int)
    choice_fam_missing: dict[tuple[str, str], int] = defaultdict(int)
    choice_fam_failed: dict[tuple[str, str], int] = defaultdict(int)
    choice_fam_unmeasured: dict[tuple[str, str], int] = defaultdict(int)

    for case in corpus.cases():
        if args.split != "all" and case["split"] != args.split:
            continue
        kind = case["truth"]["kind"]
        for condition in case["conditions"]:
            bkey = (kind, condition)
            planned_by[bkey].append(case)
            if kind == "choice":
                choice_fam_planned[(condition, _choice_family(case["id"]))] += 1
            path = run_dir / f"{case['id']}__{condition}.json"
            if not path.exists():
                missing.append(path.name)
                missing_by[bkey].append(path.name)
                if kind == "choice":
                    choice_fam_missing[(condition, _choice_family(case["id"]))] += 1
                continue
            try:
                evidence = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                err = {"case": path.name, "error": f"invalid json: {exc}"}
                failed.append(err)
                failed_by[bkey].append(err)
                if kind == "choice":
                    choice_fam_failed[(condition, _choice_family(case["id"]))] += 1
                continue
            validation_err = validate_evidence(evidence, case["truth"], require_inputs=True)
            if validation_err is not None:
                err = {"case": path.name, "error": validation_err}
                failed.append(err)
                failed_by[bkey].append(err)
                if kind == "choice":
                    choice_fam_failed[(condition, _choice_family(case["id"]))] += 1
                continue
            if evidence.get("status") == "partial":
                partial.append(path.name)
                partial_by[bkey].append(path.name)
                if is_unmeasured_partial(evidence, case["truth"]):
                    unmeasured_partial.append(path.name)
                    unmeasured_partial_by[bkey].append(path.name)
                    if kind == "choice":
                        choice_fam_unmeasured[(condition, _choice_family(case["id"]))] += 1
                    continue
                scored_partial.append(path.name)
                scored_partial_by[bkey].append(path.name)
            producer = evidence.get("producer") or {}
            try:
                scored_result = score_case(evidence, case["truth"])
                audio_s = sum(i["format"]["duration_s"] for i in evidence["inputs"])
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                err = {"case": path.name, "error": f"malformed evidence during scoring: {exc}"}
                failed.append(err)
                failed_by[bkey].append(err)
                if kind == "choice":
                    choice_fam_failed[(condition, _choice_family(case["id"]))] += 1
                if evidence.get("status") == "partial" and path.name in scored_partial:
                    scored_partial.remove(path.name)
                    scored_partial_by[bkey].remove(path.name)
                continue
            rows.append(
                {
                    "case": case["id"],
                    "condition": condition,
                    "task": case["task"],
                    "split": case["split"],
                    "truth": case["truth"],
                    "status": evidence.get("status"),
                    "result": scored_result,
                    "latency_s": producer.get("latency_s"),
                    "usage": producer.get("usage") or {},
                    "audio_s": audio_s,
                }
            )

    planned_total = sum(len(v) for v in planned_by.values())
    coverage = {
        "planned": planned_total,
        "present": planned_total - len(missing),
        "scored": len(rows),
        "complete_docs": len(rows) - len(scored_partial),
        "partial_docs": len(partial),
        "unmeasured_partial": len(unmeasured_partial),
        "missing": len(missing),
        "failed": len(failed),
        "coverage_rate": round(len(rows) / planned_total, 4) if planned_total else 0.0,
        "complete": len(missing) == 0 and len(failed) == 0 and len(unmeasured_partial) == 0,
    }
    summary: dict = {
        "run": args.run,
        "split": args.split,
        "planned": planned_total,
        "scored": len(rows),
        "coverage": coverage,
        "missing": missing,
        "failed": failed,
        "partial": partial,
        "unmeasured_partial": unmeasured_partial,
    }
    by = defaultdict(list)
    for row in rows:
        by[(row["truth"]["kind"], row["condition"])].append(row)

    for bkey in sorted(planned_by):
        kind, condition = bkey
        key = f"{kind}/{condition}"
        planned_cases = planned_by[bkey]
        p_n = len(planned_cases)
        group = by.get(bkey, [])
        results = [r["result"] for r in group]
        miss_n = len(missing_by[bkey])
        fail_n = len(failed_by[bkey])
        part_n = len(partial_by[bkey])
        scored_part_n = len(scored_partial_by[bkey])
        unmeas_part_n = len(unmeasured_partial_by[bkey])
        bucket_cov = {
            "planned": p_n,
            "present": p_n - miss_n,
            "scored": len(group),
            "complete_docs": len(group) - scored_part_n,
            "partial_docs": part_n,
            "unmeasured_partial": unmeas_part_n,
            "missing": miss_n,
            "failed": fail_n,
            "coverage_rate": round(len(group) / p_n, 4) if p_n else 0.0,
            "complete": miss_n == 0 and fail_n == 0 and unmeas_part_n == 0,
        }
        if not group:
            summary[key] = {"coverage": bucket_cov}
            continue
        if kind == "change":
            per_change_planned: dict[str, int] = defaultdict(int)
            for pc in planned_cases:
                per_change_planned[pc["truth"]["change"]] += 1
            per_change = defaultdict(list)
            per_change_fu = defaultdict(list)
            for r in group:
                per_change[r["truth"]["change"]].append(r["result"]["detected"])
                per_change_fu[r["truth"]["change"]].append(r["result"]["detected_with_follow_up"])
            consistent = [x for r in results for x in r["order_consistent"]]
            summary[key] = {
                "coverage": bucket_cov,
                "detection": wilson(sum(r["detected"] for r in results), p_n),
                "detection_scored": wilson(sum(r["detected"] for r in results), len(results)),
                "detection_after_checks": wilson(sum(r["detected_after_checks"] for r in results), p_n),
                "detection_after_checks_scored": wilson(
                    sum(r["detected_after_checks"] for r in results), len(results)
                ),
                "detection_with_follow_up": wilson(sum(r["detected_with_follow_up"] for r in results), p_n),
                "detection_with_follow_up_scored": wilson(
                    sum(r["detected_with_follow_up"] for r in results), len(results)
                ),
                "follow_up_claims": sum(r["follow_up_claims"] for r in results),
                "onset_hit3": wilson(sum(r["onset_hit3"] for r in results), p_n),
                "onset_hit3_scored": wilson(sum(r["onset_hit3"] for r in results), len(results)),
                "onset_error_s": median_ci(
                    [r["onset_error_s"] for r in results if r["onset_error_s"] is not None]
                ),
                "overlap_hit": wilson(sum(r["overlap_hit"] for r in results), p_n),
                "overlap_hit_scored": wilson(sum(r["overlap_hit"] for r in results), len(results)),
                "located_any_aspect": wilson(sum(r["located_any_aspect"] for r in results), p_n),
                "located_any_aspect_scored": wilson(
                    sum(r["located_any_aspect"] for r in results), len(results)
                ),
                "false_positive_claims_per_case": round(
                    statistics.mean(r["false_positive_claims"] for r in results), 2
                ),
                "false_positive_after_checks_per_case": round(
                    statistics.mean(r["false_positive_after_checks"] for r in results), 2
                ),
                "deterministic_onset_hit3": wilson(sum(r["deterministic_onset_hit3"] for r in results), p_n),
                "deterministic_onset_hit3_scored": wilson(
                    sum(r["deterministic_onset_hit3"] for r in results), len(results)
                ),
                "by_change": {
                    c: wilson(sum(per_change.get(c, [])), pn) for c, pn in sorted(per_change_planned.items())
                },
                "by_change_scored": {c: wilson(sum(v), len(v)) for c, v in sorted(per_change.items())},
                "by_change_with_follow_up": {
                    c: wilson(sum(per_change_fu.get(c, [])), pn)
                    for c, pn in sorted(per_change_planned.items())
                },
                "order_consistency": wilson(sum(consistent), len(consistent)),
                "order_consistency_cases_checked": sum(1 for r in results if r["order_consistent"]),
                "order_consistency_unchecked_claims": sum(
                    r["order_consistency_unchecked_claims"] for r in results
                ),
            }
        elif kind == "null":
            summary[key] = {
                "coverage": bucket_cov,
                "cases_with_hallucinated_difference": wilson(sum(r["hallucinated"] for r in results), p_n),
                "cases_with_hallucinated_difference_scored": wilson(
                    sum(r["hallucinated"] for r in results), len(results)
                ),
                "differs_claims": sum(r["differs_claims"] for r in results),
                "uncontradicted_differs_claims": sum(r["uncontradicted"] for r in results),
                "misleading_aspect_claims": sum(r["misleading_aspect_claims"] for r in results),
                "context_basis_claims": sum(r["context_basis_claims"] for r in results),
            }
        elif kind == "identical":
            summary[key] = {
                "coverage": bucket_cov,
                "planned_cases": p_n,
                "cases": len(results),
                "model_calls": sum(r["model_calls"] for r in results),
                "claims": sum(r["claims"] for r in results),
            }
        elif kind == "choice":
            families = defaultdict(list)
            for r in group:
                families[_choice_family(r["case"])].append(r)
            all_fams = sorted({f for (cnd, f) in choice_fam_planned if cnd == condition})
            by_family_planned: dict[str, dict] = {}
            by_family_scored: dict[str, dict] = {}
            by_family_cov: dict[str, dict] = {}
            for fam in all_fams:
                fp = choice_fam_planned[(condition, fam)]
                fm = choice_fam_missing[(condition, fam)]
                ff = choice_fam_failed[(condition, fam)]
                fu = choice_fam_unmeasured[(condition, fam)]
                fv = families.get(fam, [])
                fk = sum(x["result"]["correct"] for x in fv)
                by_family_planned[fam] = wilson(fk, fp)
                by_family_scored[fam] = wilson(fk, len(fv))
                by_family_cov[fam] = {
                    "planned": fp,
                    "scored": len(fv),
                    "missing": fm,
                    "failed": ff,
                    "unmeasured_partial": fu,
                    "complete": fm == 0 and ff == 0 and fu == 0,
                }
            summary[key] = {
                "coverage": bucket_cov,
                "accuracy": wilson(sum(r["correct"] for r in results), p_n),
                "accuracy_scored": wilson(sum(r["correct"] for r in results), len(results)),
                "mean_chance": round(statistics.mean(pc["truth"]["chance"] for pc in planned_cases), 3),
                "mean_chance_scored": round(statistics.mean(r["truth"]["chance"] for r in group), 3),
                "by_family": by_family_planned,
                "by_family_scored": by_family_scored,
                "by_family_coverage": by_family_cov,
                "wrong": [
                    {"case": r["case"], "answer": r["result"]["letter"], "expected": r["truth"]["answer"]}
                    for r in group
                    if not r["result"]["correct"]
                ],
            }
        else:
            summary[key] = {
                "coverage": bucket_cov,
                "cases": [{"case": r["case"], **r["result"]} for r in group],
            }

    if (
        "change/H" in summary
        and "change/H+C" in summary
        and "detection" in summary["change/H"]
        and "detection" in summary["change/H+C"]
    ):
        sc_h = [r for r in by[("change", "H")] if r["case"].startswith("sc-")]
        sc_planned = sum(1 for c in planned_by[("change", "H")] if c["id"].startswith("sc-"))
        h = wilson(sum(r["result"]["detected"] for r in sc_h), sc_planned)
        summary["context_effect_sc_detection"] = {
            "H": h,
            "H+C": summary["change/H+C"]["detection"],
            "difference": newcombe(summary["change/H+C"]["detection"], h),
        }

    timed = [r for r in rows if r["latency_s"]]
    audio_min = sum(r["audio_s"] for r in timed) / 60 or 1
    tokens_in = sum(r["usage"].get("input_tokens", 0) for r in timed)
    tokens_out = sum(r["usage"].get("output_tokens", 0) + r["usage"].get("thought_tokens", 0) for r in timed)
    cost = tokens_in / 1e6 * PRICE_PER_M["input"] + tokens_out / 1e6 * PRICE_PER_M["output"]
    summary["cost"] = {
        "calls": len(timed),
        "latency_s": median_ci([r["latency_s"] for r in timed]),
        "input_tokens": tokens_in,
        "audio_tokens": sum(r["usage"].get("audio_tokens", 0) for r in timed),
        "output_plus_thought_tokens": tokens_out,
        "estimated_usd": round(cost, 3),
        "estimated_usd_per_audio_minute": round(cost / audio_min, 4),
    }
    revision = EVAL_DIR / "runs" / args.revision / "summary.json" if args.revision else None
    if revision and revision.exists():
        summary["revision"] = json.loads(revision.read_text())
    summary["criteria"] = evaluate(summary)
    summary["criteria_summary"] = summarize_criteria(summary["criteria"], coverage)
    if not args.no_write:
        out_root = Path(args.out_dir) if args.out_dir else run_dir
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / f"summary-{args.split}.json").write_text(json.dumps(summary, indent=2))
        (out_root / f"rows-{args.split}.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
