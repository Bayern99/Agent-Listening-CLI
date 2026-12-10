"""Leak-proof connected-component GroupKFold splitting and verification for Benchmark v0.1.

Stdlib-only so both benchmark pipelines and lightweight CI eval tests share the exact
same fold assignment, four-axis cross-fold leakage assertions (full audio, constituent
segment, paired item, recording group), and data-sufficiency diagnostics.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

SILENCE_RMS_THRESHOLD = 1e-4


def manifest_digest(samples: Sequence[dict[str, Any]]) -> str:
    canonical = json.dumps(samples, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _pair_key(sample: dict[str, Any]) -> tuple[str, str, str] | None:
    item_id = sample.get("item_id")
    if not item_id:
        return None
    subset = str(sample.get("subset") or sample.get("split") or "")
    task = str(sample.get("task") or "")
    return (subset, task, str(item_id))


def _constituent_hashes(sample: dict[str, Any]) -> list[str]:
    """Return non-silent constituent recording/segment hashes for a sample.

    If `constituent_audio_hashes` is explicitly present (including `[]` when all segments
    were excluded as silence), honor it directly. Otherwise fall back to explicit segment
    fields while excluding segments whose recorded RMS is below SILENCE_RMS_THRESHOLD.
    """
    if "constituent_audio_hashes" in sample and sample["constituent_audio_hashes"] is not None:
        return [str(h) for h in sample["constituent_audio_hashes"] if h]

    excluded = set(sample.get("silent_segments_excluded") or ())
    out: list[str] = []
    specs = (
        ("24k_A", "seg24", "segment_24k_a_pcm_sha256", "segment_24k_a_rms"),
        ("24k_B", "seg24", "segment_24k_b_pcm_sha256", "segment_24k_b_rms"),
        ("native_A", "segnat", "segment_native_a_pcm_sha256", "segment_native_a_rms"),
        ("native_B", "segnat", "segment_native_b_pcm_sha256", "segment_native_b_rms"),
    )
    for lbl, ns, hkey, rms_key in specs:
        if lbl in excluded:
            continue
        hval = sample.get(hkey)
        if not hval:
            continue
        rms = sample.get(rms_key)
        if rms is not None and float(rms) < SILENCE_RMS_THRESHOLD:
            continue
        out.append(f"{ns}:{hval}")
    return sorted(set(out))


def build_connected_components(samples: Sequence[dict[str, Any]]) -> list[str]:
    """Union samples sharing recording_group_id, paired item_id, full audio, or non-silent segments."""
    n = len(samples)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    buckets: dict[tuple[str, Any], list[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        rec = sample.get("recording_group_id")
        if rec:
            buckets[("rec", str(rec))].append(idx)
        pk = _pair_key(sample)
        if pk is not None:
            buckets[("pair", pk)].append(idx)
        sha = sample.get("sha256")
        if sha:
            buckets[("sha", str(sha))].append(idx)
        pcm = sample.get("pcm_sha256")
        if pcm:
            buckets[("pcm", str(pcm))].append(idx)
        pcm24 = sample.get("pcm_24k_sha256")
        if pcm24:
            buckets[("pcm24", str(pcm24))].append(idx)
        for seg_h in _constituent_hashes(sample):
            # Shared namespace across A and B and across tasks so any shared constituent
            # recording stays in one connected component.
            buckets[("seg", seg_h)].append(idx)

    for idxs in buckets.values():
        first = idxs[0]
        for other in idxs[1:]:
            union(first, other)

    by_root: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        by_root[find(idx)].append(idx)

    comp_ids = [""] * n
    for idxs in by_root.values():
        anchor = min(str(samples[i].get("sample_id") or f"idx:{i}") for i in idxs)
        ds = str(samples[idxs[0]].get("dataset") or "cv")
        cid = f"{ds}:cc:{anchor}"
        for i in idxs:
            comp_ids[i] = cid
    return comp_ids


def verify_zero_cross_fold_leakage(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Assert zero cross-fold overlap on components, recordings, pairs, full audio, and segments."""
    cv_rows = [s for s in samples if s.get("cv_fold") is not None]
    checks: dict[str, dict[Any, set[int]]] = {
        "component": defaultdict(set),
        "recording": defaultdict(set),
        "pair": defaultdict(set),
        "sha256": defaultdict(set),
        "pcm_sha256": defaultdict(set),
        "pcm_24k_sha256": defaultdict(set),
        "segment": defaultdict(set),
        "segment_same_task": defaultdict(set),
    }
    n_silent_excluded = 0
    for s in cv_rows:
        fold = int(s["cv_fold"])
        task = str(s.get("task") or "")
        if s.get("cv_group_id"):
            checks["component"][str(s["cv_group_id"])].add(fold)
        if s.get("recording_group_id"):
            checks["recording"][str(s["recording_group_id"])].add(fold)
        pk = _pair_key(s)
        if pk is not None:
            checks["pair"][pk].add(fold)
        if s.get("sha256"):
            checks["sha256"][str(s["sha256"])].add(fold)
        if s.get("pcm_sha256"):
            checks["pcm_sha256"][str(s["pcm_sha256"])].add(fold)
        if s.get("pcm_24k_sha256"):
            checks["pcm_24k_sha256"][str(s["pcm_24k_sha256"])].add(fold)
        for seg_h in _constituent_hashes(s):
            checks["segment"][seg_h].add(fold)
            checks["segment_same_task"][(task, seg_h)].add(fold)
        n_silent_excluded += len(s.get("silent_segments_excluded") or ())

    leaks: dict[str, int] = {
        axis: sum(1 for folds in mapping.values() if len(folds) > 1) for axis, mapping in checks.items()
    }
    full_audio_leaks = leaks["sha256"] + leaks["pcm_sha256"] + leaks["pcm_24k_sha256"]
    return {
        "n_cv_samples": len(cv_rows),
        "n_folds": len({int(s["cv_fold"]) for s in cv_rows}),
        "n_unique_segments_checked": len(checks["segment"]),
        "n_silent_segments_excluded": n_silent_excluded,
        "leaks": leaks,
        "zero_component_leakage": leaks["component"] == 0,
        "zero_recording_leakage": leaks["recording"] == 0,
        "zero_pair_leakage": leaks["pair"] == 0,
        "zero_byte_leakage": leaks["sha256"] == 0,
        "zero_full_audio_leakage": full_audio_leaks == 0,
        "zero_segment_leakage": leaks["segment"] == 0 and leaks["segment_same_task"] == 0,
        "zero_leakage": all(v == 0 for v in leaks.values()),
    }


def audit_cv_sufficiency(
    samples: Sequence[dict[str, Any]],
    *,
    n_splits: int = 5,
    require_nested_inner: bool = True,
) -> dict[str, Any]:
    """Explicitly check component, fold, and class sufficiency overall and per task."""
    cv_rows = [s for s in samples if s.get("cv_fold") is not None]
    n_comps = len({str(s.get("cv_group_id") or "") for s in cv_rows if s.get("cv_group_id")})
    folds = sorted({int(s["cv_fold"]) for s in cv_rows})
    fold_sizes = {f: sum(1 for s in cv_rows if int(s["cv_fold"]) == f) for f in folds}
    warnings: list[str] = []
    if n_comps < n_splits:
        warnings.append(f"insufficient_components:{n_comps}<{n_splits}")
    if len(folds) < 2:
        warnings.append(f"insufficient_outer_folds:{len(folds)}<2")
    elif require_nested_inner and len(folds) < 3:
        warnings.append(f"insufficient_inner_folds:{len(folds)}<3")

    per_task: dict[str, Any] = {}
    tasks = sorted({str(s.get("task") or "") for s in cv_rows if s.get("task")})
    for task in tasks:
        t_rows = [s for s in cv_rows if str(s.get("task") or "") == task]
        t_comps = len({str(s.get("cv_group_id") or "") for s in t_rows if s.get("cv_group_id")})
        t_folds = sorted({int(s["cv_fold"]) for s in t_rows})
        t_fold_sizes = {f: sum(1 for s in t_rows if int(s["cv_fold"]) == f) for f in t_folds}
        t_warnings: list[str] = []
        if t_comps < n_splits:
            t_warnings.append(f"insufficient_components:{t_comps}<{n_splits}")
        if len(t_folds) < 2:
            t_warnings.append(f"insufficient_outer_folds:{len(t_folds)}<2")
        elif require_nested_inner and len(t_folds) < 3:
            t_warnings.append(f"insufficient_inner_folds:{len(t_folds)}<3")

        golds = [str(s["gold"]) for s in t_rows if s.get("gold") is not None]
        if len(golds) == len(t_rows) and len(t_folds) >= 2:
            unseen_val_classes = 0
            min_train_classes = len(set(golds))
            for vf in t_folds:
                tr_cls = {str(s["gold"]) for s in t_rows if int(s["cv_fold"]) != vf}
                va_cls = {str(s["gold"]) for s in t_rows if int(s["cv_fold"]) == vf}
                min_train_classes = min(min_train_classes, len(tr_cls))
                unseen_val_classes += len(va_cls - tr_cls)
            if min_train_classes < 2:
                t_warnings.append(f"single_class_train_fold:min_classes={min_train_classes}")
            if unseen_val_classes > 0:
                t_warnings.append(f"unseen_val_classes:{unseen_val_classes}")
            cls_counts = dict(Counter(golds))
        else:
            cls_counts = {}

        per_task[task] = {
            "n_samples": len(t_rows),
            "n_components": t_comps,
            "n_folds": len(t_folds),
            "fold_sizes": t_fold_sizes,
            "n_classes": len(cls_counts),
            "sufficient_for_cv": not any(
                w.startswith(("insufficient_outer_folds", "single_class_train_fold")) for w in t_warnings
            ),
            "sufficient_for_nested_cv": not any(
                w.startswith(
                    ("insufficient_outer_folds", "insufficient_inner_folds", "single_class_train_fold")
                )
                for w in t_warnings
            ),
            "warnings": t_warnings,
        }
        for w in t_warnings:
            warnings.append(f"{task}:{w}")

    return {
        "n_samples": len(cv_rows),
        "n_components": n_comps,
        "n_folds": len(folds),
        "fold_sizes": fold_sizes,
        "sufficient_for_cv": len(folds) >= 2 and n_comps >= 2,
        "sufficient_for_nested_cv": (not require_nested_inner or len(folds) >= 3) and n_comps >= 3,
        "warnings": warnings,
        "per_task": per_task,
    }


def assign_connected_component_folds(
    samples: list[dict[str, Any]],
    *,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Assign deterministic balanced GroupKFold splits over connected components per CV dataset.

    Enforces zero cross-fold overlap across components, recording groups, paired items,
    full audio bytes/PCM, and non-silent constituent recording segments.
    """
    by_ds: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(samples):
        if s.get("split_policy") == "cv":
            by_ds[str(s["dataset"])].append(idx)
        else:
            s["cv_fold"] = None
            s["cv_group_id"] = None

    audit: dict[str, Any] = {}
    for ds, idxs in sorted(by_ds.items()):
        ds_samples = [samples[i] for i in idxs]
        comp_ids = build_connected_components(ds_samples)
        for i, cid in zip(idxs, comp_ids, strict=True):
            samples[i]["cv_group_id"] = cid

        comp_members: dict[str, list[int]] = defaultdict(list)
        for i, cid in zip(idxs, comp_ids, strict=True):
            comp_members[cid].append(i)

        k = min(n_splits, len(comp_members))
        if k < 2:
            for i in idxs:
                samples[i]["cv_fold"] = 0
        else:
            # Deterministic greedy largest-first GroupKFold bin packing.
            ordered_comps = sorted(comp_members.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            fold_sizes = [0] * k
            for _cid, members in ordered_comps:
                best_fold = min(range(k), key=lambda f: (fold_sizes[f], f))
                for i in members:
                    samples[i]["cv_fold"] = best_fold
                fold_sizes[best_fold] += len(members)

        ds_assigned = [samples[i] for i in idxs]
        ver = verify_zero_cross_fold_leakage(ds_assigned)
        if not ver["zero_leakage"]:
            raise AssertionError(f"Cross-fold leakage detected in {ds}: {ver['leaks']}")
        suff = audit_cv_sufficiency(ds_assigned, n_splits=n_splits)
        audit[ds] = {
            "n_samples": len(idxs),
            "n_recording_groups": len({samples[i]["recording_group_id"] for i in idxs}),
            "n_groups": len(comp_members),
            "n_folds": k,
            "fold_sizes": suff["fold_sizes"],
            "n_unique_segments_checked": ver["n_unique_segments_checked"],
            "n_silent_segments_excluded": ver["n_silent_segments_excluded"],
            "leaks": ver["leaks"],
            "zero_component_leakage": ver["zero_component_leakage"],
            "zero_recording_leakage": ver["zero_recording_leakage"],
            "zero_pair_leakage": ver["zero_pair_leakage"],
            "zero_byte_leakage": ver["zero_byte_leakage"],
            "zero_full_audio_leakage": ver["zero_full_audio_leakage"],
            "zero_segment_leakage": ver["zero_segment_leakage"],
            "zero_leakage": ver["zero_leakage"],
            "sufficiency": suff,
        }
    return audit
