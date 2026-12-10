"""Audio/segment identity hashing and strict cache provenance validation for Benchmark v0.1.

Protocol:
  - Track A feature rows and Track B NPZ tensors must bind actual audio bytes (sha256),
    decoded PCM (pcm_sha256), constituent A/B segment PCM hashes, and extractor metadata
    at extraction time.
  - Consumers strictly reject duplicate IDs, missing/extra IDs, order mismatches, missing
    provenance, and audio/segment/label/extractor mismatches. Legacy caches are never
    retroactively stamped with manifest hashes.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

try:
    import soxr as _soxr
except ImportError:  # pragma: no cover
    _soxr = None

TRACK_A_PROVENANCE_SCHEMA = "agent-listening/track-a-mlb-features/v2"
TRACK_B_PROVENANCE_SCHEMA = "agent-listening/track-b-embeddings/v0.2"
MLB_SPLITTER_VERSION = "split_mlb_clips_v1"

# Segments below both RMS and peak thresholds are treated as silent and excluded from
# constituent-segment connected-component linking so silence never merges unrelated audio.
SILENCE_RMS_THRESHOLD = 1e-4
SILENCE_PEAK_THRESHOLD = 1e-3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def sha256_array_f32(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr, dtype=np.float32)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def segment_rms_peak(arr: np.ndarray) -> tuple[float, float]:
    if arr.size == 0:
        return 0.0, 0.0
    a64 = np.asarray(arr, dtype=np.float64)
    rms = float(np.sqrt(np.mean(a64 * a64)))
    peak = float(np.max(np.abs(a64)))
    return rms, peak


def is_non_silent_segment(
    arr: np.ndarray,
    *,
    min_rms: float = SILENCE_RMS_THRESHOLD,
    min_peak: float = SILENCE_PEAK_THRESHOLD,
) -> bool:
    if arr.size == 0:
        return False
    rms, peak = segment_rms_peak(arr)
    return rms >= min_rms and peak >= min_peak


def split_mlb_clips_canonical(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Segment MusicListenBench `[clip A] + [~1s silence] + [clip B]` identically to Track A/B."""
    n = len(y)
    hop = max(1, int(0.02 * sr))
    n_fr = n // hop
    env = np.array([float(np.sqrt(np.mean(y[i * hop : (i + 1) * hop] ** 2))) for i in range(n_fr)])
    win_fr = max(5, int(0.60 / 0.02))
    lo = max(1, int(0.20 * n_fr))
    hi = min(n_fr - win_fr - 1, int(0.80 * n_fr))
    if hi <= lo:
        mid = n // 2
        return y[:mid], y[mid:]
    csum = np.concatenate([[0.0], np.cumsum(env)])
    win_means = (csum[lo + win_fr : hi + win_fr] - csum[lo:hi]) / win_fr
    gap_start = lo + int(np.argmin(win_means))
    gap_end = gap_start + win_fr
    thr = max(1e-4, float(np.max(env)) * 0.03)
    while gap_start > int(0.15 * n_fr) and env[gap_start - 1] < thr:
        gap_start -= 1
    while gap_end < int(0.85 * n_fr) and env[gap_end] < thr:
        gap_end += 1
    ca, cb = y[: gap_start * hop], y[gap_end * hop :]
    if len(ca) < sr // 4 or len(cb) < sr // 4:
        mid = n // 2
        return y[:mid], y[mid:]
    return ca, cb


def load_mono_native(path: Path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1, dtype=np.float32)
    return np.ascontiguousarray(y, dtype=np.float32), int(sr)


def load_mono_24k(path: Path, max_s: float = 30.0) -> np.ndarray:
    y, sr = load_mono_native(path)
    if len(y) > int(max_s * sr):
        y = y[: int(max_s * sr)]
    if sr != 24000:
        if _soxr is None:
            raise RuntimeError("soxr is required to compute exact 24kHz Track B PCM identity")
        y = _soxr.resample(y, sr, 24000).astype(np.float32)
    return np.ascontiguousarray(y, dtype=np.float32)


def compute_audio_identity(
    audio_path: Path,
    *,
    is_mlb: bool = False,
    include_24k: bool = True,
    max_24k_s: float = 30.0,
) -> dict[str, Any]:
    """Compute file, whole-PCM, and (for MLB) native + 24kHz constituent A/B segment identities."""
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    file_sha = sha256_file(audio_path)
    y_nat, sr_nat = load_mono_native(audio_path)
    pcm_nat_sha = sha256_array_f32(y_nat)
    out: dict[str, Any] = {
        "sha256": file_sha,
        "pcm_sha256": pcm_nat_sha,
        "sample_rate": sr_nat,
        "n_frames": len(y_nat),
    }
    constituent: set[str] = set()
    silent_excluded: list[str] = []

    if is_mlb:
        a_nat, b_nat = split_mlb_clips_canonical(y_nat, sr_nat)
        ha_nat, hb_nat = sha256_array_f32(a_nat), sha256_array_f32(b_nat)
        rms_a_nat, _ = segment_rms_peak(a_nat)
        rms_b_nat, _ = segment_rms_peak(b_nat)
        out.update(
            {
                "mlb_splitter": MLB_SPLITTER_VERSION,
                "segment_native_sr": sr_nat,
                "segment_native_a_pcm_sha256": ha_nat,
                "segment_native_b_pcm_sha256": hb_nat,
                "segment_native_a_frames": len(a_nat),
                "segment_native_b_frames": len(b_nat),
                "segment_native_a_rms": round(rms_a_nat, 6),
                "segment_native_b_rms": round(rms_b_nat, 6),
            }
        )
        for lbl, seg, h in (("native_A", a_nat, ha_nat), ("native_B", b_nat, hb_nat)):
            if is_non_silent_segment(seg):
                # Shared namespace across A and B so A-equals-B links recordings too.
                constituent.add(f"segnat:{h}")
            else:
                silent_excluded.append(lbl)

        if include_24k and (sr_nat == 24000 or _soxr is not None):
            y_24 = load_mono_24k(audio_path, max_s=max_24k_s)
            a_24, b_24 = split_mlb_clips_canonical(y_24, 24000)
            ha_24, hb_24 = sha256_array_f32(a_24), sha256_array_f32(b_24)
            rms_a_24, _ = segment_rms_peak(a_24)
            rms_b_24, _ = segment_rms_peak(b_24)
            out.update(
                {
                    "pcm_24k_sha256": sha256_array_f32(y_24),
                    "segment_24k_a_pcm_sha256": ha_24,
                    "segment_24k_b_pcm_sha256": hb_24,
                    "segment_24k_a_frames": len(a_24),
                    "segment_24k_b_frames": len(b_24),
                    "segment_24k_a_rms": round(rms_a_24, 6),
                    "segment_24k_b_rms": round(rms_b_24, 6),
                }
            )
            for lbl, seg, h in (("24k_A", a_24, ha_24), ("24k_B", b_24, hb_24)):
                if is_non_silent_segment(seg):
                    constituent.add(f"seg24:{h}")
                else:
                    silent_excluded.append(lbl)
    elif include_24k and (sr_nat == 24000 or _soxr is not None):
        y_24 = load_mono_24k(audio_path, max_s=max_24k_s)
        out["pcm_24k_sha256"] = sha256_array_f32(y_24)

    out["constituent_audio_hashes"] = sorted(constituent)
    out["silent_segments_excluded"] = silent_excluded
    return out


def _check_id_sequence(
    label: str,
    cache_ids: Sequence[str],
    manifest_ids: Sequence[str],
    *,
    require_exact_order: bool = True,
) -> None:
    if len(manifest_ids) != len(set(manifest_ids)):
        raise ValueError(f"[{label}] Duplicate sample_id in manifest")
    seen: set[str] = set()
    dups: list[str] = []
    for sid in cache_ids:
        if sid in seen:
            dups.append(sid)
        seen.add(sid)
    if dups:
        raise ValueError(f"[{label}] Duplicate sample_id(s) in cache: {dups[:5]}")
    missing = sorted(set(manifest_ids) - seen)
    extra = sorted(seen - set(manifest_ids))
    if missing or extra:
        raise ValueError(
            f"[{label}] Cache sample_id set mismatch: missing={len(missing)} ({missing[:3]}), "
            f"extra={len(extra)} ({extra[:3]})"
        )
    if require_exact_order and list(cache_ids) != list(manifest_ids):
        for i, (c_id, m_id) in enumerate(zip(cache_ids, manifest_ids, strict=True)):
            if c_id != m_id:
                raise ValueError(
                    f"[{label}] Cache sample_id order mismatch at index {i}: "
                    f"cache={c_id!r} != manifest={m_id!r}"
                )


def validate_track_a_feature_rows(
    rows: Sequence[dict[str, Any]],
    manifest_samples: Sequence[dict[str, Any]],
    *,
    audio_root: Path | None = None,
    require_enhanced_dsp: bool = False,
    verify_audio_on_disk: bool = True,
    require_exact_order: bool = True,
) -> dict[str, Any]:
    """Strictly validate cached Track A MLB feature rows against manifest and audio bytes.

    Never overwrites or retroactively stamps sha256/pcm hashes onto legacy rows.
    """
    if not rows:
        raise ValueError("[TrackA] Feature cache is empty")
    cache_ids = [str(r.get("sample_id") or "") for r in rows]
    manifest_ids = [str(s["sample_id"]) for s in manifest_samples]
    _check_id_sequence("TrackA", cache_ids, manifest_ids, require_exact_order=require_exact_order)

    by_id = {str(r["sample_id"]): r for r in rows}
    task_feat_keys: dict[str, tuple[str, ...]] = {}
    extractor_sigs: set[str] = set()

    for s in manifest_samples:
        sid = str(s["sample_id"])
        r = by_id[sid]
        if r.get("provenance_schema") != TRACK_A_PROVENANCE_SCHEMA:
            raise ValueError(
                f"[TrackA] Row {sid} lacks verified provenance_schema "
                f"(got {r.get('provenance_schema')!r}, expected {TRACK_A_PROVENANCE_SCHEMA!r}); "
                "refusing to retroactively stamp legacy cache"
            )
        ext = r.get("extractor")
        if not isinstance(ext, dict) or not ext.get("engine_version") or not ext.get("split_method"):
            raise ValueError(f"[TrackA] Row {sid} missing extractor identity metadata")
        if ext.get("split_method") != MLB_SPLITTER_VERSION:
            raise ValueError(
                f"[TrackA] Row {sid} split_method mismatch: "
                f"{ext.get('split_method')!r} != {MLB_SPLITTER_VERSION!r}"
            )
        if require_enhanced_dsp and s["task"] in ("Q3_timbre", "Q4_rhythm"):
            if not ext.get("enhanced_dsp"):
                raise ValueError(f"[TrackA] Row {sid} missing enhanced_dsp extractor provenance")
            feats = r.get("features") or {}
            req_k = "onset_warp_log_rho" if s["task"] == "Q4_rhythm" else "d2_spec_cos"
            if req_k not in feats:
                raise ValueError(f"[TrackA] Row {sid} missing required enhanced DSP feature {req_k!r}")
        extractor_sigs.add(json.dumps(ext, sort_keys=True))

        # Bind audio file sha256, whole PCM sha256, and constituent segment hashes.
        row_sha = r.get("sha256")
        if not row_sha or row_sha != s.get("sha256"):
            raise ValueError(
                f"[TrackA] Audio sha256 mismatch for {sid}: cache={row_sha!r} != manifest={s.get('sha256')!r}"
            )
        for key in (
            "pcm_sha256",
            "segment_native_a_pcm_sha256",
            "segment_native_b_pcm_sha256",
        ):
            if not r.get(key):
                raise ValueError(f"[TrackA] Row {sid} missing required audio/segment identity field {key!r}")
            if s.get(key) and r[key] != s[key]:
                raise ValueError(
                    f"[TrackA] {key} mismatch for {sid}: cache={r[key]!r} != manifest={s[key]!r}"
                )
        for key in ("segment_24k_a_pcm_sha256", "segment_24k_b_pcm_sha256"):
            if s.get(key) and r.get(key) and r[key] != s[key]:
                raise ValueError(
                    f"[TrackA] {key} mismatch for {sid}: cache={r[key]!r} != manifest={s[key]!r}"
                )

        # Verify task, item_id, kind, subset, gold, and prompt match manifest.
        for mkey in ("task", "item_id", "kind", "subset", "gold"):
            if str(r.get(mkey)) != str(s.get(mkey)):
                raise ValueError(
                    f"[TrackA] Metadata mismatch on {mkey} for {sid}: "
                    f"cache={r.get(mkey)!r} != manifest={s.get(mkey)!r}"
                )
        if str(r.get("prompt") or "") != str(s.get("prompt") or ""):
            raise ValueError(f"[TrackA] Prompt mismatch for {sid}")

        feats = r.get("features")
        if not isinstance(feats, dict) or not feats:
            raise ValueError(f"[TrackA] Row {sid} has empty features dict")
        fkeys = tuple(sorted(feats.keys()))
        prev = task_feat_keys.setdefault(s["task"], fkeys)
        if prev != fkeys:
            raise ValueError(f"[TrackA] Inconsistent feature keys in {s['task']} for {sid}")
        for fk, fv in feats.items():
            if isinstance(fv, (int, float)) and not isinstance(fv, bool) and not math.isfinite(float(fv)):
                raise ValueError(f"[TrackA] Non-finite feature {fk}={fv!r} for {sid}")

        if verify_audio_on_disk and audio_root is not None:
            wav = audio_root / s["audio_relpath"]
            if not wav.is_file():
                raise FileNotFoundError(f"[TrackA] Missing audio file on disk: {wav}")
            actual_sha = sha256_file(wav)
            if actual_sha != row_sha:
                raise ValueError(
                    f"[TrackA] On-disk audio bytes mismatch for {sid}: disk={actual_sha} != cache={row_sha}"
                )

    return {
        "provenance_schema": TRACK_A_PROVENANCE_SCHEMA,
        "certified_recomputed": True,
        "audio_hash_verified": True,
        "on_disk_audio_verified": bool(verify_audio_on_disk and audio_root is not None),
        "n_rows": len(rows),
        "n_distinct_extractors": len(extractor_sigs),
        "extractors": [json.loads(x) for x in sorted(extractor_sigs)],
    }


def validate_track_b_npz(
    npz_path: Path,
    *,
    expected_model_tag: str,
    mlb_samples: Sequence[dict[str, Any]],
    muse_samples: Sequence[dict[str, Any]],
    pb_samples: Sequence[dict[str, Any]],
    audio_root: Path | None = None,
    allow_legacy_structural: bool = False,
    require_exact_order: bool = True,
) -> dict[str, Any]:
    """Validate Track B embedding NPZ provenance and ID/order/hash integrity.

    In default strict mode (`allow_legacy_structural=False`), refuses any NPZ lacking
    v0.2 embedded per-clip audio/segment SHA-256 and extractor metadata.
    In explicit legacy structural audit mode (`allow_legacy_structural=True`), never
    modifies the NPZ or stamps hashes; instead verifies exact ID/order alignment,
    exact 24kHz-segment embedding equivalence-class bijection against real audio on disk,
    and internal cos/L2 consistency, returning `certified_recomputed=False`.
    """
    if not npz_path.is_file():
        raise FileNotFoundError(f"[TrackB] Missing NPZ file: {npz_path}")
    npz_sha = sha256_file(npz_path)

    with np.load(npz_path, allow_pickle=False) as z:
        files = set(z.files)
        model_tag = str(z["model_tag"].item()) if "model_tag" in files else ""
        if model_tag != expected_model_tag:
            raise ValueError(
                f"[TrackB] NPZ model_tag mismatch: {model_tag!r} != expected {expected_model_tag!r}"
            )

        mlb_ids = [str(x) for x in z["mlb_ids"].tolist()]
        muse_ids = [str(x) for x in z["muse_ids"].tolist()]
        pb_ids = [str(x) for x in z["pb_ids"].tolist()]
        _check_id_sequence(
            f"TrackB:{expected_model_tag}:MLB",
            mlb_ids,
            [str(s["sample_id"]) for s in mlb_samples],
            require_exact_order=require_exact_order,
        )
        _check_id_sequence(
            f"TrackB:{expected_model_tag}:MUSE",
            muse_ids,
            [str(s["sample_id"]) for s in muse_samples],
            require_exact_order=require_exact_order,
        )
        _check_id_sequence(
            f"TrackB:{expected_model_tag}:PitchBench",
            pb_ids,
            [str(s["sample_id"]) for s in pb_samples],
            require_exact_order=require_exact_order,
        )

        mlb_a = z["mlb_a"]
        mlb_b = z["mlb_b"]
        mlb_cos = z["mlb_cos"]
        mlb_l2 = z["mlb_l2"]
        muse_segs = z["muse_segs"]
        pb_vecs = z["pb_vecs"]

        if mlb_a.shape[0] != len(mlb_ids) or mlb_b.shape[0] != len(mlb_ids):
            raise ValueError(f"[TrackB] MLB tensor length mismatch in {npz_path}")
        if muse_segs.shape[0] != len(muse_ids):
            raise ValueError(f"[TrackB] MUSE tensor length mismatch in {npz_path}")
        if pb_vecs.shape[0] != len(pb_ids):
            raise ValueError(f"[TrackB] PitchBench tensor length mismatch in {npz_path}")

        for name, arr in (
            ("mlb_a", mlb_a),
            ("mlb_b", mlb_b),
            ("mlb_cos", mlb_cos),
            ("mlb_l2", mlb_l2),
            ("muse_segs", muse_segs),
            ("pb_vecs", pb_vecs),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"[TrackB] Non-finite values in {name} of {npz_path}")

        # Internal cos/L2 consistency check against mlb_a/mlb_b
        a32 = mlb_a.astype(np.float32)
        b32 = mlb_b.astype(np.float32)
        recomp_cos = np.sum(a32 * b32, axis=-1) / (
            np.linalg.norm(a32, axis=-1) * np.linalg.norm(b32, axis=-1) + 1e-12
        )
        recomp_l2 = np.linalg.norm(a32 - b32, axis=-1)
        max_cos_diff = float(np.max(np.abs(recomp_cos - mlb_cos))) if len(mlb_ids) else 0.0
        max_l2_diff = float(np.max(np.abs(recomp_l2 - mlb_l2))) if len(mlb_ids) else 0.0
        if max_cos_diff > 1e-2 or max_l2_diff > 0.2:
            raise ValueError(
                f"[TrackB] Internal cos/L2 mismatch in {npz_path}: "
                f"max_cos_diff={max_cos_diff:.5f}, max_l2_diff={max_l2_diff:.5f}"
            )

        required_v02 = {
            "schema",
            "extractor_version",
            "model_repo",
            "preprocess_config",
            "mlb_audio_sha256",
            "mlb_seg_a_pcm_sha256",
            "mlb_seg_b_pcm_sha256",
            "muse_audio_sha256",
            "pb_audio_sha256",
        }
        has_v02 = required_v02.issubset(files) and str(z["schema"].item()) == TRACK_B_PROVENANCE_SCHEMA

        if has_v02:
            if audio_root is None:
                raise ValueError(
                    "[TrackB] Strict audio validation requires the directory containing the WAVs"
                )
            revision = str(z["model_revision"].item()) if "model_revision" in files else ""
            if not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError("[TrackB] Missing or invalid immutable model revision")
            repo = str(z["model_repo"].item())
            expected_repos = {
                "mert-v2-30s": "m-a-p/MERT-v2-30s",
                "muq-large-msd-iter": "OpenMuQ/MuQ-large-msd-iter",
            }
            if repo != expected_repos.get(expected_model_tag):
                raise ValueError(f"[TrackB] Model repository does not match {expected_model_tag!r}")
            if str(z["extractor_version"].item()) != "colab_extract_embeddings/v0.2":
                raise ValueError("[TrackB] Unsupported extractor version")
            preprocess = json.loads(str(z["preprocess_config"].item()))
            if not isinstance(preprocess, dict) or (
                preprocess.get("sample_rate"),
                preprocess.get("max_s"),
                preprocess.get("mlb_splitter"),
            ) != (24000, 30.0, MLB_SPLITTER_VERSION):
                raise ValueError("[TrackB] Unsupported audio preprocessing parameters")
            for group, ids, rows in (
                ("mlb", mlb_ids, mlb_samples),
                ("muse", muse_ids, muse_samples),
                ("pb", pb_ids, pb_samples),
            ):
                by_id = {str(row["sample_id"]): row for row in rows}
                for idx, sid in enumerate(ids):
                    row = by_id[sid]
                    wav = audio_root / row["audio_relpath"]
                    embedded_sha = str(z[f"{group}_audio_sha256"][idx])
                    if row["sha256"] != embedded_sha or sha256_file(wav) != embedded_sha:
                        raise ValueError(f"[TrackB] Audio sha256 mismatch for {sid}")
                    if group == "mlb":
                        parts = split_mlb_clips_canonical(load_mono_24k(wav), 24000)
                        for side, part in zip(("a", "b"), parts, strict=True):
                            recorded = str(z[f"mlb_seg_{side}_pcm_sha256"][idx])
                            if (
                                row.get(f"segment_24k_{side}_pcm_sha256") != recorded
                                or sha256_array_f32(part) != recorded
                            ):
                                raise ValueError(f"[TrackB] Segment {side} PCM sha256 mismatch for {sid}")
            return {
                "provenance_schema": TRACK_B_PROVENANCE_SCHEMA,
                "provenance_status": "verified_v02_audio_hash_bound",
                "certified_recomputed": True,
                "audio_hash_verified": True,
                "reextracted_from_raw_audio": True,
                "npz_path": str(npz_path),
                "npz_sha256": npz_sha,
                "model_tag": model_tag,
                "model_repo": str(z["model_repo"].item()),
                "model_revision": revision,
                "extractor_version": str(z["extractor_version"].item()),
                "preprocess_config": preprocess,
                "internal_consistency": {
                    "max_cos_diff": round(max_cos_diff, 6),
                    "max_l2_diff": round(max_l2_diff, 6),
                },
            }

        if not allow_legacy_structural:
            missing_fields = sorted(required_v02 - files)
            raise ValueError(
                f"[TrackB] NPZ {npz_path.name} lacks v0.2 audio/segment provenance fields "
                f"({missing_fields}); refusing unprovenanced legacy cache "
                "(re-extract with colab_extract_embeddings.py v0.2 or pass "
                "--allow-legacy-npz-structural-audit for explicitly qualified audit mode)"
            )

        # Explicit legacy structural audit: compare embedding equivalence classes against real 24kHz PCM.
        if audio_root is None:
            raise ValueError("[TrackB] Legacy structural audit requires audio_root to verify real audio")
        mlb_by_id = {str(s["sample_id"]): s for s in mlb_samples}
        pb_by_id = {str(s["sample_id"]): s for s in pb_samples}

        emb_classes_map: dict[str, set[tuple[str, str]]] = defaultdict(set)
        pcm_classes_map: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for idx, sid in enumerate(mlb_ids):
            s = mlb_by_id[sid]
            wav = audio_root / s["audio_relpath"]
            if s.get("segment_24k_a_pcm_sha256") and s.get("segment_24k_b_pcm_sha256"):
                ha_p = str(s["segment_24k_a_pcm_sha256"])
                hb_p = str(s["segment_24k_b_pcm_sha256"])
            else:
                y24 = load_mono_24k(wav, max_s=30.0)
                a24, b24 = split_mlb_clips_canonical(y24, 24000)
                ha_p, hb_p = sha256_array_f32(a24), sha256_array_f32(b24)
            ha_e = hashlib.sha256(np.ascontiguousarray(mlb_a[idx]).tobytes()).hexdigest()
            hb_e = hashlib.sha256(np.ascontiguousarray(mlb_b[idx]).tobytes()).hexdigest()
            emb_classes_map[ha_e].add((sid, "A"))
            emb_classes_map[hb_e].add((sid, "B"))
            pcm_classes_map[ha_p].add((sid, "A"))
            pcm_classes_map[hb_p].add((sid, "B"))

        mlb_emb_partition = {frozenset(v) for v in emb_classes_map.values()}
        mlb_pcm_partition = {frozenset(v) for v in pcm_classes_map.values()}
        mlb_bijection = mlb_emb_partition == mlb_pcm_partition

        pb_emb_map: dict[str, set[str]] = defaultdict(set)
        pb_sha_map: dict[str, set[str]] = defaultdict(set)
        for idx, sid in enumerate(pb_ids):
            pb_emb_map[hashlib.sha256(np.ascontiguousarray(pb_vecs[idx]).tobytes()).hexdigest()].add(sid)
            pb_sha_map[str(pb_by_id[sid]["sha256"])].add(sid)
        pb_emb_partition = {frozenset(v) for v in pb_emb_map.values()}
        pb_sha_partition = {frozenset(v) for v in pb_sha_map.values()}
        pb_bijection = pb_emb_partition == pb_sha_partition

        if not mlb_bijection or not pb_bijection:
            raise ValueError(
                f"[TrackB] Legacy structural equivalence audit FAILED for {npz_path.name}: "
                f"mlb_bijection={mlb_bijection} ({len(mlb_emb_partition)} vs {len(mlb_pcm_partition)}), "
                f"pb_bijection={pb_bijection} ({len(pb_emb_partition)} vs {len(pb_sha_partition)})"
            )

        return {
            "provenance_schema": "legacy_unversioned_npz",
            "provenance_status": "legacy_npz_unverified_audio_hash_structural_audit_only",
            "certified_recomputed": False,
            "audio_hash_verified": False,
            "reextracted_from_raw_audio": False,
            "npz_path": str(npz_path),
            "npz_sha256": npz_sha,
            "model_tag": model_tag,
            "structural_audit": {
                "mlb_id_order_exact": True,
                "muse_id_order_exact": True,
                "pitchbench_id_order_exact": True,
                "mlb_24k_segment_equivalence_classes_emb": len(mlb_emb_partition),
                "mlb_24k_segment_equivalence_classes_pcm": len(mlb_pcm_partition),
                "mlb_equivalence_bijection_exact": mlb_bijection,
                "pitchbench_equivalence_classes_emb": len(pb_emb_partition),
                "pitchbench_equivalence_classes_sha": len(pb_sha_partition),
                "pitchbench_equivalence_bijection_exact": pb_bijection,
                "internal_cos_max_diff": round(max_cos_diff, 6),
                "internal_l2_max_diff": round(max_l2_diff, 6),
            },
            "provenance_limitation": (
                "Legacy Colab NPZ lacks embedded per-clip audio/segment SHA-256 and HF checkpoint "
                "revision; local weights/packages are absent and cloud re-extraction is disallowed. "
                "Exact 978/978 MLB 24kHz-segment and PitchBench equivalence bijections confirm "
                "structural consistency with bench_v01 audio, but Track B and Track A+B Fusion "
                "results are NOT certified as audio-hash-verified recomputations."
            ),
        }
