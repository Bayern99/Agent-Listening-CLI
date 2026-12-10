"""Bach10 articulation edit identity & stem-mix parity verification for the Oracle Ladder.

Depends only on stdlib, numpy, and soundfile so both the MPS oracle pipeline and lightweight
CI eval tests execute the exact same locator and gate logic.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

INSTS = ("violin", "clarinet", "saxphone", "bassoon")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def apply_bach10_articulation_gate(
    x: np.ndarray,
    sr: int,
    onsets_s: list[float],
    span: tuple[float, float],
    *,
    keep_fraction: float = 0.4,
    min_keep_s: float = 0.08,
    fade_s: float = 0.02,
) -> np.ndarray:
    """Apply the exact eval/build.py Bach10 articulation gate to a single stem."""
    start, end = span
    gate = np.ones(len(x), dtype=np.float64)
    fade = int(fade_s * sr)
    if not onsets_s:
        return np.asarray(x, dtype=np.float32).copy()
    for onset, following in zip(onsets_s, [*onsets_s[1:], onsets_s[-1] + 1.0], strict=True):
        if not (start <= onset < end):
            continue
        keep = max((following - onset) * keep_fraction, min_keep_s)
        a, b = int((onset + keep) * sr), int(min(following, end) * sr)
        if b - a <= fade:
            continue
        gate[a : a + fade] = np.minimum(gate[a : a + fade], np.linspace(1.0, 0.0, fade))
        gate[a + fade : b] = 0.0
    return (np.asarray(x, dtype=np.float64) * gate).astype(np.float32)


def locate_edited_mix_wav(
    piece: str,
    instrument: str,
    span: tuple[float, float],
    *,
    build_manifest_path: Path,
) -> dict[str, Any]:
    """Locate and SHA-verify the exact Bach10 articulation edited mix WAV from build-manifest.json."""
    if not build_manifest_path.is_file():
        raise FileNotFoundError(f"Missing build manifest: {build_manifest_path}")
    bm = json.loads(build_manifest_path.read_text(encoding="utf-8"))
    target_span = [int(span[0]), int(span[1])]
    matches: list[tuple[str, dict[str, Any]]] = []
    for k, v in bm.items():
        rec = v.get("recipe")
        if not isinstance(rec, dict):
            continue
        rec_span = rec.get("span")
        if (
            rec.get("op") == "bach10-edit"
            and rec.get("piece") == piece
            and rec.get("edit") == "articulation"
            and rec.get("instrument") == instrument
            and isinstance(rec_span, list)
            and len(rec_span) == 2
            and [int(rec_span[0]), int(rec_span[1])] == target_span
        ):
            matches.append((k, v))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 articulation edit entry for {piece}/{instrument}/{target_span}, "
            f"found {len(matches)}"
        )
    key, entry = matches[0]
    wav_path = Path(entry["path"])
    if not wav_path.is_file():
        raise FileNotFoundError(f"Missing edited Bach10 WAV for {piece}: {wav_path}")
    actual_sha = sha256_file(wav_path)
    expected_sha = entry.get("sha256")
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {wav_path}: {actual_sha} != manifest {expected_sha}")
    return {
        "manifest_key": key,
        "recipe": entry["recipe"],
        "path": wav_path,
        "sha256": actual_sha,
    }


def verify_edited_mix_matches_stems(
    edit_mix_wav: Path,
    stem_paths: dict[str, Path],
    edit_inst: str,
    onsets_s: list[float],
    span: tuple[float, float],
    *,
    mix_gain: float = 0.5,
) -> tuple[np.ndarray, int, float]:
    """Build edited culprit stem via exact eval/build.py gate and assert mix parity with edit_mix_wav."""
    stems_data: dict[str, np.ndarray] = {}
    sr_ref = 0
    for inst in INSTS:
        arr, sr = sf.read(str(stem_paths[inst]), dtype="float64")
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1, dtype=np.float64)
        stems_data[inst] = arr
        sr_ref = int(sr)
    edited_culprit = apply_bach10_articulation_gate(stems_data[edit_inst], sr_ref, onsets_s, span)
    recon_mix = (
        sum((edited_culprit.astype(np.float64) if inst == edit_inst else stems_data[inst]) for inst in INSTS)
        * mix_gain
    )
    actual_mix, sr_mix = sf.read(str(edit_mix_wav), dtype="float64")
    if actual_mix.ndim > 1:
        actual_mix = np.mean(actual_mix, axis=1, dtype=np.float64)
    if int(sr_mix) != sr_ref or len(actual_mix) != len(recon_mix):
        raise ValueError(
            f"Edited mix shape/rate mismatch for {edit_mix_wav}: "
            f"({len(actual_mix)}, {sr_mix}) != ({len(recon_mix)}, {sr_ref})"
        )
    max_err = float(np.max(np.abs(recon_mix - actual_mix)))
    if max_err > 1e-4:
        raise AssertionError(
            f"Edited mix {edit_mix_wav} does not match reconstructed edited stems "
            f"(max_abs_err={max_err:.6g} > 1e-4)"
        )
    return edited_culprit, sr_ref, round(max_err, 8)
