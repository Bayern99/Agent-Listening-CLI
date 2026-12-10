"""Tier 0.5 Commercial-Safe Neural-Symbolic Music Perception Engine.

Runs strictly OUTSIDE `src/agent_listening/` inside the isolated `tier05-venv`
(Apache-2.0 Dettato + MIT Beat This! + NumPy/SciPy acoustic physics).

All emitted measurements are strictly culture-neutral physical/event descriptors:
Hz, cents, onset/offset seconds, IOI, beat salience, polyphonic event counts,
duty cycles, circular 100-cent grid concentration, and interval-contour correlations.
No Western key/meter/12-TET labels are emitted in the core physical schema.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn as nn
import torch.nn.functional as F
from beat_this.inference import Audio2Frames
from beat_this.model.postprocessor import Postprocessor
from dettato import Dettato
from dettato.grouper import retune as dettato_retune
from dettato.transcriber.model import AxialAttn, LaneBlock, LaneGRU, PitchMix
from scipy import signal as scipy_signal
from torch.nn.utils.fusion import fuse_conv_bn_eval

ENGINE_VERSION = "tier05-ns-v1.0"
LICENSE_TAG = "commercial-safe (Apache-2.0 Dettato + MIT Beat-This + MIT DSP)"


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_mono(
    audio_path: str | Path,
    focus: tuple[float, float] | None = None,
    max_read_s: float | None = None,
) -> tuple[np.ndarray, int, float]:
    with sf.SoundFile(str(audio_path)) as fh:
        sr = int(fh.samplerate)
        total_frames = int(fh.frames)
        if focus is not None:
            start_f = max(0, min(total_frames, round(focus[0] * sr)))
            end_f = max(start_f, min(total_frames, round(focus[1] * sr)))
            fh.seek(start_f)
            data = fh.read(max(1, end_f - start_f), dtype="float32")
            offset_s = start_f / sr
        elif max_read_s is not None and total_frames > round(max_read_s * sr):
            data = fh.read(round(max_read_s * sr), dtype="float32")
            offset_s = 0.0
        else:
            data = fh.read(dtype="float32")
            offset_s = 0.0
    if data.ndim > 1:
        data = np.mean(data, axis=1, dtype=np.float32)
    return np.ascontiguousarray(data, dtype=np.float32), sr, float(offset_s)


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _hz_to_cents(hz: float) -> float:
    return 1200.0 * math.log2(max(hz, 1e-6) / 440.0)


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64) / max(temp, 1e-4)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def _file_identity(path: Path) -> str:
    """Content-verified input identity shared by top-level and nested AMT caches."""
    st = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return f"{ENGINE_VERSION}|{path}|{st.st_size}|{st.st_mtime_ns}|{h.hexdigest()}"


def _select_active_window(y: np.ndarray, sr: int, max_s: float) -> tuple[np.ndarray, float]:
    dur = len(y) / sr
    if dur <= max_s:
        return y, 0.0
    win = int(max_s * sr)
    hop = max(sr, win // 4)
    best_e = -1.0
    best_i = 0
    for i in range(0, max(1, len(y) - win + 1), hop):
        seg = y[i : i + win]
        e = float(np.mean(seg * seg))
        if e > best_e:
            best_e = e
            best_i = i
    return y[best_i : best_i + win], best_i / sr


def continuous_tuning_physics(y: np.ndarray, sr: int, *, base_offset_s: float = 0.0) -> dict[str, Any]:
    """Culture-neutral 100-cent grid concentration via high-res parabolic spectral peaks.

    Invariant to global reference pitch (A415, A440, A444 all yield high concentration R);
    non-12-TET systems (Javanese Slendro/Pelog, microtonal modes) yield low R and high
    median deviation from any uniform 100-cent grid.
    """
    seg, win_off = _select_active_window(y, sr, max_s=45.0)
    win_dur = (len(seg) / float(sr)) if sr > 0 else 0.0
    cov = {
        "local_start_s": round(win_off, 3),
        "local_end_s": round(win_off + win_dur, 3),
        "analyzed_start_s": round(base_offset_s + win_off, 3),
        "analyzed_end_s": round(base_offset_s + win_off + win_dur, 3),
    }
    target_sr = 22050
    if sr != target_sr:
        seg = soxr.resample(seg, sr, target_sr).astype(np.float32)
    n_fft = 8192
    hop = 1102
    if len(seg) < n_fft:
        seg = np.pad(seg, (0, n_fft - len(seg)))
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(seg) - n_fft) // hop
    freqs = np.fft.rfftfreq(n_fft, 1.0 / target_sr)
    lo_bin = int(np.searchsorted(freqs, 100.0))
    hi_bin = int(np.searchsorted(freqs, 2000.0))

    frame_peaks_cents: list[float] = []
    frame_weights: list[float] = []
    step = max(1, n_frames // 400)
    for fi in range(0, n_frames, step):
        fr = seg[fi * hop : fi * hop + n_fft] * win
        rms = float(np.sqrt(np.mean(fr * fr) + 1e-12))
        if rms < 1e-3:
            continue
        mag = np.abs(np.fft.rfft(fr))
        sub = mag[lo_bin:hi_bin]
        if len(sub) < 5:
            continue
        med = float(np.median(sub)) + 1e-9
        peaks, props = scipy_signal.find_peaks(sub, height=med * 4.0, prominence=med * 3.0, distance=6)
        if len(peaks) == 0:
            continue
        top_idx = peaks[np.argsort(props["peak_heights"])[-4:]]
        for pk in top_idx:
            bi = lo_bin + int(pk)
            if 1 <= bi < len(mag) - 1:
                y0, y1, y2 = (
                    math.log(mag[bi - 1] + 1e-12),
                    math.log(mag[bi] + 1e-12),
                    math.log(mag[bi + 1] + 1e-12),
                )
                denom = y0 - 2.0 * y1 + y2
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
                delta = max(-0.5, min(0.5, delta))
                hz = (bi + delta) * (target_sr / n_fft)
            else:
                hz = float(freqs[bi])
            if 100.0 <= hz <= 2000.0:
                c = _hz_to_cents(hz)
                frame_peaks_cents.append(c)
                frame_weights.append(float(mag[bi]))

    if len(frame_peaks_cents) < 12:
        return {
            "available": False,
            **cov,
            "n_peaks": len(frame_peaks_cents),
            "circular_resultant_r": None,
            "median_grid_dev_cents": None,
            "p75_grid_dev_cents": None,
            "ref_offset_cents": None,
        }

    c_arr = np.asarray(frame_peaks_cents, dtype=np.float64)
    w_arr = np.asarray(frame_weights, dtype=np.float64)
    w_arr = w_arr / (np.sum(w_arr) + 1e-12)

    # Fold modulo 100 cents onto unit circle to find optimal reference offset invariant to A4 tuning
    angles = 2.0 * math.pi * (c_arr / 100.0)
    z = np.sum(w_arr * np.exp(1j * angles))
    r_val = float(np.abs(z))
    theta0_rad = float(np.angle(z))
    ref_offset_c = (theta0_rad / (2.0 * math.pi)) * 100.0

    shifted = (c_arr - ref_offset_c + 50.0) % 100.0 - 50.0
    abs_dev = np.abs(shifted)
    in_grid_20 = float(np.sum(w_arr[abs_dev <= 20.0]))
    hist, _ = np.histogram(shifted, bins=20, range=(-50.0, 50.0), weights=w_arr)
    hist_nz = hist[hist > 1e-12]
    grid_entropy = float(-np.sum(hist_nz * np.log(hist_nz)) / math.log(20.0))

    return {
        "available": True,
        **cov,
        "n_peaks": len(c_arr),
        "circular_resultant_r": round(r_val, 4),
        "median_grid_dev_cents": round(float(np.median(abs_dev)), 2),
        "p75_grid_dev_cents": round(float(np.percentile(abs_dev, 75)), 2),
        "in_20c_grid_fraction": round(in_grid_20, 4),
        "folded_cent_entropy": round(grid_entropy, 4),
        "ref_offset_cents": round(ref_offset_c, 2),
    }


def continuous_f0_contour(y: np.ndarray, sr: int, hop_s: float = 0.04) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight harmonic-product / autocorrelation F0 tracker for solo/microtonal fallback."""
    target_sr = 16000
    sig = soxr.resample(y, sr, target_sr).astype(np.float32) if sr != target_sr else y
    win = 1024
    hop = max(128, round(hop_s * target_sr))
    if len(sig) < win:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    n_frames = 1 + (len(sig) - win) // hop
    min_lag = int(target_sr / 1400.0)
    max_lag = int(target_sr / 60.0)
    times = []
    f0s = []
    rms_all = np.array([float(np.sqrt(np.mean(sig[i * hop : i * hop + win] ** 2))) for i in range(n_frames)])
    rms_thr = max(1e-4, float(np.percentile(rms_all, 85)) * 0.15)
    for i in range(n_frames):
        if rms_all[i] < rms_thr:
            continue
        fr = sig[i * hop : i * hop + win]
        fr = fr - np.mean(fr)
        ac = np.correlate(fr, fr, mode="full")[win - 1 :]
        if ac[0] <= 1e-10:
            continue
        ac = ac / ac[0]
        sub = ac[min_lag : min(max_lag, len(ac))]
        if len(sub) < 3:
            continue
        pk = int(np.argmax(sub))
        if sub[pk] >= 0.45:
            lag = min_lag + pk
            times.append((i * hop + 0.5 * win) / target_sr)
            f0s.append(target_sr / float(lag))
    return np.asarray(times, dtype=np.float64), np.asarray(f0s, dtype=np.float64)


def compute_pitch_contour_features(
    notes: list[dict[str, Any]],
    y: np.ndarray,
    sr: int,
    *,
    local_start_s: float = 0.0,
    base_offset_s: float = 0.0,
) -> dict[str, Any]:
    """Compute culture-neutral pitch contour geometry and 4-way contour probabilities."""
    win_dur = (len(y) / float(sr)) if sr > 0 else 0.0
    cov = {
        "local_start_s": round(local_start_s, 3),
        "local_end_s": round(local_start_s + win_dur, 3),
        "analyzed_start_s": round(base_offset_s + local_start_s, 3),
        "analyzed_end_s": round(base_offset_s + local_start_s + win_dur, 3),
    }
    pts: list[tuple[float, float]] = []
    source_used = "dettato_notes"
    if len(notes) >= 3:
        ordered = sorted(notes, key=lambda n: (n["onset_s"], -n["pitch_hz"]))
        clusters: list[list[dict[str, Any]]] = []
        for n in ordered:
            if not clusters or (n["onset_s"] - clusters[-1][0]["onset_s"]) > 0.06:
                clusters.append([n])
            else:
                clusters[-1].append(n)
        for cl in clusters:
            top = max(cl, key=lambda x: (x["pitch_hz"], x["salience"]))
            pts.append((float(top["onset_s"]), _hz_to_cents(float(top["pitch_hz"]))))
    if len(pts) < 3:
        source_used = "autocorr_f0"
        ts, f0s = continuous_f0_contour(y, sr)
        if len(ts) >= 3:
            c_raw = np.array([_hz_to_cents(f) for f in f0s], dtype=np.float64)
            k_med = min(5, len(c_raw) if len(c_raw) % 2 == 1 else max(1, len(c_raw) - 1))
            c_med = scipy_signal.medfilt(c_raw, kernel_size=k_med) if k_med >= 3 else c_raw
            pts = [(float(t), float(c)) for t, c in zip(ts, c_med, strict=True)]

    if len(pts) < 3:
        return {
            "available": False,
            **cov,
            "source": source_used,
            "n_points": len(pts),
            "contour_probs": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
        }

    t_arr = np.array([p[0] for p in pts], dtype=np.float64)
    c_arr = np.array([p[1] for p in pts], dtype=np.float64)
    t_span = max(1e-3, float(t_arr[-1] - t_arr[0]))
    u = (t_arr - t_arr[0]) / t_span

    n = len(c_arr)
    k_edge = max(1, min(2, n // 5))
    c_start = float(np.median(c_arr[:k_edge]))
    c_end = float(np.median(c_arr[-k_edge:]))
    c_min = float(np.min(c_arr))
    c_max = float(np.max(c_arr))
    span_c = max(50.0, c_max - c_min)

    peak_idx = int(np.argmax(c_arr))
    trough_idx = int(np.argmin(c_arr))
    peak_u = float(u[peak_idx])
    trough_u = float(u[trough_idx])

    z = (c_arr - np.mean(c_arr)) / (np.std(c_arr) + 1e-6)
    t_asc = 2.0 * u - 1.0
    best_arch = -2.0
    best_inv = -2.0
    for h in (0.35, 0.45, 0.50, 0.55, 0.65):
        arch = np.where(u <= h, u / h, (1.0 - u) / (1.0 - h))
        arch_z = (arch - np.mean(arch)) / (np.std(arch) + 1e-6)
        corr_a = float(np.mean(z * arch_z))
        if corr_a > best_arch:
            best_arch = corr_a
        if -corr_a > best_inv:
            best_inv = -corr_a

    corr_asc = float(np.mean(z * ((t_asc - np.mean(t_asc)) / (np.std(t_asc) + 1e-6))))
    corr_desc = -corr_asc

    net_norm = (c_end - c_start) / span_c
    mid_mask = (u >= 0.25) & (u <= 0.75)
    c_mid_max = float(np.max(c_arr[mid_mask])) if np.any(mid_mask) else c_max
    c_mid_min = float(np.min(c_arr[mid_mask])) if np.any(mid_mask) else c_min
    arch_prom = min(c_mid_max - c_start, c_mid_max - c_end) / span_c
    inv_prom = min(c_start - c_mid_min, c_end - c_mid_min) / span_c

    scores = np.array(
        [
            best_arch + 0.65 * arch_prom - 0.35 * abs(net_norm),
            best_inv + 0.65 * inv_prom - 0.35 * abs(net_norm),
            corr_asc + 0.55 * net_norm - 0.25 * max(arch_prom, inv_prom),
            corr_desc - 0.55 * net_norm - 0.25 * max(arch_prom, inv_prom),
        ],
        dtype=np.float64,
    )
    probs = _softmax(scores * 4.5)
    labels = ("A", "B", "C", "D")
    return {
        "available": True,
        **cov,
        "source": source_used,
        "n_points": n,
        "start_hz": round(440.0 * (2.0 ** (c_start / 1200.0)), 2),
        "end_hz": round(440.0 * (2.0 ** (c_end / 1200.0)), 2),
        "min_hz": round(440.0 * (2.0 ** (c_min / 1200.0)), 2),
        "max_hz": round(440.0 * (2.0 ** (c_max / 1200.0)), 2),
        "net_delta_cents": round(c_end - c_start, 1),
        "span_cents": round(span_c, 1),
        "peak_rel_pos": round(peak_u, 3),
        "trough_rel_pos": round(trough_u, 3),
        "template_corrs": {
            "Arch": round(best_arch, 4),
            "InvArch": round(best_inv, 4),
            "Asc": round(corr_asc, 4),
            "Desc": round(corr_desc, 4),
        },
        "contour_logits": {lbl: round(float(scores[i]), 4) for i, lbl in enumerate(labels)},
        "contour_probs": {lbl: round(float(probs[i]), 4) for i, lbl in enumerate(labels)},
    }


def compute_polyphony_and_voices(
    notes: list[dict[str, Any]],
    duration_s: float,
    *,
    time_offset_s: float = 0.0,
    local_start_s: float = 0.0,
    grouper_used: bool = False,
) -> dict[str, Any]:
    """Compute concurrent polyphony timeline, grouped source counts, register entries, and duty cycles.

    `notes` are in local segment coordinates [0, duration_s]; emitted event timestamps
    (`first_onset_s`, `register_entries_s`) and coverage bounds (`analyzed_start_s`, `analyzed_end_s`)
    are shifted by `time_offset_s` into recording time, while `local_start_s`/`local_end_s` record
    excerpt-relative coverage.
    """
    cov = {
        "local_start_s": round(local_start_s, 3),
        "local_end_s": round(local_start_s + max(0.0, duration_s), 3),
        "analyzed_start_s": round(time_offset_s, 3),
        "analyzed_end_s": round(time_offset_s + max(0.0, duration_s), 3),
    }
    if not notes:
        return {
            "available": False,
            **cov,
            "grouper_used": grouper_used,
            "n_notes": 0,
            "max_concurrent": 0,
            "p95_concurrent": 0,
            "p90_concurrent": 0,
            "mean_concurrent": 0.0,
            "distinct_tracks": 0,
            "source_count": 0 if grouper_used else None,
            "max_concurrent_tracks": 0 if grouper_used else None,
            "p95_concurrent_tracks": 0.0 if grouper_used else None,
            "p90_concurrent_tracks": 0.0 if grouper_used else None,
            "chord_synchrony_frac": 0.0,
            "pitch_span_cents": 0.0,
            "tracks": [],
            "pitch_rank_voices": [],
            "register_entries_s": {"low": None, "mid": None, "high": None},
            "register_entry_order": [],
            "entry_spread_s": None,
        }

    # Filter low-salience harmonic ghosts (<0.30) and trim 60ms legato release tails to avoid
    # counting beat-transition overlaps as extra simultaneous voices; count distinct MIDI pitches/frame
    # separately from distinct grouped source tracks/frame.
    hop = 0.02
    span_dur = max(duration_s, max(float(n["offset_s"]) for n in notes))
    n_frames = max(1, math.ceil(span_dur / hop))
    frame_pitches: list[set[int]] = [set() for _ in range(n_frames)]
    frame_tracks: list[set[int]] = [set() for _ in range(n_frames)]
    salient_notes = [
        n for n in notes if float(n.get("salience", 1.0)) >= 0.30 and float(n["duration_s"]) >= 0.06
    ]
    used_notes = salient_notes if len(salient_notes) >= 4 else notes
    for n in used_notes:
        eff_off = max(float(n["onset_s"]) + 0.04, float(n["offset_s"]) - 0.06)
        i0 = max(0, min(n_frames - 1, int(float(n["onset_s"]) / hop)))
        i1 = max(i0 + 1, min(n_frames, math.ceil(eff_off / hop)))
        p_bin = int(n.get("midi_est", round(69.0 + 12.0 * math.log2(max(float(n["pitch_hz"]), 1.0) / 440.0))))
        t_idx_n = int(n.get("track_idx", 0))
        for fi in range(i0, i1):
            frame_pitches[fi].add(p_bin)
            frame_tracks[fi].add(t_idx_n)
    conc = np.array([len(s) for s in frame_pitches], dtype=np.int32)
    active = conc[conc > 0]
    max_c = int(np.max(active)) if len(active) else 0
    p95_c = float(np.percentile(active, 95)) if len(active) else 0.0
    p90_c = float(np.percentile(active, 90)) if len(active) else 0.0
    p75_c = float(np.percentile(active, 75)) if len(active) else 0.0
    mean_c = float(np.mean(active)) if len(active) else 0.0

    conc_tr = np.array([len(s) for s in frame_tracks], dtype=np.int32)
    active_tr = conc_tr[conc_tr > 0]
    max_ct = int(np.max(active_tr)) if len(active_tr) else 0
    p95_ct = float(np.percentile(active_tr, 95)) if len(active_tr) else 0.0
    p90_ct = float(np.percentile(active_tr, 90)) if len(active_tr) else 0.0

    # Measure intra-track chord synchrony: fraction of notes sharing an onset (<= 35 ms) with a different
    # pitch inside the same track (high for single-instrument block chords, low for independent lines).
    by_track: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for n in notes:
        key = (int(n["track_idx"]), str(n["track_name"]))
        by_track.setdefault(key, []).append(n)

    sync_notes = 0
    for t_notes in by_track.values():
        ts_ord = sorted(t_notes, key=lambda x: float(x["onset_s"]))
        n_t = len(ts_ord)
        for i in range(n_t):
            oi = float(ts_ord[i]["onset_s"])
            pi = int(ts_ord[i].get("midi_est", round(float(ts_ord[i]["pitch_hz"]))))
            has_peer = False
            for j in range(i - 1, -1, -1):
                if oi - float(ts_ord[j]["onset_s"]) > 0.035:
                    break
                if int(ts_ord[j].get("midi_est", round(float(ts_ord[j]["pitch_hz"])))) != pi:
                    has_peer = True
                    break
            if not has_peer:
                for j in range(i + 1, n_t):
                    if float(ts_ord[j]["onset_s"]) - oi > 0.035:
                        break
                    if int(ts_ord[j].get("midi_est", round(float(ts_ord[j]["pitch_hz"])))) != pi:
                        has_peer = True
                        break
            if has_peer:
                sync_notes += 1
    chord_sync_frac = round(sync_notes / max(len(notes), 1), 3)

    tracks_out: list[dict[str, Any]] = []
    for (t_idx, t_name), t_notes in sorted(by_track.items()):
        t_notes_s = sorted(t_notes, key=lambda x: x["onset_s"])
        hzs = [x["pitch_hz"] for x in t_notes_s]
        durs = [x["duration_s"] for x in t_notes_s]
        iois = [
            t_notes_s[i + 1]["onset_s"] - t_notes_s[i]["onset_s"]
            for i in range(len(t_notes_s) - 1)
            if (t_notes_s[i + 1]["onset_s"] - t_notes_s[i]["onset_s"]) >= 0.05
        ]
        duties = [
            min(1.2, t_notes_s[i]["duration_s"] / (t_notes_s[i + 1]["onset_s"] - t_notes_s[i]["onset_s"]))
            for i in range(len(t_notes_s) - 1)
            if 0.08 <= (t_notes_s[i + 1]["onset_s"] - t_notes_s[i]["onset_s"]) <= 2.5
        ]
        last_off_loc = max(float(x["offset_s"]) for x in t_notes_s)
        tracks_out.append(
            {
                "track_idx": t_idx,
                "track_name": t_name,
                "note_count": len(t_notes_s),
                "median_pitch_hz": round(float(np.median(hzs)), 2),
                "p10_pitch_hz": round(float(np.percentile(hzs, 10)), 2),
                "p90_pitch_hz": round(float(np.percentile(hzs, 90)), 2),
                "first_onset_s": round(float(t_notes_s[0]["onset_s"]) + time_offset_s, 3),
                "last_offset_s": round(min(duration_s, last_off_loc) + time_offset_s, 3),
                "median_duration_s": round(float(np.median(durs)), 3),
                "median_ioi_s": round(float(np.median(iois)), 3) if iois else None,
                "median_duty_cycle": round(float(np.median(duties)), 3) if duties else None,
                "short_note_frac": round(float(np.mean([d < 0.25 for d in durs])), 3),
            }
        )
    tracks_out.sort(key=lambda x: x["median_pitch_hz"], reverse=True)

    min_src_notes = max(2, int(0.03 * len(notes)))
    active_sources = [t for t in tracks_out if t["note_count"] >= min_src_notes]
    source_count = (len(active_sources) if active_sources else len(tracks_out)) if grouper_used else None

    k_voices = max(1, min(4, round(p90_c) if p90_c >= 1.5 else 1))
    rank_streams: list[list[dict[str, Any]]] = [[] for _ in range(k_voices)]
    all_hz = np.array([n["pitch_hz"] for n in notes], dtype=np.float64)
    pitch_span_cents = round(
        _hz_to_cents(float(np.max(all_hz))) - _hz_to_cents(float(np.min(all_hz))),
        1,
    )
    edges = np.quantile(all_hz, np.linspace(0.0, 1.0, k_voices + 1)) if k_voices > 1 else np.array([0.0, 1e9])
    for n in sorted(notes, key=lambda x: x["onset_s"]):
        idx = 0
        if k_voices > 1:
            q_bin = int(np.searchsorted(edges[1:-1], n["pitch_hz"], side="right"))
            idx = (k_voices - 1) - min(k_voices - 1, q_bin)
        rank_streams[idx].append(n)

    rank_voices_out: list[dict[str, Any]] = []
    for v_idx, v_notes in enumerate(rank_streams):
        if not v_notes:
            continue
        v_notes.sort(key=lambda x: x["onset_s"])
        durs = [x["duration_s"] for x in v_notes]
        duties = []
        for i in range(len(v_notes) - 1):
            ioi = v_notes[i + 1]["onset_s"] - v_notes[i]["onset_s"]
            if 0.08 <= ioi <= 2.5:
                duties.append(min(1.2, v_notes[i]["duration_s"] / ioi))
        rank_voices_out.append(
            {
                "voice_rank_from_top": v_idx,
                "note_count": len(v_notes),
                "median_pitch_hz": round(float(np.median([x["pitch_hz"] for x in v_notes])), 2),
                "median_duration_s": round(float(np.median(durs)), 3),
                "median_duty_cycle": round(float(np.median(duties)), 3) if duties else None,
                "detached_frac": round(float(np.mean([d < 0.60 for d in duties])), 3) if duties else None,
            }
        )

    p33 = float(np.percentile(all_hz, 33))
    p67 = float(np.percentile(all_hz, 67))
    reg_notes: dict[str, list[dict[str, Any]]] = {"low": [], "mid": [], "high": []}
    for n in sorted(notes, key=lambda x: x["onset_s"]):
        if n["pitch_hz"] < p33:
            reg_notes["low"].append(n)
        elif n["pitch_hz"] > p67:
            reg_notes["high"].append(n)
        else:
            reg_notes["mid"].append(n)
    reg_entries: dict[str, float | None] = {}
    for r_name, r_list in reg_notes.items():
        entry_t: float | None = None
        for i, n in enumerate(r_list):
            if i + 1 < len(r_list) and (r_list[i + 1]["onset_s"] - n["onset_s"]) <= 3.0:
                entry_t = round(float(n["onset_s"]) + time_offset_s, 3)
                break
        if entry_t is None and r_list:
            entry_t = round(float(r_list[0]["onset_s"]) + time_offset_s, 3)
        reg_entries[r_name] = entry_t
    present_regs = [(k, v) for k, v in reg_entries.items() if v is not None]
    ordered_regs = [k for k, _ in sorted(present_regs, key=lambda kv: kv[1])]
    entry_spread: float | None = (
        round(max(v for _, v in present_regs) - min(v for _, v in present_regs), 3)
        if len(present_regs) == 3
        else None
    )

    return {
        "available": True,
        **cov,
        "grouper_used": grouper_used,
        "n_notes": len(notes),
        "max_concurrent": max_c,
        "p95_concurrent": round(p95_c, 2),
        "p90_concurrent": round(p90_c, 2),
        "p75_concurrent": round(p75_c, 2),
        "mean_concurrent": round(mean_c, 2),
        "distinct_tracks": len(tracks_out),
        "source_count": source_count,
        "max_concurrent_tracks": max_ct if grouper_used else None,
        "p95_concurrent_tracks": round(p95_ct, 2) if grouper_used else None,
        "p90_concurrent_tracks": round(p90_ct, 2) if grouper_used else None,
        "chord_synchrony_frac": chord_sync_frac,
        "pitch_span_cents": pitch_span_cents,
        "tracks": tracks_out,
        "pitch_rank_voices": rank_voices_out,
        "register_entries_s": reg_entries,
        "register_entry_order": ordered_regs,
        "entry_spread_s": entry_spread,
    }


def compute_motif_recurrence(
    notes: list[dict[str, Any]],
    duration_s: float,
    *,
    time_offset_s: float = 0.0,
    local_start_s: float = 0.0,
) -> dict[str, Any]:
    """Culture-neutral opening-theme self-similarity, inversion, and return detection.

    `notes` are in local segment coordinates [0, duration_s]; emitted windows and return bounds are
    clamped to [0, duration_s] and shifted once by `time_offset_s` into recording time.
    """
    cov = {
        "local_start_s": round(local_start_s, 3),
        "local_end_s": round(local_start_s + max(0.0, duration_s), 3),
        "analyzed_start_s": round(time_offset_s, 3),
        "analyzed_end_s": round(time_offset_s + max(0.0, duration_s), 3),
    }
    if len(notes) < 12 or duration_s < 15.0:
        return {"available": False, **cov, "motif_returns": [], "total_occurrences": 0}

    hop = 0.05
    n_frames = math.ceil(duration_s / hop)
    contour = np.full(n_frames, np.nan, dtype=np.float64)
    for n in sorted(notes, key=lambda x: x["pitch_hz"]):
        on_loc = float(n["onset_s"])
        off_loc = float(n["offset_s"])
        if off_loc <= 0.0 or on_loc >= duration_s:
            continue
        i0 = max(0, min(n_frames - 1, int(max(0.0, on_loc) / hop)))
        i1 = max(i0 + 1, min(n_frames, math.ceil(min(duration_s, off_loc) / hop)))
        c = _hz_to_cents(float(n["pitch_hz"]))
        contour[i0:i1] = c

    valid = np.where(~np.isnan(contour))[0]
    if len(valid) < 40:
        return {"available": False, **cov, "motif_returns": [], "total_occurrences": 0}
    start_idx = int(valid[0])
    end_idx = min(n_frames, start_idx + int(8.0 / hop))
    gap_run = 0
    for idx in range(start_idx + int(4.0 / hop), min(n_frames, start_idx + int(12.0 / hop))):
        if np.isnan(contour[idx]):
            gap_run += 1
            if gap_run >= int(1.0 / hop):
                end_idx = idx - gap_run
                break
        else:
            gap_run = 0
    w_len = end_idx - start_idx
    if w_len < int(3.0 / hop):
        return {"available": False, **cov, "motif_returns": [], "total_occurrences": 0}

    tmpl = contour[start_idx:end_idx]
    t_mask = ~np.isnan(tmpl)
    if np.mean(t_mask) < 0.4:
        return {"available": False, **cov, "motif_returns": [], "total_occurrences": 0}
    tmpl_c = tmpl[t_mask] - np.mean(tmpl[t_mask])
    tmpl_norm = float(np.linalg.norm(tmpl_c)) + 1e-6

    norm_corrs = np.zeros(max(1, n_frames - w_len), dtype=np.float64)
    inv_corrs = np.zeros_like(norm_corrs)
    ret_corrs = np.zeros_like(norm_corrs)
    trans_c = np.zeros_like(norm_corrs)

    tmpl_full = np.where(t_mask, tmpl - np.mean(tmpl[t_mask]), 0.0)
    tmpl_ret = tmpl_full[::-1]
    step = 2
    for i in range(0, len(norm_corrs), step):
        seg = contour[i : i + w_len]
        m = (~np.isnan(seg)) & t_mask
        if np.sum(m) < max(15, int(0.45 * np.sum(t_mask))):
            continue
        s_vals = seg[m]
        t_vals = tmpl[m]
        s_c = s_vals - np.mean(s_vals)
        t_c = t_vals - np.mean(t_vals)
        denom = (float(np.linalg.norm(s_c)) * float(np.linalg.norm(t_c))) + 1e-6
        corr = float(np.dot(s_c, t_c)) / denom
        norm_corrs[i] = corr
        inv_corrs[i] = -corr
        trans_c[i] = float(np.mean(s_vals) - np.mean(t_vals))
        seg_fill = np.where(~np.isnan(seg), seg - np.nanmean(seg), 0.0)
        r_denom = (float(np.linalg.norm(seg_fill)) * tmpl_norm) + 1e-6
        ret_corrs[i] = float(np.dot(seg_fill, tmpl_ret)) / r_denom

    best_curve = np.maximum(norm_corrs, inv_corrs)
    min_dist = max(1, int(0.8 * w_len))
    # Pad leading zero so an opening motif starting at t=0.0s (index 0) is detected consistently.
    padded_peaks, _ = scipy_signal.find_peaks(
        np.pad(best_curve, (1, 0), constant_values=0.0), height=0.72, distance=min_dist
    )
    peaks = padded_peaks - 1
    returns: list[dict[str, Any]] = []
    for pk in peaks:
        t0_loc = min(duration_s, float(pk * hop))
        t1_loc = min(duration_s, t0_loc + w_len * hop)
        nc = float(norm_corrs[pk])
        ic = float(inv_corrs[pk])
        rc = float(ret_corrs[pk])
        tc = float(trans_c[pk])
        if pk < int(0.5 * w_len):
            tf = "opening"
        elif ic > nc and ic >= 0.72:
            tf = "inverted"
        elif rc > max(nc, ic) and rc >= 0.72:
            tf = "retrograde"
        elif abs(tc) >= 150.0:
            tf = "transposed"
        else:
            tf = "unchanged"
        returns.append(
            {
                "start_s": round(time_offset_s + t0_loc, 2),
                "end_s": round(time_offset_s + t1_loc, 2),
                "transform": tf,
                "normal_corr": round(nc, 3),
                "inverted_corr": round(ic, 3),
                "retrograde_corr": round(rc, 3),
                "transposition_cents": round(tc, 1),
            }
        )
    open_s = round(time_offset_s + min(duration_s, start_idx * hop), 2)
    open_e = round(time_offset_s + min(duration_s, end_idx * hop), 2)
    return {
        "available": True,
        **cov,
        "opening_window_s": [open_s, open_e],
        "total_occurrences": len(returns),
        "motif_returns": returns,
    }


def split_mlb_clips(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Segment MusicListenBench `[clip A] + [~1s silence] + [clip B]` audio accurately."""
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
    best_rel = int(np.argmin(win_means))
    gap_start = lo + best_rel
    gap_end = gap_start + win_fr
    thr = max(1e-4, float(np.max(env)) * 0.03)
    while gap_start > int(0.15 * n_fr) and env[gap_start - 1] < thr:
        gap_start -= 1
    while gap_end < int(0.85 * n_fr) and env[gap_end] < thr:
        gap_end += 1
    clip_a = y[: gap_start * hop]
    clip_b = y[gap_end * hop :]
    if len(clip_a) < sr // 4 or len(clip_b) < sr // 4:
        mid = n // 2
        return y[:mid], y[mid:]
    return clip_a, clip_b


def _harmonic_chroma_36(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """36-bin (1/3 semitone) & 12-bin harmonic chroma robust to EQ/hiss/reverb."""
    target_sr = 16000
    sig = soxr.resample(y, sr, target_sr).astype(np.float32) if sr != target_sr else y
    n_fft = 4096
    hop = 512
    if len(sig) < n_fft:
        sig = np.pad(sig, (0, n_fft - len(sig)))
    _, _, zxx = scipy_signal.stft(sig, fs=target_sr, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(zxx)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / target_sr)
    mask = (freqs >= 80.0) & (freqs <= 2400.0)
    f_sub = freqs[mask]
    m_sub = mag[mask, :]
    m_log = np.log1p(10.0 * m_sub / (np.median(m_sub) + 1e-8))
    midi_sub = 69.0 + 12.0 * np.log2(f_sub / 440.0)
    c12 = np.zeros((12, m_log.shape[1]), dtype=np.float64)
    c36 = np.zeros(36, dtype=np.float64)
    mean_spec = np.mean(m_log, axis=1)
    for k in range(len(f_sub)):
        pc12 = round(midi_sub[k]) % 12
        c12[pc12] += m_log[k]
        pc36 = round(midi_sub[k] * 3.0) % 36
        c36[pc36] += mean_spec[k]
    c12 = c12 / (np.linalg.norm(c12, axis=0, keepdims=True) + 1e-9)
    c36 = c36 / (np.linalg.norm(c36) + 1e-9)
    return c12, c36


def _timbre_descriptor(y: np.ndarray, sr: int) -> np.ndarray:
    """EQ- and hiss-resilient acoustic timbre vector (attack, envelope, harmonic ratio, midband MFCC)."""
    target_sr = 16000
    sig = soxr.resample(y, sr, target_sr).astype(np.float32) if sr != target_sr else y
    sig = sig / (float(np.sqrt(np.mean(sig * sig))) + 1e-8)
    n_fft = 1024
    hop = 256
    if len(sig) < n_fft:
        sig = np.pad(sig, (0, n_fft - len(sig)))
    _, _, zxx = scipy_signal.stft(sig, fs=target_sr, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(zxx)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / target_sr)

    band = (freqs >= 200.0) & (freqs <= 3500.0)
    m_band = mag[band, :] + 1e-8
    log_m = np.log(m_band)
    # Remove per-clip linear spectral tilt (EQ invariance!) via detrending along frequency axis
    x_f = np.linspace(-1.0, 1.0, log_m.shape[0])[:, None]
    mean_f = np.mean(log_m, axis=0, keepdims=True)
    slope = np.sum(x_f * (log_m - mean_f), axis=0, keepdims=True) / (np.sum(x_f * x_f) + 1e-9)
    detrended = log_m - mean_f - slope * x_f

    from scipy.fft import dct

    ceps = dct(detrended, type=2, axis=0, norm="ortho")[1:17, :]
    ceps_mean = np.mean(ceps, axis=1)
    ceps_std = np.std(ceps, axis=1)

    env = np.sqrt(np.mean(m_band * m_band, axis=0))
    env_n = env / (np.max(env) + 1e-8)
    d_env = np.diff(env_n)
    attack_max = float(np.max(d_env)) if len(d_env) else 0.0
    attack_p90 = float(np.percentile(np.maximum(d_env, 0.0), 90)) if len(d_env) else 0.0
    decay_p10 = float(np.percentile(np.minimum(d_env, 0.0), 10)) if len(d_env) else 0.0
    crest = float(np.max(env) / (np.mean(env) + 1e-8))
    geo = np.exp(np.mean(np.log(m_band), axis=0))
    ari = np.mean(m_band, axis=0) + 1e-9
    flat_med = float(np.median(geo / ari))
    flux = float(np.mean(np.sqrt(np.sum(np.diff(m_band, axis=1) ** 2, axis=0))))

    med_spec = np.median(m_band, axis=1)
    peak_ratio = float(np.percentile(med_spec, 95) / (np.median(med_spec) + 1e-9))

    return np.concatenate(
        [
            ceps_mean,
            ceps_std,
            np.array(
                [attack_max, attack_p90, decay_p10, crest, flat_med, flux, peak_ratio], dtype=np.float64
            ),
        ]
    )


def _dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 10.0
    dp = np.full((n + 1, m + 1), 1e9, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(float(a[i - 1] - b[j - 1]))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / max(n, m))


class _FastPitchMix(nn.Module):
    """Pre-materialized FP16 pitch-mixing matrix using batched matmul instead of per-call einsum."""

    def __init__(self, orig: PitchMix) -> None:
        super().__init__()
        with torch.no_grad():
            w = torch.einsum("ck,kij->cij", orig.taps.float(), orig.S.float()).half().contiguous()
            self.register_buffer("wt", w.transpose(-1, -2).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.wt)


class _FastLaneBlock(nn.Module):
    """Fused FP16 LaneBlock: folds BatchNorm2d into pw1, gamma into pw2, and pre-caches PitchMix."""

    def __init__(self, orig: LaneBlock) -> None:
        super().__init__()
        self.dw_t = orig.dw_t.half()
        self.pmix = _FastPitchMix(orig.pmix)
        with torch.no_grad():
            bn = orig.norm
            scale = bn.weight.float() / torch.sqrt(bn.running_var.float() + bn.eps)
            shift = bn.bias.float() - bn.running_mean.float() * scale
            w1 = orig.pw1.weight.float()
            b1 = (
                orig.pw1.bias.float()
                if orig.pw1.bias is not None
                else torch.zeros(w1.shape[0], device=w1.device)
            )
            self.pw1 = nn.Conv2d(
                orig.pw1.in_channels, orig.pw1.out_channels, 1, device=w1.device, dtype=torch.float16
            )
            self.pw1.weight.copy_((w1 * scale[None, :, None, None]).half())
            self.pw1.bias.copy_((b1 + (w1[:, :, 0, 0] @ shift)).half())

            g = orig.gamma.float()
            w2 = orig.pw2.weight.float() * g[:, None, None, None]
            b2 = (
                orig.pw2.bias.float()
                if orig.pw2.bias is not None
                else torch.zeros(w2.shape[0], device=w2.device)
            ) * g
            self.pw2 = nn.Conv2d(
                orig.pw2.in_channels, orig.pw2.out_channels, 1, device=w2.device, dtype=torch.float16
            )
            self.pw2.weight.copy_(w2.half())
            self.pw2.bias.copy_(b2.half())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw_t(x)
        y = y + self.pmix(y)
        return x + self.pw2(F.gelu(self.pw1(y)))


class _FastLaneGRU(nn.Module):
    """Native FP16 bidirectional lane GRU on MPS (avoids FP32 upcast bottleneck)."""

    def __init__(self, orig: LaneGRU) -> None:
        super().__init__()
        self.ln = orig.ln.half()
        self.gru = orig.gru.half()
        self.out = orig.out.half()
        self.gru.flatten_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, p = x.shape
        s = x.permute(0, 3, 2, 1).reshape(b * p, t, c)
        h, _ = self.gru(self.ln(s))
        return x + self.out(h).view(b, p, t, c).permute(0, 3, 2, 1)


class _HalfFront(nn.Module):
    """Run HCQT frontend in FP32 and cast output once to FP16 for LaneNet body."""

    def __init__(self, front: nn.Module) -> None:
        super().__init__()
        self.front = front

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.front(audio).half()


def _optimize_lanenet_mps(model: nn.Module) -> None:
    """Fold Stem/Block BatchNorm + gamma + PitchMix and convert LaneNet to native FP16 on MPS."""
    if getattr(model, "_tier05_mps_optimized", False):
        return
    model.stem.c1 = fuse_conv_bn_eval(model.stem.c1, model.stem.n1)
    model.stem.n1 = nn.Identity()
    model.stem.c2 = fuse_conv_bn_eval(model.stem.c2, model.stem.n2)
    model.stem.n2 = nn.Identity()
    model.stem.down = fuse_conv_bn_eval(model.stem.down, model.stem.n3)
    model.stem.n3 = nn.Identity()
    model.stem = model.stem.half()
    model.down = model.down.half()
    model.up_norm = model.up_norm.half()
    model.head = model.head.half()
    for container in (model.layers, model.refine):
        for i, layer in enumerate(container):
            if isinstance(layer, LaneBlock):
                container[i] = _FastLaneBlock(layer)
            elif isinstance(layer, AxialAttn):
                layer.half()
            elif isinstance(layer, LaneGRU):
                container[i] = _FastLaneGRU(layer)
    model.front = _HalfFront(model.front)
    model._tier05_mps_optimized = True


@dataclass
class Tier05Engine:
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.device == "auto":
            self.device = _default_device()
        self._dettato: Dettato | None = None
        self._beat_frames: Audio2Frames | None = None
        self._beat_post: Postprocessor | None = None
        self._cache: dict[str, dict[str, Any]] = {}
        self._amt_cache: dict[str, tuple[list[dict[str, Any]], float, float, dict[str, Any]]] = {}
        self._amt_inflight: dict[str, threading.Event] = {}
        self._state_lock = threading.Lock()
        self._gpu_lock = threading.Lock()

    def load(self) -> None:
        with self._gpu_lock:
            did_init = False
            if self._dettato is None:
                self._dettato = Dettato.from_pretrained(device=self.device)
                if self.device == "mps":
                    _optimize_lanenet_mps(self._dettato.transcriber.model)
                did_init = True
            if self._beat_frames is None:
                self._beat_frames = Audio2Frames(checkpoint_path="final0", device=self.device, float16=False)
                self._beat_post = Postprocessor(type="minimal", fps=50)
                did_init = True
            if did_init and self.device == "mps":
                # Pre-compile Metal shaders once at server startup so first live request pays 0 JIT lag.
                with torch.no_grad():
                    dummy = torch.zeros(1, 128000, device="mps", dtype=torch.float32)
                    _ = self._dettato.transcriber.model(dummy)
                    _ = self._beat_frames(np.zeros(32000, dtype=np.float32), 16000)
                    torch.mps.synchronize()

    def _transcribe_array(
        self,
        y: np.ndarray,
        sr: int,
        *,
        need_grouper: bool = True,
        hop_frac: float = 0.5,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        self.load()
        assert self._dettato is not None
        det = self._dettato
        dur_orig = len(y) / float(sr)
        if dur_orig < 0.05:
            return [], {"info": {}, "track_names": []}

        # Resample to 16 kHz on CPU outside GPU lock; skips Dettato's 44.1 kHz DrumTranscriber completely.
        y32 = y.astype(np.float32, copy=False)
        x16 = soxr.resample(y32, sr, 16000) if sr != 16000 else y32
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            delta, strength, shift, ratio = dettato_retune.ratio(x16)
            yr = dettato_retune.resample(x16, ratio) if shift else x16

        notes: list[dict[str, Any]] = []
        track_names: list[str] = []
        info: dict[str, Any] = {}

        with self._gpu_lock, torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            pad_s = 0.35
            pad_n = round(pad_s * 16000)
            yr_pad = np.concatenate(
                [np.zeros(pad_n, dtype=np.float32), yr, np.zeros(pad_n, dtype=np.float32)]
            )
            # Short clips (<=12s) use exact hop=0.25 in 1-2 FP16 batches (~0.45s) for bit-level parity;
            # longer clips use hop=0.5 (2x faster, >99.5% note parity) with zero DrumTranscriber overhead.
            eff_hop = 0.25 if dur_orig <= 12.0 else hop_frac
            batch_sz = 8 if self.device == "mps" else 2
            if need_grouper:
                maps, bufs, (smaps, sbufs) = det.transcriber.run(
                    yr_pad,
                    hop_frac=eff_hop,
                    batch=batch_sz,
                    taps=("hidden",),
                    sub_hop_frac=0.5,
                    sub_taps=("hidden", "stem"),
                )
                rep, _, rinfo = det.repairer.from_run(det.transcriber, maps, bufs.pop("hidden"))
                na = np.stack(
                    [
                        rep["onset"],
                        np.maximum(rep["offset"], rep["onset"] + 0.03),
                        rep["pitch"].astype(np.float64),
                    ],
                    axis=1,
                )
                groups, ginfo = det.grouper.group(
                    yr_pad,
                    na,
                    det.transcriber,
                    tuning=(delta, strength, shift, ratio),
                    run=(smaps, sbufs),
                )
                info = {**rinfo, "tuning_cents": ginfo.get("tuning_cents")}
                for idx, g in enumerate(groups):
                    tname = str(g["instrument"]).replace("_", " ")
                    track_names.append(tname)
                    for row in g["notes"]:
                        on = max(0.0, float(row[0]) - pad_s)
                        off = min(dur_orig, max(on + 0.02, float(row[1]) - pad_s))
                        if on >= dur_orig or off <= 0.0:
                            continue
                        midi_p, vel = float(row[2]), float(row[3])
                        notes.append(
                            {
                                "onset_s": round(on, 4),
                                "offset_s": round(off, 4),
                                "duration_s": round(max(0.02, off - on), 4),
                                "pitch_hz": round(_midi_to_hz(midi_p), 2),
                                "cents_from_a440": round((midi_p - 69.0) * 100.0, 1),
                                "midi_est": round(midi_p),
                                "salience": round(min(1.0, max(0.0, vel / 127.0)), 3),
                                "track_idx": idx,
                                "track_name": tname,
                            }
                        )
            else:
                maps, bufs = det.transcriber.run(yr_pad, hop_frac=eff_hop, batch=batch_sz, taps=("hidden",))
                rep, _, rinfo = det.repairer.from_run(det.transcriber, maps, bufs.pop("hidden"))
                info = dict(rinfo)
                on_arr = (rep["onset"] - pad_s) * ratio
                off_arr = (np.maximum(rep["offset"], rep["onset"] + 0.03) - pad_s) * ratio
                pit_arr = rep["pitch"]
                sc_arr = rep.get("score", np.full(len(on_arr), 0.85, dtype=np.float32))
                track_names = ["pitched"]
                for o_val, e_val, p_val, s_val in zip(on_arr, off_arr, pit_arr, sc_arr, strict=False):
                    on = max(0.0, float(o_val))
                    off = min(dur_orig, max(on + 0.02, float(e_val)))
                    if on >= dur_orig or off <= 0.0:
                        continue
                    midi_p = float(p_val)
                    notes.append(
                        {
                            "onset_s": round(on, 4),
                            "offset_s": round(off, 4),
                            "duration_s": round(max(0.02, off - on), 4),
                            "pitch_hz": round(_midi_to_hz(midi_p), 2),
                            "cents_from_a440": round((midi_p - 69.0) * 100.0, 1),
                            "midi_est": round(midi_p),
                            "salience": round(min(1.0, max(0.0, float(s_val))), 3),
                            "track_idx": 0,
                            "track_name": "pitched",
                        }
                    )
        notes.sort(key=lambda x: (x["onset_s"], x["pitch_hz"]))
        return notes, {"info": info, "track_names": track_names}

    def _beats_array(self, y: np.ndarray, sr: int, *, base_offset_s: float = 0.0) -> dict[str, Any]:
        self.load()
        assert self._beat_frames is not None and self._beat_post is not None
        seg, win_off = _select_active_window(y, sr, max_s=45.0)
        win_dur = (len(seg) / float(sr)) if sr > 0 else 0.0
        cov = {
            "local_start_s": round(win_off, 3),
            "local_end_s": round(win_off + win_dur, 3),
            "analyzed_start_s": round(base_offset_s + win_off, 3),
            "analyzed_end_s": round(base_offset_s + win_off + win_dur, 3),
        }
        seg_rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if seg.size else 0.0
        seg_peak = float(np.max(np.abs(seg))) if seg.size else 0.0
        if seg.size == 0 or (seg_rms < 1e-4 and seg_peak < 1e-3):
            return {
                "available": False,
                "reason": "silent or near-silent audio",
                "has_signal": False,
                "has_beat_evidence": False,
                **cov,
                "beat_count": 0,
                "downbeat_count": 0,
                "beat_times_s": [],
            }
        with self._gpu_lock, torch.no_grad():
            beat_logits, downbeat_logits = self._beat_frames(seg, sr)
            beat_probs = torch.sigmoid(beat_logits).detach().cpu().numpy().astype(np.float64)
            beats, downbeats = self._beat_post(beat_logits, downbeat_logits)
        beats_s = [round(float(b) + base_offset_s + win_off, 4) for b in beats]
        iois = np.diff(beats) if len(beats) >= 2 else np.array([], dtype=np.float64)
        iois = iois[(iois >= 0.15) & (iois <= 2.5)]
        ioi_med = float(np.median(iois)) if len(iois) else None
        ioi_cv = float(np.std(iois) / (np.mean(iois) + 1e-9)) if len(iois) >= 2 else None

        # Beat activation periodicity via normalized autocorr (fps=50 -> 0.24..2.0s)
        bp = beat_probs - np.mean(beat_probs)
        ac_peak = 0.0
        ac_lag_s = None
        if len(bp) > 120 and float(np.std(bp)) > 1e-4:
            ac = np.correlate(bp, bp, mode="full")[len(bp) - 1 :]
            ac = ac / (ac[0] + 1e-9)
            lo_l, hi_l = 12, min(100, len(ac) - 1)
            if hi_l > lo_l:
                sub = ac[lo_l:hi_l]
                pk_i = int(np.argmax(sub))
                ac_peak = float(sub[pk_i])
                ac_lag_s = round((lo_l + pk_i) / 50.0, 4)

        p98 = float(np.percentile(beat_probs, 98)) if len(beat_probs) else 0.0
        p90 = float(np.percentile(beat_probs, 90)) if len(beat_probs) else 0.0
        p50 = float(np.median(beat_probs)) if len(beat_probs) else 0.0
        cv_term = max(0.0, 1.0 - (ioi_cv if ioi_cv is not None else 1.0) * 2.5)
        pulse_score = float(
            np.clip(0.45 * min(1.0, p98 / 0.65) + 0.35 * max(0.0, ac_peak) / 0.45 + 0.20 * cv_term, 0.0, 1.0)
        )
        has_beat_evidence = bool(len(beats_s) >= 3 and ioi_med is not None and ioi_cv is not None)
        return {
            "available": True,
            "has_signal": True,
            "has_beat_evidence": has_beat_evidence,
            **cov,
            "beat_count": len(beats_s),
            "downbeat_count": len(downbeats),
            "beat_times_s": beats_s[:40],
            "ioi_median_s": round(ioi_med, 4) if ioi_med is not None else None,
            "ioi_cv": round(ioi_cv, 4) if ioi_cv is not None else None,
            "beat_prob_p98": round(p98, 4),
            "beat_prob_p90": round(p90, 4),
            "beat_prob_median": round(p50, 4),
            "autocorr_periodicity": round(ac_peak, 4),
            "autocorr_lag_s": ac_lag_s,
            "pulse_regularity_score": round(pulse_score, 4),
        }

    def analyze_clip(
        self,
        audio_path: str | Path,
        *,
        focus: tuple[float, float] | None = None,
        max_amt_s: float = 180.0,
        include_raw_notes: bool = False,
        need_amt: bool = True,
        need_grouper: bool = True,
        need_beats: bool = True,
        need_tuning: bool = True,
        need_motif: bool = True,
        use_active_window: bool = True,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Run selective culture-neutral Tier 0.5 extraction on lossless audio."""
        t0 = time.monotonic()
        p_res = Path(audio_path).resolve()
        file_id = _file_identity(p_res)
        plan_tag = f"{need_amt}|{need_grouper}|{need_beats}|{need_tuning}|{need_motif}|{use_active_window}"
        cache_key = hashlib.sha256(f"{file_id}|{focus}|{max_amt_s}|{plan_tag}".encode()).hexdigest()
        if use_cache and cache_key in self._cache and not include_raw_notes:
            cached = dict(self._cache[cache_key])
            cached["latency_s"] = round(time.monotonic() - t0, 4)
            return cached

        if not (need_amt or need_beats or need_tuning):
            info_sf = sf.info(str(p_res))
            dur_fast = float(focus[1] - focus[0]) if focus is not None else float(info_sf.duration)
            off_fast = float(focus[0]) if focus is not None else 0.0
            return {
                "engine_version": ENGINE_VERSION,
                "license": LICENSE_TAG,
                "commercial_ok": True,
                "duration_s": round(max(0.0, dur_fast), 3),
                "offset_s": round(off_fast, 3),
                "loaded_start_s": round(off_fast, 3),
                "loaded_end_s": round(off_fast, 3),
                "latency_s": round(time.monotonic() - t0, 4),
                "beats": {"available": False},
                "tuning_physics": {"available": False},
                "pitch_contour": {"available": False},
                "polyphony": {"available": False},
                "motif_recurrence": {"available": False},
                "dettato_tracks": [],
            }

        max_read_s: float | None = None
        if focus is None:
            if not need_beats and not need_tuning and need_amt and not use_active_window:
                max_read_s = max_amt_s
            elif (not need_amt and (need_beats or need_tuning)) or (need_amt and max_amt_s <= 60.0):
                max_read_s = 60.0
        # Verify file identity brackets the read so concurrent updates never poison an older cache key.
        identity_stable = False
        y = np.zeros((0,), dtype=np.float32)
        sr = 16000
        offset_s = 0.0
        dur_s = 0.0
        for attempt in range(2):
            if attempt > 0:
                cache_key = hashlib.sha256(f"{file_id}|{focus}|{max_amt_s}|{plan_tag}".encode()).hexdigest()
                if use_cache and cache_key in self._cache and not include_raw_notes:
                    cached = dict(self._cache[cache_key])
                    cached["latency_s"] = round(time.monotonic() - t0, 4)
                    return cached
            y, sr, offset_s = _load_mono(p_res, focus=focus, max_read_s=max_read_s)
            loaded_dur_s = (len(y) / float(sr)) if sr > 0 else 0.0
            dur_s = float(sf.info(str(p_res)).duration) if focus is None else loaded_dur_s
            file_id_after = _file_identity(p_res)
            if file_id_after == file_id:
                identity_stable = True
                break
            file_id = file_id_after
        loaded_dur_s = (len(y) / float(sr)) if sr > 0 else 0.0
        can_cache = use_cache and identity_stable

        notes: list[dict[str, Any]] = []
        dettato_meta: dict[str, Any] = {"track_names": []}
        contour: dict[str, Any] = {"available": False}
        poly: dict[str, Any] = {"available": False}
        motif: dict[str, Any] = {"available": False}

        if need_amt:
            if use_active_window:
                amt_y, amt_off = _select_active_window(y, sr, max_s=max_amt_s)
            else:
                amt_y, amt_off = y[: round(max_amt_s * sr)], 0.0
            amt_dur_s = (len(amt_y) / float(sr)) if sr > 0 else 0.0
            amt_key = hashlib.sha256(
                f"{file_id}|{focus}|{max_read_s}|{max_amt_s}|{use_active_window}|{need_grouper}".encode()
            ).hexdigest()
            cached_amt: tuple[list[dict[str, Any]], float, float, dict[str, Any]] | None = None
            wait_evt: threading.Event | None = None
            own_evt: threading.Event | None = None
            if can_cache:
                with self._state_lock:
                    if amt_key in self._amt_cache:
                        cached_amt = self._amt_cache[amt_key]
                    elif amt_key in self._amt_inflight:
                        wait_evt = self._amt_inflight[amt_key]
                    else:
                        own_evt = threading.Event()
                        self._amt_inflight[amt_key] = own_evt
            if wait_evt is not None:
                wait_evt.wait()
                with self._state_lock:
                    cached_amt = self._amt_cache.get(amt_key)
            if cached_amt is not None:
                local_notes, amt_off, amt_dur_s, dettato_meta = cached_amt
            else:
                try:
                    local_notes, dettato_meta = self._transcribe_array(amt_y, sr, need_grouper=need_grouper)
                    if can_cache:
                        with self._state_lock:
                            self._amt_cache[amt_key] = (local_notes, amt_off, amt_dur_s, dettato_meta)
                finally:
                    if own_evt is not None:
                        with self._state_lock:
                            self._amt_inflight.pop(amt_key, None)
                        own_evt.set()
            amt_abs_start = offset_s + amt_off
            if amt_abs_start > 0.0:
                notes = [
                    {
                        **n,
                        "onset_s": round(float(n["onset_s"]) + amt_abs_start, 4),
                        "offset_s": round(float(n["offset_s"]) + amt_abs_start, 4),
                    }
                    for n in local_notes
                ]
            else:
                notes = [dict(n) for n in local_notes]
            contour = compute_pitch_contour_features(
                local_notes, amt_y, sr, local_start_s=amt_off, base_offset_s=offset_s
            )
            poly = compute_polyphony_and_voices(
                local_notes,
                amt_dur_s,
                time_offset_s=amt_abs_start,
                local_start_s=amt_off,
                grouper_used=need_grouper,
            )
            if need_motif and amt_dur_s >= 20.0:
                motif = compute_motif_recurrence(
                    local_notes,
                    amt_dur_s,
                    time_offset_s=amt_abs_start,
                    local_start_s=amt_off,
                )

        beats = self._beats_array(y, sr, base_offset_s=offset_s) if need_beats else {"available": False}
        tuning = (
            continuous_tuning_physics(y, sr, base_offset_s=offset_s) if need_tuning else {"available": False}
        )

        result: dict[str, Any] = {
            "engine_version": ENGINE_VERSION,
            "license": LICENSE_TAG,
            "commercial_ok": True,
            "duration_s": round(dur_s, 3),
            "offset_s": round(offset_s, 3),
            "loaded_start_s": round(offset_s, 3),
            "loaded_end_s": round(offset_s + loaded_dur_s, 3),
            "latency_s": round(time.monotonic() - t0, 4),
            "beats": beats,
            "tuning_physics": tuning,
            "pitch_contour": contour,
            "polyphony": poly,
            "motif_recurrence": motif,
            "dettato_tracks": dettato_meta.get("track_names", []),
        }
        if not identity_stable:
            result["audio_changed_during_read"] = True
        if include_raw_notes:
            result["notes"] = notes
        elif can_cache:
            self._cache[cache_key] = dict(result)
        return result

    def extract_mlb_pair_features(self, audio_path: str | Path, task: str) -> dict[str, Any]:
        """Extract paired physical/neural-symbolic features for MusicListenBench FLIP/STAY."""
        y, sr, _ = _load_mono(audio_path)
        ya, yb = split_mlb_clips(y, sr)
        out: dict[str, Any] = {
            "task": task,
            "dur_a_s": round(len(ya) / sr, 3),
            "dur_b_s": round(len(yb) / sr, 3),
        }

        if task == "Q1_melody":
            na, _ = self._transcribe_array(ya, sr)
            nb, _ = self._transcribe_array(yb, sr)
            pa = np.array([n["midi_est"] for n in na], dtype=np.float64)
            pb = np.array([n["midi_est"] for n in nb], dtype=np.float64)
            if len(pa) >= 2 and len(pb) >= 2:
                da = np.diff(pa)
                db = np.diff(pb)
                dtw_int = _dtw_distance(da, db)
                dtw_cent = _dtw_distance(pa - np.mean(pa), pb - np.mean(pb))
                m_len = min(len(pa), len(pb))
                shifts = pb[:m_len] - pa[:m_len]
                med_shift = float(np.median(shifts))
                resid = np.abs(shifts - med_shift)
                max_resid = float(np.max(resid))
                mean_resid = float(np.mean(resid))
                len_diff = abs(len(pa) - len(pb)) / max(len(pa), len(pb))
            else:
                dtw_int, dtw_cent, max_resid, mean_resid, len_diff = 3.0, 3.0, 3.0, 3.0, 1.0
            _, f0a = continuous_f0_contour(ya, sr)
            _, f0b = continuous_f0_contour(yb, sr)
            if len(f0a) >= 4 and len(f0b) >= 4:
                ma = 12.0 * np.log2(f0a / 440.0)
                mb = 12.0 * np.log2(f0b / 440.0)
                f0_dtw = _dtw_distance(ma - np.median(ma), mb - np.median(mb))
            else:
                f0_dtw = dtw_cent
            c12a, _ = _harmonic_chroma_36(ya, sr)
            c12b, _ = _harmonic_chroma_36(yb, sr)
            t_min = min(c12a.shape[1], c12b.shape[1])
            ca_m = np.mean(c12a[:, :t_min], axis=1)
            cb_m = np.mean(c12b[:, :t_min], axis=1)
            best_chroma_sim = max(
                float(np.dot(ca_m, np.roll(cb_m, s)) / (np.linalg.norm(ca_m) * np.linalg.norm(cb_m) + 1e-9))
                for s in range(12)
            )
            best_frame_sim = max(
                float(np.mean(np.sum(c12a[:, :t_min] * np.roll(c12b[:, :t_min], s, axis=0), axis=0)))
                for s in range(12)
            )
            out["features"] = {
                "n_notes_a": len(pa),
                "n_notes_b": len(pb),
                "dtw_interval": round(dtw_int, 4),
                "dtw_centered": round(dtw_cent, 4),
                "max_shift_resid_st": round(max_resid, 4),
                "mean_shift_resid_st": round(mean_resid, 4),
                "len_diff_ratio": round(len_diff, 4),
                "f0_dtw_st": round(f0_dtw, 4),
                "best_chroma_sim": round(best_chroma_sim, 4),
                "best_frame_chroma_sim": round(best_frame_sim, 4),
            }
            dist = 0.45 * dtw_int + 0.35 * dtw_cent + 0.20 * min(3.0, f0_dtw) + 0.8 * len_diff
            logit_same = (0.45 - dist) * 4.0 + (best_frame_sim - 0.72) * 3.0
            p_same = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_same))))
            out["zero_shot_probs"] = [round(p_same, 4), round(1.0 - p_same, 4)]
            out["zero_shot_pred"] = "A" if p_same >= 0.5 else "B"

        elif task == "Q2_harmony":
            na, _ = self._transcribe_array(ya, sr)
            nb, _ = self._transcribe_array(yb, sr)
            pc_a = np.zeros(12, dtype=np.float64)
            pc_b = np.zeros(12, dtype=np.float64)
            for n in na:
                pc_a[n["midi_est"] % 12] += n["duration_s"] * n["salience"]
            for n in nb:
                pc_b[n["midi_est"] % 12] += n["duration_s"] * n["salience"]
            if np.sum(pc_a) > 0:
                pc_a /= np.linalg.norm(pc_a) + 1e-9
            if np.sum(pc_b) > 0:
                pc_b /= np.linalg.norm(pc_b) + 1e-9
            amt_shift_cos = (
                max(float(np.dot(pc_a, np.roll(pc_b, s))) for s in range(12))
                if (np.sum(pc_a) > 0 and np.sum(pc_b) > 0)
                else 0.0
            )
            # Interval-class vector (circular pitch-class autocorr: 3=m3, 4=M3)
            icv_a = np.array([float(np.dot(pc_a, np.roll(pc_a, k))) for k in range(1, 7)], dtype=np.float64)
            icv_b = np.array([float(np.dot(pc_b, np.roll(pc_b, k))) for k in range(1, 7)], dtype=np.float64)
            icv_l1 = float(np.sum(np.abs(icv_a - icv_b)))
            third_diff = abs(float(icv_a[2] - icv_b[2])) + abs(float(icv_a[3] - icv_b[3]))

            c12a, c36a = _harmonic_chroma_36(ya, sr)
            c12b, c36b = _harmonic_chroma_36(yb, sr)
            ca_m = np.mean(c12a, axis=1)
            cb_m = np.mean(c12b, axis=1)
            ca_m /= np.linalg.norm(ca_m) + 1e-9
            cb_m /= np.linalg.norm(cb_m) + 1e-9
            chroma12_shift_cos = max(float(np.dot(ca_m, np.roll(cb_m, s))) for s in range(12))
            chroma36_shift_cos = max(float(np.dot(c36a, np.roll(c36b, s))) for s in range(36))
            set_a = {n["midi_est"] % 12 for n in na}
            set_b = {n["midi_est"] % 12 for n in nb}
            best_jacc = 0.0
            if set_a and set_b:
                for s in range(12):
                    sb_s = {(p + s) % 12 for p in set_b}
                    best_jacc = max(best_jacc, len(set_a & sb_s) / len(set_a | sb_s))

            out["features"] = {
                "n_notes_a": len(na),
                "n_notes_b": len(nb),
                "amt_shift_cos": round(amt_shift_cos, 4),
                "amt_best_jaccard": round(best_jacc, 4),
                "icv_l1": round(icv_l1, 4),
                "third_interval_diff": round(third_diff, 4),
                "chroma12_shift_cos": round(chroma12_shift_cos, 4),
                "chroma36_shift_cos": round(chroma36_shift_cos, 4),
            }
            if len(na) >= 2 and len(nb) >= 2:
                logit_same = (amt_shift_cos - 0.80) * 8.0 + (best_jacc - 0.65) * 4.0 - third_diff * 5.0
            else:
                logit_same = (chroma36_shift_cos - 0.82) * 10.0
            p_same = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_same))))
            out["zero_shot_probs"] = [round(p_same, 4), round(1.0 - p_same, 4)]
            out["zero_shot_pred"] = "A" if p_same >= 0.5 else "B"

        elif task == "Q3_timbre":
            na, ma = self._transcribe_array(ya, sr)
            nb, mb = self._transcribe_array(yb, sr)
            ta = set(ma.get("track_names") or [])
            tb = set(mb.get("track_names") or [])
            track_jacc = (len(ta & tb) / len(ta | tb)) if (ta or tb) else 0.5
            va = _timbre_descriptor(ya, sr)
            vb = _timbre_descriptor(yb, sr)
            cos_ceps = float(
                np.dot(va[:16], vb[:16]) / (np.linalg.norm(va[:16]) * np.linalg.norm(vb[:16]) + 1e-9)
            )
            cos_std = float(
                np.dot(va[16:32], vb[16:32]) / (np.linalg.norm(va[16:32]) * np.linalg.norm(vb[16:32]) + 1e-9)
            )
            env_l1 = float(np.mean(np.abs(va[32:] - vb[32:])))
            out["features"] = {
                "track_jaccard": round(track_jacc, 4),
                "tracks_a": sorted(ta),
                "tracks_b": sorted(tb),
                "ceps_cos": round(cos_ceps, 4),
                "ceps_std_cos": round(cos_std, 4),
                "env_l1": round(env_l1, 4),
            }
            logit_same = (cos_ceps - 0.72) * 6.0 + (track_jacc - 0.5) * 2.5 - env_l1 * 1.5
            p_same = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_same))))
            out["zero_shot_probs"] = [round(p_same, 4), round(1.0 - p_same, 4)]
            out["zero_shot_pred"] = "A" if p_same >= 0.5 else "B"

        elif task == "Q4_rhythm":
            ba = self._beats_array(ya, sr)
            bb = self._beats_array(yb, sr)
            ioi_a = ba.get("ioi_median_s") or ba.get("autocorr_lag_s")
            ioi_b = bb.get("ioi_median_s") or bb.get("autocorr_lag_s")
            na, _ = self._transcribe_array(ya, sr)
            nb, _ = self._transcribe_array(yb, sr)

            def _onset_ioi(notes: list[dict[str, Any]]) -> tuple[float | None, float]:
                if len(notes) < 2:
                    return None, float(len(notes))
                ons = sorted(n["onset_s"] for n in notes)
                uniq = [ons[0]]
                for t in ons[1:]:
                    if t - uniq[-1] >= 0.06:
                        uniq.append(t)
                diffs = np.diff(uniq)
                diffs = diffs[(diffs >= 0.08) & (diffs <= 2.0)]
                return (float(np.median(diffs)) if len(diffs) else None), float(len(uniq))

            o_ioi_a, o_cnt_a = _onset_ioi(na)
            o_ioi_b, o_cnt_b = _onset_ioi(nb)
            # Normalize octave-doubling ambiguity between Beat This! IOIs: compare ratio near 1.0
            beat_log_ratio = 0.0
            if ioi_a and ioi_b:
                r = ioi_b / ioi_a
                if r > 1.65:
                    r /= 2.0
                elif r < 0.60:
                    r *= 2.0
                beat_log_ratio = math.log(max(0.2, min(5.0, r)))
            onset_log_ratio = 0.0
            if o_ioi_a and o_ioi_b:
                r2 = o_ioi_b / o_ioi_a
                onset_log_ratio = math.log(max(0.2, min(5.0, r2)))
            rate_a = o_cnt_a / max(0.5, len(ya) / sr)
            rate_b = o_cnt_b / max(0.5, len(yb) / sr)
            rate_log_ratio = math.log((rate_a + 0.5) / (rate_b + 0.5))

            out["features"] = {
                "beat_ioi_a": ioi_a,
                "beat_ioi_b": ioi_b,
                "onset_ioi_a": round(o_ioi_a, 4) if o_ioi_a else None,
                "onset_ioi_b": round(o_ioi_b, 4) if o_ioi_b else None,
                "beat_log_ratio": round(beat_log_ratio, 4),
                "onset_log_ratio": round(onset_log_ratio, 4),
                "rate_log_ratio": round(rate_log_ratio, 4),
                "beat_count_a": ba["beat_count"],
                "beat_count_b": bb["beat_count"],
            }
            logit_a_faster = 12.0 * beat_log_ratio + 6.0 * onset_log_ratio + 2.0 * rate_log_ratio
            p_a = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_a_faster))))
            out["zero_shot_probs"] = [round(p_a, 4), round(1.0 - p_a, 4)]
            out["zero_shot_pred"] = "A" if p_a >= 0.5 else "B"

        return out
