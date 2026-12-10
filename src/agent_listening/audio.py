"""Audio identity, transport derivation and deterministic measurements.

Imports: evidence, numpy, soundfile. Originals are only ever opened read-only;
the sole writer is _write_derived for content-addressed cache files.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import os
import struct
import tempfile
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import soundfile as sf

from agent_listening.evidence import (
    AudioFormat,
    Input,
    Measurement,
    Protection,
    Transport,
    stl_robustness,
)

METHOD = "agent-listening.audio/1"

_HASH_BLOCK = 1 << 20
_PCM_SUBTYPES = frozenset({"PCM_S8", "PCM_U8", "PCM_16", "PCM_24", "PCM_32"})

_SPECTRAL_WINDOW_S = 0.2
_SPECTRAL_HOP_S = 0.1
_SPECTRAL_BAND_MIN_HZ = 25.0
_SPECTRAL_BAND_MAX_HZ = 16000.0
_SPECTRAL_BANDS_PER_OCTAVE = 12
_SPECTRAL_DYNAMIC_DB = 60.0
_SPECTRAL_CAP_DB = 30.0
_SPECTRAL_SILENCE_DBFS = -60.0
_SPECTRAL_THRESHOLD_DB = 3.0

_ERB_MIN_HZ = 25.0
_ERB_MAX_HZ = 16000.0
_ERB_JND_DB = 2.0
_ERB_QUIET_DBFS = -75.0
_ERB_MARGIN_THRESHOLD_DB = 1.0
_STEREO_ILD_JND_DB = 1.5
_STEREO_MS_JND_DB = 2.5
_STEREO_CORR_JND = 0.20

_REGISTER_BANDS: tuple[tuple[str, float, float], ...] = (
    ("low", 60.0, 175.0),
    ("lower_mid", 175.0, 350.0),
    ("upper_mid", 350.0, 750.0),
    ("high", 750.0, 2000.0),
    ("air", 2000.0, 8000.0),
)


class IdentityError(Exception):
    """A source file no longer matches its recorded identity."""


class AudioError(Exception):
    """The file cannot be decoded as audio."""


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(_HASH_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def _pcm_stream(subtype: str) -> str:
    return "int32" if subtype in _PCM_SUBTYPES else "float32"


def _pcm_sha256(path: Path, subtype: str, sample_rate: int, channels: int) -> str:
    dtype = _pcm_stream(subtype)
    digest = hashlib.sha256(f"{sample_rate}:{channels}:{dtype}\n".encode())
    with sf.SoundFile(path) as fh:
        while True:
            block = fh.read(1 << 17, dtype=dtype, always_2d=True)
            if block.size == 0:
                break
            digest.update(np.ascontiguousarray(block).tobytes())
    return digest.hexdigest()


def identify(path: str | Path, label: str, role: str) -> Input:
    """Identify an audio file: byte hash, decoded-PCM hash and format facts."""
    p = Path(path)
    if not p.is_file():
        raise AudioError(f"not a readable audio file: {p}")
    try:
        info = sf.info(str(p), verbose=False)
    except (sf.LibsndfileError, RuntimeError, TypeError) as exc:
        raise AudioError(f"not a readable audio file: {p}") from exc
    sha = _file_sha256(p)
    frames = int(info.frames)
    duration_s = frames / info.samplerate if info.samplerate else 0.0
    fmt = AudioFormat(
        container=str(info.format),
        subtype=str(info.subtype),
        sample_rate=int(info.samplerate),
        channels=int(info.channels),
        frames=frames,
        duration_s=duration_s,
    )
    pcm = _pcm_sha256(p, fmt.subtype, fmt.sample_rate, fmt.channels)
    return Input(label=label, role=role, path=str(p), sha256=sha, pcm_sha256=pcm, format=fmt)


def _derive_subtype(subtype: str) -> str:
    return "PCM_16" if subtype in {"PCM_S8", "PCM_U8", "PCM_16"} else "PCM_24"


_MP3_SAMPLE_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)


def _wire_format_spec() -> tuple[str, str, str]:
    """Choose native soundfile wire codec: MP3 (16 kHz mono) with FLAC fallback."""
    try:
        fmts = sf.available_formats()
        if "MP3" in fmts and "MPEG_LAYER_III" in sf.available_subtypes("MP3"):
            return "MP3", "MPEG_LAYER_III", ".mp3"
    except (sf.LibsndfileError, RuntimeError, ValueError):
        pass
    return "FLAC", "PCM_16", ".flac"


def _wire_sample_rate(sr: int, target_sr: int, fmt: str) -> int:
    """Pick a valid output sample rate for the chosen wire container."""
    desired = min(sr, target_sr) if sr >= 8000 else sr
    if fmt != "MP3":
        return desired
    for rate in _MP3_SAMPLE_RATES:
        if rate >= desired:
            return rate
    return _MP3_SAMPLE_RATES[-1]


def _resample_mono_block(block: npt.NDArray[Any], sr_in: int, sr_out: int) -> npt.NDArray[Any]:
    """Anti-aliased mono downmix and band-limited FFT resampling."""
    mono = np.asarray(block.mean(axis=1) if block.ndim == 2 else block, dtype=np.float64)
    n_in = int(mono.size)
    if n_in == 0 or sr_in == sr_out:
        return np.clip(mono, -1.0, 1.0).astype(np.float32)
    n_out = max(1, round(n_in * sr_out / sr_in))
    if n_in < 8 or n_out < 4:
        xs = np.linspace(0.0, float(n_in - 1), n_out, dtype=np.float64)
        xp = np.arange(n_in, dtype=np.float64)
        return np.clip(np.interp(xs, xp, mono), -1.0, 1.0).astype(np.float32)
    spec = np.fft.rfft(mono)
    out_bins = n_out // 2 + 1
    out_spec = np.zeros(out_bins, dtype=np.complex128)
    keep = min(int(spec.size), out_bins)
    out_spec[:keep] = spec[:keep]
    # Gentle raised-cosine anti-alias taper over top 8% before new Nyquist
    taper_lo = max(1, int(keep * 0.92))
    if keep > taper_lo + 1:
        t = np.linspace(0.0, np.pi, keep - taper_lo, dtype=np.float64)
        out_spec[taper_lo:keep] *= 0.5 * (1.0 + np.cos(t))
    if n_out % 2 == 0 and out_bins > 1:
        out_spec[-1] = out_spec[-1].real
    resampled = np.fft.irfft(out_spec, n=n_out) * (float(n_out) / float(n_in))
    return np.clip(resampled, -1.0, 1.0).astype(np.float32)


def _write_derived(
    target: Path,
    source: Path,
    start_frame: int,
    frames: int,
    sample_rate: int,
    channels: int,
    subtype: str,
    cache_dir: Path,
    *,
    samples: npt.NDArray[Any] | None = None,
    raw_bytes: bytes | None = None,
    out_format: str = "FLAC",
    wire_sr: int | None = None,
    wire_mono: bool = False,
) -> None:
    """Write an excerpt/whole copy, diagnostic array, or raw derived bytes atomically."""
    cache_root = cache_dir.resolve()
    resolved = target.resolve()
    if cache_root not in resolved.parents:
        raise IdentityError(f"derived target outside cache dir: {target}")
    if resolved == source.resolve():
        raise IdentityError(f"derived target equals source: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    out_sr = wire_sr if (wire_mono and wire_sr is not None) else sample_rate
    try:
        if raw_bytes is not None:
            tmp.write_bytes(raw_bytes)
        elif samples is not None:
            arr = np.asarray(samples, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            out_arr = _resample_mono_block(arr, sample_rate, out_sr) if wire_mono else np.clip(arr, -1.0, 1.0)
            out_ch_s = 1 if wire_mono else int(out_arr.shape[1])
            with sf.SoundFile(
                str(tmp), "w", samplerate=out_sr, channels=out_ch_s, subtype=subtype, format=out_format
            ) as dst:
                chunk = 1 << 17
                for pos in range(0, int(out_arr.shape[0]), chunk):
                    dst.write(out_arr[pos : pos + chunk])
        else:
            out_ch = 1 if wire_mono else channels
            chunk_in = 1 << 17
            if wire_mono and out_sr > 0 and sample_rate > out_sr and sample_rate % out_sr == 0:
                fac = sample_rate // out_sr
                chunk_in = max(fac, (chunk_in // fac) * fac)
            with (
                sf.SoundFile(str(source)) as src,
                sf.SoundFile(
                    str(tmp), "w", samplerate=out_sr, channels=out_ch, subtype=subtype, format=out_format
                ) as dst,
            ):
                src.seek(start_frame)
                remaining = frames
                while remaining > 0:
                    block = src.read(min(remaining, chunk_in), dtype="float64", always_2d=True)
                    if block.size == 0:
                        break
                    if wire_mono:
                        resampled = _resample_mono_block(block, sample_rate, out_sr)
                        if resampled.size > 0:
                            dst.write(resampled)
                    else:
                        dst.write(block)
                    remaining -= int(block.shape[0])
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _verify_input(inp: Input) -> Path:
    source = Path(inp.path)
    if _file_sha256(source) != inp.sha256:
        raise IdentityError(f"input {inp.label} changed since identification: {source}")
    return source


def _resolve_transport_span(
    inp: Input, focus: tuple[float, float] | None
) -> tuple[Path, int, int, int, str, float]:
    source = _verify_input(inp)
    sr = inp.format.sample_rate
    if focus is None:
        return source, sr, 0, inp.format.frames, "full", 0.0
    end_frame = min(round(focus[1] * sr), inp.format.frames)
    start_frame = min(round(focus[0] * sr), end_frame)
    frames = max(0, end_frame - start_frame)
    if frames <= 0:
        raise AudioError(f"focus yields empty excerpt on {inp.label}")
    return source, sr, start_frame, frames, "excerpt", start_frame / sr


def _build_transport(
    inp: Input,
    cache_dir: str | Path,
    focus: tuple[float, float] | None,
    *,
    wire: bool,
    target_sr: int = 16000,
) -> Transport:
    cache = Path(cache_dir)
    source, sr, start_frame, frames, operation, offset_s = _resolve_transport_span(inp, focus)
    if wire:
        out_format, subtype, ext = _wire_format_spec()
        out_sr = _wire_sample_rate(sr, target_sr, out_format)
        out_ch = 1
        key = f"wire:{operation}:{start_frame}:{frames}:{out_sr}:{out_format}:{subtype}"
        prefix = f"wire-{operation}"
    else:
        subtype = _derive_subtype(inp.format.subtype)
        out_format = "WAV" if inp.format.channels > 8 else "FLAC"
        ext = ".wav" if out_format == "WAV" else ".flac"
        out_sr, out_ch = sr, inp.format.channels
        key = f"{operation}:{start_frame}:{frames}:{subtype}:{out_format}"
        prefix = operation
    param_hash = hashlib.sha256(key.encode()).hexdigest()[:16]
    target = cache / "derived" / f"{inp.sha256}-{prefix}-{param_hash}{ext}"
    if not (wire and target.is_file() and target.stat().st_size > 0):
        _write_derived(
            target,
            source,
            start_frame,
            frames,
            sr,
            inp.format.channels,
            subtype,
            cache,
            out_format=out_format,
            wire_sr=out_sr if wire else None,
            wire_mono=wire,
        )
    return Transport(
        input=inp.label,
        path=str(target),
        sha256=_file_sha256(target),
        operation=operation,
        offset_s=offset_s,
        duration_s=frames / sr,
        sample_rate=out_sr,
        channels=out_ch,
    )


def wire_transport(
    inp: Input,
    cache_dir: str | Path,
    focus: tuple[float, float] | None = None,
    *,
    target_sr: int = 16000,
) -> Transport:
    """Produce lightweight 16 kHz mono wire audio for inline API transport (no Files API upload)."""
    return _build_transport(inp, cache_dir, focus, wire=True, target_sr=target_sr)


def transport(inp: Input, cache_dir: str | Path, focus: tuple[float, float] | None) -> Transport:
    """Produce the file the model hears: whole file or excerpt, lossless FLAC."""
    return _build_transport(inp, cache_dir, focus, wire=False)


def pcm_identity(a: Input, b: Input) -> Measurement:
    return Measurement(
        id="pcm-identity",
        kind="pcm-identity",
        inputs=(a.label, b.label),
        method=METHOD,
        params={},
        result={"identical": a.pcm_sha256 == b.pcm_sha256},
    )


def _decimate(mono: npt.NDArray[Any], factor: int) -> npt.NDArray[Any]:
    if factor <= 1:
        return mono
    usable = mono[: mono.size - mono.size % factor]
    return np.asarray(usable.reshape(-1, factor).mean(axis=1))


def _xcorr(a: npt.NDArray[Any], b: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """FFT cross-correlation c[k] = sum_n a[n+k] * b[n], k = 0..size(a)+size(b)-2."""
    n = a.size + b.size - 1
    nfft = 1 << max(0, (n - 1).bit_length()) if n > 1 else 1
    return np.asarray(np.fft.irfft(np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(b, nfft)), nfft))


def _decimate_2d(data: npt.NDArray[Any], factor: int) -> npt.NDArray[Any]:
    if factor <= 1:
        return data
    usable = data[: data.shape[0] - data.shape[0] % factor]
    if usable.shape[0] == 0:
        return np.zeros((0, data.shape[1]), dtype=np.float64)
    return np.asarray(usable.reshape(-1, factor, data.shape[1]).mean(axis=1), dtype=np.float64)


def _channels_decimated(path: Path, frames: int, factor: int) -> npt.NDArray[Any]:
    """Stream-read and decimate multichannel audio in bounded memory."""
    parts: list[npt.NDArray[Any]] = []
    chunk = max(factor, (48000 * 5 // factor) * factor)
    done = 0
    channels = 1
    with sf.SoundFile(str(path)) as fh:
        channels = max(1, int(fh.channels))
        while done < frames:
            n_read = min(chunk, frames - done)
            data = np.asarray(fh.read(n_read, dtype="float64", always_2d=True), dtype=np.float64)
            if data.size == 0:
                break
            dec = _decimate_2d(data, factor)
            if dec.shape[0] > 0:
                parts.append(dec)
            done += int(data.shape[0])
    return np.vstack(parts) if parts else np.zeros((0, channels), dtype=np.float64)


def _mono_decimated(path: Path, frames: int, factor: int) -> npt.NDArray[Any]:
    dec = _channels_decimated(path, frames, factor)
    return np.asarray(dec.mean(axis=1), dtype=np.float64) if dec.shape[0] else np.zeros(0)


def _select_lag_channels(
    a_arr: npt.NDArray[Any], b_arr: npt.NDArray[Any]
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Select comparable channels for lag correlation without anti-phase mono cancellation."""
    ca, cb = int(a_arr.shape[1]), int(b_arr.shape[1])
    if ca == cb:
        return a_arr, b_arr
    c_sh = min(ca, cb)
    a_sh, b_sh = a_arr[:, :c_sh], b_arr[:, :c_sh]
    if float(np.sum((a_sh - a_sh.mean(axis=0, keepdims=True)) ** 2)) > 0.0 and (
        float(np.sum((b_sh - b_sh.mean(axis=0, keepdims=True)) ** 2)) > 0.0
    ):
        return a_sh, b_sh
    ea = np.sum((a_arr - a_arr.mean(axis=0, keepdims=True)) ** 2, axis=0)
    eb = np.sum((b_arr - b_arr.mean(axis=0, keepdims=True)) ** 2, axis=0)
    ia = int(np.argmax(ea)) if ea.size else 0
    ib = int(np.argmax(eb)) if eb.size else 0
    return a_arr[:, ia : ia + 1], b_arr[:, ib : ib + 1]


def _estimate_lag(
    a_path: Path, b_path: Path, sr: int, a_frames: int, b_frames: int, max_lag_s: float
) -> tuple[int, str]:
    factor = max(1, round(sr / 2000))
    head = int(min(a_frames, b_frames, 60 * sr))
    a_dec = _channels_decimated(a_path, head, factor)
    b_dec = _channels_decimated(b_path, head, factor)
    max_lag = int(max_lag_s * sr / factor)
    if a_dec.shape[0] <= max_lag or b_dec.shape[0] <= max_lag or a_dec.shape[0] == 0:
        return 0, "low"
    a_use, b_use = _select_lag_channels(a_dec, b_dec)
    a0 = a_use - a_use.mean(axis=0, keepdims=True)
    b0 = b_use - b_use.mean(axis=0, keepdims=True)
    n_c = int(a0.shape[1])
    norm = float(np.sqrt(np.sum(a0**2) * np.sum(b0**2)))
    if norm <= 0:
        return 0, "low"
    corr = sum(_xcorr(a0[:, c], b0[:, c]) for c in range(n_c))
    assert isinstance(corr, np.ndarray)
    window = np.concatenate([corr[corr.size - max_lag :], corr[: max_lag + 1]])
    peak_idx = int(np.argmax(np.abs(window))) - max_lag
    peak = float(window[peak_idx + max_lag] / norm)
    if abs(peak) < 0.5:
        return 0, "low"
    coarse = -(peak_idx * factor)  # lag > 0 means B events occur lag seconds later than in A

    span = 4 * factor
    win_s = 2.0
    env_step = max(1, sr // 100)
    dec_env_step = max(1, env_step // factor)
    coarse_env_a = _decimate(np.mean(np.abs(a0), axis=1), dec_env_step)
    coarse_env_b = _decimate(np.mean(np.abs(b0), axis=1), dec_env_step)
    env_shift = round(coarse / max(1, dec_env_step * factor))
    if env_shift >= 0:
        ov_len = min(coarse_env_a.size, max(0, coarse_env_b.size - env_shift))
        joint_env = (
            coarse_env_a[:ov_len] + coarse_env_b[env_shift : env_shift + ov_len] if ov_len else coarse_env_a
        )
        anchor_idx = int(np.argmax(joint_env)) if joint_env.size else 0
    else:
        shift_a = -env_shift
        ov_len = min(max(0, coarse_env_a.size - shift_a), coarse_env_b.size)
        joint_env = (
            coarse_env_a[shift_a : shift_a + ov_len] + coarse_env_b[:ov_len] if ov_len else coarse_env_a
        )
        anchor_idx = shift_a + (int(np.argmax(joint_env)) if joint_env.size else 0)
    anchor = int(anchor_idx * dec_env_step * factor)
    start = max(0, min(anchor - int(win_s * sr / 2), head - int(win_s * sr)))
    n = int(win_s * sr)
    a_seg_raw = _read_frames(a_path, start, n)
    b_lo = start + coarse - span
    if b_lo < 0 or b_lo + n + 2 * span > b_frames or a_seg_raw.shape[0] == 0:
        return coarse, "high"
    b_seg_raw = _read_frames(b_path, b_lo, n + 2 * span)
    a_seg, b_seg = _select_lag_channels(a_seg_raw, b_seg_raw)
    a_seg0 = a_seg - a_seg.mean(axis=0, keepdims=True)
    b_seg0 = b_seg - b_seg.mean(axis=0, keepdims=True)
    norm2 = float(np.sqrt(np.sum(a_seg0**2) * np.sum(b_seg0**2)))
    if norm2 <= 0:
        return coarse, "high"
    corr2 = sum(_xcorr(b_seg0[:, c], a_seg0[:, c])[: 2 * span + 1] for c in range(int(a_seg0.shape[1])))
    assert isinstance(corr2, np.ndarray)
    if corr2.size == 0:
        return coarse, "high"
    j = int(np.argmax(np.abs(corr2)))
    lag = coarse - span + j
    confidence = "high" if abs(float(corr2[j]) / norm2) >= 0.5 else "low"
    return lag, confidence


def _align_channel_arrays(
    a: npt.NDArray[Any], b: npt.NDArray[Any]
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Align channel counts symmetrically: broadcast mono to N channels, or zero-pad mismatched N>1."""
    ca, cb = int(a.shape[1]), int(b.shape[1])
    if ca == cb:
        return a, b
    if ca == 1 and cb > 1:
        return np.repeat(a, cb, axis=1), b
    if cb == 1 and ca > 1:
        return a, np.repeat(b, ca, axis=1)
    ch = max(ca, cb)
    if ca < ch:
        a = np.pad(a, ((0, 0), (0, ch - ca)))
    if cb < ch:
        b = np.pad(b, ((0, 0), (0, ch - cb)))
    return a, b


def _clamped_ms_span(start_s: float, end_s: float, max_end_s: float) -> tuple[float, float]:
    """Round span to milliseconds while guaranteeing 0.0 <= start <= end <= max_end_s."""
    hi_cap = math.floor(max(0.0, max_end_s) * 1000.0 + 1e-9) / 1000.0
    end_r = min(round(end_s, 3), hi_cap)
    start_r = max(0.0, min(end_r, round(start_s, 3)))
    if start_r == end_r and 0.0 <= start_s < end_s <= max_end_s:
        return start_s, end_s
    return start_r, end_r


def _tail_window_bounds(
    frames: int, win: int, hop: int, min_tail_frames: int
) -> tuple[int, tuple[int, int] | None]:
    """Return (n_full_windows, optional trailing/short window (lo, hi)) covering [0, frames]."""
    if frames <= 0:
        return 0, None
    if frames < win:
        return 0, (0, frames)
    n_full = (frames - win) // hop + 1
    last_end = (n_full - 1) * hop + win
    if last_end >= frames:
        return n_full, None
    rem = frames - last_end
    tail_len = min(win, max(rem, min_tail_frames))
    tail_lo = min(last_end, max(0, frames - tail_len))
    return n_full, (tail_lo, frames)


def _window_time_bounds(
    frames: int, win: int, hop: int, min_tail: int, sr: int, offset_s: float, min_tail_len: int = 1
) -> tuple[int, tuple[int, int] | None, npt.NDArray[Any], npt.NDArray[Any]]:
    """Return (n_full, tail_win, win_starts_s, win_ends_s) for streaming windowed scans."""
    n_full, tail_win = _tail_window_bounds(frames, win, hop, min_tail)
    if tail_win is not None and (tail_win[1] - tail_win[0]) < min_tail_len:
        tail_win = None
    n_tot = n_full + (1 if tail_win is not None else 0)
    win_starts_s = np.zeros(n_tot)
    win_ends_s = np.zeros(n_tot)
    if n_full > 0:
        idx_f = np.arange(n_full, dtype=np.float64)
        win_starts_s[:n_full] = offset_s + (idx_f * hop) / sr
        win_ends_s[:n_full] = offset_s + (idx_f * hop + win) / sr
    if tail_win is not None:
        win_starts_s[n_full] = offset_s + tail_win[0] / sr
        win_ends_s[n_full] = offset_s + tail_win[1] / sr
    return n_full, tail_win, win_starts_s, win_ends_s


def _read_pair_slice(
    fh_a: sf.SoundFile, fh_b: sf.SoundFile, a_pos: int, b_pos: int, length: int
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    fh_a.seek(max(0, a_pos))
    fh_b.seek(max(0, b_pos))
    return (
        np.asarray(fh_a.read(length, dtype="float64", always_2d=True), dtype=np.float64),
        np.asarray(fh_b.read(length, dtype="float64", always_2d=True), dtype=np.float64),
    )


def _clamped_regions(
    marked: npt.NDArray[Any],
    sr: int,
    hop_s: float,
    gap_s: float,
    score: npt.NDArray[Any],
    offset_s: float,
    win_s: float,
    win_starts_s: npt.NDArray[Any],
    win_ends_s: npt.NDArray[Any],
    max_end_s: float,
) -> list[dict[str, float | str]]:
    raw = _merge_regions(
        marked,
        sr,
        hop_s,
        gap_s,
        score,
        offset_s=offset_s,
        win_s=win_s,
        win_starts_s=win_starts_s,
        win_ends_s=win_ends_s,
        max_end_s=max_end_s,
    )
    return [
        {"start": r[0], "end": r[1], "peak_db": round(r[2], 1)}
        for r in ((*(_clamped_ms_span(x[0], x[1], max_end_s)), x[2]) for x in raw)
    ]


def _iter_pair_blocks(
    a_path: Path,
    b_path: Path,
    a_start: int,
    b_start: int,
    frames: int,
    win: int,
    hop: int,
    n_full: int,
    tail_win: tuple[int, int] | None,
    sr: int,
    *,
    min_tail: int = 1,
) -> Any:
    """Yield (base_idx, a_blk, b_blk, cur_win, count) across full 8s blocks and optional tail window."""
    per_block = max(1, (int(8 * sr) - win) // hop)
    with sf.SoundFile(str(a_path)) as fh_a, sf.SoundFile(str(b_path)) as fh_b:
        for base in range(0, n_full, per_block):
            win_lo = base * hop
            span = min(frames, (base + per_block - 1) * hop + win) - win_lo
            a, b = _read_pair_slice(fh_a, fh_b, a_start + win_lo, b_start + win_lo, span)
            n_av = min(int(a.shape[0]), int(b.shape[0]))
            count = max(0, (n_av - win) // hop + 1)
            if count > 0:
                yield base, a[:n_av], b[:n_av], win, count
        if tail_win is not None:
            t_lo, t_hi = tail_win
            a, b = _read_pair_slice(fh_a, fh_b, a_start + t_lo, b_start + t_lo, t_hi - t_lo)
            n_t = min(int(a.shape[0]), int(b.shape[0]))
            if n_t >= min_tail:
                yield n_full, a[:n_t], b[:n_t], n_t, 1


def _window_ratios(
    a_path: Path, b_path: Path, a_start: int, b_start: int, frames: int, sr: int, same_channels: bool
) -> tuple[
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
]:
    """Per-window residual ratio (dB), residual level (dBFS, max channel), alive mask, and window bounds."""
    win = max(1, int(0.1 * sr))
    hop = max(1, int(0.05 * sr))
    n_full, tail_win, win_starts_s, win_ends_s = _window_time_bounds(
        frames, win, hop, max(1, int(0.02 * sr)), sr, a_start / sr
    )
    n_tot = int(win_starts_s.size)
    ratio = np.zeros(n_tot)
    residual = np.full(n_tot, -np.inf)
    alive = np.zeros(n_tot, dtype=bool)
    if n_tot == 0:
        return ratio, residual, alive, win_starts_s, win_ends_s
    floor_per_sample = 10 ** (-90 / 10)
    for base, a, b, cur_win, count in _iter_pair_blocks(
        a_path, b_path, a_start, b_start, frames, win, hop, n_full, tail_win, sr
    ):
        if not same_channels or base == n_full:
            a, b = _align_channel_arrays(a, b)
        ch = int(a.shape[1])
        floor_win = cur_win * floor_per_sample * ch
        cs_d = np.vstack([np.zeros((1, ch)), np.cumsum((a - b) ** 2, axis=0)])
        cs_a = np.concatenate([[0.0], np.cumsum((a**2).sum(axis=1))])
        cs_b = np.concatenate([[0.0], np.cumsum((b**2).sum(axis=1))])
        starts = np.arange(count) * hop if base < n_full else np.array([0])
        ends = starts + cur_win
        sa, sb = cs_a[ends] - cs_a[starts], cs_b[ends] - cs_b[starts]
        sd_ch = cs_d[ends] - cs_d[starts]
        active = (sa > floor_win) | (sb > floor_win)
        if not np.any(active):
            continue
        den = np.maximum(np.maximum(sa[active], sb[active]), floor_win)
        idx = base + np.nonzero(active)[0]
        ratio[idx] = 10.0 * np.log10(np.maximum(sd_ch[active].sum(axis=1), 1e-30) / den)
        residual[idx] = 10.0 * np.log10(np.maximum(sd_ch[active].max(axis=1), 1e-30) / cur_win)
        alive[idx] = True
    return ratio, residual, alive, win_starts_s, win_ends_s


def _read_frames(path: Path, start: int, frames: int) -> npt.NDArray[Any]:
    with sf.SoundFile(str(path)) as fh:
        fh.seek(max(0, start))
        return np.asarray(fh.read(frames, dtype="float64", always_2d=True), dtype=np.float64)


def _erb_rate(hz: npt.NDArray[Any] | float) -> npt.NDArray[Any]:
    return np.asarray(21.4 * np.log10(4.37 * np.asarray(hz, dtype=np.float64) / 1000.0 + 1.0))


def _inv_erb(erb: npt.NDArray[Any]) -> npt.NDArray[Any]:
    return np.asarray((10.0 ** (erb / 21.4) - 1.0) * 1000.0 / 4.37, dtype=np.float64)


def _erb_filterbank(
    freqs: npt.NDArray[Any], sr: int
) -> tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]]:
    """Glasberg-Moore ERB band bin edges, center Hz, and Schroeder-Zwicker spreading matrix."""
    fmin = _ERB_MIN_HZ
    fmax = min(_ERB_MAX_HZ, sr / 2.0)
    if fmax <= fmin * 1.2:
        edges = np.array([fmin, max(fmin * 1.2, fmax)], dtype=np.float64)
    else:
        e_lo = float(_erb_rate(fmin))
        e_hi = float(_erb_rate(fmax))
        n_bands = max(4, round(e_hi - e_lo))
        edges = _inv_erb(np.linspace(e_lo, e_hi, n_bands + 1))
    bins = np.searchsorted(freqs, edges)
    bins = np.clip(bins, 0, freqs.size)
    centers = np.sqrt(edges[:-1] * edges[1:])
    n_b = centers.size
    diff = np.arange(n_b)[:, None] - np.arange(n_b)[None, :]
    spread_db = np.where(diff >= 0, -6.0 - 10.0 * diff, -6.0 - 27.0 * (-diff))
    spread_lin = np.asarray(10.0 ** (spread_db / 10.0), dtype=np.float64)
    return bins, centers, spread_lin


def _band_sums(
    pwr: npt.NDArray[Any], lo_bins: npt.NDArray[Any], hi_bins: npt.NDArray[Any]
) -> npt.NDArray[Any]:
    cum = np.hstack([np.zeros((pwr.shape[0], 1)), np.cumsum(pwr, axis=1)])
    return np.asarray(cum[:, hi_bins] - cum[:, lo_bins], dtype=np.float64)


def _spectral_erb_block_metrics(
    pa: npt.NDArray[Any],
    pb: npt.NDArray[Any],
    cal: float,
    spec_lo: npt.NDArray[Any],
    spec_hi: npt.NDArray[Any],
    erb_bins: npt.NDArray[Any],
    spread_lin: npt.NDArray[Any],
    quiet_lin: float,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Compute per-frame 1/12-octave spectral distance and ERB/JND masking margin from power spectra."""
    if spec_lo.size > 0:
        level_a = 10.0 * np.log10(np.maximum(_band_sums(pa, spec_lo, spec_hi) * cal, 1e-30))
        level_b = 10.0 * np.log10(np.maximum(_band_sums(pb, spec_lo, spec_hi) * cal, 1e-30))
        top = np.maximum(level_a.max(axis=1, keepdims=True), level_b.max(axis=1, keepdims=True))
        band_max = np.maximum(level_a, level_b)
        considered = (band_max > (top - _SPECTRAL_DYNAMIC_DB)) & (band_max > _ERB_QUIET_DBFS)
        deltas = np.minimum(np.abs(level_a - level_b), _SPECTRAL_CAP_DB)
        counts_c = np.maximum(considered.sum(axis=1), 1)
        spec_d = np.where(considered.sum(axis=1) > 0, (deltas * considered).sum(axis=1) / counts_c, 0.0)
    else:
        spec_d = np.zeros(pa.shape[0])

    # ERB simultaneous masking & JND audibility margin (phase-invariant)
    erb_pa = np.maximum(_band_sums(pa, erb_bins[:-1], erb_bins[1:]) * cal, 1e-30)
    erb_pb = np.maximum(_band_sums(pb, erb_bins[:-1], erb_bins[1:]) * cal, 1e-30)
    erb_la = 10.0 * np.log10(erb_pa)
    erb_lb = 10.0 * np.log10(erb_pb)
    masker = np.minimum(erb_pa, erb_pb)
    mask_thr = np.maximum(masker @ spread_lin.T, quiet_lin)
    erb_top = np.maximum(erb_la.max(axis=1, keepdims=True), erb_lb.max(axis=1, keepdims=True))
    audible = (np.maximum(erb_pa, erb_pb) > mask_thr) & (np.maximum(erb_la, erb_lb) > (erb_top - 45.0))
    excess = np.where(audible, np.maximum(0.0, np.abs(erb_lb - erb_la) - _ERB_JND_DB), 0.0)
    margin_val = excess.max(axis=1) if excess.shape[1] > 0 else np.zeros(pa.shape[0])
    return spec_d, margin_val


def _spectral_and_erb_distances(
    a_path: Path, b_path: Path, a_start: int, b_start: int, frames: int, sr: int
) -> tuple[
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
    int,
    npt.NDArray[Any],
    npt.NDArray[Any],
]:
    """Streaming per-channel max 1/12-octave spectral distance and ERB/JND masking margin in dB."""
    win = max(16, int(_SPECTRAL_WINDOW_S * sr))
    hop = max(8, int(_SPECTRAL_HOP_S * sr))
    n_full, tail_win, win_starts_s, win_ends_s = _window_time_bounds(
        frames, win, hop, max(16, int(0.035 * sr)), sr, a_start / sr, min_tail_len=16
    )
    n_tot = int(win_starts_s.size)
    distance = np.zeros(n_tot)
    erb_margin = np.zeros(n_tot)
    alive = np.zeros(n_tot, dtype=bool)
    fmax = min(_SPECTRAL_BAND_MAX_HZ, sr / 2.0)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    erb_bins, erb_centers, spread_lin = _erb_filterbank(freqs, sr)
    n_erb = int(erb_centers.size)
    if n_tot == 0 or fmax <= _SPECTRAL_BAND_MIN_HZ:
        return distance, erb_margin, alive, n_erb, win_starts_s, win_ends_s
    n_edges = int(_SPECTRAL_BANDS_PER_OCTAVE * np.log2(fmax / _SPECTRAL_BAND_MIN_HZ)) + 1
    edge_hz = _SPECTRAL_BAND_MIN_HZ * 2.0 ** (np.arange(n_edges + 1) / _SPECTRAL_BANDS_PER_OCTAVE)
    edge_hz = edge_hz[edge_hz <= fmax]
    edge_bins = np.concatenate([np.searchsorted(freqs, edge_hz), [np.searchsorted(freqs, fmax)]])
    spec_lo, spec_hi = edge_bins[:-1], edge_bins[1:]
    keep_b = spec_hi > spec_lo
    spec_lo, spec_hi = spec_lo[keep_b], spec_hi[keep_b]
    hann_full = np.hanning(win)
    cal_full = 2.0 / max(float(win * np.sum(hann_full**2)), 1e-30)
    quiet_lin = 10.0 ** (_ERB_QUIET_DBFS / 10.0)
    silence_rms = 10.0 ** (_SPECTRAL_SILENCE_DBFS / 20.0)
    for base, a_raw, b_raw, cur_win, count in _iter_pair_blocks(
        a_path, b_path, a_start, b_start, frames, win, hop, n_full, tail_win, sr, min_tail=16
    ):
        a_al, b_al = _align_channel_arrays(a_raw, b_raw)
        is_tail = base == n_full
        cur_hann = np.hanning(cur_win) if is_tail else hann_full
        cur_cal = 2.0 / max(float(win * np.sum(cur_hann**2)), 1e-30) if is_tail else cal_full
        blk_dist = np.zeros(count)
        blk_erb = np.zeros(count)
        blk_alive = np.zeros(count, dtype=bool)
        for c_i in range(int(a_al.shape[1])):
            if is_tail:
                fa, fb = a_al[:, c_i][None, :], b_al[:, c_i][None, :]
            else:
                fa = np.lib.stride_tricks.sliding_window_view(a_al[:, c_i], win)[::hop][:count]
                fb = np.lib.stride_tricks.sliding_window_view(b_al[:, c_i], win)[::hop][:count]
            fa_ac = fa - fa.mean(axis=1, keepdims=True)
            fb_ac = fb - fb.mean(axis=1, keepdims=True)
            active = (np.sqrt(np.mean(fa_ac**2, axis=1)) >= silence_rms) | (
                np.sqrt(np.mean(fb_ac**2, axis=1)) >= silence_rms
            )
            if not np.any(active):
                continue
            pa = np.abs(np.fft.rfft(fa_ac[active] * cur_hann, n=win, axis=1)) ** 2
            pb = np.abs(np.fft.rfft(fb_ac[active] * cur_hann, n=win, axis=1)) ** 2
            spec_d, margin_val = _spectral_erb_block_metrics(
                pa, pb, cur_cal, spec_lo, spec_hi, erb_bins, spread_lin, quiet_lin
            )
            act_idx = np.nonzero(active)[0]
            blk_dist[act_idx] = np.maximum(blk_dist[act_idx], spec_d)
            blk_erb[act_idx] = np.maximum(blk_erb[act_idx], margin_val)
            blk_alive[act_idx] = True
        if np.any(blk_alive):
            nz = np.nonzero(blk_alive)[0]
            idx = base + nz
            distance[idx], erb_margin[idx], alive[idx] = blk_dist[nz], blk_erb[nz], True
    return distance, erb_margin, alive, n_erb, win_starts_s, win_ends_s


def _spectral_and_erb_results(
    a_path: Path, b_path: Path, a_start: int, b_start: int, frames: int, sr: int
) -> tuple[dict[str, object], dict[str, object], list[tuple[float, float, float, float]]]:
    """Phase-invariant spectral and ERB/JND masking difference regions plus compact STL series."""
    distance, erb_margin, alive, n_erb, win_starts_s, win_ends_s = _spectral_and_erb_distances(
        a_path, b_path, a_start, b_start, frames, sr
    )
    offset_s = a_start / sr
    max_end_s = (a_start + frames) / sr
    marked_s = (distance > _SPECTRAL_THRESHOLD_DB) & alive
    s_regions = _clamped_regions(
        marked_s,
        sr,
        _SPECTRAL_HOP_S,
        0.25,
        distance,
        offset_s,
        _SPECTRAL_WINDOW_S,
        win_starts_s,
        win_ends_s,
        max_end_s,
    )
    live = int(alive.sum())
    s_frac = int(marked_s.sum()) / live if live else 0.0
    spectral: dict[str, object] = {
        "available": True,
        "window_s": _SPECTRAL_WINDOW_S,
        "hop_s": _SPECTRAL_HOP_S,
        "grid": "1/12-octave 25 Hz-16 kHz",
        "threshold_db": _SPECTRAL_THRESHOLD_DB,
        "regions": s_regions,
        "changed_fraction": round(s_frac, 3),
        "max_distance_db": round(float(distance.max()) if distance.size else 0.0, 1),
        "global_change": s_frac > 0.8,
    }
    marked_e = (erb_margin > _ERB_MARGIN_THRESHOLD_DB) & alive
    e_regions = _clamped_regions(
        marked_e,
        sr,
        _SPECTRAL_HOP_S,
        0.25,
        erb_margin,
        offset_s,
        _SPECTRAL_WINDOW_S,
        win_starts_s,
        win_ends_s,
        max_end_s,
    )
    e_frac = int(marked_e.sum()) / live if live else 0.0
    erb: dict[str, object] = {
        "available": True,
        "bands": n_erb,
        "jnd_db": _ERB_JND_DB,
        "threshold_db": _ERB_MARGIN_THRESHOLD_DB,
        "regions": e_regions,
        "changed_fraction": round(e_frac, 3),
        "max_margin_db": round(float(erb_margin.max()) if erb_margin.size else 0.0, 1),
        "global_change": e_frac > 0.8,
    }
    n_win = int(distance.size)
    series: list[tuple[float, float, float, float]] = []
    if n_win > 0:
        step = max(1, (n_win + 399) // 400)
        for i in range(0, n_win, step):
            hi = min(n_win, i + step)
            w_s, w_e = _clamped_ms_span(float(win_starts_s[i]), float(win_ends_s[hi - 1]), max_end_s)
            max_d = float(distance[i:hi].max())
            max_e = float(erb_margin[i:hi].max())
            series.append((w_s, w_e, round(max_d, 2), round(max_e, 2)))
    return spectral, erb, series


def _stereo_pair_deltas(
    ea_l: npt.NDArray[Any],
    ea_r: npt.NDArray[Any],
    eb_l: npt.NDArray[Any],
    eb_r: npt.NDArray[Any],
    ea_lr: npt.NDArray[Any],
    eb_lr: npt.NDArray[Any],
    silence_pwr: float,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]]:
    """Order-invariant ILD, scale-invariant M/S ratio, and inter-channel correlation deltas."""
    ild_a = 10.0 * np.log10(np.maximum(ea_l, 1e-12) / np.maximum(ea_r, 1e-12))
    ild_b = 10.0 * np.log10(np.maximum(eb_l, 1e-12) / np.maximum(eb_r, 1e-12))
    tot_a, tot_b = ea_l + ea_r, eb_l + eb_r
    ea_mid = np.maximum(0.25 * (tot_a + 2.0 * ea_lr), 0.0)
    ea_side = np.maximum(0.25 * (tot_a - 2.0 * ea_lr), 0.0)
    eb_mid = np.maximum(0.25 * (tot_b + 2.0 * eb_lr), 0.0)
    eb_side = np.maximum(0.25 * (tot_b - 2.0 * eb_lr), 0.0)
    side_audible = np.maximum(ea_side, eb_side) > silence_pwr
    # Scale-invariant M/S ratio: uniform gain on pure side preserves side / max(mid, 1e-6 * total).
    ms_a = 10.0 * np.log10(
        np.maximum(ea_side, np.maximum(silence_pwr, 1e-6 * tot_a))
        / np.maximum(ea_mid, np.maximum(1e-12, 1e-6 * tot_a))
    )
    ms_b = 10.0 * np.log10(
        np.maximum(eb_side, np.maximum(silence_pwr, 1e-6 * tot_b))
        / np.maximum(eb_mid, np.maximum(1e-12, 1e-6 * tot_b))
    )
    ca = ea_lr / np.sqrt(np.maximum(ea_l * ea_r, 1e-30))
    cb = eb_lr / np.sqrt(np.maximum(eb_l * eb_r, 1e-30))
    return (
        np.abs(ild_b - ild_a),
        np.where(side_audible, np.abs(ms_b - ms_a), 0.0),
        np.abs(cb - ca),
    )


def _stereo_differences(
    a_path: Path, b_path: Path, a_start: int, b_start: int, frames: int, sr: int, channels: int
) -> dict[str, object]:
    """Streaming multichannel stereo difference (ILD, scale-invariant Mid/Side, inter-channel correlation)."""
    if channels < 2:
        return {"available": False, "reason": "mono input", "regions": [], "global_change": False}
    win = max(16, int(_SPECTRAL_WINDOW_S * sr))
    hop = max(8, int(_SPECTRAL_HOP_S * sr))
    offset_s = a_start / sr
    n_full, tail_win, win_starts_s, win_ends_s = _window_time_bounds(
        frames, win, hop, max(16, int(0.035 * sr)), sr, offset_s, min_tail_len=16
    )
    n_tot = int(win_starts_s.size)
    if n_tot == 0:
        return {"available": True, "regions": [], "global_change": False, "max_ild_diff_db": 0.0}
    ild_diff, ms_diff, corr_diff = np.zeros(n_tot), np.zeros(n_tot), np.zeros(n_tot)
    alive = np.zeros(n_tot, dtype=bool)
    max_end_s = (a_start + frames) / sr
    silence_pwr = 10.0 ** (_SPECTRAL_SILENCE_DBFS / 10.0)
    res_floor_pwr = 10.0 ** (-75.0 / 10.0)
    for base, a, b, cur_win, count in _iter_pair_blocks(
        a_path, b_path, a_start, b_start, frames, win, hop, n_full, tail_win, sr, min_tail=16
    ):
        starts = np.arange(count) * hop if base < n_full else np.array([0])
        ends = starts + cur_win
        inv_w = 1.0 / float(cur_win)

        def _win_mean(
            vec: npt.NDArray[Any],
            st: npt.NDArray[Any] = starts,
            en: npt.NDArray[Any] = ends,
            inv: float = inv_w,
        ) -> npt.NDArray[Any]:
            cs = np.empty(vec.size + 1, dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(vec, out=cs[1:])
            return np.asarray((cs[en] - cs[st]) * inv, dtype=np.float64)

        al, ar, bl, br = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
        ea_l, ea_r, eb_l, eb_r = (
            _win_mean(al * al),
            _win_mean(ar * ar),
            _win_mean(bl * bl),
            _win_mean(br * br),
        )
        active = ((ea_l + ea_r) > silence_pwr) & ((eb_l + eb_r) > silence_pwr)
        if not np.any(active):
            continue
        st_res = np.maximum(_win_mean((bl - al) ** 2)[active], _win_mean((br - ar) ** 2)[active])
        res_aud = st_res > res_floor_pwr
        ild_v, ms_v, corr_v = _stereo_pair_deltas(
            ea_l[active],
            ea_r[active],
            eb_l[active],
            eb_r[active],
            _win_mean(al * ar)[active],
            _win_mean(bl * br)[active],
            silence_pwr,
        )
        idx = base + np.nonzero(active)[0]
        ild_diff[idx] = np.where(res_aud, ild_v, 0.0)
        ms_diff[idx] = np.where(res_aud, ms_v, 0.0)
        corr_diff[idx] = np.where(res_aud, corr_v, 0.0)
        alive[idx] = True
    marked = (
        (ild_diff > _STEREO_ILD_JND_DB) | (ms_diff > _STEREO_MS_JND_DB) | (corr_diff > _STEREO_CORR_JND)
    ) & alive
    score = np.maximum(ild_diff, np.maximum(ms_diff, corr_diff * 10.0))
    regions = _clamped_regions(
        marked,
        sr,
        _SPECTRAL_HOP_S,
        0.25,
        score,
        offset_s,
        _SPECTRAL_WINDOW_S,
        win_starts_s,
        win_ends_s,
        max_end_s,
    )
    live = int(alive.sum())
    frac = int(marked.sum()) / live if live else 0.0
    return {
        "available": True,
        "regions": regions,
        "changed_fraction": round(frac, 3),
        "max_ild_diff_db": round(float(ild_diff.max()) if ild_diff.size else 0.0, 2),
        "max_ms_diff_db": round(float(ms_diff.max()) if ms_diff.size else 0.0, 2),
        "max_corr_diff": round(float(corr_diff.max()) if corr_diff.size else 0.0, 3),
        "global_change": frac > 0.8,
    }


def _dtw_banded(feat_a: npt.NDArray[Any], feat_b: npt.NDArray[Any], band: int) -> tuple[float, float, float]:
    """Sakoe-Chiba banded DTW on frame features; returns (cost_reduction, mean_off_f, p90_off_f)."""
    n, m = int(feat_a.shape[0]), int(feat_b.shape[0])
    if n < 6 or m < 6:
        return 0.0, 0.0, 0.0
    na = feat_a / np.maximum(np.linalg.norm(feat_a, axis=1, keepdims=True), 1e-12)
    nb = feat_b / np.maximum(np.linalg.norm(feat_b, axis=1, keepdims=True), 1e-12)
    # cosine distance matrix on banded pairs
    diag_n = min(n, m)
    diag_cost = float(np.sum(1.0 - np.sum(na[:diag_n] * nb[:diag_n], axis=1)))
    if diag_cost <= 1e-6:
        return 0.0, 0.0, 0.0
    w = max(band, abs(n - m) + 2)
    inf = 1e18
    dp = np.full((n + 1, m + 1), inf, dtype=np.float64)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    # Compute local cost matrix once (n <= 400 -> <= 1.2 MB)
    cost = 1.0 - np.clip(na @ nb.T, -1.0, 1.0)
    for i in range(1, n + 1):
        j_lo = max(1, i - w)
        j_hi = min(m, i + w)
        for j in range(j_lo, j_hi + 1):
            c0, c1, c2 = dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]
            if c0 <= c1 and c0 <= c2:
                dp[i, j] = cost[i - 1, j - 1] + c0
                ptr[i, j] = 0
            elif c1 < c2 or (c1 == c2 and abs((i - 1) - j) <= abs(i - (j - 1))):
                dp[i, j] = cost[i - 1, j - 1] + c1
                ptr[i, j] = 1
            else:
                dp[i, j] = cost[i - 1, j - 1] + c2
                ptr[i, j] = 2
    dtw_cost = float(dp[n, m])
    i, j = n, m
    offsets: list[int] = []
    while i > 0 and j > 0:
        offsets.append(j - i)
        move = int(ptr[i, j])
        if move == 0:
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    off_arr = np.abs(np.asarray(offsets, dtype=np.float64)) if offsets else np.zeros(1)
    reduction = max(0.0, 1.0 - dtw_cost / diag_cost)
    return reduction, float(off_arr.mean()), float(np.percentile(off_arr, 90))


def _hpss_median(
    mag: npt.NDArray[Any], k_time: int = 15, k_freq: int = 15
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Fitzgerald (2010) median-filter harmonic-percussive separation in pure NumPy."""
    n_t, n_f = int(mag.shape[0]), int(mag.shape[1])
    kt = min(k_time, n_t if n_t % 2 == 1 else max(1, n_t - 1))
    kf = min(k_freq, n_f if n_f % 2 == 1 else max(1, n_f - 1))
    if kt < 3 or kf < 3:
        return mag, np.zeros_like(mag)
    pad_t = kt // 2
    pad_f = kf // 2
    pt = np.pad(mag, ((pad_t, pad_t), (0, 0)), mode="edge")
    h_med = np.empty_like(mag)
    p_med = np.empty_like(mag)
    chunk_t = 256
    for i0 in range(0, n_t, chunk_t):
        i1 = min(n_t, i0 + chunk_t)
        h_med[i0:i1] = np.median(
            np.lib.stride_tricks.sliding_window_view(pt[i0 : i1 + 2 * pad_t], kt, axis=0), axis=-1
        )
        pf_blk = np.pad(mag[i0:i1], ((0, 0), (pad_f, pad_f)), mode="edge")
        p_med[i0:i1] = np.median(np.lib.stride_tricks.sliding_window_view(pf_blk, kf, axis=1), axis=-1)
    denom = h_med**2 + p_med**2 + 1e-30
    harm = mag * (h_med**2 / denom)
    perc = mag * (p_med**2 / denom)
    return harm, perc


def _roughness_median(mag: npt.NDArray[Any], freqs: npt.NDArray[Any], step: int = 2) -> float:
    """Plomp-Levelt / Sethares sensory roughness across frames (culture-neutral beating proxy)."""
    vals: list[float] = []
    for fi in range(0, int(mag.shape[0]), max(1, step)):
        sp = mag[fi]
        mx = float(sp.max()) if sp.size else 0.0
        if mx < 1e-4:
            continue
        pk_i = np.nonzero((sp[1:-1] > sp[:-2]) & (sp[1:-1] > sp[2:]) & (sp[1:-1] > 0.05 * mx))[0] + 1
        if pk_i.size < 2:
            continue
        if pk_i.size > 40:
            top_idx = np.argsort(sp[pk_i])[-40:]
            pk_i = pk_i[top_idx]
        f_pk = freqs[pk_i]
        a_pk = sp[pk_i] / mx
        df = np.abs(f_pk[:, None] - f_pk[None, :])
        fmin = np.minimum(f_pk[:, None], f_pk[None, :])
        s = 0.24 / (0.021 * fmin + 19.0)
        rough = np.minimum(a_pk[:, None], a_pk[None, :]) * (np.exp(-3.5 * s * df) - np.exp(-5.75 * s * df))
        rough = np.where((df > 2.0) & (df < 0.25 * fmin), rough, 0.0)
        vals.append(float(np.triu(rough, 1).sum()) / max(float(a_pk.sum()), 1e-9))
    return float(np.median(vals)) if vals else 0.0


def _stft_mag(sig: npt.NDArray[Any], nfft: int, hop: int) -> npt.NDArray[Any]:
    cnt = max(0, (sig.size - nfft) // hop + 1)
    if cnt == 0:
        if sig.size == 0:
            return np.zeros((1, nfft // 2 + 1))
        padded = np.zeros(nfft, dtype=np.float64)
        n_use = min(sig.size, nfft)
        padded[:n_use] = sig[:n_use]
        return np.abs(np.fft.rfft(padded * np.hanning(nfft)))[None, :]
    frames = np.lib.stride_tricks.sliding_window_view(sig, nfft)[::hop][:cnt]
    hann = np.hanning(nfft)
    out = np.empty((cnt, nfft // 2 + 1), dtype=np.float64)
    for i0 in range(0, cnt, 512):
        i1 = min(cnt, i0 + 512)
        out[i0:i1] = np.abs(np.fft.rfft(frames[i0:i1] * hann, axis=1))
    return out


def _register_label(hz: float) -> str:
    if hz < 220.0:
        return "low register"
    if hz < 550.0:
        return "lower-mid register"
    if hz < 1200.0:
        return "upper-mid register"
    return "high register"


def _diagnose_arrays(
    a_arr: npt.NDArray[Any],
    b_arr: npt.NDArray[Any],
    sr: int,
    start_s: float,
    end_s: float,
    erb_margin_db: float,
) -> dict[str, Any]:
    """Order-invariant pure-NumPy acoustic/psychoacoustic diagnosis of a single difference span."""

    def _diag(
        aspect: str,
        change_kind: str,
        confidence: str,
        voi: bool,
        voice_register: str,
        summary: str,
        metrics: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "start": round(start_s, 3),
            "end": round(end_s, 3),
            "aspect": aspect,
            "change_kind": change_kind,
            "confidence": confidence,
            "voi": voi,
            "voice_register": voice_register,
            "erb_margin_db": round(erb_margin_db, 1),
            "summary": summary,
            "metrics": metrics,
        }

    n = min(int(a_arr.shape[0]), int(b_arr.shape[0]))
    if n < max(64, int(0.05 * sr)):
        return _diag(
            "other",
            "brief",
            "low",
            True,
            "broadband",
            f"Brief acoustic difference ({end_s - start_s:.2f} s).",
            {},
        )
    a_raw = np.nan_to_num(a_arr[:n], nan=0.0, posinf=0.0, neginf=0.0)
    b_raw = np.nan_to_num(b_arr[:n], nan=0.0, posinf=0.0, neginf=0.0)
    ca_orig, cb_orig = int(a_raw.shape[1]), int(b_raw.shape[1])
    layout_extra_active = False
    layout_owner = ""
    if ca_orig != cb_orig and min(ca_orig, cb_orig) >= 2:
        c_sh = min(ca_orig, cb_orig)
        a_sh = a_raw[:, :c_sh]
        b_sh = b_raw[:, :c_sh]
        a_sh_ac = a_sh - a_sh.mean(axis=0, keepdims=True)
        b_sh_ac = b_sh - b_sh.mean(axis=0, keepdims=True)
        sh_diff_rms = float(np.sqrt(np.mean((b_sh_ac - a_sh_ac) ** 2)))
        ea_sh = float(np.mean(a_sh_ac**2))
        eb_sh = float(np.mean(b_sh_ac**2))
        sh_ref_rms = max(math.sqrt(ea_sh), math.sqrt(eb_sh), 1e-12)
        sh_rel_db = 20.0 * math.log10(max(sh_diff_rms, 1e-12) / sh_ref_rms)
        shared_rms_db = 10.0 * math.log10(max(eb_sh, 1e-12) / max(ea_sh, 1e-12))
        extra = b_raw[:, c_sh:] if cb_orig > ca_orig else a_raw[:, c_sh:]
        extra_ac = extra - extra.mean(axis=0, keepdims=True)
        extra_rms = float(np.sqrt(np.mean(extra_ac**2)))
        silence_rms = 10.0 ** (_SPECTRAL_SILENCE_DBFS / 20.0)
        layout_extra_active = extra_rms >= silence_rms
        layout_owner = "B" if cb_orig > ca_orig else "A"
        if layout_extra_active and (sh_diff_rms < silence_rms or sh_rel_db < -30.0):
            ch_desc = (
                f"ch {c_sh + 1}" if abs(cb_orig - ca_orig) == 1 else f"ch {c_sh + 1}-{max(ca_orig, cb_orig)}"
            )
            return _diag(
                "space",
                "channel-layout",
                "high",
                False,
                "broadband",
                (
                    f"Channel layout difference ({ca_orig} ch vs {cb_orig} ch): extra active {ch_desc} "
                    f"in {layout_owner}, shared {c_sh} channels unchanged ({start_s:.2f}-{end_s:.2f} s)."
                ),
                {
                    "channels_a": ca_orig,
                    "channels_b": cb_orig,
                    "shared_channels": c_sh,
                    "extra_channel_owner": layout_owner,
                    "extra_rms_dbfs": round(20.0 * math.log10(max(extra_rms, 1e-12)), 1),
                    "shared_rms_db": round(shared_rms_db, 2),
                },
            )
        # Shared channels also changed: diagnose shared channels directly without zero-pad gain dilution.
        a2, b2 = a_sh, b_sh
    else:
        a2, b2 = _align_channel_arrays(a_raw, b_raw)
    sa = a2.mean(axis=1)
    sb = b2.mean(axis=1)
    sa = sa - float(sa.mean())
    sb = sb - float(sb.mean())
    sd = sb - sa
    if a2.shape[1] >= 2:
        a_ac = a2 - a2.mean(axis=0, keepdims=True)
        b_ac = b2 - b2.mean(axis=0, keepdims=True)
        ch_diff_e = np.mean((b_ac - a_ac) ** 2, axis=0)
        e_ch_max = float(ch_diff_e.max()) if ch_diff_e.size else 0.0
        e_mono_diff = float(np.mean(sd**2))
        if e_ch_max > 1e-10 and e_mono_diff < 0.05 * e_ch_max:
            c_dom = int(np.argmax(ch_diff_e))
            sa = a_ac[:, c_dom]
            sb = b_ac[:, c_dom]
            sd = sb - sa

    # Stereo deltas & incoherent total-power conservation over the span
    ild_diff, ms_diff, corr_diff, total_stereo_rms_db, stereo_spec_l1 = 0.0, 0.0, 0.0, 0.0, 1.0
    if a2.shape[1] >= 2 and b2.shape[1] >= 2:
        la2 = a2[:, 0] - float(a2[:, 0].mean())
        ra2 = a2[:, 1] - float(a2[:, 1].mean())
        lb2 = b2[:, 0] - float(b2[:, 0].mean())
        rb2 = b2[:, 1] - float(b2[:, 1].mean())
        ea_l, ea_r = float(np.mean(la2**2)), float(np.mean(ra2**2))
        eb_l, eb_r = float(np.mean(lb2**2)), float(np.mean(rb2**2))
        total_stereo_rms_db = 10.0 * float(np.log10(max(eb_l + eb_r, 1e-12) / max(ea_l + ea_r, 1e-12)))
        ild_v, ms_v, corr_v = _stereo_pair_deltas(
            np.array([ea_l]),
            np.array([ea_r]),
            np.array([eb_l]),
            np.array([eb_r]),
            np.array([float(np.mean(la2 * ra2))]),
            np.array([float(np.mean(lb2 * rb2))]),
            10.0 ** (_SPECTRAL_SILENCE_DBFS / 10.0),
        )
        ild_diff, ms_diff, corr_diff = float(ild_v[0]), float(ms_v[0]), float(corr_v[0])
        if ild_diff >= _STEREO_ILD_JND_DB or ms_diff >= _STEREO_MS_JND_DB or corr_diff >= _STEREO_CORR_JND:
            nfft_st = min(4096, 1 << max(8, n.bit_length() - 1))
            hop_st = max(256, nfft_st // 2)
            p_st_a = (_stft_mag(la2, nfft_st, hop_st) ** 2 + _stft_mag(ra2, nfft_st, hop_st) ** 2).mean(
                axis=0
            )
            p_st_b = (_stft_mag(lb2, nfft_st, hop_st) ** 2 + _stft_mag(rb2, nfft_st, hop_st) ** 2).mean(
                axis=0
            )
            stereo_spec_l1 = float(
                np.sum(np.abs(p_st_b - p_st_a)) / max(float(np.sum(p_st_a + p_st_b)), 1e-30)
            )

    # 1. Fine-time STFT (20ms win / 10ms hop) for articulation, attack, HPSS
    nfft_t = min(1024, 1 << max(6, (n // 2).bit_length() - 1))
    hop_t = max(16, int(0.01 * sr))
    ma_t = _stft_mag(sa, nfft_t, hop_t)
    mb_t = _stft_mag(sb, nfft_t, hop_t)
    md_t = _stft_mag(sd, nfft_t, hop_t)
    ed_t = (md_t**2).sum(axis=1)
    ea_t = (ma_t**2).sum(axis=1)
    eb_t = (mb_t**2).sum(axis=1)
    p90_ed = float(np.percentile(ed_t, 90)) if ed_t.size else 0.0
    gap_frac = float(np.mean(ed_t < 0.01 * max(p90_ed, 1e-30))) if ed_t.size else 0.0
    burst = float(np.percentile(ed_t, 95) / max(float(np.median(ed_t)), 1e-12)) if ed_t.size else 1.0

    onset_res_ratio = 1.0
    rise_diff_db = 0.0
    if ma_t.shape[0] >= 5:
        flux_a = np.maximum(ma_t[1:] - ma_t[:-1], 0.0).sum(axis=1)
        flux_b = np.maximum(mb_t[1:] - mb_t[:-1], 0.0).sum(axis=1)
        flux_max = np.maximum(flux_a, flux_b)
        on_mask = flux_max > float(np.percentile(flux_max, 85))
        if np.any(on_mask) and np.any(~on_mask):
            onset_res_ratio = float(ed_t[1:][on_mask].mean() / max(float(ed_t[1:][~on_mask].mean()), 1e-30))
        la_t = 10.0 * np.log10(np.maximum(ea_t, 1e-12))
        lb_t = 10.0 * np.log10(np.maximum(eb_t, 1e-12))
        rise_a = np.maximum(la_t[2:] - la_t[:-2], 0.0)
        rise_b = np.maximum(lb_t[2:] - lb_t[:-2], 0.0)
        top_r = np.maximum(rise_a, rise_b) > float(np.percentile(np.maximum(rise_a, rise_b), 90))
        if np.any(top_r):
            rise_diff_db = float((rise_b[top_r] - rise_a[top_r]).mean())

    hpss_lim = min(int(ma_t.shape[0]), 500)
    ha, pa_h = _hpss_median(ma_t[:hpss_lim])
    hb, pb_h = _hpss_median(mb_t[:hpss_lim])
    hpss_perc_db = 10.0 * float(
        np.log10(max(float(np.sum(pb_h**2)), 1e-30) / max(float(np.sum(pa_h**2)), 1e-30))
    )
    hpss_harm_db = 10.0 * float(np.log10(max(float(np.sum(hb**2)), 1e-30) / max(float(np.sum(ha**2)), 1e-30)))
    hpss_transient_shift = abs(hpss_perc_db - hpss_harm_db)
    del ma_t, mb_t, md_t, ha, pa_h, hb, pb_h

    # 2. High-res STFT (nfft=8192) for pitch shift, resonance, spectral conservation, roughness
    nfft_f = 8192 if n >= 8192 else (1 << max(8, n.bit_length() - 1))
    hop_f = max(256, nfft_f // 4)
    ma_f = _stft_mag(sa, nfft_f, hop_f)
    mb_f = _stft_mag(sb, nfft_f, hop_f)
    md_f = _stft_mag(sd, nfft_f, hop_f)
    freqs_f = np.fft.rfftfreq(nfft_f, 1.0 / sr)
    psd_a = (ma_f**2).mean(axis=0)
    psd_b = (mb_f**2).mean(axis=0)
    psd_d = (md_f**2).mean(axis=0)
    res_centroid_hz = float(np.sum(freqs_f * psd_d) / max(float(np.sum(psd_d)), 1e-30))
    voice_reg = _register_label(res_centroid_hz)

    # Log-frequency dipole shift cross-correlation (96 bins/oct = 12.5 cents/bin)
    f_hi_grid = min(6000.0, sr / 2.2)
    pitch_cc, pitch_cc_zero, pitch_cents, dipole = 0.0, 0.0, 0.0, 0.0
    if f_hi_grid > 120.0:
        u_grid = np.linspace(np.log2(60.0), np.log2(f_hi_grid), max(48, int(96 * np.log2(f_hi_grid / 60.0))))
        f_grid = 2.0**u_grid
        idx_f = np.interp(f_grid, freqs_f, np.arange(freqs_f.size))
        i0 = np.floor(idx_f).astype(int)
        w1 = idx_f - i0
        i1 = np.minimum(i0 + 1, freqs_f.size - 1)
        la_u = ma_f[:, i0] * (1.0 - w1) + ma_f[:, i1] * w1
        lb_u = mb_f[:, i0] * (1.0 - w1) + mb_f[:, i1] * w1
        dl_u = lb_u - la_u
        pf = np.maximum(dl_u, 0.0)
        nf = np.maximum(-dl_u, 0.0)
        dipole = float(min(pf.sum(), nf.sum()) / max(pf.sum(), nf.sum(), 1e-30))
        norm_f = float(np.sqrt(np.sum(pf**2) * np.sum(nf**2))) + 1e-30
        pitch_cc_zero = float(np.sum(nf * pf) / norm_f)
        max_sh = min(96, u_grid.size // 3)
        best_sh = 0
        for sh in range(-max_sh, max_sh + 1):
            if abs(sh) < 2:
                continue
            val = (
                float(np.sum(nf[:, :-sh] * pf[:, sh:]) / norm_f)
                if sh > 0
                else float(np.sum(nf[:, -sh:] * pf[:, :sh]) / norm_f)
            )
            if val > pitch_cc:
                pitch_cc = val
                best_sh = sh
        pitch_cents = best_sh * (1200.0 / 96.0)

    # 3. Residual power cepstrum & spectral conservation & DTW (timing)
    ceps_z, ceps_delay_ms = 0.0, 0.0
    n_c = min(n, int(10.0 * sr))
    if n_c >= int(0.15 * sr):
        sd_c = sd[:n_c]
        nfft_c = 1 << (n_c - 1).bit_length()
        spec_d = np.abs(np.fft.rfft(sd_c * np.hanning(n_c), nfft_c)) ** 2
        floor_c = max(float(spec_d.max()) * 1e-6, 1e-30)
        ceps = np.fft.irfft(np.log(np.maximum(spec_d, floor_c)), nfft_c)
        lo_c = int(0.035 * sr)
        hi_c = min(int(ceps.size // 2), int(min(1.0, (n_c / sr) * 0.45) * sr))
        if hi_c > lo_c + 16:
            seg_c = ceps[lo_c:hi_c]
            min_i = int(np.argmin(seg_c))
            ceps_z = float((np.median(seg_c) - seg_c[min_i]) / (np.std(seg_c) + 1e-12))
            ceps_delay_ms = 1000.0 * (lo_c + min_i) / sr

    frame_spec_diff = float(np.mean(np.abs(mb_f - ma_f)))
    mean_spec_diff = float(np.mean(np.abs(mb_f.mean(axis=0) - ma_f.mean(axis=0))))
    spec_cons = mean_spec_diff / max(frame_spec_diff, 1e-30)

    # DTW on 24-band ERB log-spectrogram (40ms hop, capped at 300 frames -> fast < 5ms)
    dtw_hop_s = max(0.04, (n / sr) / 280.0)
    dtw_win = min(n, max(256, int(0.08 * sr)))
    dtw_hop = max(64, int(dtw_hop_s * sr))
    ma_dtw = _stft_mag(sa, dtw_win, dtw_hop) ** 2
    mb_dtw = _stft_mag(sb, dtw_win, dtw_hop) ** 2
    f_dtw = np.fft.rfftfreq(dtw_win, 1.0 / sr)
    eb_dtw, _, _ = _erb_filterbank(f_dtw, sr)
    ea_dtw = np.log1p(np.maximum(_band_sums(ma_dtw, eb_dtw[:-1], eb_dtw[1:]), 0.0) * 1e4)
    eb_dtw_f = np.log1p(np.maximum(_band_sums(mb_dtw, eb_dtw[:-1], eb_dtw[1:]), 0.0) * 1e4)
    dtw_band = max(4, int(1.0 / dtw_hop_s))
    dtw_red, dtw_mean_f, dtw_p90_f = _dtw_banded(ea_dtw, eb_dtw_f, dtw_band)
    dtw_mean_ms = dtw_mean_f * dtw_hop_s * 1000.0
    dtw_max_ms = dtw_p90_f * dtw_hop_s * 1000.0

    # 4. Narrowband resonance, phase-invariant magnitude-diff stationarity, & 1/3-octave flatness
    mask25_f = freqs_f >= 25.0
    dm_f = np.abs(mb_f - ma_f)
    psd_dm = np.where(mask25_f, (dm_f**2).mean(axis=0), 0.0)
    f_pk_mag = float(freqs_f[int(np.argmax(psd_dm))]) if psd_dm.size else 0.0
    tot_dm = max(float(psd_dm.sum()), 1e-30)
    mag_nb_conc = (
        float(
            psd_dm[(freqs_f >= f_pk_mag * 2.0 ** (-0.25)) & (freqs_f <= f_pk_mag * 2.0**0.25)].sum() / tot_dm
        )
        if f_pk_mag > 0
        else 0.0
    )
    fe_dm = (dm_f[:, mask25_f] ** 2).sum(axis=1)
    act_dm = (
        fe_dm > max(float(np.percentile(fe_dm, 90)) * 0.1, 1e-20) if fe_dm.size else np.zeros(0, dtype=bool)
    )
    if int(np.sum(act_dm)) >= 3:
        f25_f = freqs_f[mask25_f]
        pks_dm = f25_f[np.argmax(dm_f[act_dm][:, mask25_f], axis=1)]
        q25_m, q75_m = np.percentile(pks_dm, [25, 75])
        mag_peak_iqr_oct = float(np.log2(max(float(q75_m), 1.0) / max(float(q25_m), 1.0)))
    else:
        mag_peak_iqr_oct = 0.0

    f_res_max = min(12000.0, sr / 2.0)
    nb_res_frac, res_nb_conc, peak_ddb, peak_hz, nb_ratio = 0.0, 0.0, 0.0, res_centroid_hz, 0.0
    dl_mean, dl_std, n_changed_bands, hi_lo_tilt_db, min_edge_ddb = 0.0, 0.0, 0, 0.0, 0.0
    if f_res_max > 60.0:
        n_b = max(4, int(3 * np.log2(f_res_max / 25.0)))
        b_edges = 25.0 * 2.0 ** (np.arange(n_b + 1) / 3.0)
        b_bins = np.searchsorted(freqs_f, b_edges)
        ba, bb, bd_b = _band_sums(np.vstack([psd_a, psd_b, psd_d]), b_bins[:-1], b_bins[1:])
        d_db = 10.0 * np.log10(np.maximum(bb, 1e-30) / np.maximum(ba, 1e-30))
        max_b_pwr = max(float(ba.max()), float(bb.max()), 1e-30)
        act_b = np.maximum(ba, bb) > max_b_pwr * 1e-4
        abs_ddb = np.where(act_b, np.abs(d_db), 0.0)
        top_b = int(np.argmax(abs_ddb))
        peak_ddb = float(d_db[top_b])
        peak_hz = float(np.sqrt(b_edges[top_b] * b_edges[top_b + 1]))
        nb_mask = np.abs(np.arange(n_b) - top_b) <= 1
        nb_res_frac = float(bd_b[nb_mask].sum() / max(float(bd_b.sum()), 1e-30))
        out_mask = act_b & (~nb_mask)
        out_ddb = float(np.median(abs_ddb[out_mask])) if np.any(out_mask) else 0.0
        nb_ratio = abs(peak_ddb) / max(out_ddb, 0.1)
        f_pk_d = float(freqs_f[int(np.argmax(psd_d))]) if psd_d.size else 0.0
        if f_pk_d > 0:
            in_pk = (freqs_f >= f_pk_d * 2.0 ** (-0.33)) & (freqs_f <= f_pk_d * 2.0**0.33)
            res_nb_conc = float(psd_d[in_pk].sum() / max(float(psd_d.sum()), 1e-30))
        if np.any(act_b):
            dl_mean = float(d_db[act_b].mean())
            dl_std = float(d_db[act_b].std())
            n_changed_bands = int(np.sum(abs_ddb >= 1.5))
            centers_b = np.sqrt(b_edges[:-1] * b_edges[1:])
            lo_m = act_b & (centers_b < 500.0)
            hi_m = act_b & (centers_b >= 1500.0)
            if np.any(lo_m) and np.any(hi_m):
                lo_d = float(np.median(d_db[lo_m]))
                hi_d = float(np.median(d_db[hi_m]))
                hi_lo_tilt_db = abs(hi_d - lo_d)
                min_edge_ddb = min(abs(lo_d), abs(hi_d))

    # 5. Symmetric projection gain estimator & waveform correlation
    rms_a_v = float(np.sqrt(np.mean(sa**2)))
    rms_b_v = float(np.sqrt(np.mean(sb**2)))
    rms_db = 20.0 * float(np.log10(max(rms_b_v, 1e-12) / max(rms_a_v, 1e-12)))
    wf_corr = float(np.dot(sa, sb) / max(float(np.linalg.norm(sa) * np.linalg.norm(sb)), 1e-30))
    ad = float(np.dot(sa, sd))
    bd = float(np.dot(sb, sd))
    if abs(ad) > 1e-12 and abs(bd) > 1e-12:
        g_hat = bd / ad
        sym_g = min(abs(g_hat), 1.0 / abs(g_hat))
    elif abs(ad) <= 1e-12 and abs(bd) > 1e-12:
        g_hat = 999.0
        sym_g = 0.0
    elif abs(bd) <= 1e-12 and abs(ad) > 1e-12:
        g_hat = 0.0
        sym_g = 0.0
    else:
        g_hat = 1.0
        sym_g = 1.0

    rough_step = max(1, int(ma_f.shape[0]) // 25)
    rough_a = _roughness_median(ma_f, freqs_f, step=rough_step)
    rough_b = _roughness_median(mb_f, freqs_f, step=rough_step)
    rough_diff = round(rough_b - rough_a, 4)

    # Order-invariant classification (symmetric under A <-> B swap)
    aspect = "other"
    change_kind = "complex"
    confidence = "medium"
    voi = True
    summary = f"Acoustic change detected ({start_s:.2f}-{end_s:.2f} s)."

    mono_small = erb_margin_db < _ERB_MARGIN_THRESHOLD_DB and abs(peak_ddb) < 1.5 and abs(rms_db) < 1.0
    stereo_energy_conserved = abs(total_stereo_rms_db) < 1.2 and stereo_spec_l1 < 0.15
    stereo_changed = (
        ild_diff >= _STEREO_ILD_JND_DB or ms_diff >= _STEREO_MS_JND_DB or corr_diff >= _STEREO_CORR_JND
    )
    is_stationary_narrowband = (
        mag_nb_conc >= 0.72
        and mag_peak_iqr_oct <= 0.18
        and abs(rms_db) < 2.0
        and not (sym_g < 0.03 and abs(rms_db) >= 1.0)
    )
    is_mix_resonance = (
        nb_res_frac >= 0.50
        and abs(peak_ddb) >= 2.0
        and nb_ratio >= 8.0
        and mag_peak_iqr_oct <= 0.22
        and abs(rms_db) < 2.5
    )

    if (mono_small or stereo_energy_conserved) and stereo_changed:
        aspect, change_kind, confidence, voi = "space", "stereo", "high", False
        summary = (
            f"Stereo image shift ({start_s:.2f}-{end_s:.2f} s): L/R balance changed by "
            f"{ild_diff:.1f} dB, M/S ratio by {ms_diff:.1f} dB."
        )
    elif (
        (ceps_z >= 18.0 and spec_cons <= 0.35)
        or (spec_cons <= 0.25 and dipole >= 0.65 and abs(rms_db) <= 1.5 and pitch_cc < 0.50)
        or (dtw_red >= 0.45 and dtw_max_ms >= 40.0 and pitch_cc < 0.45 and abs(rms_db) <= 1.5)
    ):
        aspect, change_kind, confidence, voi = "rhythm", "timing", "high", False
        delay_desc = f"~{ceps_delay_ms:.0f} ms" if ceps_z >= 18.0 else f"~{dtw_max_ms:.0f} ms (DTW)"
        summary = (
            f"Timing / temporal alignment shift ({delay_desc}) in the {voice_reg} "
            f"({start_s:.2f}-{end_s:.2f} s), preserving spectral content."
        )
    elif pitch_cc >= 0.45 and dipole >= 0.55 and abs(pitch_cents) >= 15.0 and pitch_cc > pitch_cc_zero + 0.10:
        aspect, change_kind, confidence, voi = "pitch", "pitch", "high", False
        direction = "higher (sharp)" if pitch_cents > 0 else "lower (flat)"
        summary = (
            f"Pitch / tuning shift of approximately {abs(pitch_cents):.0f} cents {direction} "
            f"in the {voice_reg} ({start_s:.2f}-{end_s:.2f} s)."
        )
    elif (
        dipole < 0.60
        and (is_stationary_narrowband or is_mix_resonance)
        and (gap_frac < 0.28 or (max(nb_res_frac, mag_nb_conc) >= 0.75 and sym_g > 0.12))
        and not (onset_res_ratio >= 2.4 and abs(rise_diff_db) >= 1.8)
    ):
        aspect, change_kind, confidence, voi = "timbre", "resonance", "high", False
        res_hz_out = f_pk_mag if (is_stationary_narrowband and f_pk_mag > 0) else peak_hz
        direction = "boost" if (peak_ddb >= 0 if abs(peak_ddb) >= 0.5 else rms_db >= 0) else "cut"
        summary = (
            f"Narrowband spectral resonance {direction} ({peak_ddb:+.1f} dB near {res_hz_out:.0f} Hz) "
            f"({start_s:.2f}-{end_s:.2f} s)."
        )
    elif min(rms_a_v, rms_b_v) > 1e-4 and (
        (gap_frac >= 0.25 and burst >= 15.0 and sym_g <= 0.25 and dipole < 0.45)
        or (gap_frac >= 0.20 and onset_res_ratio <= 1.55 and sym_g <= 0.20 and dipole < 0.50)
    ):
        aspect, change_kind, confidence, voi = "articulation", "articulation", "high", False
        direction = "shortened / more staccato" if rms_db < 0 else "lengthened / more legato"
        summary = (
            f"Articulation change ({direction}, intermittent note-tail gating) in the {voice_reg} "
            f"({start_s:.2f}-{end_s:.2f} s)."
        )
    elif (
        (
            (onset_res_ratio >= 2.2 and abs(rise_diff_db) >= 1.5 and g_hat > 0.0 and sym_g > 0.15)
            or (hpss_transient_shift >= 2.5 and onset_res_ratio >= 1.8 and abs(rise_diff_db) >= 1.2)
            or (onset_res_ratio >= 4.0 and gap_frac >= 0.40 and g_hat > 0.0 and sym_g > 0.10)
        )
        and abs(rms_db) < 3.0
        and not (abs(rms_db) >= 2.5 and abs(peak_ddb) >= 6.0)
    ):
        aspect, change_kind, confidence, voi = "articulation", "attack", "high", False
        direction = "softer / slower attack" if rise_diff_db < 0 else "sharper / faster attack"
        summary = (
            f"Articulation / attack-transient change ({direction}, onset rise delta {rise_diff_db:+.1f} dB) "
            f"in the {voice_reg} ({start_s:.2f}-{end_s:.2f} s)."
        )
    elif dl_std <= 1.8 and abs(dl_mean) >= 1.5 and wf_corr >= 0.88:
        aspect, change_kind, confidence, voi = "dynamics", "dynamics", "high", False
        direction = "louder" if dl_mean > 0 else "quieter"
        summary = (
            f"Uniform loudness / dynamics change ({dl_mean:+.1f} dB {direction} across all bands) "
            f"({start_s:.2f}-{end_s:.2f} s)."
        )
    elif dipole < 0.45:
        narrow_tiny = abs(rms_db) < 0.8 and (
            (mag_nb_conc >= 0.65 and mag_peak_iqr_oct <= 0.20) or nb_ratio >= 15.0
        )
        if sym_g <= 0.18 and (gap_frac < 0.25 or min(rms_a_v, rms_b_v) <= 1e-4) and not narrow_tiny:
            aspect = "texture"
            change_kind = "mute" if rms_db < 0 else "entry"
            confidence, voi = "high", False
            action = "muted / dropped out" if rms_db < 0 else "entered / added"
            summary = (
                f"Voice {action} in the {voice_reg} ({start_s:.2f}-{end_s:.2f} s, RMS {rms_db:+.1f} dB)."
            )
        elif 0.18 < sym_g <= 0.85 and g_hat > 0.0 and (n_changed_bands >= 3 or abs(rms_db) >= 2.0):
            if hi_lo_tilt_db >= 12.0 and min_edge_ddb <= 1.5 and abs(rms_db) < 1.5:
                aspect, change_kind, confidence, voi = "timbre", "timbre-filter", "high", False
                summary = (
                    f"Broadband timbral / spectral-tilt change ({hi_lo_tilt_db:.1f} dB tilt) "
                    f"({start_s:.2f}-{end_s:.2f} s)."
                )
            else:
                aspect, change_kind, confidence, voi = "dynamics", "balance", "high", False
                direction = "raised" if rms_db > 0 else "lowered"
                summary = (
                    f"Voice level / mix balance {direction} in the {voice_reg} "
                    f"({start_s:.2f}-{end_s:.2f} s, RMS {rms_db:+.1f} dB)."
                )
        else:
            aspect, change_kind, confidence, voi = "timbre", "timbre", "medium", True
            summary = f"Timbral / spectral balance change in the {voice_reg} ({start_s:.2f}-{end_s:.2f} s)."
    elif spec_cons <= 0.35 and dtw_red >= 0.30:
        aspect, change_kind, confidence, voi = "rhythm", "timing", "medium", True
        summary = f"Temporal / rhythmic displacement (~{dtw_max_ms:.0f} ms) ({start_s:.2f}-{end_s:.2f} s)."
    else:
        aspect, change_kind, confidence, voi = "form", "content", "medium", True
        summary = f"Structural / musical content difference in the {voice_reg} ({start_s:.2f}-{end_s:.2f} s)."

    metrics_out: dict[str, Any] = {
        "ceps_z": round(ceps_z, 1),
        "ceps_delay_ms": round(ceps_delay_ms, 1),
        "spec_cons": round(spec_cons, 3),
        "dtw_reduction": round(dtw_red, 3),
        "dtw_mean_ms": round(dtw_mean_ms, 1),
        "dtw_max_ms": round(dtw_max_ms, 1),
        "pitch_cc": round(pitch_cc, 3),
        "pitch_cents": round(pitch_cents, 1),
        "dipole": round(dipole, 3),
        "nb_res_frac": round(nb_res_frac, 3),
        "res_nb_conc": round(res_nb_conc, 3),
        "mag_nb_conc": round(mag_nb_conc, 3),
        "mag_peak_iqr_oct": round(mag_peak_iqr_oct, 3),
        "peak_ddb": round(peak_ddb, 1),
        "peak_hz": round(f_pk_mag if (is_stationary_narrowband and f_pk_mag > 0) else peak_hz, 1),
        "nb_ratio": round(nb_ratio, 1),
        "gap_frac": round(gap_frac, 3),
        "burst": round(burst, 1),
        "onset_res_ratio": round(onset_res_ratio, 2),
        "rise_diff_db": round(rise_diff_db, 2),
        "hpss_transient_shift": round(hpss_transient_shift, 2),
        "g_hat": round(max(-999.0, min(999.0, g_hat)), 3),
        "sym_g": round(sym_g, 3),
        "rms_db": round(rms_db, 2),
        "dl_mean": round(dl_mean, 2),
        "dl_std": round(dl_std, 2),
        "wf_corr": round(wf_corr, 3),
        "rough_diff": rough_diff,
        "ild_diff_db": round(ild_diff, 2),
        "ms_diff_db": round(ms_diff, 2),
        "corr_diff": round(corr_diff, 3),
    }
    if ca_orig != cb_orig and min(ca_orig, cb_orig) >= 2:
        metrics_out["channels_a"] = ca_orig
        metrics_out["channels_b"] = cb_orig
        metrics_out["shared_channels"] = min(ca_orig, cb_orig)
        if layout_extra_active:
            metrics_out["extra_channel_owner"] = layout_owner
            summary = f"{summary.rstrip('.')} (plus channel layout difference: {ca_orig} ch vs {cb_orig} ch)."

    return _diag(aspect, change_kind, confidence, voi, voice_reg, summary, metrics_out)


def _merge_spans(
    spans: Sequence[tuple[float, float, float]], gap_s: float = 0.5
) -> list[tuple[float, float, float]]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s[0], s[1]))
    out: list[tuple[float, float, float]] = [ordered[0]]
    for start, end, score in ordered[1:]:
        ps, pe, psc = out[-1]
        if start <= pe + gap_s:
            out[-1] = (ps, max(pe, end), max(psc, score))
        else:
            out.append((start, end, score))
    return out


class _RunningMedian:
    """Exact O(log n) two-heap running median."""

    def __init__(self) -> None:
        self._lo: list[float] = []
        self._hi: list[float] = []

    def add(self, x: float) -> None:
        if not self._lo or x <= -self._lo[0]:
            heapq.heappush(self._lo, -x)
        else:
            heapq.heappush(self._hi, x)
        if len(self._lo) > len(self._hi) + 1:
            heapq.heappush(self._hi, -heapq.heappop(self._lo))
        elif len(self._hi) > len(self._lo):
            heapq.heappush(self._lo, -heapq.heappop(self._hi))

    def median(self) -> float:
        if len(self._lo) > len(self._hi):
            return -self._lo[0]
        return 0.5 * (-self._lo[0] + self._hi[0])


def _stream_span_rms_deltas(
    a_path: Path, b_path: Path, a_lo: int, b_lo: int, length: int, sr: int, step_s: float = 0.5
) -> list[tuple[int, int, float, bool, float]]:
    """Stream per-step multichannel AC RMS delta (dB) and waveform correlation in O(1) RAM."""
    step = max(64, int(step_s * sr))
    silence_pwr = 10.0 ** (_SPECTRAL_SILENCE_DBFS / 10.0)
    out: list[tuple[int, int, float, bool, float]] = []
    with sf.SoundFile(str(a_path)) as fh_a, sf.SoundFile(str(b_path)) as fh_b:
        pos = 0
        while pos < length:
            a_blk, b_blk = _read_pair_slice(fh_a, fh_b, a_lo + pos, b_lo + pos, min(step, length - pos))
            n_t = min(int(a_blk.shape[0]), int(b_blk.shape[0]))
            if n_t == 0:
                break
            ca_b, cb_b = int(a_blk.shape[1]), int(b_blk.shape[1])
            if ca_b != cb_b and min(ca_b, cb_b) >= 2:
                c_sh = min(ca_b, cb_b)
                a_al, b_al = a_blk[:n_t, :c_sh], b_blk[:n_t, :c_sh]
            else:
                a_al, b_al = _align_channel_arrays(a_blk[:n_t], b_blk[:n_t])
            a_ac = a_al - a_al.mean(axis=0, keepdims=True)
            b_ac = b_al - b_al.mean(axis=0, keepdims=True)
            ea, eb = float(np.mean(a_ac**2)), float(np.mean(b_ac**2))
            act = max(ea, eb) > silence_pwr
            db = 10.0 * math.log10(max(eb, 1e-12) / max(ea, 1e-12)) if act else 0.0
            wf_corr = (
                float(np.mean(a_ac * b_ac)) / max(math.sqrt(ea * eb), 1e-30)
                if (act and ea > 1e-12 and eb > 1e-12)
                else (1.0 if not act else 0.0)
            )
            out.append((pos, pos + n_t, db, act, wf_corr))
            pos += n_t
    return out


def _segment_level_changes(
    blocks: Sequence[tuple[int, int, float, bool, float]], total_len: int
) -> list[tuple[int, int]]:
    """Split a long span at sustained level-delta or correlation-regime jumps (O(N log N))."""
    act_indices = [i for i, b in enumerate(blocks) if b[3]]
    if len(act_indices) < 6:
        return [(0, total_len)]
    breaks: list[int] = [0]
    first_act = act_indices[0]
    run_db = _RunningMedian()
    run_corr = _RunningMedian()
    run_db.add(blocks[first_act][2])
    run_corr.add(blocks[first_act][4])
    for idx in range(first_act + 1, len(blocks)):
        _lo, _hi, db, act, corr = blocks[idx]
        if not act:
            continue
        cur_med = run_db.median()
        cur_corr = run_corr.median()
        db_jump = abs(db - cur_med) >= 3.0 or (cur_med * db < 0.0 and abs(db - cur_med) >= 2.0)
        corr_jump = (
            abs(corr - cur_corr) >= 0.35 and max(corr, cur_corr) >= 0.80 and min(corr, cur_corr) <= 0.65
        )
        if db_jump or corr_jump:
            look_b = [blocks[j] for j in range(idx, min(len(blocks), idx + 3)) if blocks[j][3]]
            if len(look_b) >= 2 and blocks[idx][0] - breaks[-1] > 0:
                db_ok = db_jump and all(
                    abs(b[2] - cur_med) >= 2.5 or (cur_med * b[2] < 0.0 and abs(b[2] - cur_med) >= 1.8)
                    for b in look_b[:2]
                )
                corr_ok = corr_jump and all(
                    abs(b[4] - cur_corr) >= 0.30
                    and max(b[4], cur_corr) >= 0.80
                    and min(b[4], cur_corr) <= 0.65
                    for b in look_b[:2]
                )
                if db_ok or corr_ok:
                    breaks.append(blocks[idx][0])
                    run_db = _RunningMedian()
                    run_corr = _RunningMedian()
                    run_db.add(db)
                    run_corr.add(corr)
                    continue
        run_db.add(db)
        run_corr.add(corr)
    breaks.append(total_len)
    segs = [(breaks[i], breaks[i + 1]) for i in range(len(breaks) - 1) if breaks[i + 1] > breaks[i]]
    return segs if 2 <= len(segs) <= 4 else [(0, total_len)]


def _diagnose_long_span(
    a_path: Path,
    b_path: Path,
    a_start: int,
    b_start: int,
    rel_lo: int,
    rel_hi: int,
    sr: int,
    reg_erb: float,
    max_diag_frames: int,
    max_end_s: float,
    blocks: Sequence[tuple[int, int, float, bool, float]] | None = None,
) -> dict[str, Any]:
    """Diagnose a span exceeding max_diag_frames via stratified sampling + full-span block verification."""
    read_len = rel_hi - rel_lo
    r_start, r_end = _clamped_ms_span((a_start + rel_lo) / sr, (a_start + rel_hi) / sr, max_end_s)
    span_blocks = (
        list(blocks)
        if blocks is not None
        else _stream_span_rms_deltas(a_path, b_path, a_start + rel_lo, b_start + rel_lo, read_len, sr)
    )
    act_blocks = [b for b in span_blocks if b[3]]
    act_dbs = [b[2] for b in act_blocks]
    act_corrs = [b[4] for b in act_blocks]
    rms_min = min(act_dbs) if act_dbs else 0.0
    rms_max = max(act_dbs) if act_dbs else 0.0
    rms_spread = rms_max - rms_min
    sign_flip = (rms_min <= -1.5) and (rms_max >= 1.5)
    min_wf_corr = min(act_corrs) if act_corrs else 1.0
    corr_spread = (max(act_corrs) - min_wf_corr) if act_corrs else 0.0
    med_db = float(np.median(act_dbs)) if act_dbs else 0.0
    g_med = 10.0 ** (med_db / 20.0)
    max_gain_res = 0.0
    for _lo, _hi, db_v, _act, corr_v in act_blocks:
        r_v = 10.0 ** (db_v / 20.0)
        res_v = (r_v * r_v + g_med * g_med - 2.0 * g_med * r_v * corr_v) / max(
            r_v * r_v, g_med * g_med, 1e-30
        )
        if res_v > max_gain_res:
            max_gain_res = res_v
    gain_uniform_all = (
        (rms_spread <= 3.0) and (not sign_flip) and (min_wf_corr >= 0.85) and (max_gain_res <= 0.12)
    )

    win_len = min(max_diag_frames // 3, read_len // 3)
    win_len = max(min(read_len, int(2.0 * sr)), win_len)
    offsets = (0, max(0, (read_len - win_len) // 2), max(0, read_len - win_len))
    sub_diags: list[dict[str, Any]] = []
    sampled_windows: list[list[float]] = []
    for off in offsets:
        a_seg = _read_frames(a_path, a_start + rel_lo + off, win_len)
        b_seg = _read_frames(b_path, b_start + rel_lo + off, win_len)
        s0, s1 = _clamped_ms_span(
            (a_start + rel_lo + off) / sr, (a_start + rel_lo + off + win_len) / sr, max_end_s
        )
        sampled_windows.append([s0, s1])
        sub_diags.append(_diagnose_arrays(a_seg, b_seg, sr, s0, s1, reg_erb))

    mid_diag = dict(sub_diags[1])
    mid_diag["start"] = r_start
    mid_diag["end"] = r_end
    metrics = dict(mid_diag.get("metrics") or {})
    metrics["sampled_coverage"] = "stratified"
    metrics["sampled_windows_s"] = sampled_windows
    metrics["rms_db_min"] = round(rms_min, 2)
    metrics["rms_db_max"] = round(rms_max, 2)
    metrics["wf_corr_min"] = round(min_wf_corr, 3)
    metrics["max_gain_residual_ratio"] = round(max_gain_res, 3)
    mid_diag["metrics"] = metrics

    kinds = {str(d.get("change_kind")) for d in sub_diags}
    aspects = {str(d.get("aspect")) for d in sub_diags}
    rms_vals = [float((d.get("metrics") or {}).get("rms_db", 0.0)) for d in sub_diags]
    same_dir = all(v > 0.5 for v in rms_vals) or all(v < -0.5 for v in rms_vals)
    uniform_ok = (len(kinds) == 1) and (rms_spread <= 3.0) and (not sign_flip)

    if mid_diag.get("change_kind") == "dynamics":
        if uniform_ok and same_dir and gain_uniform_all:
            metrics["sampled_coverage"] = "full_span_gain"
            dl_m = float(metrics.get("dl_mean", 0.0))
            direction = "louder" if dl_m > 0 else "quieter"
            mid_diag["summary"] = (
                f"Uniform loudness / dynamics change ({dl_m:+.1f} dB {direction} across all bands) "
                f"({r_start:.2f}-{r_end:.2f} s)."
            )
            return mid_diag
        if rms_spread > 3.0 or sign_flip or not same_dir:
            mid_diag["aspect"] = "dynamics"
            mid_diag["change_kind"] = "time-varying-dynamics"
            mid_diag["confidence"] = "medium"
            mid_diag["voi"] = True
            mid_diag["summary"] = (
                f"Time-varying loudness / dynamics change (ranging from {rms_min:+.1f} dB to "
                f"{rms_max:+.1f} dB) ({r_start:.2f}-{r_end:.2f} s)."
            )
            return mid_diag
        mid_diag["aspect"] = "other"
        mid_diag["change_kind"] = "complex"
        mid_diag["confidence"] = "medium"
        mid_diag["voi"] = True
        mid_diag["summary"] = (
            f"Non-uniform acoustic change across {r_start:.2f}-{r_end:.2f} s "
            f"(gain-consistent in sampled windows, but spectral/waveform deviation detected outside strata)."
        )
        return mid_diag

    if mid_diag.get("change_kind") == "channel-layout" and len(kinds) == 1 and gain_uniform_all:
        old_s = f"({sub_diags[1]['start']:.2f}-{sub_diags[1]['end']:.2f} s)"
        raw_sum = str(mid_diag["summary"])
        pos_s = raw_sum.find(old_s)
        if pos_s >= 0:
            mid_diag["summary"] = (
                f"{raw_sum[:pos_s]}({r_start:.2f}-{r_end:.2f} s){raw_sum[pos_s + len(old_s) :]}"
            )
        return mid_diag

    mid_diag["confidence"] = "medium"
    mid_diag["voi"] = True
    if not uniform_ok or len(aspects) > 1 or corr_spread > 0.35:
        if sign_flip or rms_spread > 3.0:
            mid_diag["summary"] = (
                f"Non-uniform acoustic change across {r_start:.2f}-{r_end:.2f} s "
                f"(level delta {rms_min:+.1f} to {rms_max:+.1f} dB across sampled windows)."
            )
        elif corr_spread > 0.35:
            mid_diag["summary"] = (
                f"Non-uniform acoustic change across {r_start:.2f}-{r_end:.2f} s "
                f"(waveform/spectral consistency varies across full span)."
            )
        else:
            mid_diag["summary"] = (
                f"Non-uniform acoustic change across {r_start:.2f}-{r_end:.2f} s "
                f"(sampled start/middle/end windows differ: {', '.join(sorted(kinds))})."
            )
    else:
        win_desc = ", ".join(f"{w[0]:.2f}-{w[1]:.2f} s" for w in sampled_windows)
        mid_diag["summary"] = (
            f"Consistent {mid_diag['change_kind']} change in sampled windows ({win_desc}) "
            f"within {r_start:.2f}-{r_end:.2f} s (unobserved intervals not fully diagnosed)."
        )
    return mid_diag


def _diagnose_difference_regions(
    a_path: Path,
    b_path: Path,
    a_start: int,
    b_start: int,
    frames: int,
    sr: int,
    wf_regions: Sequence[Mapping[str, Any]],
    wf_global: bool,
    spectral: Mapping[str, Any],
    erb: Mapping[str, Any],
    stereo: Mapping[str, Any],
    duration_diff_s: float = 0.0,
) -> tuple[list[dict[str, Any]], bool]:
    """Diagnose every audible non-phase-only difference region with bounded memory."""
    spec_regions = list(spectral.get("regions", ())) if isinstance(spectral.get("regions"), list) else []
    erb_regions = list(erb.get("regions", ())) if isinstance(erb.get("regions"), list) else []
    st_regions = list(stereo.get("regions", ())) if isinstance(stereo.get("regions"), list) else []
    spec_global = bool(spectral.get("global_change"))
    erb_global = bool(erb.get("global_change"))
    st_global = bool(stereo.get("global_change"))
    spec_max = float(spectral.get("max_distance_db", 0.0) or 0.0)
    erb_max = float(erb.get("max_margin_db", 0.0) or 0.0)
    has_only_in = any("only_in" in r for r in wf_regions)

    # Phase-only difference: no spectral, ERB, or stereo change above JND, and no audible unmatched ends.
    no_perceptual = not (spec_regions or erb_regions or st_regions or spec_global or erb_global or st_global)
    phase_only = no_perceptual and (wf_global or (spec_max < 1.0 and erb_max <= 0.0))
    if phase_only and not has_only_in:
        return [], False

    candidates: list[tuple[float, float, float]] = []
    if not wf_global and not phase_only:
        candidates.extend(
            (float(r["start"]), float(r["end"]), erb_max) for r in wf_regions if "only_in" not in r
        )
    for group in (spec_regions, erb_regions, st_regions):
        candidates.extend((float(r["start"]), float(r["end"]), float(r.get("peak_db", 0.0))) for r in group)

    max_end_s = (a_start + frames) / sr
    if not candidates and (spec_global or erb_global or st_global):
        candidates.append((a_start / sr, max_end_s, erb_max))

    merged = _merge_spans(candidates, gap_s=0.5)
    # Keep up to 6 most significant regions for bounded runtime
    if len(merged) > 6:
        merged.sort(key=lambda s: (-(s[2]), -(s[1] - s[0])))
        merged = sorted(merged[:6], key=lambda s: s[0])

    def _diag_short(lo_rel: int, length: int, ds: float, de: float, reg_e: float) -> dict[str, Any]:
        return _diagnose_arrays(
            _read_frames(a_path, a_start + lo_rel, length),
            _read_frames(b_path, b_start + lo_rel, length),
            sr,
            ds,
            de,
            reg_e,
        )

    diagnoses: list[dict[str, Any]] = []
    max_diag_frames = int(12.0 * sr)
    for r_start, r_end, _r_score in merged:
        rel_lo = max(0, round(r_start * sr) - a_start)
        rel_hi = min(frames, round(r_end * sr) - a_start)
        if rel_hi <= rel_lo:
            continue
        read_len = rel_hi - rel_lo
        reg_erb = max(
            (
                float(er.get("peak_db", 0.0))
                for er in erb_regions
                if float(er["end"]) >= r_start and float(er["start"]) <= r_end
            ),
            default=erb_max if (erb_global or not erb_regions) else 0.0,
        )
        if read_len > max_diag_frames:
            blocks = _stream_span_rms_deltas(a_path, b_path, a_start + rel_lo, b_start + rel_lo, read_len, sr)
            for s_lo, s_hi in _segment_level_changes(blocks, read_len):
                sub_rel_lo, sub_rel_hi = rel_lo + s_lo, rel_lo + s_hi
                sub_len = sub_rel_hi - sub_rel_lo
                if sub_len <= 0:
                    continue
                if sub_len > max_diag_frames:
                    sub_blocks = [b for b in blocks if b[0] >= s_lo and b[1] <= s_hi]
                    diag = _diagnose_long_span(
                        a_path,
                        b_path,
                        a_start,
                        b_start,
                        sub_rel_lo,
                        sub_rel_hi,
                        sr,
                        reg_erb,
                        max_diag_frames,
                        max_end_s,
                        blocks=sub_blocks or None,
                    )
                else:
                    ds, de = _clamped_ms_span(
                        (a_start + sub_rel_lo) / sr, (a_start + sub_rel_hi) / sr, max_end_s
                    )
                    diag = _diag_short(sub_rel_lo, sub_len, ds, de, reg_erb)
                diagnoses.append(diag)
        else:
            ds, de = _clamped_ms_span(r_start, r_end, max_end_s)
            diagnoses.append(_diag_short(rel_lo, read_len, ds, de, reg_erb))

    # Record audible only_in head/tail regions as structural entry/removal (bounded to owner timeline)
    for r in wf_regions:
        if "only_in" in r:
            owner = str(r["only_in"])
            pos_tag = str(r.get("position") or "tail")
            r_s, r_e = float(r["start"]), float(r["end"])
            time_digits = 6 if r_e - r_s < 0.01 else 2
            interval = f"{r_s:.{time_digits}f}-{r_e:.{time_digits}f} s"
            kind_tag = "duration-head" if pos_tag == "head" else "duration-tail"
            metrics_only: dict[str, Any] = {
                "only_in": owner,
                "position": pos_tag,
                "time_base": str(r.get("time_base") or owner),
            }
            if "rms_dbfs" in r:
                metrics_only["rms_dbfs"] = r["rms_dbfs"]
            if "peak_dbfs" in r:
                metrics_only["peak_dbfs"] = r["peak_dbfs"]
            diagnoses.append(
                {
                    "start": r_s,
                    "end": r_e,
                    "aspect": "form",
                    "change_kind": kind_tag,
                    "confidence": "high",
                    "voi": False,
                    "voice_register": "broadband",
                    "erb_margin_db": round(erb_max, 1),
                    "summary": f"Audio present only in {owner} ({interval}).",
                    "metrics": metrics_only,
                }
            )
    diagnoses.sort(key=lambda d: float(d["start"]))
    return diagnoses, bool(diagnoses)


def _merge_regions(
    masked: npt.NDArray[Any],
    sr: int,
    hop_s: float,
    merge_gap_s: float,
    ratio: npt.NDArray[Any],
    offset_s: float = 0.0,
    win_s: float = 0.1,
    *,
    win_starts_s: npt.NDArray[Any] | None = None,
    win_ends_s: npt.NDArray[Any] | None = None,
    max_end_s: float | None = None,
) -> list[tuple[float, float, float]]:
    regions: list[tuple[float, float, float]] = []
    gap_limit = round(merge_gap_s / hop_s)
    current: list[int] = []

    def _flush() -> None:
        if not current:
            return
        if win_starts_s is not None and win_ends_s is not None:
            start, end = float(win_starts_s[current[0]]), float(win_ends_s[current[-1]])
        else:
            start, end = offset_s + current[0] * hop_s, offset_s + current[-1] * hop_s + win_s
        if max_end_s is not None:
            end = min(end, max_end_s)
            start = min(start, end)
        regions.append((start, end, float(ratio[current].max())))

    for idx in np.nonzero(masked)[0]:
        i_val = int(idx)
        if current:
            last_idx = current[-1]
            contiguous = (
                float(win_starts_s[i_val]) <= float(win_ends_s[last_idx]) + merge_gap_s + 1e-6
                if (win_starts_s is not None and win_ends_s is not None)
                else (i_val - last_idx <= gap_limit + 1)
            )
            if not contiguous:
                _flush()
                current = []
        current.append(i_val)
    _flush()
    return regions


def _unmatched_segment_activity(
    path: Path, start_f: int, length_f: int, sr: int
) -> tuple[bool, list[tuple[float, float, float]], float, float]:
    """Scan an unmatched head/tail segment across all channels for audible activity (> -60 dBFS RMS)."""
    if length_f <= 0:
        return False, [], -120.0, -120.0
    win = max(1, int(0.05 * sr))
    hop = max(1, int(0.025 * sr))
    base_s = start_f / sr
    n_full, tail_win, win_starts_s, win_ends_s = _window_time_bounds(
        length_f, win, hop, max(1, int(0.015 * sr)), sr, base_s
    )
    n_tot = int(win_starts_s.size)
    if n_tot == 0:
        return False, [], -120.0, -120.0
    silence_rms = 10.0 ** (_SPECTRAL_SILENCE_DBFS / 20.0)
    win_rms_db = np.full(n_tot, -120.0)
    marked = np.zeros(n_tot, dtype=bool)
    max_end_s = (start_f + length_f) / sr

    sum_sq_ch: npt.NDArray[Any] | None = None
    total_n = 0
    max_abs = 0.0
    block = int(8 * sr)
    per_block = max(1, (block - win) // hop)
    with sf.SoundFile(str(path)) as fh:
        fh.seek(max(0, start_f))
        rem = length_f
        while rem > 0:
            blk = np.asarray(fh.read(min(rem, block), dtype="float64", always_2d=True), dtype=np.float64)
            if blk.size == 0:
                break
            blk_ac = blk - blk.mean(axis=0, keepdims=True)
            ch_sq = np.sum(blk_ac**2, axis=0)
            sum_sq_ch = ch_sq if sum_sq_ch is None else (sum_sq_ch + ch_sq)
            total_n += int(blk.shape[0])
            max_abs = max(max_abs, float(np.max(np.abs(blk_ac))))
            rem -= int(blk.shape[0])

        for base in range(0, n_full, per_block):
            w_lo = base * hop
            w_hi = min(length_f, (base + per_block - 1) * hop + win)
            fh.seek(max(0, start_f + w_lo))
            raw = np.asarray(fh.read(w_hi - w_lo, dtype="float64", always_2d=True), dtype=np.float64)
            cnt = max(0, (int(raw.shape[0]) - win) // hop + 1)
            if cnt == 0:
                continue
            max_ch_rms = np.zeros(cnt)
            for c_i in range(int(raw.shape[1])):
                fr = np.lib.stride_tricks.sliding_window_view(raw[:, c_i], win)[::hop][:cnt]
                fr_ac = fr - fr.mean(axis=1, keepdims=True)
                max_ch_rms = np.maximum(max_ch_rms, np.sqrt(np.mean(fr_ac**2, axis=1)))
            idx_sl = slice(base, base + cnt)
            win_rms_db[idx_sl] = 20.0 * np.log10(np.maximum(max_ch_rms, 1e-12))
            marked[idx_sl] = max_ch_rms >= silence_rms

        if tail_win is not None:
            t_lo, t_hi = tail_win
            fh.seek(max(0, start_f + t_lo))
            raw = np.asarray(fh.read(t_hi - t_lo, dtype="float64", always_2d=True), dtype=np.float64)
            if raw.shape[0] > 0:
                raw_ac = raw - raw.mean(axis=0, keepdims=True)
                t_rms = float(np.sqrt(np.mean(raw_ac**2, axis=0)).max())
                win_rms_db[n_full] = 20.0 * math.log10(max(t_rms, 1e-12))
                marked[n_full] = t_rms >= silence_rms

    seg_rms = (
        float(np.sqrt(float(sum_sq_ch.max()) / max(total_n, 1)))
        if (sum_sq_ch is not None and total_n > 0)
        else 0.0
    )
    rms_dbfs = round(20.0 * math.log10(max(seg_rms, 1e-12)), 1)
    peak_dbfs = round(20.0 * math.log10(max(max_abs, 1e-12)), 1)
    if not np.any(marked):
        return False, [], rms_dbfs, peak_dbfs
    raw_spans = _merge_regions(
        marked,
        sr,
        0.025,
        0.25,
        win_rms_db,
        offset_s=base_s,
        win_s=0.05,
        win_starts_s=win_starts_s,
        win_ends_s=win_ends_s,
        max_end_s=max_end_s,
    )
    spans = [(*_clamped_ms_span(s, e, max_end_s), round(pk, 1)) for s, e, pk in raw_spans if e > s]
    return bool(spans), spans, rms_dbfs, peak_dbfs


def select_difference_span(
    diff_result: Mapping[str, Any],
    duration_s: float,
    *,
    pad_s: float = 2.0,
    max_s: float = 30.0,
) -> dict[str, Any]:
    """Select an energy-aware visual diff span covering localized overlap changes, reporting coverage."""
    dur = max(0.0, float(duration_s))
    raw_spans: list[tuple[float, float, float]] = []
    for r in diff_result.get("regions") or ():
        if isinstance(r, Mapping) and "only_in" not in r and "start" in r and "end" in r:
            s, e = float(r["start"]), float(r["end"])
            if e > s:
                # Waveform peak_db is relative residual ratio (higher = stronger); map to positive weight
                wt = max(1.0, 40.0 + float(r.get("peak_db", -30.0)))
                raw_spans.append((s, e, wt))
    for key in ("spectral", "erb", "stereo"):
        sub = diff_result.get(key)
        if isinstance(sub, Mapping) and sub.get("available"):
            for r in sub.get("regions") or ():
                if isinstance(r, Mapping) and "start" in r and "end" in r:
                    s, e = float(r["start"]), float(r["end"])
                    if e > s:
                        wt = max(1.0, float(r.get("peak_db", 1.0)) * 4.0)
                        raw_spans.append((s, e, wt))
    if not raw_spans or dur <= 0.0:
        return {
            "span": [0.0, round(min(dur, max_s), 3)],
            "covered_regions": 0,
            "total_regions": 0,
            "coverage_fraction": 1.0,
            "truncated": dur > max_s,
            "omitted_regions": [],
        }

    merged = _merge_spans(raw_spans, gap_s=0.5)
    total_w = sum((e - s) * w for s, e, w in merged)
    all_lo = max(0.0, min(s for s, _, _ in merged) - pad_s)
    all_hi = min(dur, max(e for _, e, _ in merged) + pad_s)

    if all_hi - all_lo <= max_s:
        best_lo, best_hi = _clamped_ms_span(all_lo, all_hi, dur)
    else:
        # Slide candidate windows anchored at each region start/end to maximize captured energy * duration.
        cand_starts: set[float] = set()
        for s, e, _ in merged:
            cand_starts.add(max(0.0, min(dur - max_s, s - pad_s)))
            cand_starts.add(max(0.0, min(dur - max_s, e + pad_s - max_s)))
            cand_starts.add(max(0.0, min(dur - max_s, 0.5 * (s + e) - 0.5 * max_s)))
        best_score = -1.0
        best_pair = (0.0, min(dur, max_s))
        for st in sorted(cand_starts):
            en = min(dur, st + max_s)
            score = sum(max(0.0, min(e, en) - max(s, st)) * w for s, e, w in merged)
            if score > best_score:
                best_score = score
                best_pair = (st, en)
        best_lo, best_hi = _clamped_ms_span(best_pair[0], best_pair[1], dur)

    covered_w = 0.0
    covered_n = 0
    omitted: list[dict[str, float]] = []
    for s, e, w in merged:
        ov = max(0.0, min(e, best_hi) - max(s, best_lo))
        covered_w += ov * w
        if best_lo <= s and e <= best_hi:
            covered_n += 1
        for lo, hi in ((s, min(e, best_lo)), (max(s, best_hi), e)):
            if lo < hi:
                os0, oe0 = _clamped_ms_span(lo, hi, dur)
                omitted.append({"start": os0, "end": oe0})
    cov_frac = round(covered_w / max(total_w, 1e-12), 3)
    return {
        "span": [best_lo, best_hi],
        "covered_regions": covered_n,
        "total_regions": len(merged),
        "coverage_fraction": cov_frac,
        "truncated": bool(omitted),
        "omitted_regions": omitted,
    }


def signal_difference(a: Input, b: Input) -> Measurement:
    """Measured difference regions between two same-rate inputs."""
    params = {
        "window_s": 0.1,
        "hop_s": 0.05,
        "threshold_db": -30,
        "max_lag_s": 1.0,
        "merge_gap_s": 0.25,
        "silence_dbfs": -90,
        "residual_floor_dbfs": -80,
    }
    if a.format.sample_rate != b.format.sample_rate:
        return Measurement(
            id="signal-difference",
            kind="signal-difference",
            inputs=(a.label, b.label),
            method=METHOD,
            params=params,
            result={
                "available": False,
                "reason": f"sample rates differ ({a.format.sample_rate} vs {b.format.sample_rate})",
                "spectral": {"available": False},
            },
        )
    sr = a.format.sample_rate
    lag, lag_confidence = _estimate_lag(
        Path(a.path), Path(b.path), sr, a.format.frames, b.format.frames, params["max_lag_s"]
    )
    same_channels = a.format.channels == b.format.channels
    st_ch = min(a.format.channels, b.format.channels) if same_channels else 1
    if lag != 0 and a.format.frames == b.format.frames:
        # Verify non-zero lag on equal-length audio is not a periodic phase-shift artifact.
        z_spec, z_erb, _ = _spectral_and_erb_results(Path(a.path), Path(b.path), 0, 0, a.format.frames, sr)
        z_st = _stereo_differences(Path(a.path), Path(b.path), 0, 0, a.format.frames, sr, st_ch)
        z_no_perc = not (
            z_spec.get("regions")
            or z_erb.get("regions")
            or z_st.get("regions")
            or z_spec.get("global_change")
            or z_erb.get("global_change")
            or z_st.get("global_change")
        )
        z_spec_max = float(z_spec.get("max_distance_db", 0.0) or 0.0)  # type: ignore[arg-type]
        z_erb_max = float(z_erb.get("max_margin_db", 0.0) or 0.0)  # type: ignore[arg-type]
        if z_no_perc and z_spec_max < 1.0 and z_erb_max <= 0.0:
            lag = 0
            lag_confidence = "low"

    a_start, b_start = 0, lag
    if lag < 0:
        a_start, b_start = -lag, 0
    frames = max(0, min(a.format.frames - a_start, b.format.frames - b_start))
    max_ov_end_s = (a_start + frames) / sr
    ratio, residual, alive, wf_starts_s, wf_ends_s = _window_ratios(
        Path(a.path), Path(b.path), a_start, b_start, frames, sr, same_channels
    )
    hop_s = float(params["hop_s"])
    marked = (
        (ratio > float(params["threshold_db"])) & (residual > float(params["residual_floor_dbfs"])) & alive
    )
    regions = _clamped_regions(
        marked,
        sr,
        hop_s,
        float(params["merge_gap_s"]),
        ratio,
        a_start / sr,
        0.1,
        wf_starts_s,
        wf_ends_s,
        max_ov_end_s,
    )

    a_tail = max(0, a.format.frames - (a_start + frames))
    b_tail = max(0, b.format.frames - (b_start + frames))
    unmatched_ends: list[dict[str, Any]] = []
    end_checks: tuple[tuple[Input, str, int, int], ...] = (
        (a, "head", 0, a_start),
        (b, "head", 0, b_start),
        (a, "tail", a_start + frames, a_tail),
        (b, "tail", b_start + frames, b_tail),
    )
    for owner_inp, pos_tag, seg_start_f, seg_len_f in end_checks:
        if seg_len_f <= 0:
            continue
        is_aud, act_spans, seg_rms_db, seg_pk_db = _unmatched_segment_activity(
            Path(owner_inp.path), seg_start_f, seg_len_f, sr
        )
        raw_s, raw_e = _clamped_ms_span(
            seg_start_f / sr, (seg_start_f + seg_len_f) / sr, owner_inp.format.duration_s
        )
        unmatched_ends.append(
            {
                "input": owner_inp.label,
                "position": pos_tag,
                "start": raw_s,
                "end": raw_e,
                "audible": is_aud,
                "rms_dbfs": seg_rms_db,
                "peak_dbfs": seg_pk_db,
            }
        )
        if is_aud:
            for sp_s, sp_e, _sp_rms in act_spans:
                cs, ce = _clamped_ms_span(sp_s, sp_e, owner_inp.format.duration_s)
                if ce > cs:
                    regions.append(
                        {
                            "start": cs,
                            "end": ce,
                            "peak_db": 0.0,
                            "only_in": owner_inp.label,
                            "position": pos_tag,
                            "time_base": owner_inp.label,
                            "rms_dbfs": seg_rms_db,
                            "peak_dbfs": seg_pk_db,
                        }
                    )
    regions.sort(key=lambda r: float(r["start"]))
    while len(regions) > 200:
        gaps = [
            (float(regions[i + 1]["start"]) - float(regions[i]["end"]), i) for i in range(len(regions) - 1)
        ]
        _, i = min(gaps)
        merged: dict[str, float | str] = {
            "start": regions[i]["start"],
            "end": regions[i + 1]["end"],
            "peak_db": max(float(regions[i]["peak_db"]), float(regions[i + 1]["peak_db"])),
        }
        if "only_in" in regions[i] and regions[i].get("only_in") == regions[i + 1].get("only_in"):
            merged["only_in"] = regions[i]["only_in"]
            if "position" in regions[i]:
                merged["position"] = regions[i]["position"]
            if "time_base" in regions[i]:
                merged["time_base"] = regions[i]["time_base"]
        regions[i : i + 2] = [merged]

    live = int(alive.sum())
    changed = int(marked.sum())
    changed_fraction = changed / live if live else 0.0
    max_ratio = float(ratio.max()) if ratio.size else 0.0
    wf_global = changed_fraction > 0.8
    spectral, erb, stl_series = _spectral_and_erb_results(
        Path(a.path), Path(b.path), a_start, b_start, frames, sr
    )
    stereo = _stereo_differences(
        Path(a.path),
        Path(b.path),
        a_start,
        b_start,
        frames,
        sr,
        min(a.format.channels, b.format.channels) if same_channels else 1,
    )
    duration_diff_s = round((b.format.frames - a.format.frames) / sr, 3)
    diagnoses, audible_change = _diagnose_difference_regions(
        Path(a.path),
        Path(b.path),
        a_start,
        b_start,
        frames,
        sr,
        regions,
        wf_global,
        spectral,
        erb,
        stereo,
        duration_diff_s=abs(duration_diff_s),
    )
    result_dict: dict[str, Any] = {
        "available": True,
        "lag_s": round(lag / sr, 6),
        "lag_confidence": lag_confidence,
        "duration_diff_s": duration_diff_s,
        "unmatched_ends": unmatched_ends,
        "regions": regions,
        "changed_fraction": round(changed_fraction, 3),
        "max_ratio_db": round(max_ratio, 1),
        "global_change": wf_global,
        "spectral": spectral,
        "erb": erb,
        "stereo": stereo,
        "audible_change": audible_change,
        "diagnoses": diagnoses,
        "stl_series": [[s, e, sd, em] for s, e, sd, em in stl_series],
    }
    if any("only_in" not in r for r in regions) or bool(spectral.get("regions")) or bool(erb.get("regions")):
        result_dict["visual_span_hint"] = select_difference_span(result_dict, a.format.duration_s)
    return Measurement(
        id="signal-difference",
        kind="signal-difference",
        inputs=(a.label, b.label),
        method=METHOD,
        params=params,
        result=result_dict,
    )


def _db(x: float) -> float:
    return float(10 * np.log10(max(x, 1e-30)))


def _focus_frames(inp: Input, focus: tuple[float, float] | None) -> tuple[int, int]:
    sr = inp.format.sample_rate
    if focus is None:
        return 0, inp.format.frames
    start = round(focus[0] * sr)
    end = min(round(focus[1] * sr), inp.format.frames)
    return start, max(0, end - start)


def _cap_series(series: list[dict[str, object]], limit: int = 400) -> list[dict[str, object]]:
    if len(series) <= limit:
        return series
    step = (len(series) - 1) / (limit - 1)
    return [series[round(i * step)] for i in range(limit)]


def _level(data: npt.NDArray[Any], sr: int, base_s: float) -> dict[str, object]:
    win = int(0.5 * sr)
    series: list[dict[str, object]] = []
    sq = data**2
    for start in range(0, data.shape[0] - win + 1, win):
        seg = data[start : start + win]
        rms = float(np.sqrt(sq[start : start + win].mean()))
        peak = float(np.abs(seg).max())
        series.append(
            {
                "t": round(base_s + start / sr, 3),
                "rms_dbfs": round(20 * np.log10(max(rms, 1e-10)), 1),
                "peak_dbfs": round(20 * np.log10(max(peak, 1e-10)), 1),
            }
        )
    rms_all = float(np.sqrt(sq.mean())) if sq.size else 0.0
    peak_all = float(np.abs(data).max()) if data.size else 0.0
    return {
        "windows": _cap_series(series),
        "rms_dbfs": round(20 * np.log10(max(rms_all, 1e-10)), 1),
        "peak_dbfs": round(20 * np.log10(max(peak_all, 1e-10)), 1),
        "crest_db": round(20 * np.log10(max(peak_all, 1e-10)) - 20 * np.log10(max(rms_all, 1e-10)), 1),
    }


def _centroid_rolloff(power: npt.NDArray[Any], freqs: npt.NDArray[Any]) -> tuple[float, float]:
    if power.shape[0] == 0:
        return 0.0, 0.0
    total = np.maximum(power.sum(axis=1), 1e-30)
    centroid = float(((power * freqs).sum(axis=1) / total).mean())
    cumsum = np.cumsum(power, axis=1) / total[:, None]
    rolloff = float(freqs[np.argmax(cumsum >= 0.85, axis=1)].mean())
    return centroid, rolloff


def _octave_bands_db(power: npt.NDArray[Any], freqs: npt.NDArray[Any], sr: int) -> dict[str, float]:
    total_power = float(power.sum()) or 1e-30
    edges = (63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)
    sqrt2 = math.sqrt(2.0)
    out: dict[str, float] = {}
    for i, center in enumerate(edges):
        lo = center / sqrt2
        hi = (edges[i + 1] / sqrt2) if i + 1 < len(edges) else min(center * sqrt2, sr / 2.0)
        band_power = float(power[:, (freqs >= lo) & (freqs < hi)].sum())
        out[str(center)] = round(10.0 * math.log10(max(band_power, 1e-30) / total_power), 1)
    return out


def _fft_butter_mask(
    freqs: npt.NDArray[Any],
    *,
    lo: float | None = None,
    hi: float | None = None,
    order: int = 8,
) -> npt.NDArray[Any]:
    mask = np.ones_like(freqs, dtype=np.float64)
    if lo is not None:
        mask = mask / np.sqrt(1.0 + (lo / np.maximum(freqs, 1e-6)) ** order)
    if hi is not None:
        mask = mask / np.sqrt(1.0 + (freqs / hi) ** order)
    return mask


def _spectrum(data: npt.NDArray[Any], sr: int, base_s: float) -> dict[str, object]:
    mono = data.mean(axis=1)
    win = int(0.5 * sr)
    nfft, hop = 2048, 1024
    freqs = np.fft.rfftfreq(nfft, 1 / sr)
    window = np.hanning(nfft)

    def frame_power(seg: npt.NDArray[Any]) -> npt.NDArray[Any]:
        count = max(0, (seg.size - nfft) // hop + 1)
        if count == 0:
            return np.zeros((0, freqs.size))
        frames = np.lib.stride_tricks.sliding_window_view(seg, nfft)[::hop][:count]
        return np.asarray(np.abs(np.fft.rfft(frames * window, axis=1)) ** 2, dtype=np.float64)

    series: list[dict[str, object]] = []
    for start in range(0, mono.size - win + 1, win):
        c, r = _centroid_rolloff(frame_power(mono[start : start + win]), freqs)
        series.append(
            {"t": round(base_s + start / sr, 3), "centroid_hz": round(c, 1), "rolloff85_hz": round(r, 1)}
        )
    return {"windows": _cap_series(series), "octave_bands_db": _octave_bands_db(frame_power(mono), freqs, sr)}


def _stereo_stats(
    lef: npt.NDArray[Any], rig: npt.NDArray[Any], *, mean_power_floor: float = 0.0
) -> tuple[float, float, float]:
    el, er = float(np.sum(lef**2)), float(np.sum(rig**2))
    denom = math.sqrt(el * er)
    corr = float(np.sum(lef * rig) / denom) if denom > 0 else 0.0
    mid, side = (lef + rig) * 0.5, (lef - rig) * 0.5
    energy_floor = mean_power_floor * lef.size
    denominator_floor = max(energy_floor, 1e-30)
    sm_db = _db(max(float(np.sum(side**2)), energy_floor) / max(float(np.sum(mid**2)), denominator_floor))
    bal_db = _db(max(el, energy_floor) / max(er, denominator_floor))
    return corr, sm_db, bal_db


def _stereo(data: npt.NDArray[Any], sr: int, base_s: float) -> dict[str, object]:
    if data.shape[1] < 2:
        return {"available": False, "reason": "mono input"}
    left, right = data[:, 0], data[:, 1]
    win = int(0.5 * sr)
    series: list[dict[str, object]] = []
    for start in range(0, data.shape[0] - win + 1, win):
        corr, sm_db, bal_db = _stereo_stats(left[start : start + win], right[start : start + win])
        series.append(
            {
                "t": round(base_s + start / sr, 3),
                "corr": round(corr, 3),
                "side_mid_db": round(sm_db, 1),
                "lr_balance_db": round(bal_db, 1),
            }
        )
    return {"windows": _cap_series(series)}


def _onsets(data: npt.NDArray[Any], sr: int, base_s: float) -> dict[str, object]:
    mono = data.mean(axis=1)
    nfft, hop = 2048, 512
    if mono.size < nfft:
        return {"count": 0, "onsets": []}
    count = (mono.size - nfft) // hop + 1
    window = np.hanning(nfft)
    flux = np.zeros(count)
    prev = np.abs(np.fft.rfft(mono[:nfft] * window))
    for i in range(1, count):
        mag = np.abs(np.fft.rfft(mono[i * hop : i * hop + nfft] * window))
        flux[i] = float(np.maximum(mag - prev, 0).sum())
        prev = mag
    median = float(np.median(flux))
    mad = float(np.median(np.abs(flux - median)))
    threshold = median + 8 * mad if mad > 0 else median + 1e-6
    min_gap_s = 0.05
    picks: list[tuple[float, float]] = []
    order = np.argsort(flux)[::-1]
    for idx in order:
        if len(picks) >= 200 or flux[idx] <= threshold:
            break
        t = (idx * hop + nfft // 2) / sr
        if any(abs(t - p[0]) < min_gap_s for p in picks):
            continue
        picks.append((t, float(flux[idx])))
    picks.sort()
    strength_max = float(flux.max()) or 1.0
    return {
        "count": len(picks),
        "onsets": [{"t": round(base_s + t, 3), "strength": round(s / strength_max, 3)} for t, s in picks],
    }


def _parabolic_peak_hz(
    mag: npt.NDArray[Any], freqs: npt.NDArray[Any], lo: float, hi: float, sr: int, nfft: int
) -> tuple[float | None, float]:
    """Parabolic-interpolated dominant spectral peak in [lo, hi] Hz plus relative magnitude."""
    mask = (freqs >= lo) & (freqs < hi)
    idx = np.nonzero(mask)[0]
    if idx.size < 3:
        return None, 0.0
    sub = mag[idx]
    local = int(np.argmax(sub))
    k = int(idx[local])
    peak_val = float(mag[k])
    if peak_val <= 1e-9:
        return None, 0.0
    if 0 < k < mag.size - 1:
        y0 = float(np.log(max(float(mag[k - 1]), 1e-30)))
        y1 = float(np.log(max(float(mag[k]), 1e-30)))
        y2 = float(np.log(max(float(mag[k + 1]), 1e-30)))
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = max(-0.5, min(0.5, delta))
        return float((k + delta) * sr / nfft), peak_val
    return float(freqs[k]), peak_val


def _boxcar_mean(arr: npt.NDArray[Any], win: int) -> npt.NDArray[Any]:
    """O(N) prefix-sum moving average matching np.convolve(arr, ones(win)/win, 'same')."""
    if win <= 1 or arr.size == 0:
        return np.asarray(arr, dtype=np.float64)
    n = int(arr.size)
    if win > n:
        return np.convolve(arr, np.ones(win, dtype=np.float64) / float(win), mode="same")
    off = win // 2
    buf = np.zeros(n + win, dtype=np.float64)
    np.cumsum(arr, dtype=np.float64, out=buf[off + 1 : off + 1 + n])
    buf[off + 1 + n :] = buf[off + n]
    return (buf[win:] - buf[:-win]) / float(win)


def _profile_arrays(data: npt.NDArray[Any], sr: int, base_s: float) -> dict[str, Any]:
    """Culture-neutral deterministic acoustic profile (Hz, dBFS, ms, s, relative cents, ERB)."""
    if data.size == 0 or data.shape[0] < 64:
        return {"available": False, "has_signal": False, "reason": "empty audio"}
    mono = data.mean(axis=1)
    ch_rms = np.sqrt(np.mean((data - data.mean(axis=0, keepdims=True)) ** 2, axis=0))
    max_ch_rms = float(ch_rms.max()) if ch_rms.size else 0.0
    mono_rms = float(np.sqrt(np.mean((mono - float(mono.mean())) ** 2)))
    if data.shape[1] >= 2 and max_ch_rms >= 1e-4 and mono_rms < 0.05 * max_ch_rms:
        mono = data[:, int(np.argmax(ch_rms))]
        mono_rms = max_ch_rms
    has_signal = max(mono_rms, max_ch_rms) >= 1e-4
    n_samples = int(mono.size)
    dur_s = n_samples / sr
    nfft = 8192 if n_samples >= 8192 else (1 << max(6, n_samples.bit_length() - 1))
    hop = max(64, min(1024, nfft // 4))
    mag = _stft_mag(mono, nfft, hop)
    pwr = mag**2
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    n_frames = int(mag.shape[0])
    times = base_s + (np.arange(n_frames) * hop + nfft / 2.0) / sr
    tot_e = pwr.sum(axis=1)
    max_e = float(tot_e.max()) if tot_e.size else 0.0
    act = np.nonzero(tot_e > max(max_e * 0.005, 1e-12))[0]
    a0, a1 = (int(act[0]), int(act[-1])) if act.size else (0, max(0, n_frames - 1))
    mid_lo = a0 + (a1 - a0) // 4
    mid_hi = max(mid_lo + 1, a0 + 3 * (a1 - a0) // 4)
    mid_sl = slice(mid_lo, min(n_frames, mid_hi + 1))

    # 1. Register levels, entry times, and opening-vs-full prominence
    cal = 2.0 / max(float(nfft * np.sum(np.hanning(nfft) ** 2)), 1e-30)

    def _measure_bands(
        band_specs: Sequence[tuple[str, float, float]], fallback_mean: bool
    ) -> tuple[dict[str, float], dict[str, float | None]]:
        levels: dict[str, float] = {}
        entries: dict[str, float | None] = {}
        for bname, f0, f1 in band_specs:
            bm = (freqs >= f0) & (freqs < f1)
            if not np.any(bm):
                levels[bname], entries[bname] = -120.0, None
                continue
            ep = pwr[:, bm].sum(axis=1) * cal
            mean_mid = (
                float(ep[mid_sl].mean())
                if mid_sl.stop > mid_sl.start
                else (float(ep.mean()) if fallback_mean else 0.0)
            )
            levels[bname] = round(10.0 * math.log10(max(mean_mid, 1e-12)), 1)
            p90 = float(np.percentile(ep[act], 90)) if act.size else 0.0
            on = np.nonzero(ep > max(p90 * 0.15, 1e-7))[0]
            entries[bname] = round(float(times[on[0]]), 2) if on.size else None
        return levels, entries

    reg_levels, reg_entries = _measure_bands(_REGISTER_BANDS, fallback_mean=True)
    coarse_db, coarse_entries = _measure_bands(
        (("low", 60.0, 240.0), ("mid", 240.0, 460.0), ("high", 500.0, 4000.0)), fallback_mean=False
    )
    high_vs_lower_db = round(coarse_db["high"] - max(coarse_db["low"], coarse_db["mid"]), 1)

    stereo_entries: dict[str, float | None] = {}
    stereo_summary: dict[str, object] = {"available": False}
    if data.shape[1] >= 2:
        lef, rig = data[:, 0], data[:, 1]
        win_st = max(1, int(0.05 * sr))
        l_e = _boxcar_mean(lef**2, win_st)[::hop]
        r_e = _boxcar_mean(rig**2, win_st)[::hop]
        l_only = np.maximum(l_e - 1.2 * r_e, 0.0)
        r_only = np.maximum(r_e - 1.2 * l_e, 0.0)
        for zn, ze in (("left", l_only), ("right", r_only)):
            mx = float(ze.max()) if ze.size else 0.0
            if mx > 1e-6:
                on_z = np.nonzero(ze > 0.1 * mx)[0]
                stereo_entries[zn] = round(float(base_s + on_z[0] * hop / sr), 2) if on_z.size else None
        corr_all, sm_db, bal_db = _stereo_stats(lef, rig, mean_power_floor=1e-12)
        stereo_summary = {
            "available": True,
            "corr": round(corr_all, 3),
            "side_mid_db": round(sm_db, 1),
            "lr_balance_db": round(bal_db, 1),
            "zone_entries_s": stereo_entries,
        }

    # Opening solo-to-full-mix prominence shift (first 1.8 s after onset vs middle)
    open_t0 = float(times[a0]) if n_frames else base_s
    open_mask = (times >= open_t0) & (times <= open_t0 + 1.8)
    open_rms_db = round(
        10.0
        * float(np.log10(max(float(tot_e[open_mask].mean() * cal) if np.any(open_mask) else 0.0, 1e-12))),
        1,
    )
    mid_rms_db = round(
        10.0
        * float(
            np.log10(max(float(tot_e[mid_sl].mean() * cal) if mid_sl.stop > mid_sl.start else 0.0, 1e-12))
        ),
        1,
    )
    open_to_mid_jump_db = round(mid_rms_db - open_rms_db, 1)

    # 2. Opening note attack 10%-90% rise time (ms)
    t_start_i = max(0, int((open_t0 - base_s) * sr) - int(0.05 * sr))
    seg_att = mono[t_start_i : min(n_samples, t_start_i + int(2.2 * sr))]
    med_rise_ms: float | None = None
    if seg_att.size >= int(0.1 * sr):
        w_env = max(1, int(0.005 * sr))
        env = np.sqrt(np.maximum(_boxcar_mean(seg_att**2, w_env), 0.0))
        e_max = float(env.max())
        if e_max > 1e-5:
            peaks: list[int] = []
            min_d = int(0.28 * sr)
            for idx_p in np.argsort(env)[::-1]:
                if float(env[idx_p]) < 0.3 * e_max:
                    break
                if all(abs(int(idx_p) - p) > min_d for p in peaks):
                    peaks.append(int(idx_p))
            peaks.sort()
            rises: list[float] = []
            for p_i in peaks:
                pk = float(env[p_i])
                lo_i = max(0, p_i - int(0.25 * sr))
                pre = env[lo_i : p_i + 1]
                trough = lo_i + int(np.argmin(pre))
                base_v = float(env[trough])
                if pk <= base_v + 1e-6:
                    continue
                seg_r = env[trough : p_i + 1]
                t10 = trough + int(np.argmax(seg_r >= base_v + 0.1 * (pk - base_v)))
                t90 = trough + int(np.argmax(seg_r >= base_v + 0.9 * (pk - base_v)))
                rises.append(1000.0 * (t90 - t10) / sr)
            if rises:
                med_rise_ms = round(float(np.median(rises)), 1)

    # 3. Two-sided narrowband stationary resonance prominence (>= 1000 Hz) across mono & stereo channels
    chs: list[tuple[str, npt.NDArray[Any]]] = [("mono", mono)]
    if data.shape[1] >= 2:
        chs.extend([("L", data[:, 0]), ("R", data[:, 1])])
    f_res_hi = min(8000.0, sr / 2.2)
    res_prom_db, res_hz, res_ch, res_hi_frac = 0.0, 0.0, "mono", 0.0
    if f_res_hi > 1400.0 and n_samples >= int(0.5 * sr):
        n6 = max(6, int(6 * np.log2(f_res_hi / 400.0)))
        e6 = 400.0 * 2.0 ** (np.arange(n6 + 1) / 6.0)
        lo_seg, hi_seg = n_samples // 5, max(n_samples // 5 + 256, 4 * n_samples // 5)
        for tag, sig_c in chs:
            seg_c = sig_c[lo_seg : min(n_samples, hi_seg)]
            if seg_c.size < 256:
                continue
            sp_c = np.abs(np.fft.rfft(seg_c * np.hanning(seg_c.size))) ** 2
            fr_c = np.fft.rfftfreq(seg_c.size, 1.0 / sr)
            b6 = np.array([sp_c[(fr_c >= e6[i]) & (fr_c < e6[i + 1])].sum() for i in range(n6)])
            b6_db = 10.0 * np.log10(np.maximum(b6, 1e-30))
            hi_tot = float(sp_c[fr_c >= 1000.0].sum())
            tot_c = float(sp_c.sum())
            for i in range(3, n6 - 3):
                fc = float(np.sqrt(e6[i] * e6[i + 1]))
                if fc < 1000.0:
                    continue
                lo_side = float(np.mean(b6_db[i - 3 : i - 1]))
                hi_side = float(np.mean(b6_db[i + 2 : i + 4]))
                two_side = min(float(b6_db[i] - lo_side), float(b6_db[i] - hi_side))
                frac_hi = float(b6[i] / max(hi_tot, 1e-30))
                rel_tot = float(10.0 * np.log10(max(float(b6[i]), 1e-30) / max(tot_c, 1e-30)))
                if rel_tot > -25.0 and frac_hi > 0.35 and two_side > res_prom_db:
                    res_prom_db = round(two_side, 1)
                    res_hz = round(fc, 1)
                    res_ch = tag
                    res_hi_frac = round(frac_hi, 2)

    # 4. Cross-register octave-folded tuning alignment (cents), opening fine peaks (Hz), & pitch drift
    nbins = 240
    hist_reg: dict[str, npt.NDArray[Any]] = {}
    ker = np.exp(-0.5 * (np.arange(-6, 7) / 1.5) ** 2)
    ker = ker / ker.sum()
    for rname, f0, f1 in (("low", 70.0, 260.0), ("mid", 260.0, 520.0), ("high", 520.0, 2200.0)):
        h_arr = np.zeros(nbins)
        idx_r = np.nonzero((freqs >= f0) & (freqs < f1))[0]
        if idx_r.size >= 3 and mid_sl.stop > mid_sl.start:
            sp_r = pwr[mid_sl][:, idx_r].mean(axis=0)
            f_r = freqs[idx_r]
            c_idx = np.round((np.log2(f_r) % 1.0) * nbins).astype(int) % nbins
            np.add.at(h_arr, c_idx, np.sqrt(sp_r))
            h_arr = np.convolve(np.concatenate([h_arr[-6:], h_arr, h_arr[:6]]), ker, mode="valid")
            norm_h = float(np.linalg.norm(h_arr))
            if norm_h > 0:
                h_arr = h_arr / norm_h
        hist_reg[rname] = h_arr

    def _circ_cents(h1: npt.NDArray[Any], h2: npt.NDArray[Any]) -> tuple[int, float]:
        if float(np.linalg.norm(h1)) <= 0 or float(np.linalg.norm(h2)) <= 0:
            return 0, 0.0
        best_sh, best_v = 0, -1.0
        for sh in range(-20, 21):
            v = float(np.dot(h1, np.roll(h2, sh)))
            if v > best_v:
                best_v, best_sh = v, sh
        return best_sh * 5, round(best_v, 3)

    lm_c, lm_corr = _circ_cents(hist_reg["low"], hist_reg["mid"])
    lh_c, lh_corr = _circ_cents(hist_reg["low"], hist_reg["high"])
    mh_c, mh_corr = _circ_cents(hist_reg["mid"], hist_reg["high"])

    # High-resolution opening/closing dominant peaks per register (parabolic FFT)
    nfft_p = 32768
    seg_first = mono[: min(n_samples, int(2.0 * sr))]
    mag_first = (
        np.abs(np.fft.rfft(seg_first * np.hanning(seg_first.size), nfft_p))
        if seg_first.size >= 256
        else np.zeros(nfft_p // 2 + 1)
    )
    freqs_p = np.fft.rfftfreq(nfft_p, 1.0 / sr)
    open_peaks: dict[str, float | None] = {}
    for rn, (f0, f1) in (("low", (80.0, 175.0)), ("mid", (175.0, 340.0)), ("high", (340.0, 750.0))):
        pk_hz, _ = _parabolic_peak_hz(mag_first, freqs_p, f0, f1, sr, nfft_p)
        open_peaks[rn] = round(pk_hz, 2) if pk_hz is not None else None
    oct_err_lm: float | None = None
    oct_err_mh: float | None = None
    if open_peaks["low"] and open_peaks["mid"]:
        oct_err_lm = round(1200.0 * float(np.log2(open_peaks["mid"] / (2.0 * open_peaks["low"]))), 1)
    if open_peaks["mid"] and open_peaks["high"]:
        oct_err_mh = round(1200.0 * float(np.log2(open_peaks["high"] / (2.0 * open_peaks["mid"]))), 1)

    # Start vs end upper-register (>180 Hz) pitch contour shift (0.5 s active-span boundary windows)
    drift_st: float | None = None
    start_hi_hz: float | None = None
    end_hi_hz: float | None = None
    if dur_s >= 1.0:
        win_c = min(n_samples, int(0.5 * sr))
        blk_c = max(1, int(0.02 * sr))
        n_blk_c = n_samples // blk_c
        if win_c >= 256 and n_blk_c >= 1:
            rms_b = np.sqrt(np.mean(mono[: n_blk_c * blk_c].reshape(n_blk_c, blk_c) ** 2, axis=1))
            peak_rms = float(rms_b.max()) if rms_b.size else 0.0
            act_b = np.nonzero(rms_b > max(peak_rms * 0.05, 1e-4))[0]
            if act_b.size:
                s0_c = int(act_b[0]) * blk_c
                s1_c = min(n_samples, (int(act_b[-1]) + 1) * blk_c)
                seg_s = mono[:0]
                seg_e = mono[:0]
                if s1_c - s0_c >= 2 * win_c:
                    seg_s = mono[s0_c : s0_c + win_c]
                    seg_e = mono[s1_c - win_c : s1_c]
                elif s1_c - s0_c >= win_c and n_samples >= 2 * win_c:
                    s0_adj = min(s0_c, n_samples - 2 * win_c)
                    e0_adj = min(n_samples - win_c, max(s0_adj + win_c, s1_c - win_c))
                    seg_s = mono[s0_adj : s0_adj + win_c]
                    seg_e = mono[e0_adj : e0_adj + win_c]
                if (
                    seg_s.size == win_c
                    and seg_e.size == win_c
                    and float(np.sqrt(np.mean(seg_s**2))) > 1e-4
                    and float(np.sqrt(np.mean(seg_e**2))) > 1e-4
                ):
                    nfft_c = max(nfft_p, 1 << (win_c - 1).bit_length())
                    freqs_c = freqs_p if nfft_c == nfft_p else np.fft.rfftfreq(nfft_c, 1.0 / sr)
                    ms = np.abs(np.fft.rfft(seg_s * np.hanning(win_c), nfft_c))
                    me = np.abs(np.fft.rfft(seg_e * np.hanning(win_c), nfft_c))
                    f_s_pk, _ = _parabolic_peak_hz(ms, freqs_c, 180.0, 1600.0, sr, nfft_c)
                    f_e_pk, _ = _parabolic_peak_hz(me, freqs_c, 180.0, 1600.0, sr, nfft_c)
                    if f_s_pk and f_e_pk:
                        start_hi_hz = round(f_s_pk, 1)
                        end_hi_hz = round(f_e_pk, 1)
                        drift_val = round(12.0 * float(np.log2(f_e_pk / f_s_pk)), 1)
                        drift_st = 0.0 if drift_val == 0.0 else drift_val

    # 5. CASA beating modulation & roughness
    rough_med = round(_roughness_median(mag[mid_sl], freqs, step=4), 3) if mid_sl.stop > mid_sl.start else 0.0
    fs_env = sr / hop
    beat_p90 = 0.0
    if mid_sl.stop - mid_sl.start >= 16 and fs_env > 50.0:
        n_eb = max(4, int(6 * np.log2(min(3000.0, sr / 2.2) / 150.0)))
        e_edges = 150.0 * 2.0 ** (np.arange(n_eb + 1) / 6.0)
        mods: list[float] = []
        sub_p = pwr[mid_sl]
        m_freqs = np.fft.rfftfreq(sub_p.shape[0], 1.0 / fs_env)
        beat_mask = (m_freqs >= 3.5) & (m_freqs <= 25.0)
        for bi in range(n_eb):
            bm = (freqs >= e_edges[bi]) & (freqs < e_edges[bi + 1])
            if not np.any(bm):
                continue
            env_b = np.sqrt(sub_p[:, bm].sum(axis=1))
            mean_b = float(env_b.mean())
            if mean_b < 1e-4:
                continue
            bp = np.fft.irfft(np.where(beat_mask, np.fft.rfft(env_b), 0.0), env_b.size)
            mods.append(float(np.sqrt(np.mean(bp**2))) / mean_b)
        if mods:
            beat_p90 = round(float(np.percentile(mods, 90)), 3)

    # 6. Early prominent onsets with newly-activated spectral peak Hz
    nfft_on = min(4096, nfft)
    hop_on = max(128, min(512, nfft_on // 4))
    mag_on = _stft_mag(mono, nfft_on, hop_on)
    freqs_on = np.fft.rfftfreq(nfft_on, 1.0 / sr)
    onset_peaks: list[dict[str, object]] = []
    if mag_on.shape[0] >= 4:
        flux = np.maximum(mag_on[1:] - mag_on[:-1], 0.0).sum(axis=1)
        f_max_v = float(flux.max()) or 1.0
        med_fl = float(np.median(flux))
        mad_fl = float(np.median(np.abs(flux - med_fl)))
        th_fl = med_fl + 5.0 * mad_fl if mad_fl > 0 else med_fl + 1e-6
        lo_f_mask = freqs_on < 1600.0
        picked: list[tuple[float, float, list[float]]] = []
        for idx_o in np.argsort(flux)[::-1]:
            if len(picked) >= 12 or float(flux[idx_o]) < th_fl:
                break
            t_o = base_s + (int(idx_o) + 1) * hop_on / sr
            if any(abs(t_o - p[0]) < 0.15 for p in picked):
                continue
            prev_i = max(0, int(idx_o) - 2)
            df = np.maximum(mag_on[int(idx_o) + 1] - mag_on[prev_i], 0.0)
            df_sub = df[lo_f_mask]
            df_max = float(df_sub.max()) if df_sub.size else 0.0
            pks_hz: list[float] = []
            if df_max > 0:
                for k_o in np.argsort(df_sub)[::-1]:
                    if len(pks_hz) >= 3 or float(df_sub[k_o]) < 0.25 * df_max:
                        break
                    fh = float(freqs_on[k_o])
                    if fh >= 60.0 and all(abs(fh - prev_f) > 35.0 for prev_f in pks_hz):
                        pks_hz.append(round(fh, 1))
            picked.append((round(t_o, 2), round(float(flux[idx_o]) / f_max_v, 2), sorted(pks_hz)))
        picked.sort()
        onset_peaks = [{"t": t_o, "strength": st_o, "peak_hz": pks} for t_o, st_o, pks in picked]

    # 7. Broadband level, standard octave-band distribution, spectral center and 85% rolloff
    overall_level_db = round(20.0 * math.log10(max(float(np.sqrt(np.mean(mono**2))), 1e-10)), 1)
    oct_bands = _octave_bands_db(pwr, freqs, sr)
    c_hz, r85_hz = _centroid_rolloff(pwr[act] if act.size else pwr, freqs)
    center_hz, rolloff85_hz = round(c_hz, 1), round(r85_hz, 1)

    # Band envelope modulation depth (MTF p90/p10 in dB): separates articulated voices from continuous maskers
    band_mod_db: dict[str, float] = {}
    band_lvl_db: dict[str, float] = {}
    band_clarity: dict[str, str] = {}
    mod_hop = max(1, int(0.05 * sr))
    if mono.size >= mod_hop * 4:
        full_spec = np.fft.rfft(mono)
        full_freqs = np.fft.rfftfreq(mono.size, 1.0 / sr)
        for bname, flo, fhi in (
            ("sub_bass", 40.0, 90.0),
            ("low", 90.0, 200.0),
            ("mid", 200.0, 650.0),
            ("high", 650.0, 3000.0),
        ):
            if flo >= sr / 2.0:
                continue
            hi_c = max(min(fhi, sr / 2.0 - 1.0), flo + 1.0)
            band_sig = np.fft.irfft(full_spec * _fft_butter_mask(full_freqs, lo=flo, hi=hi_c), mono.size)
            n_b = band_sig.size // mod_hop
            frm_rms = np.sqrt(np.mean(band_sig[: n_b * mod_hop].reshape(n_b, mod_hop) ** 2, axis=1) + 1e-12)
            lvl_db = round(float(20.0 * np.log10(float(np.sqrt(np.mean(band_sig**2))) + 1e-12)), 1)
            p90 = float(np.percentile(frm_rms, 90))
            p10 = float(np.percentile(frm_rms, 10))
            m_db = round(float(20.0 * np.log10(max(p90, 1e-12) / max(p10, 1e-12))), 1)
            band_lvl_db[bname] = lvl_db
            band_mod_db[bname] = m_db
            if lvl_db <= -55.0:
                band_clarity[bname] = "quiet"
            elif m_db >= 5.5:
                band_clarity[bname] = "articulated"
            elif m_db <= 3.0:
                band_clarity[bname] = "steady"
            else:
                band_clarity[bname] = "moderate"

    out_prof: dict[str, Any] = {
        "available": has_signal,
        "has_signal": has_signal,
        "duration_s": round(dur_s, 3),
        "overall_level_db": overall_level_db,
        "octave_bands_db": oct_bands,
        "spectral_center_hz": center_hz,
        "spectral_rolloff85_hz": rolloff85_hz,
        "band_level_db": band_lvl_db,
        "band_modulation_db": band_mod_db,
        "band_voice_clarity": band_clarity,
        "register_bands_hz": {rname: [f0, f1] for rname, f0, f1 in _REGISTER_BANDS},
        "register_levels_db": reg_levels,
        "register_entries_s": reg_entries,
        "coarse_register_bands_hz": {"low": [60.0, 240.0], "mid": [240.0, 460.0], "high": [500.0, 4000.0]},
        "coarse_register_entries_s": coarse_entries,
        "coarse_register_levels_db": coarse_db,
        "high_vs_lower_db": high_vs_lower_db,
        "opening_level_db": open_rms_db,
        "middle_level_db": mid_rms_db,
        "opening_to_middle_jump_db": open_to_mid_jump_db,
        "opening_attack_rise_ms": med_rise_ms,
        "stationary_resonance": {
            "prominence_db": res_prom_db,
            "freq_hz": res_hz,
            "channel": res_ch,
            "high_band_fraction": res_hi_frac,
        },
        "tuning_and_beating": {
            "cross_register_cents": {
                "low_mid": lm_c,
                "low_high": lh_c,
                "mid_high": mh_c,
                "low_mid_corr": lm_corr,
                "low_high_corr": lh_corr,
                "mid_high_corr": mh_corr,
            },
            "opening_register_peaks_hz": open_peaks,
            "opening_octave_err_cents": {"low_to_mid": oct_err_lm, "mid_to_high": oct_err_mh},
            "pitch_contour": {
                "start_hz": start_hi_hz,
                "end_hz": end_hi_hz,
                "drift_semitones": drift_st,
            },
            "roughness": rough_med,
            "beating_mod_p90": beat_p90,
        },
        "onsets_with_peaks": onset_peaks,
        "stereo": stereo_summary,
    }
    if not has_signal:
        out_prof["reason"] = "no audible signal detected (RMS below -80 dBFS)"
    return out_prof


def acoustic_profile(inp: Input, focus: tuple[float, float] | None = None) -> Measurement:
    """Bounded-memory deterministic acoustic profile of a single audio input."""
    start_frame, frames = _focus_frames(inp, focus)
    sr = inp.format.sample_rate
    max_frames = int(60.0 * sr)
    use_frames = min(frames, max_frames)
    data = _read_frames(Path(inp.path), start_frame, use_frames)
    base_s = start_frame / sr
    result = _profile_arrays(data, sr, base_s)
    an_s, an_e = _clamped_ms_span(base_s, base_s + use_frames / sr, inp.format.duration_s)
    result["analyzed_span_s"] = [an_s, an_e]
    result["input_duration_s"] = round(inp.format.duration_s, 3)
    result["truncated"] = frames > max_frames
    if frames > max_frames:
        result["analyzed_first_s"] = round(use_frames / sr, 2)
    return Measurement(
        id="acoustic-profile",
        kind="acoustic-profile",
        inputs=(inp.label,),
        method=METHOD,
        params={
            "focus": [round(base_s, 3), round(use_frames / sr, 3)] if focus is not None else None,
        },
        result=result,
    )


def _normalize_peak(arr: npt.NDArray[Any], target_peak: float = 0.7) -> tuple[npt.NDArray[Any], float]:
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak <= 1e-12:
        return arr, 0.0
    gain = min(target_peak / peak, 100.0)
    return np.clip(arr * gain, -1.0, 1.0), round(20.0 * float(np.log10(gain)), 1)


def _read_span(inp: Input, span: tuple[float, float], name: str) -> tuple[npt.NDArray[Any], int, int, int]:
    sr = inp.format.sample_rate
    lo = max(0, round(span[0] * sr))
    hi = min(inp.format.frames, round(span[1] * sr))
    if hi <= lo:
        raise AudioError(f"{name} span empty")
    return _read_frames(Path(inp.path), lo, hi - lo), sr, lo, hi


def _write_diagnostic(
    inp: Input,
    cache_dir: str | Path,
    tag: str,
    samples: npt.NDArray[Any],
    offset_s: float,
    sr: int,
    extra_key: str,
    *,
    wire: bool = False,
    wire_sr: int = 16000,
) -> Transport:
    cache = Path(cache_dir)
    source = _verify_input(inp)
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] == 0:
        raise AudioError(f"diagnostic transform {tag} yielded empty audio on {inp.label}")
    if wire:
        out_format, subtype, ext = _wire_format_spec()
        out_sr = _wire_sample_rate(sr, wire_sr, out_format)
        out_ch = 1
        key = f"diagw:{tag}:{extra_key}:{arr.shape[0]}:{out_sr}:{out_format}:{subtype}"
    else:
        out_format, subtype, ext = "FLAC", _derive_subtype(inp.format.subtype), ".flac"
        out_sr, out_ch = sr, int(arr.shape[1])
        key = f"diag:{tag}:{extra_key}:{arr.shape[0]}:{arr.shape[1]}:{subtype}"
    param_hash = hashlib.sha256(key.encode()).hexdigest()[:16]
    target = cache / "derived" / f"{inp.sha256}-{tag}-{param_hash}{ext}"
    if not (wire and target.is_file() and target.stat().st_size > 0):
        _write_derived(
            target,
            source,
            0,
            int(arr.shape[0]),
            sr,
            out_ch,
            subtype,
            cache,
            samples=arr,
            out_format=out_format,
            wire_sr=out_sr if wire else None,
            wire_mono=wire,
        )
    return Transport(
        input=inp.label,
        path=str(target),
        sha256=_file_sha256(target),
        operation="excerpt",
        offset_s=max(0.0, offset_s),
        duration_s=int(arr.shape[0]) / sr,
        sample_rate=out_sr,
        channels=out_ch,
    )


def diagnostic_residual(
    a: Input,
    b: Input,
    lag_s: float,
    span: tuple[float, float],
    cache_dir: str | Path,
    *,
    wire: bool = False,
) -> tuple[Transport, float]:
    """Aligned normalized residual (B - A) over span for high-SNR diagnostic listening."""
    sr = a.format.sample_rate
    if sr != b.format.sample_rate:
        raise AudioError("diagnostic_residual requires equal sample rates")
    src_a, src_b = _verify_input(a), _verify_input(b)
    a_lo = max(0, round(span[0] * sr))
    a_hi = min(a.format.frames, round(span[1] * sr))
    b_lo_raw = a_lo + round(lag_s * sr)
    if b_lo_raw < 0:
        a_lo += -b_lo_raw
        b_lo = 0
    else:
        b_lo = b_lo_raw
    n = min(a_hi - a_lo, b.format.frames - b_lo)
    if a_lo >= a.format.frames or b_lo >= b.format.frames or n <= 0:
        raise AudioError("diagnostic_residual span out of bounds")
    xa = _read_frames(src_a, a_lo, n)
    xb = _read_frames(src_b, b_lo, n)
    if xa.shape[1] != xb.shape[1]:
        xa = xa.mean(axis=1, keepdims=True)
        xb = xb.mean(axis=1, keepdims=True)
    diff, gain_db = _normalize_peak(xb - xa)
    tr = _write_diagnostic(
        b, cache_dir, "residual", diff, b_lo / sr, sr, f"{a.sha256[:12]}:{a_lo}:{b_lo}:{n}", wire=wire
    )
    return tr, gain_db


def diagnostic_band_isolate(
    inp: Input,
    span: tuple[float, float],
    f_lo: float,
    f_hi: float,
    cache_dir: str | Path,
    *,
    wire: bool = False,
) -> tuple[Transport, float]:
    """Zero-phase FFT bandpass-isolated excerpt over [f_lo, f_hi] Hz."""
    data, sr, lo, hi = _read_span(inp, span, "diagnostic_band_isolate")
    freqs = np.fft.rfftfreq(data.shape[0], 1.0 / sr)
    # smooth raised-cosine skirt
    bw = max(20.0, (f_hi - f_lo) * 0.15)
    mask = np.ones_like(freqs)
    low_t = (freqs < f_lo) & (freqs >= max(0.0, f_lo - bw))
    high_t = (freqs > f_hi) & (freqs <= f_hi + bw)
    mask[freqs < max(0.0, f_lo - bw)] = 0.0
    mask[freqs > f_hi + bw] = 0.0
    if np.any(low_t):
        mask[low_t] = 0.5 * (1.0 + np.cos(np.pi * (f_lo - freqs[low_t]) / bw))
    if np.any(high_t):
        mask[high_t] = 0.5 * (1.0 + np.cos(np.pi * (freqs[high_t] - f_hi) / bw))
    filtered = np.fft.irfft(np.fft.rfft(data, axis=0) * mask[:, None], n=data.shape[0], axis=0)
    normed, gain_db = _normalize_peak(filtered)
    tr = _write_diagnostic(
        inp, cache_dir, "band", normed, lo / sr, sr, f"{lo}:{hi}:{f_lo:.1f}:{f_hi:.1f}", wire=wire
    )
    return tr, gain_db


def diagnostic_mid_side(
    inp: Input,
    span: tuple[float, float],
    mode: str,
    cache_dir: str | Path,
    *,
    wire: bool = False,
) -> tuple[Transport, float]:
    """Extract normalized Mid=(L+R)/2 or Side=(L-R)/2 mono excerpt for stereo-blind models."""
    if mode not in ("mid", "side"):
        raise AudioError(f"unknown mid/side mode: {mode}")
    data, sr, lo, hi = _read_span(inp, span, "diagnostic_mid_side")
    if data.shape[1] < 2:
        mono = data[:, 0:1] if mode == "mid" else np.zeros((data.shape[0], 1))
    else:
        mono = ((data[:, 0] + data[:, 1] if mode == "mid" else data[:, 0] - data[:, 1]) * 0.5)[:, None]
    normed, gain_db = _normalize_peak(mono)
    tr = _write_diagnostic(inp, cache_dir, f"ms-{mode}", normed, lo / sr, sr, f"{lo}:{hi}:{mode}", wire=wire)
    return tr, gain_db


def _phase_vocoder_mono(
    x: npt.NDArray[Any], rate: float, nfft: int = 2048, hop_a: int = 512
) -> npt.NDArray[Any]:
    """Pitch-preserving time stretch via pure-NumPy phase vocoder (rate < 1 slows down)."""
    if x.size < nfft:
        return x
    hop_s = max(64, round(hop_a / rate))
    window = np.hanning(nfft)
    n_frames = (x.size - nfft) // hop_a + 1
    frames = np.lib.stride_tricks.sliding_window_view(x, nfft)[::hop_a][:n_frames]
    spec = np.fft.rfft(frames * window, axis=1)
    mag = np.abs(spec)
    phase = np.angle(spec)
    omega = 2.0 * np.pi * np.arange(spec.shape[1]) / nfft
    expected = omega * hop_a
    dp = np.diff(phase, axis=0) - expected[None, :]
    dp = (dp + np.pi) % (2.0 * np.pi) - np.pi
    inst_freq = expected[None, :] + dp
    synth_phase = np.zeros_like(phase)
    synth_phase[0] = phase[0]
    if n_frames > 1:
        synth_phase[1:] = phase[0:1] + np.cumsum(inst_freq * (hop_s / hop_a), axis=0)
    synth_frames = np.fft.irfft(mag * np.exp(1j * synth_phase), nfft, axis=1) * window
    out_len = (n_frames - 1) * hop_s + nfft
    out = np.zeros(out_len, dtype=np.float64)
    norm = np.zeros(out_len, dtype=np.float64)
    w2 = window**2
    for i in range(n_frames):
        pos = i * hop_s
        out[pos : pos + nfft] += synth_frames[i]
        norm[pos : pos + nfft] += w2
    return np.where(norm > 1e-8, out / np.maximum(norm, 1e-8), out)


def diagnostic_time_stretch(
    inp: Input,
    span: tuple[float, float],
    rate: float,
    cache_dir: str | Path,
    *,
    wire: bool = False,
) -> Transport:
    """Pitch-preserving time-stretched excerpt (rate=0.5 gives 2x slowdown at original pitch)."""
    if not (0.25 <= rate <= 2.0):
        raise AudioError(f"time stretch rate must be in [0.25, 2.0], got {rate}")
    data, sr, lo, hi = _read_span(inp, span, "diagnostic_time_stretch")
    cols = [_phase_vocoder_mono(data[:, c], rate) for c in range(int(data.shape[1]))]
    min_len = min(c.size for c in cols)
    normed, _ = _normalize_peak(np.stack([c[:min_len] for c in cols], axis=1), target_peak=0.85)
    return _write_diagnostic(inp, cache_dir, "slow", normed, lo / sr, sr, f"{lo}:{hi}:{rate:.3f}", wire=wire)


def diagnostic_mushra_anchor(
    inp: Input,
    span: tuple[float, float],
    cache_dir: str | Path,
    *,
    cutoff_hz: float = 3500.0,
    wire: bool = False,
) -> Transport:
    """ITU-R BS.1534 MUSHRA 3.5 kHz lowpass hidden anchor derived from input span."""
    data, sr, lo, hi = _read_span(inp, span, "diagnostic_mushra_anchor")
    freqs = np.fft.rfftfreq(data.shape[0], 1.0 / sr)
    filt = _fft_butter_mask(freqs, hi=max(cutoff_hz, 200.0), order=12)
    anchored = np.fft.irfft(np.fft.rfft(data, axis=0) * filt[:, None], n=data.shape[0], axis=0)
    return _write_diagnostic(
        inp, cache_dir, "anchor35", anchored, lo / sr, sr, f"{lo}:{hi}:{cutoff_hz:.0f}", wire=wire
    )


def diagnostic_register_bands(
    inp: Input,
    span: tuple[float, float],
    cache_dir: str | Path,
    *,
    wire: bool = True,
) -> dict[str, Transport]:
    """Build orthogonal register-isolated working-memory clips: REG_LOW, REG_MID, REG_HIGH."""
    data, sr, lo, hi = _read_span(inp, span, "diagnostic_register_bands")
    mono = data.mean(axis=1)
    freqs = np.fft.rfftfreq(mono.size, 1.0 / sr)
    spec = np.fft.rfft(mono)
    out: dict[str, Transport] = {}
    for label, f_lo, f_hi in (
        ("REG_LOW", 50.0, 260.0),
        ("REG_MID", 260.0, 700.0),
        ("REG_HIGH", 700.0, 3500.0),
    ):
        hi_c = min(f_hi, sr / 2.0 - 1.0)
        if f_lo >= hi_c:
            continue
        normed, _ = _normalize_peak(
            np.fft.irfft(spec * _fft_butter_mask(freqs, lo=f_lo, hi=hi_c), n=mono.size)
        )
        out[label] = _write_diagnostic(
            inp, cache_dir, label.lower(), normed, lo / sr, sr, f"{lo}:{hi}:{f_lo:.0f}:{hi_c:.0f}", wire=wire
        )
    return out


def diagnostic_mushra_anchor_set(
    inp: Input,
    span: tuple[float, float],
    cache_dir: str | Path,
    *,
    wire: bool = True,
) -> dict[str, Transport]:
    """Build a 5-anchor blind set (ref, lp_3500, lp_1200, lp_700, hp_1800) for statistical MUSHRA."""
    data, sr, lo, hi = _read_span(inp, span, "diagnostic_mushra_anchor_set")
    mono = data.mean(axis=1)
    freqs = np.fft.rfftfreq(mono.size, 1.0 / sr)
    spec = np.fft.rfft(mono)
    specs: tuple[tuple[str, float | None, float | None], ...] = (
        ("ref", None, None),
        ("lp_3500", None, 3500.0),
        ("lp_1200", None, 1200.0),
        ("lp_700", None, 700.0),
        ("hp_1800", 1800.0, None),
    )
    return {
        name: _write_diagnostic(
            inp,
            cache_dir,
            f"mushra-{name}",
            mono
            if (f_lo is None and f_hi is None)
            else np.fft.irfft(spec * _fft_butter_mask(freqs, lo=f_lo, hi=f_hi, order=12), n=mono.size),
            lo / sr,
            sr,
            f"{lo}:{hi}:{name}",
            wire=wire,
        )
        for name, f_lo, f_hi in specs
    }


def select_roi_spans(
    inp: Input,
    *,
    max_spans: int = 3,
    window_s: float = 15.0,
) -> tuple[tuple[float, float], ...]:
    """Select up to `max_spans` active high-information time windows stratified across the piece."""
    dur = inp.format.duration_s
    if dur <= 0.0 or max_spans <= 0 or window_s <= 0.0:
        return ()
    if dur <= window_s * 1.25:
        return ((0.0, dur),)
    sr = inp.format.sample_rate
    factor = max(1, round(sr / 1000))
    dec = _mono_decimated(Path(inp.path), inp.format.frames, factor)
    eff_sr = max(1.0, sr / factor)
    hop = max(1, round(eff_sr))
    n_sec = dec.size // hop
    if n_sec <= 1:
        return ((0.0, min(dur, window_s)),)
    rms = np.sqrt(np.mean(dec[: n_sec * hop].reshape(n_sec, hop) ** 2, axis=1) + 1e-12)
    flux = np.abs(np.diff(rms, prepend=rms[0]))
    max_rms = float(np.max(rms))
    has_signal = max_rms > 1e-4
    active_thresh = max(1e-4, 0.05 * max_rms) if has_signal else 0.0
    win_sec = max(1, math.ceil(window_s))
    score = 0.8 * rms / (max_rms + 1e-12) + 0.2 * flux / (float(np.max(flux)) + 1e-12)

    def _span_at(start_s: float) -> tuple[float, float]:
        s0 = max(0.0, min(start_s, max(0.0, dur - window_s)))
        return s0, min(dur, s0 + window_s)

    def _window_active(start_i: int) -> bool:
        if not has_signal:
            return True
        seg = rms[start_i : min(n_sec, start_i + win_sec)]
        return seg.size > 0 and float(seg.mean()) >= active_thresh

    def _window_score(start_i: int) -> float:
        seg = score[start_i : min(n_sec, start_i + win_sec)]
        return float(seg.mean()) if seg.size > 0 else 0.0

    def _try_add(spans: list[tuple[float, float]], st_f: float, max_ov: float) -> None:
        st_i = min(n_sec - 1, max(0, int(st_f)))
        if not _window_active(st_i):
            return
        s0, s1 = _span_at(st_f)
        if all(min(s1, e) - max(s0, b) <= max_ov for b, e in spans):
            spans.append((s0, s1))

    if max_spans >= 2 and n_sec >= win_sec * max_spans:
        spans: list[tuple[float, float]] = []
        for k in range(max_spans):
            z_lo, z_hi = (n_sec * k) // max_spans, (n_sec * (k + 1)) // max_spans
            hi_bound = max(z_lo, min(n_sec - win_sec, z_hi - win_sec))
            _try_add(spans, float(max(range(z_lo, hi_bound + 1), key=_window_score)), 0.0)
        if len(spans) < max_spans:
            for st in sorted(range(0, max(1, n_sec - win_sec + 1)), key=lambda i: -_window_score(i)):
                if len(spans) >= max_spans:
                    break
                _try_add(spans, float(st), 0.0)
        if spans:
            return tuple(sorted(spans, key=lambda sp: sp[0]))

    cand_starts = sorted(range(0, max(0, n_sec - win_sec) + 1), key=lambda i: -_window_score(i))
    spans = [_span_at(float(cand_starts[0] if cand_starts else 0))]
    if max_spans <= 1:
        return tuple(spans)
    tail_start = max(0.0, dur - window_s)
    cand_floats = [float(st) for st in cand_starts]
    if tail_start not in cand_floats:
        cand_floats.append(tail_start)
    for st_f in cand_floats:
        if len(spans) >= max_spans:
            break
        _try_add(spans, st_f, window_s * 0.25)
    return tuple(sorted(spans, key=lambda sp: sp[0]))


def monitor_protect_stl(
    protections: Sequence[Protection],
    *,
    subject: Input,
    before: Input | None = None,
    diff_measurement: Measurement | None = None,
    spectral_threshold_db: float = _SPECTRAL_THRESHOLD_DB,
    erb_threshold_db: float = _ERB_MARGIN_THRESHOLD_DB,
    continuity_floor_dbfs: float = -55.0,
) -> Measurement:
    """Quantitative STL monitoring of brief.protect loci (G_[start,end])."""
    identical_cmp = before is not None and before.pcm_sha256 == subject.pcm_sha256
    diff_cmp = (
        not identical_cmp
        and before is not None
        and diff_measurement is not None
        and bool(diff_measurement.result.get("available"))
        and before.format.sample_rate == subject.format.sample_rate
    )
    mode = "compare-change" if (identical_cmp or diff_cmp) else "subject-continuity"
    zero_rho = round(min(spectral_threshold_db, erb_threshold_db), 3)
    sr_cmp, a_base, b_base, ov_frames = 0, 0, 0, 0
    rms_windows: list[tuple[float, float, float]] = []
    if diff_cmp and before is not None and diff_measurement is not None:
        sr_cmp = before.format.sample_rate
        lag_frames = round(float(diff_measurement.result.get("lag_s", 0.0)) * sr_cmp)
        a_base, b_base = (0, lag_frames) if lag_frames >= 0 else (-lag_frames, 0)
        ov_frames = min(before.format.frames - a_base, subject.format.frames - b_base)
    elif mode == "subject-continuity":
        sr = subject.format.sample_rate
        win, hop = max(1, int(0.2 * sr)), max(1, int(0.1 * sr))
        n_win = max(0, (subject.format.frames - win) // hop + 1)
        per_block = max(1, (int(10 * sr) - win) // hop)
        for base in range(0, n_win, per_block):
            lo = base * hop
            hi = min(subject.format.frames, (base + per_block - 1) * hop + win)
            arr = _read_frames(Path(subject.path), lo, hi - lo).mean(axis=1)
            cnt = max(0, (arr.size - win) // hop + 1)
            if cnt == 0:
                continue
            fr = np.lib.stride_tricks.sliding_window_view(arr, win)[::hop][:cnt]
            rms_db = 10.0 * np.log10(np.maximum(np.mean(fr**2, axis=1), 1e-12))
            for wi in range(cnt):
                t0 = (lo + wi * hop) / sr
                rms_windows.append((round(t0, 3), round(t0 + win / sr, 3), round(float(rms_db[wi]), 2)))

    results: list[dict[str, Any]] = []
    for prot in protections:
        if not prot.loci:
            results.append(
                {
                    "id": prot.id,
                    "mode": mode,
                    "loci_monitored": 0,
                    "satisfied": None,
                    "robustness_db": None,
                    "note": "no time loci specified in brief",
                }
            )
            continue
        reports: list[dict[str, Any]] = []
        for loc in prot.loci:
            base_rep: dict[str, Any] = {"start": loc.start, "end": loc.end, "voice": loc.voice}
            if identical_cmp:
                s_stl = {
                    "satisfied": True,
                    "robustness": round(spectral_threshold_db, 3),
                    "worst_t": loc.start,
                    "worst_value": 0.0,
                    "samples": 1,
                }
                e_stl = {**s_stl, "robustness": round(erb_threshold_db, 3)}
                reports.append(
                    {
                        **base_rep,
                        "satisfied": True,
                        "robustness_db": zero_rho,
                        "spectral_stl": s_stl,
                        "erb_stl": e_stl,
                    }
                )
            elif diff_cmp and before is not None:
                pad_f = int(_SPECTRAL_WINDOW_S * sr_cmp)
                rel_lo = max(0, round(loc.start * sr_cmp) - a_base - pad_f)
                rel_hi = min(ov_frames, round(loc.end * sr_cmp) - a_base + pad_f)
                span_f = max(0, rel_hi - rel_lo)
                spec_w: list[tuple[float, float, float]] = []
                erb_w: list[tuple[float, float, float]] = []
                if span_f >= 16:
                    dist_l, erb_l, _, _, ws_l, we_l = _spectral_and_erb_distances(
                        Path(before.path),
                        Path(subject.path),
                        a_base + rel_lo,
                        b_base + rel_lo,
                        span_f,
                        sr_cmp,
                    )
                    spec_w = [
                        (float(ws_l[i]), float(we_l[i]), float(dist_l[i])) for i in range(int(dist_l.size))
                    ]
                    erb_w = [
                        (float(ws_l[i]), float(we_l[i]), float(erb_l[i])) for i in range(int(erb_l.size))
                    ]
                s_res = stl_robustness(spec_w, loc.start, loc.end, spectral_threshold_db, upper_bound=True)
                e_res = stl_robustness(erb_w, loc.start, loc.end, erb_threshold_db, upper_bound=True)
                s_rho, e_rho = s_res["robustness"], e_res["robustness"]
                worst = (
                    round(min(float(s_rho), float(e_rho)), 3)
                    if (s_rho is not None and e_rho is not None)
                    else None
                )
                reports.append(
                    {
                        **base_rep,
                        "satisfied": bool(s_res["satisfied"] and e_res["satisfied"]),
                        "robustness_db": worst,
                        "spectral_stl": s_res,
                        "erb_stl": e_res,
                    }
                )
            else:
                c_stl = stl_robustness(
                    rms_windows, loc.start, loc.end, continuity_floor_dbfs, upper_bound=False
                )
                reports.append(
                    {
                        **base_rep,
                        "satisfied": bool(c_stl["satisfied"]),
                        "robustness_db": c_stl["robustness"],
                        "continuity_stl": c_stl,
                    }
                )
        rhos = [float(r["robustness_db"]) for r in reports if r["robustness_db"] is not None]
        results.append(
            {
                "id": prot.id,
                "mode": mode,
                "loci_monitored": len(reports),
                "satisfied": all(bool(r["satisfied"]) for r in reports),
                "robustness_db": round(min(rhos), 3) if rhos else None,
                "loci": reports,
            }
        )
    inps = (before.label, subject.label) if before is not None else (subject.label,)
    return Measurement(
        id="stl-protect",
        kind="stl-protect",
        inputs=inps,
        method=METHOD,
        params={
            "spectral_threshold_db": spectral_threshold_db,
            "erb_threshold_db": erb_threshold_db,
            "continuity_floor_dbfs": continuity_floor_dbfs,
        },
        result={"protections": results},
    )


def _pair_erb_energy_diff(a_mono: npt.NDArray[Any], b_mono: npt.NDArray[Any], sr: int) -> float:
    """Fast scalar ERB-weighted perceptual difference energy between equal-length mono arrays."""
    n = min(a_mono.size, b_mono.size)
    win = min(n, max(256, int(0.2 * sr)))
    hop = max(128, win // 2)
    ma = _stft_mag(a_mono[:n], win, hop) ** 2
    mb = _stft_mag(b_mono[:n], win, hop) ** 2
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    eb, _, _ = _erb_filterbank(freqs, sr)
    la = 10.0 * np.log10(np.maximum(_band_sums(ma, eb[:-1], eb[1:]), 1e-18))
    lb = 10.0 * np.log10(np.maximum(_band_sums(mb, eb[:-1], eb[1:]), 1e-18))
    top = np.maximum(la.max(axis=1, keepdims=True), lb.max(axis=1, keepdims=True))
    act = np.maximum(la, lb) > (top - 45.0)
    excess = np.where(act, np.maximum(0.0, np.abs(lb - la) - 1.0), 0.0)
    return float(np.sum(excess**2))


def delta_debug_stems(
    mix_a: Input,
    mix_b: Input,
    stem_pairs: Sequence[tuple[str, Input, Input]],
) -> Measurement:
    """Gray-box Zeller ddmin Delta Debugging over paired stems/buses to isolate minimal culprit subset."""
    if not stem_pairs:
        raise AudioError("delta_debug_stems requires at least one stem pair")
    sr = mix_a.format.sample_rate
    if any(sa.format.sample_rate != sr or sb.format.sample_rate != sr for _, sa, sb in stem_pairs):
        raise AudioError("all stems must match mix sample rate")
    max_frames = min(
        mix_a.format.frames,
        mix_b.format.frames,
        min(min(sa.format.frames, sb.format.frames) for _, sa, sb in stem_pairs),
        int(60.0 * sr),
    )
    names = [name for name, _, _ in stem_pairs]
    stems_a = [_read_frames(Path(sa.path), 0, max_frames) for _, sa, _ in stem_pairs]
    stems_b = [_read_frames(Path(sb.path), 0, max_frames) for _, _, sb in stem_pairs]
    base_mix_a = sum(s.mean(axis=1) for s in stems_a)
    base_mix_b = sum(s.mean(axis=1) for s in stems_b)
    assert isinstance(base_mix_a, np.ndarray) and isinstance(base_mix_b, np.ndarray)
    deltas_mono = [sb.mean(axis=1) - sa.mean(axis=1) for sa, sb in zip(stems_a, stems_b, strict=True)]
    full_diff_e = _pair_erb_energy_diff(base_mix_a, base_mix_b, sr)

    # Unexplained master-bus residual after fitting scalar linear bus gain
    actual_a = _read_frames(Path(mix_a.path), 0, max_frames).mean(axis=1)
    actual_b = _read_frames(Path(mix_b.path), 0, max_frames).mean(axis=1)
    actual_diff = actual_b - actual_a
    stem_sum_diff = base_mix_b - base_mix_a
    denom_bus = float(np.dot(stem_sum_diff, stem_sum_diff))
    bus_gain = max(0.0, float(np.dot(actual_diff, stem_sum_diff)) / denom_bus) if denom_bus > 1e-24 else 1.0
    unexplained_pwr = float(np.mean((actual_diff - bus_gain * stem_sum_diff) ** 2))
    total_diff_pwr = max(float(np.mean(actual_diff**2)), 1e-30)
    unexplained_db = round(10.0 * float(np.log10(max(unexplained_pwr, 1e-30) / total_diff_pwr)), 1)

    eval_count = [0]
    cache_scores: dict[frozenset[int], bool] = {}

    def reproduces(subset: Sequence[int]) -> bool:
        key = frozenset(subset)
        if key in cache_scores:
            return cache_scores[key]
        eval_count[0] += 1
        if not subset or full_diff_e <= 1e-9:
            cache_scores[key] = False
            return False
        hybrid = base_mix_a + sum(deltas_mono[i] for i in subset)
        score = _pair_erb_energy_diff(base_mix_a, hybrid, sr)
        hit = score >= 0.85 * full_diff_e
        cache_scores[key] = hit
        return hit

    # Zeller's ddmin algorithm for 1-minimal culprit subset
    culprits = list(range(len(names)))
    if full_diff_e <= 1e-9:
        culprits = []
    else:
        n_parts = 2
        while len(culprits) >= 2:
            chunk = max(1, (len(culprits) + n_parts - 1) // n_parts)
            parts = [culprits[i : i + chunk] for i in range(0, len(culprits), chunk)]
            reduced = False
            for part in parts:
                if reproduces(part):
                    culprits = part
                    n_parts = 2
                    reduced = True
                    break
            if reduced:
                continue
            for part in parts:
                comp = [idx for idx in culprits if idx not in part]
                if comp and reproduces(comp):
                    culprits = comp
                    n_parts = max(n_parts - 1, 2)
                    reduced = True
                    break
            if not reduced:
                if n_parts >= len(culprits):
                    break
                n_parts = min(len(culprits), n_parts * 2)

    unchanged = [
        names[i]
        for i in range(len(names))
        if i not in culprits and float(np.sqrt(np.mean(deltas_mono[i] ** 2))) < 1e-4
    ]
    per_stem: dict[str, Any] = {}
    for i in culprits:
        stem_diff = signal_difference(stem_pairs[i][1], stem_pairs[i][2])
        per_stem[names[i]] = {
            "lag_s": stem_diff.result.get("lag_s", 0.0),
            "diagnoses": stem_diff.result.get("diagnoses", []),
            "regions": stem_diff.result.get("regions", []),
            "max_erb_margin_db": stem_diff.result.get("erb", {}).get("max_margin_db", 0.0),
        }

    return Measurement(
        id="stem-delta-debug",
        kind="stem-delta-debug",
        inputs=(mix_a.label, mix_b.label),
        method=METHOD,
        params={"stems": names},
        result={
            "stems_tested": names,
            "culprit_stems": [names[i] for i in culprits],
            "unchanged_stems": unchanged,
            "ddmin_evaluations": eval_count[0],
            "bus_gain_fit": round(bus_gain, 4),
            "residual_bus_unexplained_db": unexplained_db,
            "per_stem_diagnosis": per_stem,
        },
    )


_DESCRIBE_KINDS = ("level", "spectrum", "stereo", "onsets")


def describe(inp: Input, focus: tuple[float, float] | None, kinds: Sequence[str]) -> list[Measurement]:
    """Deterministic measurements over a focus span (original time base)."""
    start_frame, frames = _focus_frames(inp, focus)
    data = _read_frames(Path(inp.path), start_frame, frames)
    base_s = start_frame / inp.format.sample_rate
    profile = (
        _profile_arrays(data, inp.format.sample_rate, base_s)
        if any(k in ("spectrum", "onsets") for k in kinds)
        else {}
    )
    out = []
    for kind in kinds:
        if kind not in _DESCRIBE_KINDS:
            raise AudioError(f"unknown measure kind: {kind}")
        if kind == "level":
            result = _level(data, inp.format.sample_rate, base_s)
        elif kind == "spectrum":
            result = _spectrum(data, inp.format.sample_rate, base_s)
            if profile.get("available"):
                for k in (
                    "register_levels_db",
                    "band_level_db",
                    "band_modulation_db",
                    "band_voice_clarity",
                    "stationary_resonance",
                    "tuning_and_beating",
                ):
                    result[k] = profile[k]
        elif kind == "stereo":
            result = _stereo(data, inp.format.sample_rate, base_s)
        else:
            result = _onsets(data, inp.format.sample_rate, base_s)
            if profile.get("available"):
                for k in ("opening_attack_rise_ms", "coarse_register_entries_s", "onsets_with_peaks"):
                    result[k] = profile[k]
        out.append(
            Measurement(
                id=kind,
                kind=kind,
                inputs=(inp.label,),
                method=METHOD,
                params={
                    "focus": [
                        round(start_frame / inp.format.sample_rate, 3),
                        round(frames / inp.format.sample_rate, 3),
                    ]
                    if focus is not None
                    else None
                },
                result=result,
            )
        )
    return out


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_VISUAL_REF_HZS: tuple[int, ...] = (40, 80, 160, 320, 640, 1280, 2560, 5120)
_INFERNO_ANCHORS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 4),
    (16, 7, 46),
    (43, 11, 87),
    (75, 12, 107),
    (106, 23, 110),
    (136, 34, 106),
    (165, 44, 96),
    (192, 58, 81),
    (215, 75, 63),
    (233, 97, 43),
    (245, 125, 21),
    (251, 155, 6),
    (250, 187, 24),
    (244, 219, 76),
    (242, 244, 130),
    (252, 255, 164),
)
_BITMAP_GLYPHS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("0", ("111", "101", "101", "101", "111")),
    ("1", ("010", "110", "010", "010", "111")),
    ("2", ("111", "001", "111", "100", "111")),
    ("3", ("111", "001", "111", "001", "111")),
    ("4", ("101", "101", "111", "001", "001")),
    ("5", ("111", "100", "111", "001", "111")),
    ("6", ("111", "100", "111", "101", "111")),
    ("7", ("111", "001", "010", "010", "010")),
    ("8", ("111", "101", "111", "101", "111")),
    ("9", ("111", "101", "111", "001", "111")),
    (".", ("000", "000", "000", "000", "010")),
    ("k", ("100", "101", "110", "101", "101")),
    ("s", ("000", "111", "110", "001", "111")),
    ("H", ("101", "101", "111", "101", "101")),
    ("z", ("000", "111", "010", "100", "111")),
    (" ", ("000", "000", "000", "000", "000")),
)


def _inferno_lut() -> npt.NDArray[np.uint8]:
    anchors = np.asarray(_INFERNO_ANCHORS, dtype=np.float64)
    x_anc = np.linspace(0.0, 255.0, anchors.shape[0])
    x_out = np.arange(256, dtype=np.float64)
    cols = [np.interp(x_out, x_anc, anchors[:, c]) for c in range(3)]
    return np.asarray(np.clip(np.round(np.stack(cols, axis=1)), 0, 255), dtype=np.uint8)


def _encode_png_rgb(rgb: npt.NDArray[np.uint8]) -> bytes:
    """RFC 2083 8-bit RGB PNG encoder using stdlib struct and zlib."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise AudioError("visual probe image must be an (H, W, 3) uint8 RGB array")
    h, w, _ = rgb.shape
    if h <= 0 or w <= 0:
        raise AudioError("visual probe image dimensions must be positive")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    contig = np.ascontiguousarray(rgb, dtype=np.uint8).reshape(h, w * 3)
    filtered = np.empty((h, w * 3 + 1), dtype=np.uint8)
    filtered[:, 0] = 0
    filtered[:, 1:] = contig
    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(filtered.tobytes(), level=6)
    return _PNG_MAGIC + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _read_png_dimensions(path: Path) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if len(raw) < 33 or raw[:8] != _PNG_MAGIC:
        return None
    pos = 8
    width = 0
    height = 0
    seen_ihdr = False
    seen_idat = False
    while pos + 12 <= len(raw):
        length = struct.unpack("!I", raw[pos : pos + 4])[0]
        tag = raw[pos + 4 : pos + 8]
        data_end = pos + 8 + length
        crc_end = data_end + 4
        if crc_end > len(raw):
            return None
        chunk_data = raw[pos + 8 : data_end]
        crc_expected = struct.unpack("!I", raw[data_end:crc_end])[0]
        if (zlib.crc32(tag + chunk_data) & 0xFFFFFFFF) != crc_expected:
            return None
        pos = crc_end
        if not seen_ihdr:
            if tag != b"IHDR" or length != 13:
                return None
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                "!IIBBBBB", chunk_data
            )
            if width <= 0 or height <= 0 or (bit_depth, color_type, comp, filt, interlace) != (8, 2, 0, 0, 0):
                return None
            seen_ihdr = True
        elif tag == b"IDAT":
            if length > 0:
                seen_idat = True
        elif tag == b"IEND":
            if length != 0 or pos != len(raw) or not seen_idat:
                return None
            return int(width), int(height)
    return None


def _draw_bitmap_text(
    canvas: npt.NDArray[np.uint8],
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int] = (230, 235, 240),
    scale: int = 2,
) -> None:
    h, w, _ = canvas.shape
    glyphs = dict(_BITMAP_GLYPHS)
    cx = x
    for ch in text:
        glyph = glyphs.get(ch)
        if glyph is None:
            cx += 4 * scale
            continue
        for r, row in enumerate(glyph):
            for c, bit in enumerate(row):
                if bit == "1":
                    y0, y1 = y + r * scale, y + (r + 1) * scale
                    x0, x1 = cx + c * scale, cx + (c + 1) * scale
                    if y0 >= 0 and y1 <= h and x0 >= 0 and x1 <= w:
                        canvas[y0:y1, x0:x1] = color
        cx += 4 * scale


def _annotate_spec_canvas(
    spec_rgb: npt.NDArray[np.uint8],
    *,
    f_min: float,
    f_max: float,
    offset_s: float,
    dur_s: float,
) -> npt.NDArray[np.uint8]:
    left_pad, bot_pad = 68, 28
    h, w, _ = spec_rgb.shape
    canvas = np.full((h + bot_pad, w + left_pad, 3), 14, dtype=np.uint8)
    canvas[:h, left_pad:] = spec_rgb
    log_min = math.log2(f_min)
    log_span = math.log2(f_max) - log_min
    if log_span > 0.0:
        for hz in _VISUAL_REF_HZS:
            if f_min <= hz <= f_max:
                frac = (math.log2(hz) - log_min) / log_span
                row = round((1.0 - frac) * (h - 1))
                for x in range(left_pad, left_pad + w, 8):
                    x_hi = min(left_pad + w, x + 3)
                    canvas[row, x:x_hi] = np.clip(canvas[row, x:x_hi].astype(np.int16) + 55, 0, 255).astype(
                        np.uint8
                    )
                canvas[row, left_pad - 5 : left_pad] = (210, 220, 230)
                label = f"{hz}" if hz < 1000 else f"{hz / 1000:.1f}k"
                _draw_bitmap_text(canvas, 6, max(2, row - 5), label, color=(225, 232, 240), scale=2)
    if dur_s <= 1.2:
        step_s = 0.2 if dur_s <= 0.6 else 0.5
    elif dur_s <= 13.0:
        step_s = 1.0
    elif dur_s <= 26.0:
        step_s = 2.0
    else:
        step_s = 5.0
    t_tick = math.ceil((offset_s - 1e-9) / step_s) * step_s
    t_end = offset_s + dur_s + 1e-6
    while t_tick <= t_end:
        col = left_pad + round((t_tick - offset_s) / max(dur_s, 1e-6) * (w - 1))
        if left_pad <= col < left_pad + w:
            canvas[h : h + 5, col] = (210, 220, 230)
            tick_label = f"{round(t_tick)}s" if step_s >= 1.0 else f"{t_tick:.1f}s"
            label_w = max(0, len(tick_label) * 8 - 2)
            tick_x = min(left_pad + w - label_w - 2, max(left_pad, col - label_w // 2))
            _draw_bitmap_text(canvas, tick_x, h + 9, tick_label, color=(225, 232, 240), scale=2)
        t_tick += step_s
    return canvas


def _visual_stft_mag(y: npt.NDArray[np.float64], n_fft: int, hop: int) -> npt.NDArray[np.float64]:
    """Centered Hann STFT magnitude normalized by window sum for cross-resolution amplitude match."""
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)
    pad = n_fft // 2
    if y.size > pad:
        yp = np.asarray(np.pad(y, (pad, pad), mode="reflect"), dtype=np.float64)
    else:
        yp = np.asarray(np.pad(y, (pad, pad), mode="constant"), dtype=np.float64)
    n_frames = max(1, 1 + (yp.size - n_fft) // hop)
    if yp.size < n_fft:
        yp = np.pad(yp, (0, n_fft - yp.size), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(yp, n_fft)[::hop][:n_frames]
    scale = 2.0 / max(float(np.sum(win)), 1e-12)
    n_bins = n_fft // 2 + 1
    out = np.empty((n_bins, n_frames), dtype=np.float64)
    for i0 in range(0, n_frames, 256):
        i1 = min(n_frames, i0 + 256)
        chunk = np.abs(np.fft.rfft(frames[i0:i1] * win[None, :], n=n_fft, axis=1)) * scale
        out[:, i0:i1] = chunk.T
    return out


def _fft_resample_exact(blk: npt.NDArray[np.float64], n_out: int, taper: int = 0) -> npt.NDArray[np.float64]:
    """Bandlimited FFT resampling of one block onto exactly n_out samples spanning the same duration.

    The outer `taper` samples on each side get a raised-cosine fade so the block's circular
    wrap-around is continuous, keeping Gibbs ringing out of the untapered interior.
    """
    n_in = int(blk.size)
    if taper > 0 and n_in > 2 * taper:
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(taper, dtype=np.float64) + 0.5) / taper)
        blk = np.array(blk, dtype=np.float64)
        blk[:taper] *= ramp
        blk[-taper:] *= ramp[::-1]
    spec = np.fft.rfft(blk, n=n_in)
    keep = n_out // 2 + 1
    spec_out = np.zeros(keep, dtype=np.complex128)
    m = min(keep, int(spec.size))
    spec_out[:m] = spec[:m]
    if n_out < n_in and n_out % 2 == 0:
        spec_out[-1] = 0.0
    elif n_out > n_in and n_in % 2 == 0:
        spec_out[n_in // 2] *= 0.5
    return np.asarray(np.fft.irfft(spec_out * (n_out / n_in), n=n_out), dtype=np.float64)


def _edge_pad(seg: npt.NDArray[np.float64], left: int, right: int) -> npt.NDArray[np.float64]:
    if left <= 0 and right <= 0:
        return seg
    pads = (max(0, left), max(0, right))
    if seg.size > max(pads):
        return np.asarray(np.pad(seg, pads, mode="reflect", reflect_type="odd"), dtype=np.float64)
    return np.asarray(np.pad(seg, pads, mode="constant"), dtype=np.float64)


def _resample_bandlimited(x: npt.NDArray[np.float64], sr_in: int, sr_out: int) -> npt.NDArray[np.float64]:
    """Zero-phase FFT bandlimited resampling; output sample k sits exactly at time k / sr_out.

    Every FFT block spans a whole number of q = sr_in / gcd input samples, so block
    boundaries and padding map onto integer output sample positions without drift.
    """
    if sr_in == sr_out or x.size == 0:
        return x
    n_in = int(x.size)
    n_out = max(1, round(n_in * sr_out / sr_in))
    g = math.gcd(sr_in, sr_out)
    p = sr_out // g
    q = sr_in // g
    pad_in = q * max(1, -(-4096 // q))
    pad_out = pad_in // q * p
    if n_in > 1_500_000 and q <= 4096 and p <= 4096:
        step_in = q * max(1, 65536 // q)
        step_out = step_in // q * p
        blk_in = step_in + 2 * pad_in
        blk_out = blk_in // q * p
        out = np.empty(n_out, dtype=np.float64)
        pos_in = 0
        pos_out = 0
        while pos_out < n_out:
            lo = pos_in - pad_in
            hi = pos_in + step_in + pad_in
            blk = _edge_pad(x[max(0, lo) : min(n_in, hi)], max(0, -lo), max(0, hi - n_in))
            y_blk = _fft_resample_exact(blk, blk_out, taper=pad_in)
            take = min(step_out, n_out - pos_out)
            out[pos_out : pos_out + take] = y_blk[pad_out : pad_out + take]
            pos_in += step_in
            pos_out += take
        return out
    right = pad_in + (-(n_in + 2 * pad_in)) % q
    xp = _edge_pad(np.asarray(x, dtype=np.float64), pad_in, right)
    yp = _fft_resample_exact(xp, int(xp.size) // q * p, taper=pad_in)
    cropped = yp[pad_out : pad_out + n_out]
    if cropped.size < n_out:
        cropped = np.pad(cropped, (0, n_out - cropped.size), mode="edge")
    return np.asarray(cropped, dtype=np.float64)


def _visual_analysis_sr(sr: int, f_max: float) -> int:
    """Upper-bounded analysis rate >= 2.5 * f_max for uniform physical windows and fast STFT."""
    sr_cap = max(16000, math.ceil(f_max * 2.5 / 1000.0) * 1000)
    return min(sr, sr_cap)


def _pool_columns(
    arr: npt.NDArray[np.float64], target_width: int, *, signed: bool = False
) -> npt.NDArray[np.float64]:
    """Pool time frames to target_width columns (unsigned max or largest-magnitude signed peak)."""
    n_frames = int(arr.shape[1])
    if n_frames == target_width:
        return arr
    if n_frames == 1:
        return np.repeat(arr, target_width, axis=1)
    if n_frames < target_width:
        t_pos = np.linspace(0.0, float(n_frames - 1), target_width)
        t0 = np.minimum(t_pos.astype(np.int64), n_frames - 2)
        tf = (t_pos - t0)[None, :]
        return np.asarray((1.0 - tf) * arr[:, t0] + tf * arr[:, t0 + 1], dtype=np.float64)
    edges = np.linspace(0, n_frames, target_width + 1, dtype=np.int64)
    starts, ends = edges[:-1], np.maximum(edges[:-1] + 1, edges[1:])
    n_rows = int(arr.shape[0])
    row_idx = np.arange(n_rows)
    out = np.empty((n_rows, target_width), dtype=np.float64)
    for col in range(target_width):
        seg = arr[:, starts[col] : ends[col]]
        out[:, col] = seg[row_idx, np.argmax(np.abs(seg), axis=1)] if signed else np.max(seg, axis=1)
    return out


def _dual_res_log_mag_frames(
    y: npt.NDArray[np.float64],
    sr: int,
    *,
    f_min: float = 25.0,
    f_max: float = 6400.0,
    n_log_bins: int = 576,
    target_width: int = 1024,
    analysis_sr: int | None = None,
    hop_override: int | None = None,
    n_hi_override: int | None = None,
) -> tuple[npt.NDArray[np.float64], float]:
    """Continuous-overlap dual-window Hann STFT RMS-channel magnitude on a log-frequency grid."""
    if y.size == 0 or sr <= 0:
        raise AudioError("visual probe requires non-empty audio and positive sample rate")
    if not (0.0 < f_min < f_max):
        raise AudioError(f"invalid visual probe frequency range: {f_min}-{f_max} Hz")
    if n_log_bins < 2 or target_width < 2:
        raise AudioError("visual probe grid dimensions must be at least 2x2")
    arr = np.asarray(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_orig = int(arr.shape[0])
    dur_s = n_orig / sr
    sr_ana = _visual_analysis_sr(sr, f_max) if analysis_sr is None else analysis_sr
    n_ch = int(arr.shape[1])
    channels = [_resample_bandlimited(arr[:, c], sr, sr_ana) for c in range(n_ch)]
    n_samples = min(int(ch.size) for ch in channels)
    channels = [ch[:n_samples] for ch in channels]

    # Physical window lengths: ~64 ms high-res and ~256 ms low-res, hop <= n_hi // 4 (75%+ overlap)
    n_hi = (
        1 << max(8, round(math.log2(max(256.0, 0.064 * sr_ana))))
        if n_hi_override is None
        else max(2, n_hi_override)
    )
    n_lo = n_hi * 4
    max_safe_hop = max(1, n_hi // 4)
    raw_hop = max(1, n_samples // target_width)
    hop = min(max_safe_hop, raw_hop) if hop_override is None else max(1, hop_override)

    pow_lo: npt.NDArray[np.float64] | None = None
    pow_hi: npt.NDArray[np.float64] | None = None
    for ch in channels:
        ml = _visual_stft_mag(ch, n_fft=n_lo, hop=hop)
        mh = _visual_stft_mag(ch, n_fft=n_hi, hop=hop)
        nf = min(int(ml.shape[1]), int(mh.shape[1]))
        ml2 = ml[:, :nf] ** 2
        mh2 = mh[:, :nf] ** 2
        if pow_lo is None or pow_hi is None:
            pow_lo = ml2
            pow_hi = mh2
        else:
            nf_common = min(int(pow_lo.shape[1]), nf)
            pow_lo = pow_lo[:, :nf_common] + ml2[:, :nf_common]
            pow_hi = pow_hi[:, :nf_common] + mh2[:, :nf_common]
    assert pow_lo is not None and pow_hi is not None
    mag_lo = np.sqrt(pow_lo / n_ch)
    mag_hi = np.sqrt(pow_hi / n_ch)

    log_freqs = np.geomspace(f_min, f_max, n_log_bins)
    f_lo = np.fft.rfftfreq(n_lo, d=1.0 / sr_ana)
    f_hi = np.fft.rfftfreq(n_hi, d=1.0 / sr_ana)

    def _interp_freq(mag: npt.NDArray[np.float64], freqs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        df = float(freqs[1] - freqs[0])
        max_idx = freqs.size - 2
        pos = np.clip(log_freqs / df, 0.0, float(freqs.size - 1))
        i0 = np.minimum(pos.astype(np.int64), max_idx)
        frac = (pos - i0)[:, None]
        interp = (1.0 - frac) * mag[i0, :] + frac * mag[i0 + 1, :]
        nyq_mask = (log_freqs <= float(freqs[-1]))[:, None]
        return np.asarray(np.where(nyq_mask, interp, 0.0), dtype=np.float64)

    spec_lo = _interp_freq(mag_lo, f_lo)
    spec_hi = _interp_freq(mag_hi, f_hi)

    # Log-frequency linear blend from 180 Hz (lo-res) to 340 Hz (hi-res)
    w_hi = np.clip(
        (np.log2(log_freqs) - math.log2(180.0)) / (math.log2(340.0) - math.log2(180.0)),
        0.0,
        1.0,
    )[:, None]
    spec = np.asarray((1.0 - w_hi) * spec_lo + w_hi * spec_hi, dtype=np.float64)
    return spec, dur_s


def _dual_res_log_mag(
    y: npt.NDArray[np.float64],
    sr: int,
    *,
    f_min: float = 25.0,
    f_max: float = 6400.0,
    n_log_bins: int = 576,
    target_width: int = 1024,
    analysis_sr: int | None = None,
) -> tuple[npt.NDArray[np.float64], float]:
    """Dual-window Hann STFT RMS-channel magnitude pooled onto target_width columns."""
    frames, dur_s = _dual_res_log_mag_frames(
        y,
        sr,
        f_min=f_min,
        f_max=f_max,
        n_log_bins=n_log_bins,
        target_width=target_width,
        analysis_sr=analysis_sr,
    )
    return _pool_columns(frames, target_width), dur_s


def _dual_res_log_spec(
    y: npt.NDArray[np.float64],
    sr: int,
    *,
    f_min: float = 25.0,
    f_max: float = 6400.0,
    n_log_bins: int = 576,
    target_width: int = 1024,
) -> tuple[npt.NDArray[np.float64], float]:
    """Dual-window log-frequency spectrogram in dB relative to peak."""
    spec, dur_s = _dual_res_log_mag(
        y, sr, f_min=f_min, f_max=f_max, n_log_bins=n_log_bins, target_width=target_width
    )
    peak = float(np.max(spec))
    if peak <= 1e-9:
        return np.full_like(spec, -120.0), dur_s
    db = np.asarray(20.0 * np.log10(np.maximum(spec, 1e-12) / peak), dtype=np.float64)
    return db, dur_s


def _visual_probe_measurement(
    inputs: tuple[str, ...],
    method: str,
    probe_type: str,
    target: Path,
    dims: tuple[int, int],
    *,
    f_min: float,
    f_max: float,
    offset_s: float,
    dur_s: float,
    lag_s: float | None = None,
) -> Measurement:
    common: dict[str, object] = {
        "probe_type": probe_type,
        "f_min_hz": round(f_min, 2),
        "f_max_hz": round(f_max, 2),
        "offset_s": round(offset_s, 3),
        "duration_s": round(dur_s, 3),
    }
    if lag_s is not None:
        common["lag_s"] = round(lag_s, 4)
    return Measurement(
        id="m0",
        kind="visual-probe",
        inputs=inputs,
        method=method,
        params=common,
        result={
            "probe_type": probe_type,
            "path": str(target),
            "sha256": _file_sha256(target),
            "format": "png",
            "width": dims[0],
            "height": dims[1],
            **{k: v for k, v in common.items() if k != "probe_type"},
        },
    )


def diagnostic_visual_spec(
    inp: Input,
    span: tuple[float, float] | None,
    cache_dir: str | Path,
    *,
    f_min: float = 25.0,
    f_max: float = 6400.0,
    target_width: int = 1024,
    n_log_bins: int = 576,
    max_duration_s: float = 60.0,
) -> Measurement:
    """Render an annotated dual-resolution log-frequency spectrogram PNG into cache/derived."""
    cache = Path(cache_dir)
    source = _verify_input(inp)
    if max_duration_s <= 0.0:
        raise AudioError("visual spec max_duration_s must be positive")
    if n_log_bins < 2 or target_width < 2:
        raise AudioError("visual spec grid dimensions must be at least 2x2")
    sr = inp.format.sample_rate
    if span is None:
        start_frame, frames = 0, inp.format.frames
    else:
        start_frame = min(inp.format.frames, round(max(0.0, span[0]) * sr))
        end_frame = min(inp.format.frames, round(min(inp.format.duration_s, span[1]) * sr))
        frames = max(0, end_frame - start_frame)
    frames = min(frames, max(1, round(max_duration_s * sr)))
    if frames <= 0:
        raise AudioError(f"visual spec span empty on {inp.label}")
    f_max_eff = min(f_max, sr * 0.5)
    if f_max_eff <= f_min * 1.1:
        raise AudioError(f"sample rate {sr} Hz too low for visual spec range {f_min}-{f_max} Hz")
    offset_s, dur_s = start_frame / sr, frames / sr
    param_key = (
        f"spec:v2:{start_frame}:{frames}:{f_min:.2f}:{f_max_eff:.2f}:{n_log_bins}:{target_width}".encode()
    )
    target = cache / "derived" / f"{inp.sha256}-spec-{hashlib.sha256(param_key).hexdigest()[:16]}.png"
    dims = _read_png_dimensions(target)
    if dims is None:
        raw_frames = _read_frames(source, start_frame, frames)
        db, dur_s = _dual_res_log_spec(
            raw_frames, sr, f_min=f_min, f_max=f_max_eff, n_log_bins=n_log_bins, target_width=target_width
        )
        norm = np.clip((db - (-72.0)) / 72.0, 0.0, 1.0)
        idx = np.clip(np.round(norm[::-1, :] * 255.0), 0, 255).astype(np.uint8)
        canvas = _annotate_spec_canvas(
            _inferno_lut()[idx], f_min=f_min, f_max=f_max_eff, offset_s=offset_s, dur_s=dur_s
        )
        _write_derived(target, source, 0, 0, sr, 1, "PNG", cache, raw_bytes=_encode_png_rgb(canvas))
        dims = (int(canvas.shape[1]), int(canvas.shape[0]))
    return _visual_probe_measurement(
        (inp.label,),
        "dual-stft-log-spec-v1",
        "SPEC",
        target,
        dims,
        f_min=f_min,
        f_max=f_max_eff,
        offset_s=offset_s,
        dur_s=dur_s,
    )


def _aligned_diff_frames(
    sides: tuple[tuple[Path, int, int, float, int, int, int], tuple[Path, int, int, float, int, int, int]],
    *,
    dur_s: float,
    f_min: float,
    f_max: float,
    n_log_bins: int,
    target_width: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """STFT frames of two inputs centred on identical physical instants t_side + k * hop.

    Each side is (path, sr, total_frames, t_side_s, analysis_sr, hop, n_hi) with matched hop_s
    and win_s. Reads real neighbouring context, applies a Nyquist-headroom raised-cosine fade
    (2-16 ms at recording boundaries, up to 64 ms inside context), and zero-guards z hops.
    """
    hop_s = sides[0][5] / sides[0][4]
    win_s = sides[0][6] / sides[0][4]
    n_span = math.floor(dur_s / hop_s + 1e-9) + 1
    want = math.ceil((2.0 * win_s + 0.064) / hop_s)
    c_lo = min(want, *(math.floor(t / hop_s + 1e-9) for _, _, _, t, _, _, _ in sides))
    c_hi = max(
        0,
        min(want, *(math.floor(((n - 1) / sr - t - dur_s) / hop_s + 1e-9) for _, sr, n, t, _, _, _ in sides)),
    )
    z = math.ceil(2.0 * win_s / hop_s)
    headroom_hz = max(62.5, 0.5 * min(sides[0][4], sides[1][4]) - f_max)
    edge_s = min(0.016, max(0.002, 2.0 / headroom_hz))
    fade_lo_s = min(0.064, max(edge_s, c_lo * hop_s))
    fade_hi_s = min(0.064, max(edge_s, c_hi * hop_s))
    out: list[npt.NDArray[np.float64]] = []
    for src, sr, n_tot, t, sr_ana, hop, n_hi in sides:
        start = max(0, round((t - c_lo * hop_s) * sr))
        n_read = min(n_tot - start, round(((c_lo + c_hi) * hop_s + dur_s) * sr) + 1)
        raw = np.asarray(_read_frames(src, start, n_read), dtype=np.float64)
        if raw.ndim == 1:
            raw = raw[:, None]
        n_lo = min(round(fade_lo_s * sr), raw.shape[0] // 2)
        n_hi_fade = min(round(fade_hi_s * sr), raw.shape[0] // 2)
        if n_lo > 0:
            raw[:n_lo] *= (0.5 - 0.5 * np.cos(np.pi * np.arange(n_lo, dtype=np.float64) / n_lo))[:, None]
        if n_hi_fade > 0:
            ramp_hi = 0.5 - 0.5 * np.cos(np.pi * np.arange(n_hi_fade, dtype=np.float64) / n_hi_fade)
            raw[raw.shape[0] - n_hi_fade :] *= ramp_hi[::-1, None]
        pre = start - round((t - (c_lo + z) * hop_s) * sr)
        raw = np.pad(raw, ((pre, round(z * hop_s * sr) + 1), (0, 0)))
        frames, _ = _dual_res_log_mag_frames(
            raw,
            sr,
            f_min=f_min,
            f_max=f_max,
            n_log_bins=n_log_bins,
            target_width=target_width,
            analysis_sr=sr_ana,
            hop_override=hop,
            n_hi_override=n_hi,
        )
        out.append(frames[:, z + c_lo : z + c_lo + n_span])
    return out[0], out[1]


def diagnostic_visual_diff(
    inp_a: Input,
    inp_b: Input,
    span: tuple[float, float] | None,
    cache_dir: str | Path,
    *,
    lag_s: float = 0.0,
    f_min: float = 25.0,
    f_max: float = 6400.0,
    target_width: int = 1024,
    n_log_bins: int = 576,
    max_diff_db: float = 18.0,
    max_duration_s: float = 60.0,
) -> Measurement:
    """Render an annotated signed B-minus-A log-frequency difference spectrogram PNG."""
    cache = Path(cache_dir)
    src_a, src_b = _verify_input(inp_a), _verify_input(inp_b)
    if max_duration_s <= 0.0:
        raise AudioError("visual diff max_duration_s must be positive")
    if max_diff_db <= 0.0:
        raise AudioError("visual diff max_diff_db must be positive")
    if n_log_bins < 2 or target_width < 2:
        raise AudioError("visual diff grid dimensions must be at least 2x2")
    sr_a, sr_b = inp_a.format.sample_rate, inp_b.format.sample_rate
    g = math.gcd(sr_a, sr_b)
    t0 = max(0.0, -lag_s, span[0] if span is not None else 0.0)
    t1 = min(
        span[1] if span is not None else inp_a.format.duration_s,
        (inp_a.format.frames - 1) / sr_a,
        (inp_b.format.frames - 1) / sr_b - lag_s,
        t0 + max_duration_s,
    )
    if t1 <= t0:
        raise AudioError("visual diff span empty")
    dur_s = t1 - t0
    native = sr_a != sr_b and g >= 100
    w_units = max(4, round(0.064 * g))
    guard_hz = 4.0 * g / w_units if native else 0.0
    f_max_eff = min(f_max, sr_a * 0.5 - guard_hz, sr_b * 0.5 - guard_hz)
    if f_max_eff <= f_min * 1.1:
        raise AudioError(f"sample rate too low for visual diff range {f_min}-{f_max} Hz")
    if native:
        hop_units = max(1, min(w_units // 4, math.floor(dur_s * g + 1e-9) // target_width))
        ana_a = (sr_a, hop_units * (sr_a // g), w_units * (sr_a // g))
        ana_b = (sr_b, hop_units * (sr_b // g), w_units * (sr_b // g))
    else:
        sr_common = _visual_analysis_sr(min(sr_a, sr_b), f_max_eff)
        n_hi_c = 1 << max(8, round(math.log2(max(256.0, 0.064 * sr_common))))
        shared_hop = min(max(1, n_hi_c // 4), max(1, round(dur_s * sr_common) // target_width))
        ana_a = ana_b = (sr_common, shared_hop, n_hi_c)
    param_key = (
        f"spec_diff:v5:{sr_a}:{sr_b}:{t0:.9f}:{t1:.9f}:{lag_s:.9f}:"
        f"{f_min:.2f}:{f_max_eff:.2f}:{n_log_bins}:{target_width}:{max_diff_db:.1f}".encode()
    )
    param_hash = hashlib.sha256(param_key).hexdigest()[:16]
    target = cache / "derived" / f"{inp_a.sha256[:16]}_{inp_b.sha256[:16]}-spec_diff-{param_hash}.png"
    if target.resolve() == src_a.resolve():
        raise IdentityError(f"derived target equals source: {target}")
    dims = _read_png_dimensions(target)
    if dims is None:
        mag_a_f, mag_b_f = _aligned_diff_frames(
            (
                (src_a, sr_a, inp_a.format.frames, t0, *ana_a),
                (src_b, sr_b, inp_b.format.frames, t0 + lag_s, *ana_b),
            ),
            dur_s=dur_s,
            f_min=f_min,
            f_max=f_max_eff,
            n_log_bins=n_log_bins,
            target_width=target_width,
        )
        nf_common = min(int(mag_a_f.shape[1]), int(mag_b_f.shape[1]))
        mag_a_f, mag_b_f = mag_a_f[:, :nf_common], mag_b_f[:, :nf_common]
        ref = max(float(np.max(mag_a_f)), float(np.max(mag_b_f)))
        if ref <= 1e-9:
            diff = np.zeros((n_log_bins, target_width), dtype=np.float64)
        else:
            dba = 20.0 * np.log10(np.maximum(mag_a_f, 1e-12) / ref)
            dbb = 20.0 * np.log10(np.maximum(mag_b_f, 1e-12) / ref)
            diff_f = np.where(np.maximum(dba, dbb) > -62.0, dbb - dba, 0.0)
            diff_f = np.where(np.abs(diff_f) < 1.5, 0.0, diff_f)
            diff = _pool_columns(diff_f, target_width, signed=True)
        v = np.clip(diff / max_diff_db, -1.0, 1.0)[::-1, :]
        rgb = np.zeros((v.shape[0], v.shape[1], 3), dtype=np.uint8)
        pos, neg = np.maximum(0.0, v), np.maximum(0.0, -v)
        rgb[:, :, 0] = np.clip(pos * 255.0 * 1.4, 0, 255).astype(np.uint8)
        rgb[:, :, 1] = np.maximum(
            np.clip((pos - 0.4) * 255.0 * 1.6, 0, 255).astype(np.uint8),
            np.clip((neg - 0.4) * 255.0 * 1.5, 0, 255).astype(np.uint8),
        )
        rgb[:, :, 2] = np.clip(neg * 255.0 * 1.4, 0, 255).astype(np.uint8)
        canvas = _annotate_spec_canvas(rgb, f_min=f_min, f_max=f_max_eff, offset_s=t0, dur_s=dur_s)
        _write_derived(target, src_b, 0, 0, sr_b, 1, "PNG", cache, raw_bytes=_encode_png_rgb(canvas))
        dims = (int(canvas.shape[1]), int(canvas.shape[0]))
    return _visual_probe_measurement(
        (inp_a.label, inp_b.label),
        "dual-stft-log-spec-diff-v1",
        "SPEC_DIFF",
        target,
        dims,
        f_min=f_min,
        f_max=f_max_eff,
        offset_s=t0,
        dur_s=dur_s,
        lag_s=lag_s,
    )
