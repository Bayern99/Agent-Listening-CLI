"""Audio identity, transport derivation and deterministic measurements.

Imports: evidence, numpy, soundfile. Originals are only ever opened read-only;
the sole writer is _write_derived for content-addressed cache files.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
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
_SPECTRAL_BAND_MIN_HZ = 60.0
_SPECTRAL_BAND_MAX_HZ = 16000.0
_SPECTRAL_BANDS_PER_OCTAVE = 12
_SPECTRAL_DYNAMIC_DB = 60.0
_SPECTRAL_CAP_DB = 30.0
_SPECTRAL_SILENCE_DBFS = -60.0
_SPECTRAL_THRESHOLD_DB = 3.0

_ERB_MIN_HZ = 50.0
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
    out_format: str = "FLAC",
    wire_sr: int | None = None,
    wire_mono: bool = False,
) -> None:
    """Write an excerpt/whole copy or derived diagnostic array atomically; the only audio writer."""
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
        if samples is not None:
            arr = np.asarray(samples, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            if wire_mono:
                mono_out = _resample_mono_block(arr, sample_rate, out_sr)
                with sf.SoundFile(
                    str(tmp),
                    "w",
                    samplerate=out_sr,
                    channels=1,
                    subtype=subtype,
                    format=out_format,
                ) as dst:
                    chunk = 1 << 17
                    for pos in range(0, int(mono_out.size), chunk):
                        dst.write(mono_out[pos : pos + chunk])
            else:
                arr = np.clip(arr, -1.0, 1.0)
                with sf.SoundFile(
                    str(tmp),
                    "w",
                    samplerate=out_sr,
                    channels=int(arr.shape[1]),
                    subtype=subtype,
                    format=out_format,
                ) as dst:
                    chunk = 1 << 17
                    for pos in range(0, int(arr.shape[0]), chunk):
                        dst.write(arr[pos : pos + chunk])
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


def wire_transport(
    inp: Input,
    cache_dir: str | Path,
    focus: tuple[float, float] | None = None,
    *,
    target_sr: int = 16000,
) -> Transport:
    """Produce lightweight 16 kHz mono wire audio for inline API transport (no Files API upload)."""
    cache = Path(cache_dir)
    source = Path(inp.path)
    if _file_sha256(source) != inp.sha256:
        raise IdentityError(f"input {inp.label} changed since identification: {source}")
    sr = inp.format.sample_rate
    start_frame = 0
    frames = inp.format.frames
    operation = "full"
    offset_s = 0.0
    if focus is not None:
        start, end = focus
        start_frame = round(start * sr)
        end_frame = min(round(end * sr), inp.format.frames)
        start_frame = min(start_frame, end_frame)
        frames = max(0, end_frame - start_frame)
        operation = "excerpt"
        offset_s = start_frame / sr
        if frames <= 0:
            raise AudioError(f"focus yields empty excerpt on {inp.label}")
    fmt, subtype, ext = _wire_format_spec()
    out_sr = _wire_sample_rate(sr, target_sr, fmt)
    param_key = f"wire:{operation}:{start_frame}:{frames}:{out_sr}:{fmt}:{subtype}".encode()
    param_hash = hashlib.sha256(param_key).hexdigest()[:16]
    target = cache / "derived" / f"{inp.sha256}-wire-{operation}-{param_hash}{ext}"
    if not (target.is_file() and target.stat().st_size > 0):
        _write_derived(
            target,
            source,
            start_frame,
            frames,
            sr,
            inp.format.channels,
            subtype,
            cache,
            out_format=fmt,
            wire_sr=out_sr,
            wire_mono=True,
        )
    derived_sha = _file_sha256(target)
    return Transport(
        input=inp.label,
        path=str(target),
        sha256=derived_sha,
        operation=operation,
        offset_s=offset_s,
        duration_s=frames / sr,
        sample_rate=out_sr,
        channels=1,
    )


def transport(inp: Input, cache_dir: str | Path, focus: tuple[float, float] | None) -> Transport:
    """Produce the file the model hears: whole file or excerpt, lossless FLAC."""
    cache = Path(cache_dir)
    source = Path(inp.path)
    if _file_sha256(source) != inp.sha256:
        raise IdentityError(f"input {inp.label} changed since identification: {source}")
    sr = inp.format.sample_rate
    start_frame = 0
    frames = inp.format.frames
    operation = "full"
    offset_s = 0.0
    if focus is not None:
        start, end = focus
        start_frame = round(start * sr)
        end_frame = min(round(end * sr), inp.format.frames)
        start_frame = min(start_frame, end_frame)
        frames = max(0, end_frame - start_frame)
        operation = "excerpt"
        offset_s = start_frame / sr
        if frames <= 0:
            raise AudioError(f"focus yields empty excerpt on {inp.label}")
    subtype = _derive_subtype(inp.format.subtype)
    param_key = f"{operation}:{start_frame}:{frames}:{subtype}".encode()
    param_hash = hashlib.sha256(param_key).hexdigest()[:16]
    target = cache / "derived" / f"{inp.sha256}-{operation}-{param_hash}.flac"
    _write_derived(target, source, start_frame, frames, sr, inp.format.channels, subtype, cache)
    derived_sha = _file_sha256(target)
    return Transport(
        input=inp.label,
        path=str(target),
        sha256=derived_sha,
        operation=operation,
        offset_s=offset_s,
        duration_s=frames / sr,
        sample_rate=sr,
        channels=inp.format.channels,
    )


def pcm_identity(a: Input, b: Input) -> Measurement:
    return Measurement(
        id="pcm-identity",
        kind="pcm-identity",
        inputs=(a.label, b.label),
        method=METHOD,
        params={},
        result={"identical": a.pcm_sha256 == b.pcm_sha256},
    )


def _mono(path: Path, start_frame: int, frames: int) -> npt.NDArray[Any]:
    with sf.SoundFile(str(path)) as fh:
        fh.seek(start_frame)
        data = fh.read(frames, dtype="float64", always_2d=True)
    if data.size == 0:
        return np.zeros(0)
    return np.asarray(data.mean(axis=1), dtype=np.float64)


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


def _mono_decimated(path: Path, frames: int, factor: int) -> npt.NDArray[Any]:
    """Stream-read and decimate mono audio in bounded memory."""
    parts: list[npt.NDArray[Any]] = []
    chunk = max(factor, (48000 * 5 // factor) * factor)
    done = 0
    with sf.SoundFile(str(path)) as fh:
        while done < frames:
            n_read = min(chunk, frames - done)
            data = fh.read(n_read, dtype="float64", always_2d=True)
            if data.size == 0:
                break
            mono = data.mean(axis=1)
            parts.append(_decimate(mono, factor))
            done += int(data.shape[0])
    return np.concatenate(parts) if parts else np.zeros(0)


def _estimate_lag(
    a_path: Path, b_path: Path, sr: int, a_frames: int, b_frames: int, max_lag_s: float
) -> tuple[int, str]:
    factor = max(1, round(sr / 2000))
    head = int(min(a_frames, b_frames, 60 * sr))
    a_dec = _mono_decimated(a_path, head, factor)
    b_dec = _mono_decimated(b_path, head, factor)
    max_lag = int(max_lag_s * sr / factor)
    if a_dec.size <= max_lag or b_dec.size <= max_lag or a_dec.size == 0:
        return 0, "low"
    a0 = a_dec - a_dec.mean()
    b0 = b_dec - b_dec.mean()
    corr = _xcorr(a0, b0)
    window = np.concatenate([corr[corr.size - max_lag :], corr[: max_lag + 1]])
    norm = float(np.sqrt(np.sum(a0**2) * np.sum(b0**2)))
    if norm <= 0:
        return 0, "low"
    peak_idx = int(np.argmax(np.abs(window))) - max_lag
    peak = float(window[peak_idx + max_lag] / norm)
    if abs(peak) < 0.5:
        return 0, "low"
    coarse = -(peak_idx * factor)  # lag > 0 means B events occur lag seconds later than in A

    span = 4 * factor
    win_s = 2.0
    env_step = max(1, sr // 100)
    dec_env_step = max(1, env_step // factor)
    coarse_env_a = _decimate(np.abs(a0), dec_env_step)
    coarse_env_b = _decimate(np.abs(b0), dec_env_step)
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
    a_seg = _mono(a_path, start, n)
    b_lo = start + coarse - span
    if b_lo < 0 or b_lo + n + 2 * span > b_frames or a_seg.size == 0:
        return coarse, "high"
    b_seg = _mono(b_path, b_lo, n + 2 * span)
    a_seg0 = a_seg - a_seg.mean()
    b_seg0 = b_seg - b_seg.mean()
    corr2 = _xcorr(b_seg0, a_seg0)[: 2 * span + 1]
    norm2 = float(np.sqrt(np.sum(a_seg0**2) * np.sum(b_seg0**2)))
    if norm2 <= 0 or corr2.size == 0:
        return coarse, "high"
    j = int(np.argmax(np.abs(corr2)))
    lag = coarse - span + j
    confidence = "high" if abs(float(corr2[j]) / norm2) >= 0.5 else "low"
    return lag, confidence


def _window_ratios(
    a_path: Path, b_path: Path, a_start: int, b_start: int, frames: int, sr: int, same_channels: bool
) -> tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]]:
    """Per-window residual ratio in dB, absolute residual level in dBFS (max channel), and alive mask."""
    win = max(1, int(0.1 * sr))
    hop = max(1, int(0.05 * sr))
    n_win = max(0, (frames - win) // hop + 1)
    ratio = np.zeros(n_win)
    residual = np.full(n_win, -np.inf)
    alive = np.zeros(n_win, dtype=bool)
    if n_win == 0:
        return ratio, residual, alive
    floor_per_sample = 10 ** (-90 / 10)
    block = int(8 * sr)
    per_block = max(1, (block - win) // hop)
    with sf.SoundFile(str(a_path)) as fh_a, sf.SoundFile(str(b_path)) as fh_b:
        for base in range(0, n_win, per_block):
            win_lo = base * hop
            win_hi = min(frames, (base + per_block - 1) * hop + win)
            span = win_hi - win_lo
            fh_a.seek(max(0, a_start + win_lo))
            fh_b.seek(max(0, b_start + win_lo))
            a = np.asarray(fh_a.read(span, dtype="float64", always_2d=True), dtype=np.float64)
            b = np.asarray(fh_b.read(span, dtype="float64", always_2d=True), dtype=np.float64)
            if not same_channels:
                a = a.mean(axis=1, keepdims=True)
                b = b.mean(axis=1, keepdims=True)
            count = max(0, (span - win) // hop + 1)
            if count == 0:
                continue
            ch = int(a.shape[1])
            floor_win = win * floor_per_sample * ch
            diff2 = (a - b) ** 2
            a2 = a**2
            b2 = b**2
            cs_d = np.vstack([np.zeros((1, ch)), np.cumsum(diff2, axis=0)])
            cs_a = np.concatenate([[0.0], np.cumsum(a2.sum(axis=1))])
            cs_b = np.concatenate([[0.0], np.cumsum(b2.sum(axis=1))])
            starts = np.arange(count) * hop
            ends = starts + win
            sa = cs_a[ends] - cs_a[starts]
            sb = cs_b[ends] - cs_b[starts]
            sd_ch = cs_d[ends] - cs_d[starts]
            sd_tot = sd_ch.sum(axis=1)
            active = (sa > floor_win) | (sb > floor_win)
            if not np.any(active):
                continue
            den = np.maximum(np.maximum(sa[active], sb[active]), floor_win)
            idx = base + np.nonzero(active)[0]
            ratio[idx] = 10.0 * np.log10(np.maximum(sd_tot[active], 1e-30) / den)
            residual[idx] = 10.0 * np.log10(np.maximum(sd_ch[active].max(axis=1), 1e-30) / win)
            alive[idx] = True
    return ratio, residual, alive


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


def _spectral_and_erb_distances(
    a_path: Path, b_path: Path, a_start: int, b_start: int, frames: int, sr: int
) -> tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any], int]:
    """Streaming vectorized 1/12-octave spectral distance and ERB/JND masking margin in dB."""
    win = max(16, int(_SPECTRAL_WINDOW_S * sr))
    hop = max(8, int(_SPECTRAL_HOP_S * sr))
    n_win = max(0, (frames - win) // hop + 1)
    distance = np.zeros(n_win)
    erb_margin = np.zeros(n_win)
    alive = np.zeros(n_win, dtype=bool)
    fmax = min(_SPECTRAL_BAND_MAX_HZ, sr / 2.0)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    erb_bins, erb_centers, spread_lin = _erb_filterbank(freqs, sr)
    n_erb = int(erb_centers.size)
    if n_win == 0 or fmax <= _SPECTRAL_BAND_MIN_HZ:
        return distance, erb_margin, alive, n_erb
    n_edges = int(_SPECTRAL_BANDS_PER_OCTAVE * np.log2(fmax / _SPECTRAL_BAND_MIN_HZ)) + 1
    edge_hz = _SPECTRAL_BAND_MIN_HZ * 2.0 ** (np.arange(n_edges + 1) / _SPECTRAL_BANDS_PER_OCTAVE)
    edge_hz = edge_hz[edge_hz <= fmax]
    edge_bins = np.concatenate([np.searchsorted(freqs, edge_hz), [np.searchsorted(freqs, fmax)]])
    hann = np.hanning(win)
    cal = 2.0 / max(float(win * np.sum(hann**2)), 1e-30)
    quiet_lin = 10.0 ** (_ERB_QUIET_DBFS / 10.0)
    silence_rms = 10.0 ** (_SPECTRAL_SILENCE_DBFS / 20.0)
    block = int(8 * sr)
    per_block = max(1, (block - win) // hop)
    with sf.SoundFile(str(a_path)) as fh_a, sf.SoundFile(str(b_path)) as fh_b:
        for base in range(0, n_win, per_block):
            win_lo = base * hop
            win_hi = min(frames, (base + per_block - 1) * hop + win)
            span = win_hi - win_lo
            fh_a.seek(max(0, a_start + win_lo))
            fh_b.seek(max(0, b_start + win_lo))
            a = np.asarray(fh_a.read(span, dtype="float64", always_2d=True), dtype=np.float64).mean(axis=1)
            b = np.asarray(fh_b.read(span, dtype="float64", always_2d=True), dtype=np.float64).mean(axis=1)
            count = max(0, (span - win) // hop + 1)
            if count == 0:
                continue
            fa = np.lib.stride_tricks.sliding_window_view(a, win)[::hop][:count]
            fb = np.lib.stride_tricks.sliding_window_view(b, win)[::hop][:count]
            fa_ac = fa - fa.mean(axis=1, keepdims=True)
            fb_ac = fb - fb.mean(axis=1, keepdims=True)
            rms_a = np.sqrt(np.mean(fa_ac**2, axis=1))
            rms_b = np.sqrt(np.mean(fb_ac**2, axis=1))
            active = (rms_a >= silence_rms) | (rms_b >= silence_rms)
            if not np.any(active):
                continue
            pa = np.abs(np.fft.rfft(fa_ac[active] * hann, axis=1)) ** 2
            pb = np.abs(np.fft.rfft(fb_ac[active] * hann, axis=1)) ** 2
            zeros_col = np.zeros((pa.shape[0], 1))
            cum_a = np.hstack([zeros_col, np.cumsum(pa, axis=1)])
            cum_b = np.hstack([zeros_col, np.cumsum(pb, axis=1)])
            level_a = 10.0 * np.log10(
                np.maximum((cum_a[:, edge_bins[1:]] - cum_a[:, edge_bins[:-1]]) * cal, 1e-30)
            )
            level_b = 10.0 * np.log10(
                np.maximum((cum_b[:, edge_bins[1:]] - cum_b[:, edge_bins[:-1]]) * cal, 1e-30)
            )
            top = np.maximum(level_a.max(axis=1, keepdims=True), level_b.max(axis=1, keepdims=True))
            band_max = np.maximum(level_a, level_b)
            considered = (band_max > (top - _SPECTRAL_DYNAMIC_DB)) & (band_max > _ERB_QUIET_DBFS)
            deltas = np.minimum(np.abs(level_a - level_b), _SPECTRAL_CAP_DB)
            counts_c = np.maximum(considered.sum(axis=1), 1)
            spec_d = np.where(considered.sum(axis=1) > 0, (deltas * considered).sum(axis=1) / counts_c, 0.0)

            # ERB simultaneous masking & JND audibility margin (phase-invariant)
            erb_pa = np.maximum((cum_a[:, erb_bins[1:]] - cum_a[:, erb_bins[:-1]]) * cal, 1e-30)
            erb_pb = np.maximum((cum_b[:, erb_bins[1:]] - cum_b[:, erb_bins[:-1]]) * cal, 1e-30)
            erb_la = 10.0 * np.log10(erb_pa)
            erb_lb = 10.0 * np.log10(erb_pb)
            masker = np.minimum(erb_pa, erb_pb)
            mask_thr = np.maximum(masker @ spread_lin.T, quiet_lin)
            erb_top = np.maximum(erb_la.max(axis=1, keepdims=True), erb_lb.max(axis=1, keepdims=True))
            audible = (np.maximum(erb_pa, erb_pb) > mask_thr) & (
                np.maximum(erb_la, erb_lb) > (erb_top - 45.0)
            )
            excess = np.where(audible, np.maximum(0.0, np.abs(erb_lb - erb_la) - _ERB_JND_DB), 0.0)
            margin_val = excess.max(axis=1) if excess.shape[1] > 0 else np.zeros(pa.shape[0])

            idx = base + np.nonzero(active)[0]
            distance[idx] = spec_d
            erb_margin[idx] = margin_val
            alive[idx] = True
    return distance, erb_margin, alive, n_erb


def _spectral_distances(
    a_path: Path, b_path: Path, a_start: int, b_start: int, frames: int, sr: int
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    """Phase-invariant per-window spectral distance in dB over a 1/12-octave grid."""
    distance, _, alive, _ = _spectral_and_erb_distances(a_path, b_path, a_start, b_start, frames, sr)
    return distance, alive


def _spectral_and_erb_results(
    a_path: Path, b_path: Path, a_start: int, b_start: int, frames: int, sr: int
) -> tuple[dict[str, object], dict[str, object], list[tuple[float, float, float, float]]]:
    """Phase-invariant spectral and ERB/JND masking difference regions plus compact STL series."""
    distance, erb_margin, alive, n_erb = _spectral_and_erb_distances(
        a_path, b_path, a_start, b_start, frames, sr
    )
    offset_s = a_start / sr
    marked_s = (distance > _SPECTRAL_THRESHOLD_DB) & alive
    raw_s = _merge_regions(
        marked_s,
        sr,
        _SPECTRAL_HOP_S,
        0.25,
        distance,
        offset_s=offset_s,
        win_s=_SPECTRAL_WINDOW_S,
    )
    s_regions = [{"start": round(r[0], 3), "end": round(r[1], 3), "peak_db": round(r[2], 1)} for r in raw_s]
    live = int(alive.sum())
    s_changed = int(marked_s.sum())
    s_frac = s_changed / live if live else 0.0
    spectral: dict[str, object] = {
        "available": True,
        "window_s": _SPECTRAL_WINDOW_S,
        "hop_s": _SPECTRAL_HOP_S,
        "grid": "1/12-octave 60 Hz-16 kHz",
        "threshold_db": _SPECTRAL_THRESHOLD_DB,
        "regions": s_regions,
        "changed_fraction": round(s_frac, 3),
        "max_distance_db": round(float(distance.max()) if distance.size else 0.0, 1),
        "global_change": s_frac > 0.8,
    }
    marked_e = (erb_margin > _ERB_MARGIN_THRESHOLD_DB) & alive
    raw_e = _merge_regions(
        marked_e,
        sr,
        _SPECTRAL_HOP_S,
        0.25,
        erb_margin,
        offset_s=offset_s,
        win_s=_SPECTRAL_WINDOW_S,
    )
    e_regions = [{"start": round(r[0], 3), "end": round(r[1], 3), "peak_db": round(r[2], 1)} for r in raw_e]
    e_changed = int(marked_e.sum())
    e_frac = e_changed / live if live else 0.0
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
            w_s = round(offset_s + i * _SPECTRAL_HOP_S, 3)
            w_e = round(offset_s + (hi - 1) * _SPECTRAL_HOP_S + _SPECTRAL_WINDOW_S, 3)
            max_d = float(distance[i:hi].max())
            max_e = float(erb_margin[i:hi].max())
            series.append((w_s, w_e, round(max_d, 2), round(max_e, 2)))
    return spectral, erb, series


def _stereo_differences(
    a_path: Path, b_path: Path, a_start: int, b_start: int, frames: int, sr: int, channels: int
) -> dict[str, object]:
    """Streaming multichannel stereo difference (ILD, Mid/Side, inter-channel correlation)."""
    if channels < 2:
        return {"available": False, "reason": "mono input", "regions": [], "global_change": False}
    win = max(16, int(_SPECTRAL_WINDOW_S * sr))
    hop = max(8, int(_SPECTRAL_HOP_S * sr))
    n_win = max(0, (frames - win) // hop + 1)
    if n_win == 0:
        return {"available": True, "regions": [], "global_change": False, "max_ild_diff_db": 0.0}
    ild_diff = np.zeros(n_win)
    ms_diff = np.zeros(n_win)
    corr_diff = np.zeros(n_win)
    alive = np.zeros(n_win, dtype=bool)
    silence_pwr = 10.0 ** (_SPECTRAL_SILENCE_DBFS / 10.0)
    block = int(8 * sr)
    per_block = max(1, (block - win) // hop)
    inv_win = 1.0 / float(win)
    with sf.SoundFile(str(a_path)) as fh_a, sf.SoundFile(str(b_path)) as fh_b:
        for base in range(0, n_win, per_block):
            win_lo = base * hop
            win_hi = min(frames, (base + per_block - 1) * hop + win)
            span = win_hi - win_lo
            fh_a.seek(max(0, a_start + win_lo))
            fh_b.seek(max(0, b_start + win_lo))
            a = np.asarray(fh_a.read(span, dtype="float64", always_2d=True), dtype=np.float64)
            b = np.asarray(fh_b.read(span, dtype="float64", always_2d=True), dtype=np.float64)
            count = max(0, (span - win) // hop + 1)
            if count == 0:
                continue
            starts = np.arange(count) * hop
            ends = starts + win

            def _win_mean(
                vec: npt.NDArray[Any],
                st: npt.NDArray[Any] = starts,
                en: npt.NDArray[Any] = ends,
            ) -> npt.NDArray[Any]:
                cs = np.empty(vec.size + 1, dtype=np.float64)
                cs[0] = 0.0
                np.cumsum(vec, out=cs[1:])
                return np.asarray((cs[en] - cs[st]) * inv_win, dtype=np.float64)

            al, ar = a[:, 0], a[:, 1]
            bl, br = b[:, 0], b[:, 1]
            ea_l = _win_mean(al * al)
            ea_r = _win_mean(ar * ar)
            eb_l = _win_mean(bl * bl)
            eb_r = _win_mean(br * br)
            active = ((ea_l + ea_r) > silence_pwr) & ((eb_l + eb_r) > silence_pwr)
            if not np.any(active):
                continue
            ea_lr = _win_mean(al * ar)[active]
            eb_lr = _win_mean(bl * br)[active]
            ea_la, ea_ra = ea_l[active], ea_r[active]
            eb_la, eb_ra = eb_l[active], eb_r[active]
            ild_a = 10.0 * np.log10(np.maximum(ea_la, 1e-12) / np.maximum(ea_ra, 1e-12))
            ild_b = 10.0 * np.log10(np.maximum(eb_la, 1e-12) / np.maximum(eb_ra, 1e-12))
            ea_mid = np.maximum(0.25 * (ea_la + ea_ra + 2.0 * ea_lr), 0.0)
            ea_side = np.maximum(0.25 * (ea_la + ea_ra - 2.0 * ea_lr), 0.0)
            eb_mid = np.maximum(0.25 * (eb_la + eb_ra + 2.0 * eb_lr), 0.0)
            eb_side = np.maximum(0.25 * (eb_la + eb_ra - 2.0 * eb_lr), 0.0)
            side_audible = np.maximum(ea_side, eb_side) > silence_pwr
            ms_a = 10.0 * np.log10(np.maximum(ea_side, silence_pwr) / np.maximum(ea_mid, 1e-12))
            ms_b = 10.0 * np.log10(np.maximum(eb_side, silence_pwr) / np.maximum(eb_mid, 1e-12))
            da = np.sqrt(np.maximum(ea_la * ea_ra, 1e-30))
            db = np.sqrt(np.maximum(eb_la * eb_ra, 1e-30))
            ca = ea_lr / da
            cb = eb_lr / db
            dl = bl - al
            dr = br - ar
            st_res = np.maximum(_win_mean(dl * dl)[active], _win_mean(dr * dr)[active])
            res_audible = st_res > (10.0 ** (-75.0 / 10.0))
            idx = base + np.nonzero(active)[0]
            ild_diff[idx] = np.where(res_audible, np.abs(ild_b - ild_a), 0.0)
            ms_diff[idx] = np.where(res_audible & side_audible, np.abs(ms_b - ms_a), 0.0)
            corr_diff[idx] = np.where(res_audible, np.abs(cb - ca), 0.0)
            alive[idx] = True
    marked = (
        (ild_diff > _STEREO_ILD_JND_DB) | (ms_diff > _STEREO_MS_JND_DB) | (corr_diff > _STEREO_CORR_JND)
    ) & alive
    score = np.maximum(ild_diff, np.maximum(ms_diff, corr_diff * 10.0))
    raw = _merge_regions(
        marked, sr, _SPECTRAL_HOP_S, 0.25, score, offset_s=a_start / sr, win_s=_SPECTRAL_WINDOW_S
    )
    regions = [{"start": round(r[0], 3), "end": round(r[1], 3), "peak_db": round(r[2], 1)} for r in raw]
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
    n = min(int(a_arr.shape[0]), int(b_arr.shape[0]))
    if n < max(64, int(0.05 * sr)):
        return {
            "start": round(start_s, 3),
            "end": round(end_s, 3),
            "aspect": "other",
            "change_kind": "brief",
            "confidence": "low",
            "voi": True,
            "voice_register": "broadband",
            "erb_margin_db": round(erb_margin_db, 1),
            "summary": f"Brief acoustic difference ({end_s - start_s:.2f} s).",
            "metrics": {},
        }
    a2 = np.nan_to_num(a_arr[:n], nan=0.0, posinf=0.0, neginf=0.0)
    b2 = np.nan_to_num(b_arr[:n], nan=0.0, posinf=0.0, neginf=0.0)
    sa = a2.mean(axis=1)
    sb = b2.mean(axis=1)
    sa = sa - float(sa.mean())
    sb = sb - float(sb.mean())
    sd = sb - sa

    # Stereo deltas & incoherent total-power conservation over the span
    ild_diff = 0.0
    ms_diff = 0.0
    corr_diff = 0.0
    total_stereo_rms_db = 0.0
    stereo_spec_l1 = 1.0
    if a2.shape[1] >= 2 and b2.shape[1] >= 2:
        la2 = a2[:, 0] - float(a2[:, 0].mean())
        ra2 = a2[:, 1] - float(a2[:, 1].mean())
        lb2 = b2[:, 0] - float(b2[:, 0].mean())
        rb2 = b2[:, 1] - float(b2[:, 1].mean())
        ea_l, ea_r = float(np.mean(la2**2)), float(np.mean(ra2**2))
        eb_l, eb_r = float(np.mean(lb2**2)), float(np.mean(rb2**2))
        total_stereo_rms_db = 10.0 * float(np.log10(max(eb_l + eb_r, 1e-12) / max(ea_l + ea_r, 1e-12)))
        ild_a = 10.0 * np.log10(max(ea_l, 1e-12) / max(ea_r, 1e-12))
        ild_b = 10.0 * np.log10(max(eb_l, 1e-12) / max(eb_r, 1e-12))
        ild_diff = abs(float(ild_b - ild_a))
        ma_s, sa_s = (la2 + ra2) * 0.5, (la2 - ra2) * 0.5
        mb_s, sb_s = (lb2 + rb2) * 0.5, (lb2 - rb2) * 0.5
        s_floor = 10.0 ** (_SPECTRAL_SILENCE_DBFS / 10.0)
        ea_sd, eb_sd = float(np.mean(sa_s**2)), float(np.mean(sb_s**2))
        if max(ea_sd, eb_sd) > s_floor:
            ms_a = 10.0 * np.log10(max(ea_sd, s_floor) / max(float(np.mean(ma_s**2)), 1e-12))
            ms_b = 10.0 * np.log10(max(eb_sd, s_floor) / max(float(np.mean(mb_s**2)), 1e-12))
            ms_diff = abs(float(ms_b - ms_a))
        ca = float(np.mean(la2 * ra2)) / max(float(np.sqrt(ea_l * ea_r)), 1e-12)
        cb = float(np.mean(lb2 * rb2)) / max(float(np.sqrt(eb_l * eb_r)), 1e-12)
        corr_diff = abs(cb - ca)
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
    z_a = np.hstack([np.zeros((ma_dtw.shape[0], 1)), np.cumsum(ma_dtw, axis=1)])
    z_b = np.hstack([np.zeros((mb_dtw.shape[0], 1)), np.cumsum(mb_dtw, axis=1)])
    ea_dtw = np.log1p(np.maximum(z_a[:, eb_dtw[1:]] - z_a[:, eb_dtw[:-1]], 0.0) * 1e4)
    eb_dtw_f = np.log1p(np.maximum(z_b[:, eb_dtw[1:]] - z_b[:, eb_dtw[:-1]], 0.0) * 1e4)
    dtw_band = max(4, int(1.0 / dtw_hop_s))
    dtw_red, dtw_mean_f, dtw_p90_f = _dtw_banded(ea_dtw, eb_dtw_f, dtw_band)
    dtw_mean_ms = dtw_mean_f * dtw_hop_s * 1000.0
    dtw_max_ms = dtw_p90_f * dtw_hop_s * 1000.0

    # 4. Narrowband resonance, phase-invariant magnitude-diff stationarity, & 1/3-octave flatness
    mask60_f = freqs_f >= 60.0
    dm_f = np.abs(mb_f - ma_f)
    psd_dm = np.where(mask60_f, (dm_f**2).mean(axis=0), 0.0)
    f_pk_mag = float(freqs_f[int(np.argmax(psd_dm))]) if psd_dm.size else 0.0
    tot_dm = max(float(psd_dm.sum()), 1e-30)
    mag_nb_conc = (
        float(
            psd_dm[(freqs_f >= f_pk_mag * 2.0 ** (-0.25)) & (freqs_f <= f_pk_mag * 2.0**0.25)].sum() / tot_dm
        )
        if f_pk_mag > 0
        else 0.0
    )
    fe_dm = (dm_f[:, mask60_f] ** 2).sum(axis=1)
    act_dm = (
        fe_dm > max(float(np.percentile(fe_dm, 90)) * 0.1, 1e-20) if fe_dm.size else np.zeros(0, dtype=bool)
    )
    if int(np.sum(act_dm)) >= 3:
        f60_f = freqs_f[mask60_f]
        pks_dm = f60_f[np.argmax(dm_f[act_dm][:, mask60_f], axis=1)]
        q25_m, q75_m = np.percentile(pks_dm, [25, 75])
        mag_peak_iqr_oct = float(np.log2(max(float(q75_m), 1.0) / max(float(q25_m), 1.0)))
    else:
        mag_peak_iqr_oct = 0.0

    f_res_max = min(12000.0, sr / 2.0)
    nb_res_frac, res_nb_conc, peak_ddb, peak_hz, nb_ratio = 0.0, 0.0, 0.0, res_centroid_hz, 0.0
    dl_mean, dl_std, n_changed_bands, hi_lo_tilt_db, min_edge_ddb = 0.0, 0.0, 0, 0.0, 0.0
    if f_res_max > 120.0:
        n_b = max(4, int(3 * np.log2(f_res_max / 60.0)))
        b_edges = 60.0 * 2.0 ** (np.arange(n_b + 1) / 3.0)
        ba = np.array([psd_a[(freqs_f >= b_edges[i]) & (freqs_f < b_edges[i + 1])].sum() for i in range(n_b)])
        bb = np.array([psd_b[(freqs_f >= b_edges[i]) & (freqs_f < b_edges[i + 1])].sum() for i in range(n_b)])
        bd_b = np.array(
            [psd_d[(freqs_f >= b_edges[i]) & (freqs_f < b_edges[i + 1])].sum() for i in range(n_b)]
        )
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
    elif (gap_frac >= 0.25 and burst >= 15.0 and sym_g <= 0.25 and dipole < 0.45) or (
        gap_frac >= 0.20 and onset_res_ratio <= 1.55 and sym_g <= 0.20 and dipole < 0.50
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
        if sym_g <= 0.18 and gap_frac < 0.25 and not narrow_tiny:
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

    return {
        "start": round(start_s, 3),
        "end": round(end_s, 3),
        "aspect": aspect,
        "change_kind": change_kind,
        "confidence": confidence,
        "voi": voi,
        "voice_register": voice_reg,
        "erb_margin_db": round(erb_margin_db, 1),
        "summary": summary,
        "metrics": {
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
        },
    }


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

    # Phase-only difference: no spectral, ERB, or stereo change above JND.
    no_perceptual = not (spec_regions or erb_regions or st_regions or spec_global or erb_global or st_global)
    phase_only = no_perceptual and (wf_global or (spec_max < 1.0 and erb_max <= 0.0))
    if phase_only and duration_diff_s <= 0.1:
        return [], False

    candidates: list[tuple[float, float, float]] = []
    if not wf_global and not phase_only:
        for r in wf_regions:
            if "only_in" not in r:
                candidates.append((float(r["start"]), float(r["end"]), erb_max))
    for r in spec_regions:
        candidates.append((float(r["start"]), float(r["end"]), float(r.get("peak_db", 0.0))))
    for r in erb_regions:
        candidates.append((float(r["start"]), float(r["end"]), float(r.get("peak_db", 0.0))))
    for r in st_regions:
        candidates.append((float(r["start"]), float(r["end"]), float(r.get("peak_db", 0.0))))

    if not candidates and (spec_global or erb_global or st_global):
        candidates.append((a_start / sr, (a_start + frames) / sr, erb_max))

    merged = _merge_spans(candidates, gap_s=0.5)
    # Keep up to 6 most significant regions for bounded runtime
    if len(merged) > 6:
        merged.sort(key=lambda s: (-(s[2]), -(s[1] - s[0])))
        merged = sorted(merged[:6], key=lambda s: s[0])

    diagnoses: list[dict[str, Any]] = []
    max_diag_frames = int(12.0 * sr)
    for r_start, r_end, _r_score in merged:
        rel_lo = max(0, round(r_start * sr) - a_start)
        rel_hi = min(frames, round(r_end * sr) - a_start)
        if rel_hi <= rel_lo:
            continue
        read_lo = rel_lo
        read_len = rel_hi - rel_lo
        if read_len > max_diag_frames:
            mid = rel_lo + read_len // 2
            read_lo = max(rel_lo, mid - max_diag_frames // 2)
            read_len = min(max_diag_frames, rel_hi - read_lo)
        a_seg = _read_frames(a_path, a_start + read_lo, read_len)
        b_seg = _read_frames(b_path, b_start + read_lo, read_len)
        # Region-specific ERB margin if available
        reg_erb = max(
            (
                float(er.get("peak_db", 0.0))
                for er in erb_regions
                if float(er["end"]) >= r_start and float(er["start"]) <= r_end
            ),
            default=erb_max if (erb_global or not erb_regions) else 0.0,
        )
        diag = _diagnose_arrays(a_seg, b_seg, sr, r_start, r_end, reg_erb)
        diagnoses.append(diag)

    # Also record only_in tail regions as structural entry/removal
    for r in wf_regions:
        if "only_in" in r:
            owner = str(r["only_in"])
            r_s, r_e = float(r["start"]), float(r["end"])
            diagnoses.append(
                {
                    "start": round(r_s, 3),
                    "end": round(r_e, 3),
                    "aspect": "form",
                    "change_kind": "duration-tail",
                    "confidence": "high",
                    "voi": False,
                    "voice_register": "broadband",
                    "erb_margin_db": round(erb_max, 1),
                    "summary": f"Audio present only in {owner} ({r_s:.2f}-{r_e:.2f} s).",
                    "metrics": {"only_in": owner},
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
) -> list[tuple[float, float, float]]:
    regions: list[tuple[float, float, float]] = []
    gap_limit = round(merge_gap_s / hop_s)
    current: list[int] | None = None
    last_idx = -1
    for idx in np.nonzero(masked)[0]:
        if current is not None and idx - last_idx <= gap_limit + 1:
            current.append(int(idx))
        else:
            if current:
                regions.append(_region_span(current, sr, hop_s, ratio, offset_s, win_s))
            current = [int(idx)]
        last_idx = int(idx)
    if current:
        regions.append(_region_span(current, sr, hop_s, ratio, offset_s, win_s))
    return regions


def _region_span(
    indices: Sequence[int],
    sr: int,
    hop_s: float,
    ratio: npt.NDArray[Any],
    offset_s: float,
    win_s: float,
) -> tuple[float, float, float]:
    start = offset_s + indices[0] * hop_s
    end = offset_s + indices[-1] * hop_s + win_s
    peak = float(ratio[indices].max())
    return start, end, peak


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

    a_start, b_start = 0, lag
    if lag < 0:
        a_start, b_start = -lag, 0
    frames = min(a.format.frames - a_start, b.format.frames - b_start)
    same_channels = a.format.channels == b.format.channels
    ratio, residual, alive = _window_ratios(
        Path(a.path), Path(b.path), a_start, b_start, frames, sr, same_channels
    )
    hop_s = float(params["hop_s"])
    marked = (
        (ratio > float(params["threshold_db"])) & (residual > float(params["residual_floor_dbfs"])) & alive
    )
    raw_regions = _merge_regions(
        marked, sr, hop_s, float(params["merge_gap_s"]), ratio, offset_s=a_start / sr
    )
    regions: list[dict[str, float | str]] = [
        {"start": round(r[0], 3), "end": round(r[1], 3), "peak_db": round(r[2], 1)} for r in raw_regions
    ]

    a_tail = a.format.frames - (a_start + frames)
    b_tail = b.format.frames - (b_start + frames)
    if a_tail / sr > 0.1:
        regions.append(
            {
                "start": round((a_start + frames) / sr, 3),
                "end": round((a_start + frames + a_tail) / sr, 3),
                "peak_db": 0.0,
                "only_in": a.label,
            }
        )
    elif b_tail / sr > 0.1:
        regions.append(
            {
                "start": round((a_start + frames) / sr, 3),
                "end": round((a_start + frames + b_tail) / sr, 3),
                "peak_db": 0.0,
                "only_in": b.label,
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
        duration_diff_s=abs(a.format.frames - b.format.frames) / sr,
    )
    return Measurement(
        id="signal-difference",
        kind="signal-difference",
        inputs=(a.label, b.label),
        method=METHOD,
        params=params,
        result={
            "available": True,
            "lag_s": round(lag / sr, 6),
            "lag_confidence": lag_confidence,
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
        },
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


def _spectrum(data: npt.NDArray[Any], sr: int, base_s: float) -> dict[str, object]:
    mono = data.mean(axis=1)
    win = int(0.5 * sr)
    nfft = 2048
    hop = 1024
    freqs = np.fft.rfftfreq(nfft, 1 / sr)
    window = np.hanning(nfft)

    def frame_mags(seg: npt.NDArray[Any]) -> npt.NDArray[Any]:
        count = max(0, (seg.size - nfft) // hop + 1)
        if count == 0:
            return np.zeros((0, freqs.size))
        out = np.empty((count, freqs.size))
        for i in range(count):
            out[i] = np.abs(np.fft.rfft(seg[i * hop : i * hop + nfft] * window))
        return out

    def centroid_rolloff(mags: npt.NDArray[Any]) -> tuple[float, float]:
        if mags.shape[0] == 0:
            return 0.0, 0.0
        power = mags**2
        total = power.sum(axis=1)
        total[total <= 0] = 1e-30
        centroid = float(((power * freqs).sum(axis=1) / total).mean())
        cumsum = np.cumsum(power, axis=1) / total[:, None]
        rolloff_idx = np.argmax(cumsum >= 0.85, axis=1)
        rolloff = float(freqs[rolloff_idx].mean())
        return centroid, rolloff

    series: list[dict[str, object]] = []
    for start in range(0, mono.size - win + 1, win):
        c, r = centroid_rolloff(frame_mags(mono[start : start + win]))
        series.append(
            {"t": round(base_s + start / sr, 3), "centroid_hz": round(c, 1), "rolloff85_hz": round(r, 1)}
        )
    all_mags = frame_mags(mono)
    total_power = float((all_mags**2).sum()) or 1e-30
    bands: dict[str, float] = {}
    edges = [63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    for i, center in enumerate(edges):
        lo = center / np.sqrt(2)
        hi = (edges[i + 1] / np.sqrt(2)) if i + 1 < len(edges) else min(center * np.sqrt(2), sr / 2)
        band_power = float((all_mags[:, (freqs >= lo) & (freqs < hi)] ** 2).sum())
        bands[str(center)] = round(10 * np.log10(max(band_power, 1e-30) / total_power), 1)
    return {"windows": _cap_series(series), "octave_bands_db": bands}


def _stereo(data: npt.NDArray[Any], sr: int, base_s: float) -> dict[str, object]:
    if data.shape[1] < 2:
        return {"available": False, "reason": "mono input"}
    left, right = data[:, 0], data[:, 1]
    win = int(0.5 * sr)
    series: list[dict[str, object]] = []
    for start in range(0, data.shape[0] - win + 1, win):
        lef, rig = left[start : start + win], right[start : start + win]
        denom = float(np.sqrt((lef**2).sum() * (rig**2).sum()))
        corr = float((lef * rig).sum() / denom) if denom > 0 else 0.0
        mid = (lef + rig) / 2
        side = (lef - rig) / 2
        sm = float((side**2).sum() / max((mid**2).sum(), 1e-30))
        bal = float((lef**2).sum() / max((rig**2).sum(), 1e-30))
        series.append(
            {
                "t": round(base_s + start / sr, 3),
                "corr": round(corr, 3),
                "side_mid_db": round(10 * np.log10(max(sm, 1e-30)), 1),
                "lr_balance_db": round(10 * np.log10(max(bal, 1e-30)), 1),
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
        return {"available": False, "reason": "empty audio"}
    mono = data.mean(axis=1)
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
    reg_levels: dict[str, float] = {}
    reg_entries: dict[str, float | None] = {}
    reg_power: dict[str, npt.NDArray[Any]] = {}
    for rname, f0, f1 in _REGISTER_BANDS:
        bm = (freqs >= f0) & (freqs < f1)
        if not np.any(bm):
            reg_levels[rname] = -120.0
            reg_entries[rname] = None
            reg_power[rname] = np.zeros(n_frames)
            continue
        ep = pwr[:, bm].sum(axis=1) * cal
        reg_power[rname] = ep
        mean_mid = float(ep[mid_sl].mean()) if mid_sl.stop > mid_sl.start else float(ep.mean())
        reg_levels[rname] = round(10.0 * float(np.log10(max(mean_mid, 1e-12))), 1)
        p90 = float(np.percentile(ep[act], 90)) if act.size else 0.0
        on = np.nonzero(ep > max(p90 * 0.15, 1e-7))[0]
        reg_entries[rname] = round(float(times[on[0]]), 2) if on.size else None

    # Coarse 3-register entries (low 60-240, mid 240-460, high 500-4000) & stereo zone entries
    coarse_entries: dict[str, float | None] = {}
    coarse_db: dict[str, float] = {}
    for cname, f0, f1 in (("low", 60.0, 240.0), ("mid", 240.0, 460.0), ("high", 500.0, 4000.0)):
        bm = (freqs >= f0) & (freqs < f1)
        ep = pwr[:, bm].sum(axis=1) * cal if np.any(bm) else np.zeros(n_frames)
        p90 = float(np.percentile(ep[act], 90)) if act.size else 0.0
        on = np.nonzero(ep > max(p90 * 0.15, 1e-7))[0]
        coarse_entries[cname] = round(float(times[on[0]]), 2) if on.size else None
        coarse_db[cname] = round(
            10.0
            * float(np.log10(max(float(ep[mid_sl].mean()) if mid_sl.stop > mid_sl.start else 0.0, 1e-12))),
            1,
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
        denom_st = float(np.sqrt(float(np.sum(lef**2)) * float(np.sum(rig**2))))
        corr_all = float(np.sum(lef * rig) / denom_st) if denom_st > 0 else 0.0
        mid_st, side_st = (lef + rig) * 0.5, (lef - rig) * 0.5
        sm_db = 10.0 * float(
            np.log10(max(float(np.mean(side_st**2)), 1e-12) / max(float(np.mean(mid_st**2)), 1e-12))
        )
        bal_db = 10.0 * float(
            np.log10(max(float(np.mean(lef**2)), 1e-12) / max(float(np.mean(rig**2)), 1e-12))
        )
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
    overall_level_db = round(20.0 * float(np.log10(max(float(np.sqrt(np.mean(mono**2))), 1e-10))), 1)
    tot_pwr_all = float(pwr.sum()) or 1e-30
    oct_bands: dict[str, float] = {}
    oct_centers = (63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)
    for oi, o_center in enumerate(oct_centers):
        o_lo = o_center / np.sqrt(2.0)
        o_hi = (
            (oct_centers[oi + 1] / np.sqrt(2.0))
            if oi + 1 < len(oct_centers)
            else min(o_center * np.sqrt(2.0), sr / 2.0)
        )
        o_pwr = float(pwr[:, (freqs >= o_lo) & (freqs < o_hi)].sum())
        oct_bands[str(o_center)] = round(10.0 * float(np.log10(max(o_pwr, 1e-30) / tot_pwr_all)), 1)
    pwr_act = pwr[act] if act.size else pwr
    frame_tot = np.maximum(pwr_act.sum(axis=1), 1e-30)
    center_hz = round(float(((pwr_act * freqs).sum(axis=1) / frame_tot).mean()), 1) if pwr_act.size else 0.0
    if pwr_act.size:
        csum_p = np.cumsum(pwr_act, axis=1) / frame_tot[:, None]
        rolloff85_hz = round(float(freqs[np.argmax(csum_p >= 0.85, axis=1)].mean()), 1)
    else:
        rolloff85_hz = 0.0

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
            hi_c = min(fhi, sr / 2.0 - 1.0)
            filt_m = (1.0 / np.sqrt(1.0 + (flo / np.maximum(full_freqs, 1e-6)) ** 8)) * (
                1.0 / np.sqrt(1.0 + (full_freqs / max(hi_c, flo + 1.0)) ** 8)
            )
            band_sig = np.fft.irfft(full_spec * filt_m, mono.size)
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

    return {
        "available": True,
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


def acoustic_profile(inp: Input, focus: tuple[float, float] | None = None) -> Measurement:
    """Bounded-memory deterministic acoustic profile of a single audio input."""
    start_frame, frames = _focus_frames(inp, focus)
    sr = inp.format.sample_rate
    max_frames = int(60.0 * sr)
    use_frames = min(frames, max_frames)
    data = _read_frames(Path(inp.path), start_frame, use_frames)
    base_s = start_frame / sr
    result = _profile_arrays(data, sr, base_s)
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
    source = Path(inp.path)
    if _file_sha256(source) != inp.sha256:
        raise IdentityError(f"input {inp.label} changed since identification: {source}")
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] == 0:
        raise AudioError(f"diagnostic transform {tag} yielded empty audio on {inp.label}")
    if wire:
        fmt, subtype, ext = _wire_format_spec()
        out_sr = _wire_sample_rate(sr, wire_sr, fmt)
        key = f"diagw:{tag}:{extra_key}:{arr.shape[0]}:{out_sr}:{fmt}:{subtype}".encode()
        param_hash = hashlib.sha256(key).hexdigest()[:16]
        target = cache / "derived" / f"{inp.sha256}-{tag}-{param_hash}{ext}"
        if not (target.is_file() and target.stat().st_size > 0):
            _write_derived(
                target,
                source,
                0,
                int(arr.shape[0]),
                sr,
                1,
                subtype,
                cache,
                samples=arr,
                out_format=fmt,
                wire_sr=out_sr,
                wire_mono=True,
            )
        derived_sha = _file_sha256(target)
        return Transport(
            input=inp.label,
            path=str(target),
            sha256=derived_sha,
            operation="excerpt",
            offset_s=max(0.0, offset_s),
            duration_s=int(arr.shape[0]) / sr,
            sample_rate=out_sr,
            channels=1,
        )
    subtype = _derive_subtype(inp.format.subtype)
    key = f"diag:{tag}:{extra_key}:{arr.shape[0]}:{arr.shape[1]}:{subtype}".encode()
    param_hash = hashlib.sha256(key).hexdigest()[:16]
    target = cache / "derived" / f"{inp.sha256}-{tag}-{param_hash}.flac"
    _write_derived(target, source, 0, int(arr.shape[0]), sr, int(arr.shape[1]), subtype, cache, samples=arr)
    derived_sha = _file_sha256(target)
    return Transport(
        input=inp.label,
        path=str(target),
        sha256=derived_sha,
        operation="excerpt",
        offset_s=max(0.0, offset_s),
        duration_s=int(arr.shape[0]) / sr,
        sample_rate=sr,
        channels=int(arr.shape[1]),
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
    if _file_sha256(Path(a.path)) != a.sha256 or _file_sha256(Path(b.path)) != b.sha256:
        raise IdentityError("input changed since identification")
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
    xa = _read_frames(Path(a.path), a_lo, n)
    xb = _read_frames(Path(b.path), b_lo, n)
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
    sr = inp.format.sample_rate
    lo = max(0, round(span[0] * sr))
    hi = min(inp.format.frames, round(span[1] * sr))
    if hi <= lo:
        raise AudioError("diagnostic_band_isolate span empty")
    data = _read_frames(Path(inp.path), lo, hi - lo)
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
    sr = inp.format.sample_rate
    lo = max(0, round(span[0] * sr))
    hi = min(inp.format.frames, round(span[1] * sr))
    if hi <= lo:
        raise AudioError("diagnostic_mid_side span empty")
    data = _read_frames(Path(inp.path), lo, hi - lo)
    if data.shape[1] < 2:
        mono = data[:, 0:1] if mode == "mid" else np.zeros((data.shape[0], 1))
    elif mode == "mid":
        mono = ((data[:, 0] + data[:, 1]) * 0.5)[:, None]
    else:
        mono = ((data[:, 0] - data[:, 1]) * 0.5)[:, None]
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
    sr = inp.format.sample_rate
    lo = max(0, round(span[0] * sr))
    hi = min(inp.format.frames, round(span[1] * sr))
    if hi <= lo:
        raise AudioError("diagnostic_time_stretch span empty")
    data = _read_frames(Path(inp.path), lo, hi - lo)
    cols = [_phase_vocoder_mono(data[:, c], rate) for c in range(int(data.shape[1]))]
    min_len = min(c.size for c in cols)
    stretched = np.stack([c[:min_len] for c in cols], axis=1)
    normed, _ = _normalize_peak(stretched, target_peak=0.85)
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
    sr = inp.format.sample_rate
    lo = max(0, round(span[0] * sr))
    hi = min(inp.format.frames, round(span[1] * sr))
    if hi <= lo:
        raise AudioError("diagnostic_mushra_anchor span empty")
    data = _read_frames(Path(inp.path), lo, hi - lo)
    freqs = np.fft.rfftfreq(data.shape[0], 1.0 / sr)
    filt = 1.0 / np.sqrt(1.0 + (freqs / max(cutoff_hz, 200.0)) ** 12)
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
    sr = inp.format.sample_rate
    lo = max(0, round(span[0] * sr))
    hi = min(inp.format.frames, round(span[1] * sr))
    if hi <= lo:
        raise AudioError("diagnostic_register_bands span empty")
    data = _read_frames(Path(inp.path), lo, hi - lo)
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
        mask = (1.0 / np.sqrt(1.0 + (f_lo / np.maximum(freqs, 1e-6)) ** 8)) * (
            1.0 / np.sqrt(1.0 + (freqs / hi_c) ** 8)
        )
        filtered = np.fft.irfft(spec * mask, n=mono.size)
        normed, _ = _normalize_peak(filtered)
        out[label] = _write_diagnostic(
            inp,
            cache_dir,
            label.lower(),
            normed,
            lo / sr,
            sr,
            f"{lo}:{hi}:{f_lo:.0f}:{hi_c:.0f}",
            wire=wire,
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
    sr = inp.format.sample_rate
    lo = max(0, round(span[0] * sr))
    hi = min(inp.format.frames, round(span[1] * sr))
    if hi <= lo:
        raise AudioError("diagnostic_mushra_anchor_set span empty")
    data = _read_frames(Path(inp.path), lo, hi - lo)
    mono = data.mean(axis=1)
    freqs = np.fft.rfftfreq(mono.size, 1.0 / sr)
    spec = np.fft.rfft(mono)
    variants: tuple[tuple[str, npt.NDArray[Any]], ...] = (
        ("ref", mono),
        ("lp_3500", np.fft.irfft(spec / np.sqrt(1.0 + (freqs / 3500.0) ** 12), n=mono.size)),
        ("lp_1200", np.fft.irfft(spec / np.sqrt(1.0 + (freqs / 1200.0) ** 12), n=mono.size)),
        ("lp_700", np.fft.irfft(spec / np.sqrt(1.0 + (freqs / 700.0) ** 12), n=mono.size)),
        (
            "hp_1800",
            np.fft.irfft(spec / np.sqrt(1.0 + (1800.0 / np.maximum(freqs, 1e-6)) ** 12), n=mono.size),
        ),
    )
    return {
        name: _write_diagnostic(
            inp,
            cache_dir,
            f"mushra-{name}",
            arr,
            lo / sr,
            sr,
            f"{lo}:{hi}:{name}",
            wire=wire,
        )
        for name, arr in variants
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

    if max_spans >= 2 and n_sec >= win_sec * max_spans:
        spans: list[tuple[float, float]] = []
        for k in range(max_spans):
            z_lo = (n_sec * k) // max_spans
            z_hi = (n_sec * (k + 1)) // max_spans
            hi_bound = max(z_lo, min(n_sec - win_sec, z_hi - win_sec))
            best_st = max(range(z_lo, hi_bound + 1), key=_window_score)
            if not _window_active(best_st):
                continue
            s0, s1 = _span_at(float(best_st))
            if all(min(s1, e) - max(s0, b) <= 0.0 for b, e in spans):
                spans.append((s0, s1))
        if len(spans) < max_spans:
            cand_all = sorted(range(0, max(1, n_sec - win_sec + 1)), key=lambda i: -_window_score(i))
            for st in cand_all:
                if len(spans) >= max_spans:
                    break
                if not _window_active(st):
                    continue
                s0, s1 = _span_at(float(st))
                if all(min(s1, e) - max(s0, b) <= 0.0 for b, e in spans):
                    spans.append((s0, s1))
        if spans:
            spans.sort(key=lambda sp: sp[0])
            return tuple(spans)

    max_st = max(0, n_sec - win_sec)
    cand_starts = sorted(range(0, max_st + 1), key=lambda i: -_window_score(i))
    best_first = cand_starts[0] if cand_starts else 0
    spans = [_span_at(float(best_first))]
    if max_spans <= 1:
        return tuple(spans)
    tail_start = max(0.0, dur - window_s)
    cand_floats: list[float] = [float(st) for st in cand_starts]
    if tail_start not in cand_floats:
        cand_floats.append(tail_start)
    for st_f in cand_floats:
        if len(spans) >= max_spans:
            break
        st_i = min(n_sec - 1, max(0, int(st_f)))
        if not _window_active(st_i):
            continue
        s0, s1 = _span_at(st_f)
        if all(min(s1, e) - max(s0, b) <= window_s * 0.25 for b, e in spans):
            spans.append((s0, s1))
    spans.sort(key=lambda sp: sp[0])
    return tuple(spans)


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
    results: list[dict[str, Any]] = []
    if before is not None and before.pcm_sha256 == subject.pcm_sha256:
        zero_rho = round(min(spectral_threshold_db, erb_threshold_db), 3)
        for prot in protections:
            if not prot.loci:
                results.append(
                    {
                        "id": prot.id,
                        "mode": "compare-change",
                        "loci_monitored": 0,
                        "satisfied": None,
                        "robustness_db": None,
                        "note": "no time loci specified in brief",
                    }
                )
                continue
            id_reports = [
                {
                    "start": loc.start,
                    "end": loc.end,
                    "voice": loc.voice,
                    "satisfied": True,
                    "robustness_db": zero_rho,
                    "spectral_stl": {
                        "satisfied": True,
                        "robustness": round(spectral_threshold_db, 3),
                        "worst_t": loc.start,
                        "worst_value": 0.0,
                        "samples": 1,
                    },
                    "erb_stl": {
                        "satisfied": True,
                        "robustness": round(erb_threshold_db, 3),
                        "worst_t": loc.start,
                        "worst_value": 0.0,
                        "samples": 1,
                    },
                }
                for loc in prot.loci
            ]
            results.append(
                {
                    "id": prot.id,
                    "mode": "compare-change",
                    "loci_monitored": len(id_reports),
                    "satisfied": True,
                    "robustness_db": zero_rho,
                    "loci": id_reports,
                }
            )
    elif (
        before is not None
        and diff_measurement is not None
        and diff_measurement.result.get("available")
        and before.format.sample_rate == subject.format.sample_rate
    ):
        sr = before.format.sample_rate
        lag_frames = round(float(diff_measurement.result.get("lag_s", 0.0)) * sr)
        a_base, b_base = (0, lag_frames) if lag_frames >= 0 else (-lag_frames, 0)
        ov_frames = min(before.format.frames - a_base, subject.format.frames - b_base)
        for prot in protections:
            if not prot.loci:
                results.append(
                    {
                        "id": prot.id,
                        "mode": "compare-change",
                        "loci_monitored": 0,
                        "satisfied": None,
                        "robustness_db": None,
                        "note": "no time loci specified in brief",
                    }
                )
                continue
            locus_reports: list[dict[str, Any]] = []
            for loc in prot.loci:
                pad_f = int(_SPECTRAL_WINDOW_S * sr)
                rel_lo = max(0, round(loc.start * sr) - a_base - pad_f)
                rel_hi = min(ov_frames, round(loc.end * sr) - a_base + pad_f)
                span_f = max(0, rel_hi - rel_lo)
                spec_windows: list[tuple[float, float, float]] = []
                erb_windows: list[tuple[float, float, float]] = []
                if span_f >= max(16, int(_SPECTRAL_WINDOW_S * sr)):
                    dist_l, erb_l, _alive_l, _ = _spectral_and_erb_distances(
                        Path(before.path), Path(subject.path), a_base + rel_lo, b_base + rel_lo, span_f, sr
                    )
                    off_l = (a_base + rel_lo) / sr
                    for wi in range(int(dist_l.size)):
                        ws = off_l + wi * _SPECTRAL_HOP_S
                        we = ws + _SPECTRAL_WINDOW_S
                        spec_windows.append((ws, we, float(dist_l[wi])))
                        erb_windows.append((ws, we, float(erb_l[wi])))
                s_stl = stl_robustness(
                    spec_windows, loc.start, loc.end, spectral_threshold_db, upper_bound=True
                )
                e_stl = stl_robustness(erb_windows, loc.start, loc.end, erb_threshold_db, upper_bound=True)
                s_rho, e_rho = s_stl["robustness"], e_stl["robustness"]
                worst_rho = (
                    round(min(float(s_rho), float(e_rho)), 3)
                    if (s_rho is not None and e_rho is not None)
                    else None
                )
                locus_reports.append(
                    {
                        "start": loc.start,
                        "end": loc.end,
                        "voice": loc.voice,
                        "satisfied": bool(s_stl["satisfied"] and e_stl["satisfied"]),
                        "robustness_db": worst_rho,
                        "spectral_stl": s_stl,
                        "erb_stl": e_stl,
                    }
                )
            numeric_rhos = [
                float(lr["robustness_db"]) for lr in locus_reports if lr["robustness_db"] is not None
            ]
            overall_rho = round(min(numeric_rhos), 3) if numeric_rhos else None
            results.append(
                {
                    "id": prot.id,
                    "mode": "compare-change",
                    "loci_monitored": len(locus_reports),
                    "satisfied": all(bool(lr["satisfied"]) for lr in locus_reports),
                    "robustness_db": overall_rho,
                    "loci": locus_reports,
                }
            )
    else:
        # Single-file STL continuity monitoring over subject RMS envelope
        sr = subject.format.sample_rate
        win = max(1, int(0.2 * sr))
        hop = max(1, int(0.1 * sr))
        n_win = max(0, (subject.format.frames - win) // hop + 1)
        rms_windows: list[tuple[float, float, float]] = []
        block = int(10 * sr)
        per_block = max(1, (block - win) // hop)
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
        for prot in protections:
            if not prot.loci:
                results.append(
                    {
                        "id": prot.id,
                        "mode": "subject-continuity",
                        "loci_monitored": 0,
                        "satisfied": None,
                        "robustness_db": None,
                        "note": "no time loci specified in brief",
                    }
                )
                continue
            cont_reports: list[dict[str, Any]] = []
            for loc in prot.loci:
                c_stl = stl_robustness(
                    rms_windows, loc.start, loc.end, continuity_floor_dbfs, upper_bound=False
                )
                cont_reports.append(
                    {
                        "start": loc.start,
                        "end": loc.end,
                        "voice": loc.voice,
                        "satisfied": bool(c_stl["satisfied"]),
                        "robustness_db": c_stl["robustness"],
                        "continuity_stl": c_stl,
                    }
                )
            numeric_c = [float(lr["robustness_db"]) for lr in cont_reports if lr["robustness_db"] is not None]
            overall_c = round(min(numeric_c), 3) if numeric_c else None
            results.append(
                {
                    "id": prot.id,
                    "mode": "subject-continuity",
                    "loci_monitored": len(cont_reports),
                    "satisfied": all(bool(lr["satisfied"]) for lr in cont_reports),
                    "robustness_db": overall_c,
                    "loci": cont_reports,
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
    za = np.hstack([np.zeros((ma.shape[0], 1)), np.cumsum(ma, axis=1)])
    zb = np.hstack([np.zeros((mb.shape[0], 1)), np.cumsum(mb, axis=1)])
    la = 10.0 * np.log10(np.maximum(za[:, eb[1:]] - za[:, eb[:-1]], 1e-18))
    lb = 10.0 * np.log10(np.maximum(zb[:, eb[1:]] - zb[:, eb[:-1]], 1e-18))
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
                result["register_levels_db"] = profile["register_levels_db"]
                result["band_level_db"] = profile["band_level_db"]
                result["band_modulation_db"] = profile["band_modulation_db"]
                result["band_voice_clarity"] = profile["band_voice_clarity"]
                result["stationary_resonance"] = profile["stationary_resonance"]
                result["tuning_and_beating"] = profile["tuning_and_beating"]
        elif kind == "stereo":
            result = _stereo(data, inp.format.sample_rate, base_s)
        else:
            result = _onsets(data, inp.format.sample_rate, base_s)
            if profile.get("available"):
                result["opening_attack_rise_ms"] = profile["opening_attack_rise_ms"]
                result["coarse_register_entries_s"] = profile["coarse_register_entries_s"]
                result["onsets_with_peaks"] = profile["onsets_with_peaks"]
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
