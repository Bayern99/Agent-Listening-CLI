from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from agent_listening import audio
from conftest import sine, write_wav

SR = 48000


def _id(path, label="A", role="subject"):
    return audio.identify(path, label, role)


def test_identify_sha_matches_hashlib(wav_factory):
    path = wav_factory(sine(SR, 0.5))
    inp = _id(path)
    assert inp.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert inp.format.sample_rate == SR
    assert inp.format.channels == 2


def test_identify_rejects_non_audio(tmp_path):
    junk = tmp_path / "junk.txt"
    junk.write_text("not audio at all")
    with pytest.raises(audio.AudioError):
        _id(junk)


@given(st.floats(min_value=200, max_value=2000), st.floats(min_value=0.2, max_value=1.0))
@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_pcm_sha256_wav_flac_invariant(tmp_path, freq, seconds):
    data = (sine(SR, seconds, freq=freq) * 32767).astype(np.int16)
    wav = tmp_path / "a.wav"
    flac = tmp_path / "a.flac"
    sf.write(str(wav), data, SR, subtype="PCM_16", format="WAV")
    sf.write(str(flac), data, SR, subtype="PCM_16", format="FLAC")
    a, b = _id(wav), _id(flac)
    assert a.pcm_sha256 == b.pcm_sha256
    assert a.sha256 != b.sha256


def test_pcm_sha256_changes_on_one_sample(wav_factory, tmp_path):
    data = sine(SR, 0.5)
    path = wav_factory(data)
    data2 = data.copy()
    data2[1234, 0] = -data2[1234, 0]
    path2 = write_wav(tmp_path / "changed.wav", data2, SR)
    assert _id(path).pcm_sha256 != _id(path2).pcm_sha256


def test_transport_excerpt(wav_factory, tmp_path):
    data = sine(SR, 2.0)
    path = wav_factory(data)
    inp = _id(path)
    tr = audio.transport(inp, tmp_path / "cache", (0.5, 1.5))
    assert tr.operation == "excerpt"
    assert tr.offset_s == pytest.approx(0.5, abs=1e-4)
    assert tr.duration_s == pytest.approx(1.0, abs=1e-3)
    out = sf.read(tr.path, dtype="float64", always_2d=True)[0]
    ref = data[int(0.5 * SR) : int(1.5 * SR)]
    assert out.shape[0] == ref.shape[0]
    assert np.abs(out - ref).max() < 1e-3
    assert Path(tr.path).parent == (tmp_path / "cache" / "derived")
    assert tr.sha256 == hashlib.sha256(Path(tr.path).read_bytes()).hexdigest()


def test_transport_full_and_reuse(wav_factory, tmp_path):
    inp = _id(wav_factory(sine(SR, 0.5)))
    t1 = audio.transport(inp, tmp_path / "cache", None)
    t2 = audio.transport(inp, tmp_path / "cache", None)
    assert t1.path == t2.path and t1.sha256 == t2.sha256
    assert t1.operation == "full"


def test_transport_regenerates_tampered_cache(wav_factory, tmp_path):
    inp = _id(wav_factory(sine(SR, 0.5)))
    cache = tmp_path / "cache"
    t1 = audio.transport(inp, cache, None)
    Path(t1.path).write_bytes(b"tampered")
    t2 = audio.transport(inp, cache, None)
    assert t2.path == t1.path
    assert t2.sha256 == t1.sha256
    assert hashlib.sha256(Path(t2.path).read_bytes()).hexdigest() == t1.sha256


def test_transport_detects_modification(wav_factory, tmp_path):
    data = sine(SR, 1.0)
    path = wav_factory(data)
    inp = _id(path)
    write_wav(path, sine(SR, 1.0, freq=880.0), SR)
    with pytest.raises(audio.IdentityError):
        audio.transport(inp, tmp_path / "cache", None)


def test_write_derived_refuses_outside_cache(wav_factory, tmp_path):
    src = wav_factory(sine(SR, 0.5))
    with pytest.raises(audio.IdentityError):
        audio._write_derived(
            tmp_path / "elsewhere" / "out.flac", src, 0, 1000, SR, 2, "PCM_16", tmp_path / "cache"
        )


def test_write_derived_refuses_source_collision(wav_factory, tmp_path):
    src = wav_factory(sine(SR, 0.5))
    with pytest.raises(audio.IdentityError):
        audio._write_derived(src, src, 0, 1000, SR, 2, "PCM_16", src.parent)


def test_transport_refuses_target_collision(wav_factory, tmp_path):
    inp = _id(wav_factory(sine(SR, 0.5)))
    cache = tmp_path / "cache"
    cache.mkdir()
    blocker = cache / "derived"
    blocker.write_text("a directory should be here")
    with pytest.raises(OSError):
        audio.transport(inp, cache, None)


def test_source_untouched_after_transport(wav_factory, tmp_path):
    path = wav_factory(sine(SR, 0.5))
    before = path.read_bytes()
    inp = _id(path)
    audio.transport(inp, tmp_path / "cache", (0.1, 0.4))
    assert path.read_bytes() == before


def test_pcm_identity_measurement(wav_factory):
    data = sine(SR, 0.5)
    a = _id(wav_factory(data))
    b = _id(wav_factory(data.copy()))
    m = audio.pcm_identity(a, b)
    assert m.result["identical"] is True
    c = _id(wav_factory(sine(SR, 0.5, freq=880.0)))
    assert audio.pcm_identity(a, c).result["identical"] is False


def test_signal_difference_identical(wav_factory):
    data = sine(SR, 1.0)
    a = _id(wav_factory(data))
    b = _id(wav_factory(data.copy()))
    m = audio.signal_difference(a, b)
    assert m.result["available"] is True
    assert m.result["regions"] == []
    assert m.result["global_change"] is False


def test_signal_difference_low_noise(wav_factory):
    rng = np.random.default_rng(0)
    data = sine(SR, 2.0)
    noisy = data + rng.normal(0, 1e-6, data.shape)
    a = _id(wav_factory(data))
    b = _id(wav_factory(noisy))
    m = audio.signal_difference(a, b)
    assert m.result["regions"] == [], m.result


@given(st.floats(min_value=0.2, max_value=1.4))
@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_signal_difference_localized_change(tmp_path, change_start):
    seconds = 2.0
    a_data = sine(SR, seconds, freq=440.0, amp=0.2)
    b_data = a_data.copy()
    lo, hi = int(change_start * SR), int((change_start + 0.5) * SR)
    b_data[lo:hi] *= 3.0
    a = _id(write_wav(tmp_path / "a.wav", a_data, SR))
    b = _id(write_wav(tmp_path / "b.wav", b_data, SR))
    m = audio.signal_difference(a, b)
    regions = m.result["regions"]
    assert regions, m.result
    assert any(
        r["start"] <= change_start + 0.15 and r["end"] >= change_start + 0.5 - 0.15 for r in regions
    ), regions


def test_signal_difference_delayed_copy(tmp_path):
    sr = SR
    rng = np.random.default_rng(1)
    # pure tones are periodic, so a delay is not identifiable; use noise-dominated signal
    a_data = 0.05 * sine(sr, 2.0, freq=330.0) + 0.25 * rng.standard_normal((int(2.0 * sr), 2))
    pad = np.zeros((int(0.3 * sr), 2))
    b_data = np.concatenate([pad, a_data])
    a = _id(write_wav(tmp_path / "a.wav", a_data, sr))
    b = _id(write_wav(tmp_path / "b.wav", b_data, sr))
    m = audio.signal_difference(a, b)
    assert m.result["lag_s"] == pytest.approx(0.3, abs=0.05), m.result
    assert m.result["regions"] == [], m.result


def test_signal_difference_advanced_b_regions_in_a_time(tmp_path):
    """B = A advanced by 0.3 s (negative lag): regions must be in A's time base."""
    sr = SR
    rng = np.random.default_rng(2)
    a_data = 0.05 * sine(sr, 2.0, freq=330.0) + 0.25 * rng.standard_normal((int(2.0 * sr), 2))
    b_data = a_data[int(0.3 * sr) :].copy()
    b_data[int(0.8 * sr) : int(1.3 * sr)] *= 3.0  # corresponds to A-time 1.1-1.6 s
    a = _id(write_wav(tmp_path / "a.wav", a_data, sr))
    b = _id(write_wav(tmp_path / "b.wav", b_data, sr))
    m = audio.signal_difference(a, b)
    assert m.result["lag_s"] == pytest.approx(-0.3, abs=0.05), m.result
    regions = m.result["regions"]
    assert any(r["start"] <= 1.25 and r["end"] >= 1.45 for r in regions), regions
    # The trimmed 0.0-0.3 s audible intro in A is reported as an audible A-only head bounded within A.
    only_a = [r for r in regions if r.get("only_in") == "A"]
    assert only_a and all(
        0.0 <= r["start"] < r["end"] <= 0.35 and r.get("position") == "head" for r in only_a
    )


def test_signal_difference_residual_floor_in_near_silence(tmp_path):
    """-100 dBFS noise on a decaying tail is ratio-high but inaudible: no regions."""
    t = np.arange(int(4 * SR)) / SR
    env = 0.1 * np.exp(-t / 0.37)
    a_data = np.stack([env * np.sin(2 * np.pi * 220 * t)] * 2, axis=1)
    rng = np.random.default_rng(3)
    b_data = a_data + rng.normal(0, 1e-5, a_data.shape)
    a = _id(write_wav(tmp_path / "a.wav", a_data, SR))
    b = _id(write_wav(tmp_path / "b.wav", b_data, SR))
    m = audio.signal_difference(a, b)
    assert m.params["residual_floor_dbfs"] == -80
    assert m.result["regions"] == [], m.result["regions"]


def test_signal_difference_residual_floor_passes_real_change(tmp_path):
    """A residual around -40 dBFS is above the audibility floor and still marked."""
    t = np.arange(int(4 * SR)) / SR
    env = 0.1 * np.exp(-t / 0.37)
    a_data = np.stack([env * np.sin(2 * np.pi * 220 * t)] * 2, axis=1)
    rng = np.random.default_rng(4)
    b_data = a_data.copy()
    lo, hi = int(2.9 * SR), int(3.4 * SR)
    b_data[lo:hi] += rng.normal(0, 1e-2, (hi - lo, 2))
    a = _id(write_wav(tmp_path / "a.wav", a_data, SR))
    b = _id(write_wav(tmp_path / "b.wav", b_data, SR))
    m = audio.signal_difference(a, b)
    regions = m.result["regions"]
    assert any(r["start"] <= 3.0 and r["end"] >= 3.3 for r in regions), regions


def test_signal_difference_global_gain(tmp_path):
    a_data = sine(SR, 2.0)
    b_data = a_data * 2.0
    a = _id(write_wav(tmp_path / "a.wav", a_data, SR))
    b = _id(write_wav(tmp_path / "b.wav", b_data, SR))
    m = audio.signal_difference(a, b)
    assert m.result["global_change"] is True


def test_signal_difference_rate_mismatch(tmp_path):
    a = _id(write_wav(tmp_path / "a.wav", sine(SR, 0.5), SR))
    b = _id(write_wav(tmp_path / "b.wav", sine(44100, 0.5), 44100))
    m = audio.signal_difference(a, b)
    assert m.result["available"] is False


def test_describe_level_and_onsets(tmp_path):
    sr = SR
    clicks = np.zeros((sr,))
    for k in range(5):
        clicks[int(0.1 * sr + k * 0.2 * sr)] = 0.9
    data = np.stack([clicks, clicks], axis=1)
    path = write_wav(tmp_path / "clicks.wav", data, sr)
    inp = _id(path)
    out = {m.kind: m.result for m in audio.describe(inp, (0.0, 1.0), ("level", "onsets", "stereo"))}
    onsets = out["onsets"]["onsets"]
    detected = [o["t"] for o in onsets]
    for expected in [0.1, 0.3, 0.5, 0.7, 0.9]:
        assert any(abs(d - expected) < 0.02 for d in detected), detected
    assert out["level"]["peak_dbfs"] > -3
    assert out["stereo"]["windows"][0]["corr"] == pytest.approx(1.0)


def test_describe_spectrum_centroid(tmp_path):
    path = write_wav(tmp_path / "sine.wav", sine(SR, 1.0, freq=1000.0), SR)
    inp = _id(path)
    out = {m.kind: m.result for m in audio.describe(inp, (0.0, 1.0), ("spectrum",))}
    centroid = np.mean([w["centroid_hz"] for w in out["spectrum"]["windows"]])
    assert centroid == pytest.approx(1000.0, rel=0.15)


@pytest.mark.parametrize("seconds", [1, 2])
def test_stereo_profile_balance_floor_is_independent_of_recording_length(tmp_path, seconds):
    sr = 16000
    left = 0.3 * np.sin(2 * np.pi * 440 * np.arange(seconds * sr) / sr)
    path = tmp_path / "left-only.wav"
    sf.write(path, np.column_stack((left, np.zeros_like(left))), sr, subtype="FLOAT")
    stereo = audio.acoustic_profile(_id(path)).result["stereo"]
    assert stereo["lr_balance_db"] == 106.5
    assert stereo["side_mid_db"] == 0.0


def test_describe_mono_stereo_unavailable(tmp_path):
    path = write_wav(tmp_path / "mono.wav", sine(SR, 0.5)[:, :1], SR)
    inp = _id(path)
    out = {m.kind: m.result for m in audio.describe(inp, None, ("stereo",))}
    assert out["stereo"]["available"] is False


# --- spectral difference (phase-invariant) ---


def _voice(f0, partials, amp, seconds, seed):
    t = np.arange(int(SR * seconds)) / SR
    rng = np.random.default_rng(seed)
    sig = np.zeros_like(t)
    for h, a in enumerate(partials, start=1):
        sig += a * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 2 * np.pi))
    return amp * sig


def _mix(seconds=6.0, v3_seed=3, seed_base=0):
    """Three-voice multi-partial mix; v3 has a partial at 1500 Hz (375*4)."""
    v1 = _voice(110, [1, 0.5, 0.25, 0.12], 0.15, seconds, seed_base * 10 + 1)
    v2 = _voice(220, [1, 0.4, 0.2], 0.12, seconds, seed_base * 10 + 2)
    v3 = _voice(375, [1, 0.45, 0.22, 0.35], 0.10, seconds, v3_seed)
    return np.repeat((v1 + v2 + v3)[:, None], 2, axis=1)


def _v3(seconds=6.0, seed=3, f0=375.0):
    return np.repeat(_voice(f0, [1, 0.45, 0.22, 0.35], 0.10, seconds, seed)[:, None], 2, axis=1)


def _spectral(tmp_path, a_data, b_data):
    a = _id(write_wav(tmp_path / "a.wav", a_data, SR), "A", "before")
    b = _id(write_wav(tmp_path / "b.wav", b_data, SR), "B", "after")
    return audio.signal_difference(a, b).result


def test_spectral_phase_only_no_regions(tmp_path):
    """Same tones, new oscillator start phases: waveform diff is global, spectral is clean."""
    res = _spectral(tmp_path, _mix(), _mix(v3_seed=13, seed_base=1))
    spec = res["spectral"]
    assert spec["available"] is True
    assert spec["regions"] == [], spec["regions"]
    assert spec["global_change"] is False


def test_spectral_tiny_noise_no_regions(tmp_path):
    a = _mix()
    b = a + 1e-5 * np.random.default_rng(0).standard_normal(a.shape)
    res = _spectral(tmp_path, a, b)
    assert res["spectral"]["regions"] == [], res["spectral"]["regions"]


def test_spectral_detuned_voice_region(tmp_path):
    a = _mix()
    b = a.copy()
    lo, hi = int(2.0 * SR), int(4.0 * SR)
    b[lo:hi] += (_v3(f0=375 * 2 ** (50 / 1200), seed=9) - _v3())[lo:hi]
    res = _spectral(tmp_path, a, b)
    regions = res["spectral"]["regions"]
    assert any(r["start"] <= 2.1 and r["end"] >= 3.9 for r in regions), regions


def test_spectral_gain_drop_region(tmp_path):
    a = _mix()
    b = a.copy()
    lo, hi = int(2.0 * SR), int(4.0 * SR)
    b[lo:hi] += (10 ** (-9 / 20) - 1.0) * _v3()[lo:hi]
    res = _spectral(tmp_path, a, b)
    assert res["spectral"]["regions"], res["spectral"]


def _peaking(x, f0, q, gain_db):
    a_lin = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / SR
    alpha = np.sin(w0) / (2 * q)
    b0, b1, b2 = 1 + alpha * a_lin, -2 * np.cos(w0), 1 - alpha * a_lin
    a0, a1, a2 = 1 + alpha / a_lin, -2 * np.cos(w0), 1 - alpha / a_lin
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1, a1 / a0, a2 / a0])
    y = np.zeros_like(x)
    for i in range(2, x.shape[0]):
        y[i] = b[0] * x[i] + b[1] * x[i - 1] + b[2] * x[i - 2] - a[1] * y[i - 1] - a[2] * y[i - 2]
    return y


def test_spectral_eq_boost_region(tmp_path):
    a = _mix()
    b = a.copy()
    lo, hi = int(2.0 * SR), int(4.0 * SR)
    v3 = _v3()
    v3_eq = np.repeat(_peaking(v3[:, 0], 1500, 8, 12)[:, None], 2, axis=1)
    b[lo:hi] += (v3_eq - v3)[lo:hi]
    res = _spectral(tmp_path, a, b)
    assert res["spectral"]["regions"], res["spectral"]


def _pluck_mix(attack_s, seconds=6.0):
    v1 = _voice(110, [1, 0.5, 0.25, 0.12], 0.15, seconds, 1)
    v3 = _voice(375, [1, 0.45, 0.22, 0.35], 0.10, seconds, 3)
    pluck = np.zeros(int(SR * seconds))
    for start in np.arange(0, seconds, 1.0):
        n = int(SR * min(1.0, seconds - start))
        t = np.arange(n) / SR
        env = np.minimum(t / attack_s, 1.0) * np.exp(-3 * t)
        ph = np.sin(2 * np.pi * 220 * t) + 0.4 * np.sin(2 * np.pi * 440 * t)
        pluck[int(start * SR) : int(start * SR) + n] += 0.15 * env * ph
    return np.repeat((v1 + pluck + v3)[:, None], 2, axis=1)


def test_spectral_attack_change_region(tmp_path):
    res = _spectral(tmp_path, _pluck_mix(0.010), _pluck_mix(0.150))
    assert res["spectral"]["regions"], res["spectral"]


def test_spectral_identical_inputs(tmp_path):
    res = _spectral(tmp_path, _mix(), _mix())
    spec = res["spectral"]
    assert spec["available"] is True
    assert spec["regions"] == []
    assert spec["changed_fraction"] == 0


# --- ERB/JND masking, A/B symmetry, diagnostic transforms, acoustic profile, STL, ddmin ---


@given(
    st.floats(min_value=150.0, max_value=1200.0),
    st.integers(min_value=0, max_value=999),
)
@example(174.625, 0)
@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_adversarial_zero_false_positive_nearnull_and_phase(tmp_path, freq, seed):
    """Adversarial property: -100 dBFS noise, polarity flip, and all-pass never trigger audible_change."""
    t = np.arange(int(SR * 2.0)) / SR
    sig = 0.2 * (np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(2 * np.pi * 2 * freq * t))
    base = np.stack([sig, sig], axis=1)
    rng = np.random.default_rng(seed)
    noisy = base + rng.normal(0, 1e-5, base.shape)
    res_null = _spectral(tmp_path, base, noisy)
    assert res_null["audible_change"] is False and res_null["diagnoses"] == []

    res_flip = _spectral(tmp_path, base, -base)
    assert res_flip["audible_change"] is False and res_flip["diagnoses"] == []

    freqs = np.fft.rfftfreq(len(base), 1.0 / SR)
    ap = np.exp(-1j * 2.0 * np.arctan(freqs / 600.0))
    dispersed = np.fft.irfft(np.fft.rfft(base, axis=0) * ap[:, None], len(base), axis=0)
    res_ap = _spectral(tmp_path, base, dispersed)
    assert res_ap["audible_change"] is False and res_ap["diagnoses"] == []


def test_deterministic_diagnosis_ab_symmetry_all_families(tmp_path):
    """Every core acoustic edit is diagnosed with the right aspect AND identical aspect under A <-> B swap."""
    t = np.arange(int(SR * 4.0)) / SR
    step = 0.5
    v1, v2 = np.zeros_like(t), np.zeros_like(t)
    for i, f0 in enumerate((110.0, 130.8, 146.8, 130.8, 110.0, 123.5, 130.8, 110.0)):
        loc = t - i * step
        on = (loc >= 0) & (loc < step)
        env = np.minimum(1.0, loc[on] / 0.015) * np.exp(-3.0 * loc[on] / step)
        v1[on] += 0.18 * env * (np.sin(2 * np.pi * f0 * loc[on]) + 0.4 * np.sin(4 * np.pi * f0 * loc[on]))
        v2[on] += (
            0.16
            * env
            * (
                np.sin(2 * np.pi * 3.0 * f0 * loc[on])
                + 0.35 * np.sin(2 * np.pi * 6.0 * f0 * loc[on])
                + 0.25 * np.sin(2 * np.pi * 12.0 * f0 * loc[on])
            )
        )
    base = np.stack([v1 + v2, v1 + v2], axis=1)
    w = ((t >= 1.0) & (t <= 3.0)).astype(float)

    def check_sym(mod, expected):
        r_ab = _spectral(tmp_path, base, mod)
        r_ba = _spectral(tmp_path, mod, base)
        a_ab = [d["aspect"] for d in r_ab["diagnoses"]]
        a_ba = [d["aspect"] for d in r_ba["diagnoses"]]
        assert a_ab == a_ba, (a_ab, a_ba)
        assert any(a in expected for a in a_ab), (a_ab, expected)

    # 1. Timing delay (200 ms on v1)
    d = int(0.2 * SR)
    check_sym(
        np.stack([v1 * (1 - w) + np.concatenate([np.zeros(d), v1[:-d]]) * w + v2] * 2, axis=1), ("rhythm",)
    )
    # 2. Resonance boost at 1500 Hz on v2
    v2_eq = _peaking(v2, 1500.0, 8.0, 14.0)
    check_sym(np.stack([v1 + v2 * (1 - w) + v2_eq * w] * 2, axis=1), ("timbre",))
    # 3. Mute v2
    check_sym(np.stack([v1 + v2 * (1 - w)] * 2, axis=1), ("texture",))
    # 4. Uniform dynamics +6 dB
    check_sym(base * (1.0 + w)[:, None], ("dynamics",))
    # 5. Stereo pan
    check_sym(np.stack([v1 + v2 * (1.0 + 0.6 * w), v1 + v2 * (1.0 - 0.6 * w)], axis=1), ("space",))


def test_diagnostic_audio_transforms_and_mushra_anchor(tmp_path):
    t = np.arange(int(SR * 2.0)) / SR
    a_sig = np.stack([0.2 * np.sin(2 * np.pi * 440 * t) + 0.15 * np.sin(2 * np.pi * 6000 * t)] * 2, axis=1)
    b_sig = a_sig.copy()
    b_sig[:, 0] += 0.05 * np.sin(2 * np.pi * 1500 * t)
    pa = _id(write_wav(tmp_path / "a.wav", a_sig, SR), "A", "before")
    pb = _id(write_wav(tmp_path / "b.wav", b_sig, SR), "B", "after")
    cache = tmp_path / "cache"

    tr_res, gain_db = audio.diagnostic_residual(pa, pb, 0.0, (0.2, 1.5), cache)
    assert Path(tr_res.path).is_file() and gain_db > 0
    tr_band, _ = audio.diagnostic_band_isolate(pb, (0.2, 1.5), 1200.0, 1800.0, cache)
    assert Path(tr_band.path).is_file()
    tr_side, _ = audio.diagnostic_mid_side(pb, (0.2, 1.5), "side", cache)
    assert tr_side.channels == 1
    tr_slow = audio.diagnostic_time_stretch(pa, (0.2, 1.2), 0.5, cache)
    assert tr_slow.duration_s == pytest.approx(2.0, abs=0.15)
    tr_anc = audio.diagnostic_mushra_anchor(pa, (0.0, 1.5), cache, cutoff_hz=3500.0)
    anc_arr, _ = sf.read(tr_anc.path, dtype="float64", always_2d=True)
    sp = np.abs(np.fft.rfft(anc_arr[:, 0] * np.hanning(anc_arr.shape[0]))) ** 2
    fr = np.fft.rfftfreq(anc_arr.shape[0], 1.0 / SR)
    p440 = sp[(fr >= 400) & (fr <= 480)].sum()
    p6k = sp[(fr >= 5800) & (fr <= 6200)].sum()
    assert 10 * np.log10(max(p6k, 1e-30) / max(p440, 1e-30)) < -20.0


def test_acoustic_profile_and_stl_monitor(tmp_path):
    from agent_listening.evidence import BriefLocus, Protection

    t = np.arange(int(SR * 4.0)) / SR
    a_sig = np.stack([0.2 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    b_sig = a_sig.copy()
    b_sig[int(2.5 * SR) : int(3.5 * SR)] *= 3.0
    ia = _id(write_wav(tmp_path / "a.wav", a_sig, SR), "A", "before")
    ib = _id(write_wav(tmp_path / "b.wav", b_sig, SR), "B", "subject")
    prof = audio.acoustic_profile(ia)
    assert prof.result["available"] is True
    assert abs(prof.result["tuning_and_beating"]["opening_octave_err_cents"]["mid_to_high"]) < 5.0

    diff = audio.signal_difference(ia, ib)
    prots = (
        Protection("p_ok", "opening preserved", (BriefLocus(0.2, 1.5),)),
        Protection("p_bad", "late section preserved", (BriefLocus(2.5, 3.5),)),
    )
    stl_m = audio.monitor_protect_stl(prots, subject=ib, before=ia, diff_measurement=diff)
    by_id = {p["id"]: p for p in stl_m.result["protections"]}
    assert by_id["p_ok"]["satisfied"] is True and by_id["p_ok"]["robustness_db"] > 0
    assert by_id["p_bad"]["satisfied"] is False and by_id["p_bad"]["robustness_db"] < 0


def test_delta_debug_stems_isolates_single_and_detects_bus(tmp_path):
    t = np.arange(int(SR * 3.0)) / SR
    s1 = np.stack([0.18 * np.sin(2 * np.pi * 150 * t)] * 2, axis=1)
    s2 = np.stack([0.18 * np.sin(2 * np.pi * 370 * t)] * 2, axis=1)
    s3 = np.stack([0.18 * np.sin(2 * np.pi * 880 * t)] * 2, axis=1)
    s2_b = s2.copy()
    s2_b[int(0.8 * SR) : int(2.2 * SR)] *= 0.1
    files = {}
    for k, arr in (
        ("s1a", s1),
        ("s1b", s1),
        ("s2a", s2),
        ("s2b", s2_b),
        ("s3a", s3),
        ("s3b", s3),
        ("ma", s1 + s2 + s3),
        ("mb", s1 + s2_b + s3),
    ):
        files[k] = _id(write_wav(tmp_path / f"{k}.wav", arr, SR), k, "before")
    dd = audio.delta_debug_stems(
        files["ma"],
        files["mb"],
        [
            ("low", files["s1a"], files["s1b"]),
            ("mid", files["s2a"], files["s2b"]),
            ("high", files["s3a"], files["s3b"]),
        ],
    )
    assert dd.result["culprit_stems"] == ["mid"]
    assert set(dd.result["unchanged_stems"]) == {"low", "high"}
    assert dd.result["residual_bus_unexplained_db"] < -50.0


def test_adversarial_zero_fp_sub60hz_and_dc_with_nearnull(tmp_path):
    """Adversarial regression: -100 dBFS noise over 30 Hz sub-bass or DC never triggers spectral/audible."""
    t = np.arange(int(SR * 2.0)) / SR
    rng = np.random.default_rng(11)
    for base in (
        np.stack([0.2 * np.sin(2 * np.pi * 30.0 * t)] * 2, axis=1),
        np.full((int(SR * 2.0), 2), 0.3),
    ):
        noisy = base + rng.normal(0, 1e-5, base.shape)
        res = _spectral(tmp_path, base, noisy)
        assert res["audible_change"] is False, res
        assert res["spectral"]["regions"] == [], res["spectral"]
        assert res["diagnoses"] == [], res["diagnoses"]


def test_equal_power_pan2_stereo_and_resonance_vs_balance_separation(tmp_path):
    """Equal-power Pan2 -> stereo; masked/breathy resonance -> resonance; bell melody -> balance."""
    t = np.arange(int(SR * 4.0)) / SR
    # 1. Equal-power Pan2 center -> left
    s = 0.2 * (np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 440 * t))
    pan_a = np.stack([s * np.sqrt(0.5), s * np.sqrt(0.5)], axis=1)
    pan_b = pan_a.copy()
    w = (t >= 1.0) & (t <= 3.0)
    pan_b[w, 0] = s[w]
    pan_b[w, 1] = 0.0
    r_pan = _spectral(tmp_path, pan_a, pan_b)
    assert any(d["aspect"] == "space" and d["change_kind"] == "stereo" for d in r_pan["diagnoses"]), r_pan[
        "diagnoses"
    ]

    # 2. Masked 4-voice low-amplitude Q=8 resonance at 1500 Hz -> timbre/resonance (voi=False)
    v1 = sum((0.18 / h) * np.sin(2 * np.pi * 440 * h * t + h) for h in range(1, 7))
    v2 = sum((0.15 / h) * np.sin(2 * np.pi * 330 * h * t + 2 * h) for h in range(1, 7))
    v3 = sum((0.15 / h) * np.sin(2 * np.pi * 220 * h * t + 3 * h) for h in range(1, 7))
    v4 = sum((0.20 / (h**1.8)) * np.sin(2 * np.pi * 110 * h * t + 4 * h) for h in range(1, 18))
    v4_res = _peaking(v4, 1500.0, 8.0, 15.0)
    ma = np.stack([v1 + v2 + v3 + v4] * 2, axis=1)
    mb = np.stack([v1 + v2 + v3 + v4_res] * 2, axis=1)
    d_mask = audio._diagnose_arrays(ma, mb, SR, 0.0, 4.0, 6.0)
    assert d_mask["aspect"] == "timbre" and d_mask["change_kind"] == "resonance" and d_mask["voi"] is False

    # 3. Breathy wind + Q=8 resonance at 2000 Hz -> timbre/resonance (not texture/entry)
    rng = np.random.default_rng(1)
    flute = (
        0.25 * np.sin(2 * np.pi * 520 * t)
        + 0.08 * np.sin(2 * np.pi * 1040 * t)
        + 0.03 * rng.normal(0, 1, t.size)
    )
    flute_res = _peaking(flute, 2000.0, 8.0, 15.0)
    d_br = audio._diagnose_arrays(
        np.stack([flute] * 2, axis=1), np.stack([flute_res] * 2, axis=1), SR, 0.0, 4.0, 15.0
    )
    assert d_br["aspect"] == "timbre" and d_br["change_kind"] == "resonance", d_br

    # 4. Melodic pure-sine bell voice lowered -9 dB -> dynamics/balance (not timbre/resonance)
    bell = np.zeros_like(t)
    for i, hz in enumerate((660.0, 740.0, 830.0, 880.0, 990.0, 880.0, 740.0, 660.0)):
        lo, hi = int(i * 0.5 * SR), int((i + 1) * 0.5 * SR)
        tl = np.arange(hi - lo) / SR
        bell[lo:hi] = (
            0.28
            * np.minimum(1.0, tl / 0.01)
            * np.exp(-3.0 * tl)
            * (np.sin(2 * np.pi * hz * tl) + 0.3 * np.sin(2 * np.pi * hz * 2.01 * tl))
        )
    low_v = 0.12 * np.sin(2 * np.pi * 220 * t)
    mid_v = 0.12 * np.sin(2 * np.pi * 330 * t)
    d_bal = audio._diagnose_arrays(
        np.stack([low_v + mid_v + bell] * 2, axis=1),
        np.stack([low_v + mid_v + 0.35 * bell] * 2, axis=1),
        SR,
        0.0,
        4.0,
        10.0,
    )
    assert d_bal["aspect"] == "dynamics" and d_bal["change_kind"] == "balance", d_bal


@given(
    f1=st.floats(min_value=100.0, max_value=600.0),
    f2=st.floats(min_value=200.0, max_value=1400.0),
    amp_a=st.floats(min_value=0.0, max_value=0.25),
    amp_b=st.floats(min_value=0.05, max_value=0.45),
    att_a=st.floats(min_value=0.002, max_value=0.10),
    att_b=st.floats(min_value=0.002, max_value=0.10),
    dc_a=st.floats(min_value=-0.15, max_value=0.15),
    dc_b=st.floats(min_value=-0.15, max_value=0.15),
    seed=st.integers(min_value=0, max_value=50),
)
@settings(max_examples=25, deadline=None)
def test_adversarial_diagnose_arrays_strict_ab_symmetry(f1, f2, amp_a, amp_b, att_a, att_b, dc_a, dc_b, seed):
    """Adversarial property: _diagnose_arrays aspect and voi are strictly invariant under A <-> B swap."""
    sr = 16000
    t = np.arange(int(1.2 * sr)) / sr
    rng = np.random.default_rng(seed)
    bg = 0.08 * np.sin(2 * np.pi * f1 * t) + 0.02 * rng.standard_normal(t.size)
    sa = bg + dc_a
    sb = bg + dc_b
    for k in range(3):
        lo = int(k * 0.4 * sr)
        n = int(0.36 * sr)
        tl = np.arange(n) / sr
        tone = np.sin(2 * np.pi * f2 * tl) + 0.5 * np.sin(4 * np.pi * f2 * tl)
        sa[lo : lo + n] += amp_a * np.minimum(1.0, tl / att_a) * np.exp(-5.0 * tl) * tone
        sb[lo : lo + n] += amp_b * np.minimum(1.0, tl / att_b) * np.exp(-5.0 * tl) * tone
    arr_a = np.stack([sa, sa], axis=1)
    arr_b = np.stack([sb, sb], axis=1)
    r_ab = audio._diagnose_arrays(arr_a, arr_b, sr, 0.0, 1.2, 8.0)
    r_ba = audio._diagnose_arrays(arr_b, arr_a, sr, 0.0, 1.2, 8.0)
    assert r_ab["aspect"] == r_ba["aspect"], (r_ab, r_ba)
    assert r_ab["voi"] == r_ba["voi"], (r_ab, r_ba)


def test_stl_monitor_long_clip_short_violation_and_identical(tmp_path):
    """Exact-locus STL catches a 0.16 s violation on a 180 s file and handles PCM-identical pairs."""
    from agent_listening.evidence import BriefLocus, Protection

    sr = 16000
    t = np.arange(int(180 * sr)) / sr
    x = np.stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    y = x.copy()
    i0, i1 = int(60.22 * sr), int(60.38 * sr)
    y[i0:i1] += 0.3 * np.sin(2 * np.pi * 2000 * t[i0:i1])[:, None]
    pa = write_wav(tmp_path / "long_a.wav", x, sr)
    pb = write_wav(tmp_path / "long_b.wav", y, sr)
    ia, ib = _id(pa, "A", "before"), _id(pb, "B", "subject")
    diff = audio.signal_difference(ia, ib)
    prot = (Protection("p1", "stay clean", (BriefLocus(60.0, 60.5),)),)
    stl_bad = audio.monitor_protect_stl(prot, subject=ib, before=ia, diff_measurement=diff)
    p_bad = stl_bad.result["protections"][0]
    assert p_bad["satisfied"] is False and p_bad["robustness_db"] < 0.0

    # Identical inputs -> compare-change satisfied=True with positive margin
    stl_id = audio.monitor_protect_stl(prot, subject=ia, before=ia, diff_measurement=None)
    p_id = stl_id.result["protections"][0]
    assert p_id["mode"] == "compare-change" and p_id["satisfied"] is True and p_id["robustness_db"] > 0.0


def test_delta_debug_stems_bus_gain_fit_and_empty_error(tmp_path):
    """Linear bus scaling (0.5x) yields near-zero unexplained bus residual; empty stems raise AudioError."""
    t = np.arange(int(SR * 2.0)) / SR
    s1 = np.stack([0.2 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1)
    s2 = np.stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    s2_b = s2.copy()
    s2_b[int(0.5 * SR) : int(1.5 * SR)] *= 0.2
    ma, mb = 0.5 * (s1 + s2), 0.5 * (s1 + s2_b)
    ids = {
        k: _id(write_wav(tmp_path / f"{k}.wav", arr, SR), k, "before")
        for k, arr in (("s1a", s1), ("s1b", s1), ("s2a", s2), ("s2b", s2_b), ("ma", ma), ("mb", mb))
    }
    dd = audio.delta_debug_stems(
        ids["ma"], ids["mb"], [("s1", ids["s1a"], ids["s1b"]), ("s2", ids["s2a"], ids["s2b"])]
    )
    assert dd.result["culprit_stems"] == ["s2"]
    assert dd.result["bus_gain_fit"] == pytest.approx(0.5, abs=0.02)
    assert dd.result["residual_bus_unexplained_db"] < -50.0
    with pytest.raises(audio.AudioError):
        audio.delta_debug_stems(ids["ma"], ids["mb"], [])


@given(
    f_left=st.floats(min_value=140.0, max_value=320.0),
    seed_a=st.integers(min_value=0, max_value=200),
    seed_b=st.integers(min_value=201, max_value=400),
)
@settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_adversarial_disjoint_stereo_phase_only_zero_fp(tmp_path, f_left, seed_a, seed_b):
    """Adversarial property: frequency-disjoint stereo phase-only re-renders never trigger audible_change."""
    t = np.arange(int(SR * 2.5)) / SR
    # Place right channel on an irrational ratio (sqrt(2) * 3.1) above left so harmonics stay disjoint
    f_right = f_left * 3.17

    def render(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        left = sum(
            (0.18 / h) * np.sin(2 * np.pi * f_left * h * t + rng.uniform(0, 2 * np.pi)) for h in (1, 2)
        )
        right = sum(
            (0.18 / h) * np.sin(2 * np.pi * f_right * h * t + rng.uniform(0, 2 * np.pi)) for h in (1, 2)
        )
        return np.stack([left, right], axis=1)

    base = render(seed_a)
    rephased = render(seed_b)
    for variant in (
        rephased,
        np.stack([-base[:, 0], base[:, 1]], axis=1),
        -base,
    ):
        res = _spectral(tmp_path, base, variant)
        assert res["audible_change"] is False, res
        assert res["diagnoses"] == [], res["diagnoses"]
        assert res["spectral"]["regions"] == [], res["spectral"]
        assert res["erb"]["regions"] == [], res["erb"]
        assert res["stereo"]["regions"] == [], res["stereo"]


def test_pitch_contour_half_second_boundary_notes():
    """0.5 s boundary windows isolate opening/closing notes without smearing adjacent 0.5 s notes."""
    sr = 24000
    notes_hz = [440.0, 493.9, 523.3, 587.3, 587.3, 622.3, 622.3, 698.5]
    segs = []
    t_note = np.arange(int(0.5 * sr)) / sr
    env = np.minimum(1.0, t_note / 0.01) * np.exp(-1.5 * t_note)
    for hz in notes_hz:
        segs.append(0.18 * env * (np.sin(2 * np.pi * hz * t_note) + 0.3 * np.sin(4 * np.pi * hz * t_note)))
    melody = np.concatenate(segs)
    t_all = np.arange(melody.size) / sr
    drone = 0.10 * (np.sin(2 * np.pi * 110.0 * t_all) + 0.3 * np.sin(2 * np.pi * 220.0 * t_all))
    arr = np.stack([melody + drone] * 2, axis=1)
    pc = audio._profile_arrays(arr, sr, 0.0)["tuning_and_beating"]["pitch_contour"]
    assert pc["start_hz"] == pytest.approx(440.0, abs=1.0)
    assert pc["end_hz"] == pytest.approx(698.5, abs=1.0)
    assert pc["drift_semitones"] == pytest.approx(8.0, abs=0.2)

    # Constant boundary pitch yields +0.0 (never -0.0)
    notes_const = [440.0, 523.3, 587.3, 440.0]
    segs_c = [0.18 * env * np.sin(2 * np.pi * hz * t_note) for hz in notes_const]
    arr_c = np.stack([np.concatenate(segs_c)] * 2, axis=1)
    pc_c = audio._profile_arrays(arr_c, sr, 0.0)["tuning_and_beating"]["pitch_contour"]
    assert pc_c["start_hz"] == pytest.approx(440.0, abs=1.0)
    assert pc_c["end_hz"] == pytest.approx(440.0, abs=1.0)
    assert pc_c["drift_semitones"] == 0.0
    assert str(pc_c["drift_semitones"]) == "0.0"


@given(
    f_start=st.floats(min_value=240.0, max_value=900.0),
    f_end=st.floats(min_value=240.0, max_value=900.0),
    f_mid=st.floats(min_value=240.0, max_value=900.0),
)
@settings(max_examples=12, deadline=None)
def test_adversarial_pitch_contour_boundary_accuracy(f_start, f_end, f_mid):
    """Adversarial property: 0.5 s opening/closing windows recover exact boundary note pitches."""
    sr = 24000
    t_n = np.arange(int(0.5 * sr)) / sr
    env = np.minimum(1.0, t_n / 0.01) * np.exp(-1.5 * t_n)
    sig = np.concatenate([0.2 * env * np.sin(2 * np.pi * hz * t_n) for hz in (f_start, f_mid, f_mid, f_end)])
    pc = audio._profile_arrays(np.stack([sig, sig], axis=1), sr, 0.0)["tuning_and_beating"]["pitch_contour"]
    expected_drift = 12.0 * float(np.log2(f_end / f_start))
    assert pc["start_hz"] == pytest.approx(f_start, abs=2.0)
    assert pc["end_hz"] == pytest.approx(f_end, abs=2.0)
    assert pc["drift_semitones"] == pytest.approx(expected_drift, abs=0.25)


def test_pitch_contour_ignores_trailing_silence_and_nearnull_noise():
    """Active-span boundary windows ignore trailing silence and never lock onto -100 dBFS noise."""
    sr = 24000
    t_n = np.arange(int(0.5 * sr)) / sr
    env = np.minimum(1.0, t_n / 0.01) * np.exp(-1.5 * t_n)
    active = np.concatenate([0.2 * env * np.sin(2 * np.pi * hz * t_n) for hz in (440.0, 523.3, 587.3, 698.5)])
    padded = np.concatenate([np.zeros(int(0.2 * sr)), active, np.zeros(int(2.0 * sr))])
    rng = np.random.default_rng(123)
    nearnull = padded + rng.normal(0.0, 1e-5, padded.shape)

    pc_clean = audio._profile_arrays(np.stack([padded, padded], axis=1), sr, 0.0)["tuning_and_beating"][
        "pitch_contour"
    ]
    pc_nn = audio._profile_arrays(np.stack([nearnull, nearnull], axis=1), sr, 0.0)["tuning_and_beating"][
        "pitch_contour"
    ]
    assert pc_clean["start_hz"] == pytest.approx(440.0, abs=1.5)
    assert pc_clean["end_hz"] == pytest.approx(698.5, abs=1.5)
    assert pc_clean["drift_semitones"] == pytest.approx(8.0, abs=0.2)
    assert pc_nn == pc_clean

    # Pure -100 dBFS noise must not report spurious boundary pitches
    only_noise = rng.normal(0.0, 1e-5, (int(2.0 * sr), 2))
    pc_noise = audio._profile_arrays(only_noise, sr, 0.0)["tuning_and_beating"]["pitch_contour"]
    assert pc_noise == {"start_hz": None, "end_hz": None, "drift_semitones": None}


def test_diagnostic_residual_aligns_positive_and_negative_lag(tmp_path):
    """diagnostic_residual aligns both positive and negative lags and sets offset_s in B's time base."""
    sr = 24000
    rng = np.random.default_rng(77)
    sig = 0.2 * rng.standard_normal(int(6.0 * sr))
    a_arr = np.stack([sig, sig], axis=1)

    # Positive lag (+2.0 s): B starts 2.0 s later, with an edit at t_A=2.5..3.5 (t_B=4.5..5.5)
    b_pos = np.concatenate([np.zeros((int(2.0 * sr), 2)), a_arr], axis=0)
    b_pos[int(4.5 * sr) : int(5.5 * sr)] *= 2.5
    pa, pb_pos = tmp_path / "a.wav", tmp_path / "b_pos.wav"
    sf.write(str(pa), a_arr, sr, subtype="PCM_24")
    sf.write(str(pb_pos), b_pos, sr, subtype="PCM_24")
    ia = audio.identify(pa, "A", "before")
    ib_pos = audio.identify(pb_pos, "B", "after")
    tr_pos, _ = audio.diagnostic_residual(ia, ib_pos, lag_s=2.0, span=(1.0, 5.0), cache_dir=tmp_path / "c1")
    assert tr_pos.input == "B"
    assert tr_pos.offset_s == pytest.approx(3.0, abs=1e-3)
    res_pos, _ = sf.read(tr_pos.path)
    # First 1.0 s of residual (t_A=1.0..2.0, t_B=3.0..4.0) is unedited -> ~0
    assert float(np.max(np.abs(res_pos[: int(1.0 * sr)]))) < 1e-3
    # Edit window (clip-local 1.5..2.5 s -> t_B=4.5..5.5 s) carries strong residual
    assert float(np.max(np.abs(res_pos[int(1.6 * sr) : int(2.4 * sr)]))) > 0.3

    # Negative lag (-2.0 s) where span[0] + lag < 0: jointly shifted so identical audio cancels to 0
    b_neg = a_arr[int(2.0 * sr) :].copy()
    pb_neg = tmp_path / "b_neg.wav"
    sf.write(str(pb_neg), b_neg, sr, subtype="PCM_24")
    ib_neg = audio.identify(pb_neg, "B", "after")
    tr_neg, _ = audio.diagnostic_residual(ia, ib_neg, lag_s=-2.0, span=(0.5, 5.0), cache_dir=tmp_path / "c2")
    assert tr_neg.offset_s == pytest.approx(0.0, abs=1e-3)
    assert tr_neg.duration_s == pytest.approx(3.0, abs=1e-2)
    res_neg, _ = sf.read(tr_neg.path)
    assert float(np.max(np.abs(res_neg))) < 1e-4


def test_acoustic_profile_octave_bands_and_rolloff():
    """acoustic_profile exposes unambiguous octave bands, rolloff85, centroid, RMS, and Hz band bounds."""
    sr = 48000
    t = np.arange(int(2.0 * sr)) / sr
    open_sig = (
        0.2 * np.sin(2 * np.pi * 220 * t)
        + 0.15 * np.sin(2 * np.pi * 880 * t)
        + 0.12 * np.sin(2 * np.pi * 3520 * t)
    )
    dull_sig = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 880 * t)
    p_open = audio._profile_arrays(np.stack([open_sig, open_sig], axis=1), sr, 0.0)
    p_dull = audio._profile_arrays(np.stack([dull_sig, dull_sig], axis=1), sr, 0.0)
    expected_oct = {"63", "125", "250", "500", "1000", "2000", "4000", "8000", "16000"}
    assert set(p_open["octave_bands_db"]) == expected_oct
    assert p_open["register_bands_hz"]["high"] == [750.0, 2000.0]
    assert p_open["register_bands_hz"]["air"] == [2000.0, 8000.0]
    assert p_open["octave_bands_db"]["4000"] - p_dull["octave_bands_db"]["4000"] > 30.0
    assert p_open["spectral_rolloff85_hz"] > 2500.0
    assert p_dull["spectral_rolloff85_hz"] < 1200.0
    assert p_open["spectral_center_hz"] > p_dull["spectral_center_hz"]
    assert -25.0 < p_open["overall_level_db"] < -5.0


def test_wire_transport_register_bands_mushra_anchors_and_roi(wav_factory, tmp_path):
    sr = 48000
    t = np.arange(int(6.0 * sr)) / sr
    # Pulsing sub-bass (60 Hz) + continuous mid pad (250 Hz) + pulsing high melody (1000 Hz)
    env_pulse = np.exp(-5.0 * ((t * 2.0) % 1.0))
    sig = (
        0.25 * env_pulse * np.sin(2 * np.pi * 60.0 * t)
        + 0.20 * np.sin(2 * np.pi * 250.0 * t)
        + 0.15 * env_pulse * np.sin(2 * np.pi * 1000.0 * t)
    )
    wav = wav_factory(np.stack([sig, sig], axis=1))
    inp = _id(wav)
    cache = tmp_path / "cache"

    # Wire transport downmixes to lightweight 16 kHz mono inline format
    tr_wire = audio.wire_transport(inp, cache, None)
    assert tr_wire.channels == 1
    assert tr_wire.sample_rate == 16000
    assert Path(tr_wire.path).stat().st_size < Path(wav).stat().st_size // 5
    # Excerpt wire transport and cache reuse
    tr_ex = audio.wire_transport(inp, cache, (1.0, 3.0))
    assert tr_ex.operation == "excerpt" and tr_ex.duration_s == pytest.approx(2.0, abs=1e-2)
    assert audio.wire_transport(inp, cache, (1.0, 3.0)).sha256 == tr_ex.sha256

    # Orthogonal register bands & 5-anchor MUSHRA set
    bands = audio.diagnostic_register_bands(inp, (0.5, 3.5), cache, wire=True)
    assert set(bands) == {"REG_LOW", "REG_MID", "REG_HIGH"}
    anchors = audio.diagnostic_mushra_anchor_set(inp, (0.5, 3.5), cache, wire=True)
    assert set(anchors) == {"ref", "lp_3500", "lp_1200", "lp_700", "hp_1800"}

    # RoI selection
    spans = audio.select_roi_spans(inp, max_spans=2, window_s=2.0)
    assert len(spans) == 2 and spans[0][0] < spans[1][0]
    assert spans[1][0] >= spans[0][1]

    # Band modulation depth separates articulated pulsing bands from steady mid pad
    prof = audio.acoustic_profile(inp).result
    assert prof["band_voice_clarity"]["sub_bass"] == "articulated"
    assert prof["band_voice_clarity"]["high"] == "articulated"
    assert prof["band_voice_clarity"]["mid"] == "steady"
    assert prof["band_modulation_db"]["high"] > prof["band_modulation_db"]["mid"] + 5.0


def test_wire_resample_anti_aliasing_44100_to_16000():
    """Band-limited FFT resampling rejects above-Nyquist energy on 44.1->16 kHz and handles tiny tails."""
    sr_in, sr_out = 44100, 16000
    t = np.arange(sr_in) / sr_in
    # 12 kHz tone is above 8 kHz target Nyquist and must be strongly attenuated (not aliased to 4 kHz)
    hi_tone = 0.8 * np.sin(2 * np.pi * 12000.0 * t)
    lo_tone = 0.8 * np.sin(2 * np.pi * 1000.0 * t)
    out_hi = audio._resample_mono_block(hi_tone, sr_in, sr_out)
    out_lo = audio._resample_mono_block(lo_tone, sr_in, sr_out)
    rms_hi = float(np.sqrt(np.mean(out_hi**2)))
    rms_lo = float(np.sqrt(np.mean(out_lo**2)))
    assert rms_lo > 0.45
    assert 20.0 * np.log10(max(rms_hi, 1e-12) / rms_lo) < -40.0
    # Tiny tail blocks still produce non-empty output
    tiny = audio._resample_mono_block(np.array([0.1, 0.2], dtype=np.float32), 48000, 16000)
    assert tiny.size >= 1


def test_balance_vs_attack_disambiguation(tmp_path):
    """Sustained voice-level balance drop with percussive bell notes must classify as dynamics, not attack."""
    sr = 48000
    t = np.arange(int(6.0 * sr)) / sr
    # Voice 1: multi-note melodic bell line with sharp attacks; Voice 2: lower accompaniment
    v1 = np.zeros_like(t)
    notes = (523.25, 659.25, 783.99, 987.77, 880.0, 698.46, 587.33, 1046.5, 932.33, 739.99, 622.25, 830.61)
    step = 6.0 / len(notes)
    for i, hz in enumerate(notes):
        loc = t - i * step
        on = (loc >= 0.0) & (loc < step)
        env = np.exp(-3.5 * loc[on] / step) * np.minimum(1.0, loc[on] / 0.008)
        v1[on] = env * (np.sin(2 * np.pi * hz * loc[on]) + 0.35 * np.sin(4 * np.pi * hz * loc[on]))
    v2 = 0.14 * np.sin(2 * np.pi * 196.0 * t) + 0.10 * np.sin(2 * np.pi * 293.7 * t)
    a = np.stack([0.50 * v1 + v2, 0.50 * v1 + v2], axis=1)
    b = np.stack([0.16 * v1 + v2, 0.16 * v1 + v2], axis=1)  # voice-balance drop (~-10 dB on v1, ~-4 dB mix)
    pa, pb = tmp_path / "bal_a.wav", tmp_path / "bal_b.wav"
    write_wav(pa, a, sr)
    write_wav(pb, b, sr)
    diff = audio.signal_difference(_id(pa, "A", "before"), _id(pb, "B", "after"))
    assert diff.result["audible_change"] is True
    assert any(d["aspect"] == "dynamics" for d in diff.result["diagnoses"])


def test_wire_transport_non_mpeg_sample_rates(tmp_path):
    """Wire transport snaps non-MPEG rates (<8 kHz or 10/14 kHz) to valid MPEG rates without failing."""
    cache = tmp_path / "cache"
    for sr, expected_sr in ((4000, 8000), (10000, 11025), (14000, 16000)):
        t = np.arange(sr * 2) / sr
        p = tmp_path / f"sr_{sr}.wav"
        write_wav(p, 0.3 * np.sin(2 * np.pi * 440.0 * t)[:, None], sr)
        inp = _id(p)
        tr = audio.wire_transport(inp, cache, None)
        assert tr.channels == 1
        assert tr.sample_rate == expected_sr
        assert Path(tr.path).is_file() and Path(tr.path).stat().st_size > 0
        bands = audio.diagnostic_register_bands(inp, (0.0, 1.5), cache, wire=True)
        assert bands and all(b.sample_rate == expected_sr for b in bands.values())


def test_select_roi_spans_silence_and_boundaries(tmp_path):
    """select_roi_spans skips silent strata, avoids silence-floor traps, and handles non-integer windows."""
    sr = 8000
    # 1. 60s leading silence + 60s tone (3x15s): zero spans may land in pure silence
    sig_a = np.concatenate([np.zeros(60 * sr), 0.4 * np.sin(2 * np.pi * 440.0 * np.arange(60 * sr) / sr)])
    pa = tmp_path / "lead_sil_120.wav"
    write_wav(pa, sig_a[:, None], sr)
    spans_a = audio.select_roi_spans(_id(pa), max_spans=3, window_s=15.0)
    assert len(spans_a) == 3
    assert all(s >= 59.0 for s, _ in spans_a)
    assert all(spans_a[i + 1][0] >= spans_a[i][1] for i in range(len(spans_a) - 1))

    # 2. 25s leading silence + 25s tone (1x20s): must not fall into leading silence
    sig_b = np.concatenate([np.zeros(25 * sr), 0.4 * np.sin(2 * np.pi * 440.0 * np.arange(25 * sr) / sr)])
    pb = tmp_path / "lead_sil_50.wav"
    write_wav(pb, sig_b[:, None], sr)
    spans_b = audio.select_roi_spans(_id(pb), max_spans=1, window_s=20.0)
    assert (
        len(spans_b) == 1 and spans_b[0][0] >= 24.0 and spans_b[0][1] - spans_b[0][0] == pytest.approx(20.0)
    )

    # 3. Late activity (48s silence + 2s tone, 1x20s): must cover the active tail
    sig_f = np.concatenate([np.zeros(48 * sr), 0.4 * np.sin(2 * np.pi * 440.0 * np.arange(2 * sr) / sr)])
    pf = tmp_path / "late_tail_50.wav"
    write_wav(pf, sig_f[:, None], sr)
    spans_f = audio.select_roi_spans(_id(pf), max_spans=1, window_s=20.0)
    assert len(spans_f) == 1 and spans_f[0][1] >= 49.0

    # 4. Non-integer window_s (3.4s on 6.5s tone, max_spans=2) keeps both spans
    sig_c = 0.4 * np.sin(2 * np.pi * 440.0 * np.arange(int(6.5 * sr)) / sr)
    pc = tmp_path / "nonint_65.wav"
    write_wav(pc, sig_c[:, None], sr)
    ic = _id(pc)
    spans_c = audio.select_roi_spans(ic, max_spans=2, window_s=3.4)
    assert len(spans_c) == 2 and spans_c[0][0] < spans_c[1][0]

    # 5. Zero max_spans or window_s returns empty tuple; all-silent track still returns valid spans
    assert audio.select_roi_spans(ic, max_spans=0, window_s=2.0) == ()
    assert audio.select_roi_spans(ic, max_spans=2, window_s=0.0) == ()
    ps = tmp_path / "all_silent.wav"
    write_wav(ps, np.zeros((60 * sr, 1)), sr)
    spans_s = audio.select_roi_spans(_id(ps), max_spans=2, window_s=15.0)
    assert len(spans_s) == 2 and spans_s[1][0] >= spans_s[0][1]


def _burst_signal(sr: int = 24000, seconds: float = 6.0) -> np.ndarray:
    rng = np.random.default_rng(222)
    t = np.arange(int(seconds * sr)) / sr
    sig = np.zeros(t.size)
    for start, end, freq in (
        (0.2, 0.60, 330),
        (0.81, 1.22, 500),
        (1.27, 1.92, 430),
        (2.41, 3.45, 610),
        (3.61, 5.17, 740),
    ):
        mask = (t >= start) & (t < end)
        ramp = np.minimum(np.minimum((t[mask] - start) * 25.0, (end - t[mask]) * 25.0), 1.0)
        sig[mask] = 0.45 * np.sin(2.0 * np.pi * freq * t[mask]) * ramp
    sig += 0.012 * rng.normal(size=t.size) * (np.abs(sig) > 0)
    return sig


def test_signal_difference_antiphase_multichannel_and_polarity_controls(tmp_path: Path) -> None:
    """Anti-phase stereo, channel-count mismatch, and ch3-4 edits are detected; polarity flips stay quiet."""
    sr = 24000
    sig = _burst_signal(sr)
    z = np.zeros_like(sig)
    wide = np.column_stack([sig, -sig])
    silent2 = np.column_stack([z, z])

    def run_pair(name: str, a_arr: np.ndarray, b_arr: np.ndarray) -> dict[str, object]:
        pa = tmp_path / f"{name}_a.wav"
        pb = tmp_path / f"{name}_b.wav"
        sf.write(str(pa), a_arr, sr, subtype="PCM_24")
        sf.write(str(pb), b_arr, sr, subtype="PCM_24")
        return audio.signal_difference(_id(pa, "A", "before"), _id(pb, "B", "after")).result

    r_sil = run_pair("side_sil", silent2, wide)
    assert r_sil["audible_change"] is True and r_sil["diagnoses"]
    assert r_sil["diagnoses"][0]["aspect"] == "texture"

    r_ms = run_pair("side_mono_st", z[:, None], wide)
    assert r_ms["audible_change"] is True and r_ms["diagnoses"]

    r_gain = run_pair("gain_side", wide, 0.5 * wide)
    assert r_gain["audible_change"] is True
    assert r_gain["diagnoses"][0]["change_kind"] == "dynamics"
    assert r_gain["stereo"]["max_ms_diff_db"] == 0.0

    ch4_a = np.column_stack([sig, sig, z, z])
    ch4_b = np.column_stack([sig, sig, sig, -sig])
    r_ch4 = run_pair("ch4", ch4_a, ch4_b)
    assert r_ch4["audible_change"] is True and r_ch4["diagnoses"]

    # Negative controls: pure polarity inversions and mono vs identical dual-mono
    r_inv = run_pair("inv_side", wide, -wide)
    assert r_inv["audible_change"] is False and r_inv["diagnoses"] == []

    r_inv4 = run_pair("inv_ch4", ch4_b, -ch4_b)
    assert r_inv4["audible_change"] is False and r_inv4["diagnoses"] == []

    r_dual = run_pair("mono_vs_dual", sig[:, None], np.column_stack([sig, sig]))
    assert r_dual["audible_change"] is False and r_dual["diagnoses"] == []


def test_signal_difference_subbass_40hz_and_polarity_control(tmp_path: Path) -> None:
    """Audible 30-50 Hz sub-bass vs silence is detected; 40 Hz polarity inversion stays quiet."""
    sr = 24000
    t = np.arange(2 * sr) / sr
    zeros = np.zeros_like(t)
    for freq in (30.0, 35.0, 40.0, 45.0, 50.0):
        tone = 0.5 * np.sin(2.0 * np.pi * freq * t)
        pa, pb = tmp_path / f"sub{int(freq)}_a.wav", tmp_path / f"sub{int(freq)}_b.wav"
        sf.write(str(pa), zeros, sr, subtype="PCM_24")
        sf.write(str(pb), tone, sr, subtype="PCM_24")
        res = audio.signal_difference(_id(pa, "A", "before"), _id(pb, "B", "after")).result
        assert res["audible_change"] is True and res["diagnoses"], freq

    t40 = 0.5 * np.sin(2.0 * np.pi * 40.0 * t)
    pa40, pb40 = tmp_path / "p40_a.wav", tmp_path / "p40_b.wav"
    sf.write(str(pa40), t40, sr, subtype="PCM_24")
    sf.write(str(pb40), -t40, sr, subtype="PCM_24")
    res_flip = audio.signal_difference(_id(pa40, "A", "before"), _id(pb40, "B", "after")).result
    assert res_flip["audible_change"] is False and res_flip["diagnoses"] == []


def test_signal_difference_short_35ms_and_trailing_tail_bounds(tmp_path: Path) -> None:
    """35 ms files and 35 ms trailing tails are detected without exceeding file duration."""
    sr = 24000
    sig = _burst_signal(sr)
    span = round(0.035 * sr)
    short = 0.7 * np.sin(2.0 * np.pi * 780.0 * np.arange(span) / sr) * np.hanning(span)

    pa, pb = tmp_path / "short_a.wav", tmp_path / "short_b.wav"
    sf.write(str(pa), np.zeros(span), sr, subtype="PCM_24")
    sf.write(str(pb), short, sr, subtype="PCM_24")
    ia, ib = _id(pa, "A", "before"), _id(pb, "B", "after")
    r_short = audio.signal_difference(ia, ib).result
    assert r_short["audible_change"] is True and r_short["diagnoses"]
    assert all(0.0 <= r["start"] < r["end"] <= ia.format.duration_s for r in r_short["regions"])

    # Polarity flip of 35 ms tone stays quiet
    pc = tmp_path / "short_neg.wav"
    sf.write(str(pc), -short, sr, subtype="PCM_24")
    r_short_flip = audio.signal_difference(ib, _id(pc, "C", "after")).result
    assert r_short_flip["audible_change"] is False and r_short_flip["diagnoses"] == []

    # Final 35 ms of a 3.035 s file
    j = 3 * sr
    pad_a = sig[: j + span].copy()
    pad_a[j:] = 0.0
    end_b = sig[: j + span].copy()
    end_b[j:] = short
    pfa, pfb = tmp_path / "fin_a.wav", tmp_path / "fin_b.wav"
    sf.write(str(pfa), pad_a, sr, subtype="PCM_24")
    sf.write(str(pfb), end_b, sr, subtype="PCM_24")
    ifa, ifb = _id(pfa, "A", "before"), _id(pfb, "B", "after")
    r_fin = audio.signal_difference(ifa, ifb).result
    assert r_fin["audible_change"] is True and r_fin["diagnoses"]
    assert any(r["start"] >= 2.95 and r["end"] <= ifa.format.duration_s for r in r_fin["regions"])
    assert all(0.0 <= d["start"] < d["end"] <= ifa.format.duration_s for d in r_fin["diagnoses"])


def test_signal_difference_lag_heads_tails_and_silent_padding(tmp_path: Path) -> None:
    """Bidirectional lag heads/tails distinguish audible additions from digital silence and stay in bounds."""
    sr = 24000
    sig = _burst_signal(sr)
    shift_n = round(0.4 * sr)
    delayed = np.concatenate([np.zeros(shift_n), sig[:-shift_n]])
    intro = delayed.copy()
    t_in = np.arange(shift_n) / sr
    intro[:shift_n] = 0.7 * np.sin(2.0 * np.pi * 985.0 * t_in) * np.hanning(shift_n)

    def run(name: str, a_arr: np.ndarray, b_arr: np.ndarray) -> tuple[audio.Input, audio.Input, dict]:
        pa, pb = tmp_path / f"{name}_a.wav", tmp_path / f"{name}_b.wav"
        sf.write(str(pa), a_arr, sr, subtype="PCM_24")
        sf.write(str(pb), b_arr, sr, subtype="PCM_24")
        ia, ib = _id(pa, "A", "before"), _id(pb, "B", "after")
        return ia, ib, audio.signal_difference(ia, ib).result

    # 1. Equal-length file with audible 0.4 s intro in B (positive lag)
    _ia, ib, r_intro = run("intro", sig, intro)
    assert r_intro["lag_s"] == pytest.approx(0.4, abs=0.02)
    assert r_intro["audible_change"] is True
    only_b = [r for r in r_intro["regions"] if r.get("only_in") == "B"]
    assert only_b and only_b[0]["position"] == "head" and 0.0 <= only_b[0]["start"] < only_b[0]["end"] <= 0.45
    assert not any(r.get("only_in") == "A" for r in r_intro["regions"])
    assert all(0.0 <= d["start"] < d["end"] <= ib.format.duration_s for d in r_intro["diagnoses"])

    # 2. Equal-length file with 0.4 s silence shift (both unmatched ends silent -> no audible change)
    _, _, r_sil_shift = run("sil_shift", sig, delayed)
    assert r_sil_shift["lag_s"] == pytest.approx(0.4, abs=0.02)
    assert r_sil_shift["audible_change"] is False and r_sil_shift["regions"] == []

    # 3. 1.0 s digital silence appended to B -> duration_diff_s recorded, NOT an audible change
    _, _, r_pad = run("sil_pad", sig, np.concatenate([sig, np.zeros(sr)]))
    assert r_pad["audible_change"] is False
    assert r_pad["regions"] == [] and r_pad["diagnoses"] == []
    assert r_pad["duration_diff_s"] == pytest.approx(1.0, abs=1e-3)
    assert any(
        u["input"] == "B" and u["position"] == "tail" and u["audible"] is False
        for u in r_pad["unmatched_ends"]
    )

    # 4. Audible 1.0 s tail appended to B -> detected as B tail bounded within B
    tail_tone = 0.3 * np.sin(2.0 * np.pi * 660.0 * np.arange(sr) / sr)
    _, ib_t, r_tail = run("aud_tail", sig, np.concatenate([sig, tail_tone]))
    assert r_tail["audible_change"] is True
    b_tails = [r for r in r_tail["regions"] if r.get("only_in") == "B" and r.get("position") == "tail"]
    assert b_tails and 6.0 <= b_tails[0]["start"] < b_tails[0]["end"] <= ib_t.format.duration_s


def test_signal_difference_long_span_no_center_extrapolation(tmp_path: Path) -> None:
    """30 s volume flip (-6/+6/-6 dB) never extrapolates center +6 dB uniformly across 0-30 s."""
    sr = 16000
    rng = np.random.default_rng(77)
    t = np.arange(30 * sr) / sr
    a = sum(0.03 * np.sin(2.0 * np.pi * f * t) for f in (119, 227, 434, 885, 1505, 2019))
    a *= 0.65 + 0.35 * np.sin(2.0 * np.pi * 1.1 * t) ** 2
    a += rng.normal(0.0, 0.002, size=t.size)
    b_flip = a * np.where((t >= 8.0) & (t < 22.0), 2.0, 0.5)

    pa, pb = tmp_path / "vf_a.wav", tmp_path / "vf_b.wav"
    sf.write(str(pa), a, sr, subtype="PCM_24")
    sf.write(str(pb), b_flip, sr, subtype="PCM_24")
    ia, ib = _id(pa, "A", "before"), _id(pb, "B", "after")
    r_ab = audio.signal_difference(ia, ib).result
    r_ba = audio.signal_difference(ib, ia).result
    diags = r_ab["diagnoses"]
    assert not any("0.00-30.00 s" in d["summary"] and "Uniform" in d["summary"] for d in diags), diags
    assert len(diags) == 3
    assert "quieter" in diags[0]["summary"] and diags[0]["end"] <= 9.0
    assert "louder" in diags[1]["summary"] and diags[1]["start"] >= 7.0 and diags[1]["end"] <= 23.0
    assert "quieter" in diags[2]["summary"] and diags[2]["start"] >= 21.0
    assert [d["aspect"] for d in r_ab["diagnoses"]] == [d["aspect"] for d in r_ba["diagnoses"]]

    # Truly uniform +6 dB across 30 s remains uniform dynamics
    pu = tmp_path / "vu_b.wav"
    sf.write(str(pu), a * 2.0, sr, subtype="PCM_24")
    r_uni = audio.signal_difference(ia, _id(pu, "B", "after")).result
    assert len(r_uni["diagnoses"]) == 1
    assert r_uni["diagnoses"][0]["change_kind"] == "dynamics"
    assert "Uniform" in r_uni["diagnoses"][0]["summary"]

    # Rapid multi-flip (> 4 segments) downgrades to honest time-varying medium/voi=True
    b_lfo = a * np.where((t.astype(int) // 3) % 2 == 0, 2.0, 0.5)
    pl = tmp_path / "vl_b.wav"
    sf.write(str(pl), b_lfo, sr, subtype="PCM_24")
    r_lfo = audio.signal_difference(ia, _id(pl, "B", "after")).result
    assert r_lfo["diagnoses"]
    assert all("Uniform" not in d["summary"] for d in r_lfo["diagnoses"])
    assert any(d["voi"] is True and d["confidence"] == "medium" for d in r_lfo["diagnoses"])


def test_select_difference_span_coverage_and_truncation() -> None:
    """select_difference_span covers all nearby regions and flags omitted regions when > max_s."""
    # Multi-region case like Bach10-05 (9.0-9.3 weak + 10.9-14.0 strong + 14.5-14.85)
    diff_near = {
        "regions": [
            {"start": 9.0, "end": 9.3, "peak_db": -29.5},
            {"start": 10.9, "end": 14.0, "peak_db": -17.9},
            {"start": 14.5, "end": 14.85, "peak_db": -28.4},
        ],
        "erb": {
            "available": True,
            "regions": [{"start": 10.5, "end": 13.7, "peak_db": 5.5}],
        },
    }
    hint = audio.select_difference_span(diff_near, 35.8, pad_s=2.0, max_s=30.0)
    assert hint["span"] == [7.0, 16.85]
    assert hint["truncated"] is False
    assert hint["coverage_fraction"] == 1.0
    assert hint["omitted_regions"] == []

    # Far-apart regions exceeding max_s: prefers higher-energy window and reports omitted regions
    diff_far = {
        "regions": [
            {"start": 2.0, "end": 3.0, "peak_db": -29.0},
            {"start": 50.0, "end": 60.0, "peak_db": -10.0},
        ],
    }
    hint_far = audio.select_difference_span(diff_far, 70.0, pad_s=2.0, max_s=30.0)
    assert hint_far["truncated"] is True
    assert hint_far["span"][0] <= 50.0 and hint_far["span"][1] >= 60.0
    assert hint_far["omitted_regions"] == [{"start": 2.0, "end": 3.0}]
    assert 0.0 < hint_far["coverage_fraction"] < 1.0

    partial = audio.select_difference_span({"regions": [{"start": 0.0, "end": 33.0}]}, 33.0)
    assert partial["span"] == [0.0, 30.0]
    assert partial["covered_regions"] == 0
    assert partial["truncated"] is True
    assert partial["omitted_regions"] == [{"start": 30.0, "end": 33.0}]


@pytest.mark.parametrize("n_samples", [192, 20])
def test_short_unmatched_tail_measures_audio_and_silence(tmp_path: Path, n_samples: int) -> None:
    sr = 48000
    t = np.arange(sr) / sr
    prefix = 0.3 * np.sin(2 * np.pi * (220 * t + 80 * t**2)) * np.sin(np.pi * t) ** 2
    burst = 0.8 * np.sin(2 * np.pi * 2200 * np.arange(n_samples) / sr) * np.hanning(n_samples)
    ref = tmp_path / "reference.wav"
    sf.write(ref, prefix, sr, subtype="FLOAT")
    for name, tail in (("burst", burst), ("silence", np.zeros_like(burst))):
        extended = tmp_path / f"{name}.wav"
        sf.write(extended, np.concatenate([prefix, tail]), sr, subtype="FLOAT")
        result = audio.signal_difference(_id(ref, "A", "before"), _id(extended, "B", "after")).result
        assert result["audible_change"] is (name == "burst")
        if name == "burst":
            region = next(r for r in result["regions"] if r.get("only_in") == "B")
            assert region["start"] == 1.0
            assert region["end"] == pytest.approx(1.0 + len(tail) / sr)
            diagnosis = next(d for d in result["diagnoses"] if d["change_kind"] == "duration-tail")
            assert (diagnosis["start"], diagnosis["end"]) == (region["start"], region["end"])


def test_acoustic_profile_silence_antiphase_and_truncation(tmp_path: Path) -> None:
    """Digital silence returns available=False; >60 s reports analyzed_span_s; anti-phase stays active."""
    sr = 16000
    p_sil = tmp_path / "sil.wav"
    sf.write(str(p_sil), np.zeros((4 * sr, 2)), sr, subtype="PCM_16")
    prof_sil = audio.acoustic_profile(_id(p_sil)).result
    assert prof_sil["available"] is False and prof_sil["has_signal"] is False
    assert prof_sil["analyzed_span_s"] == [0.0, 4.0]

    t75 = np.arange(75 * sr) / sr
    p_long = tmp_path / "long75.wav"
    sf.write(str(p_long), 0.2 * np.sin(2.0 * np.pi * 440.0 * t75), sr, subtype="PCM_16")
    prof_long = audio.acoustic_profile(_id(p_long)).result
    assert prof_long["available"] is True and prof_long["truncated"] is True
    assert prof_long["analyzed_first_s"] == 60.0
    assert prof_long["analyzed_span_s"] == [0.0, 60.0]
    assert prof_long["input_duration_s"] == 75.0

    t2 = np.arange(2 * sr) / sr
    s = 0.25 * np.sin(2.0 * np.pi * 440.0 * t2)
    p_anti = tmp_path / "anti.wav"
    sf.write(str(p_anti), np.column_stack([s, -s]), sr, subtype="PCM_16")
    prof_anti = audio.acoustic_profile(_id(p_anti)).result
    assert prof_anti["available"] is True and prof_anti["has_signal"] is True


def test_signal_difference_long_span_spectral_deviation_same_rms_and_linear_scaling(tmp_path: Path) -> None:
    """Same-RMS spectral substitution outside start/mid/end strata never reports uniform 0-32 s dynamics."""
    sr = 16000
    t = np.arange(32 * sr) / sr
    x = 0.2 * np.sin(2.0 * np.pi * 443.0 * t)
    y = 0.4 * np.sin(2.0 * np.pi * 443.0 * t)
    mask_mid = (t >= 6.0) & (t < 10.0)
    y[mask_mid] = 0.4 * np.sin(2.0 * np.pi * 887.0 * t[mask_mid])

    pa, pb = tmp_path / "spec32_a.wav", tmp_path / "spec32_b.wav"
    sf.write(str(pa), x, sr, subtype="FLOAT")
    sf.write(str(pb), y, sr, subtype="FLOAT")
    res = audio.signal_difference(_id(pa, "A", "before"), _id(pb, "B", "after")).result
    diags = res["diagnoses"]
    assert res["audible_change"] is True and diags
    assert not any("(0.00-32.00 s)" in d["summary"] and "Uniform" in d["summary"] for d in diags), diags
    assert any(d["start"] >= 5.5 and d["end"] <= 10.5 and d["change_kind"] != "dynamics" for d in diags), (
        diags
    )

    # Brief 0.5 s deviation (unsplit -> _diagnose_long_span) also refuses high-confidence uniform claim
    y_brief = 0.4 * np.sin(2.0 * np.pi * 443.0 * t)
    mask_b = (t >= 7.0) & (t < 7.5)
    y_brief[mask_b] = 0.4 * np.sin(2.0 * np.pi * 887.0 * t[mask_b])
    pb2 = tmp_path / "spec32_brief_b.wav"
    sf.write(str(pb2), y_brief, sr, subtype="FLOAT")
    res_b = audio.signal_difference(_id(pa, "A", "before"), _id(pb2, "B", "after")).result
    assert res_b["diagnoses"]
    assert not any("Uniform" in d["summary"] and d["confidence"] == "high" for d in res_b["diagnoses"])

    # Pure uniform +6 dB positive control remains high-confidence uniform dynamics
    pu = tmp_path / "spec32_uni_b.wav"
    sf.write(str(pu), 2.0 * x, sr, subtype="FLOAT")
    res_u = audio.signal_difference(_id(pa, "A", "before"), _id(pu, "B", "after")).result
    assert len(res_u["diagnoses"]) == 1
    assert res_u["diagnoses"][0]["change_kind"] == "dynamics"
    assert res_u["diagnoses"][0]["confidence"] == "high"
    assert "Uniform" in res_u["diagnoses"][0]["summary"]

    # _segment_level_changes scales O(N log N), not O(N^2), on long uniform block sequences
    blocks = [(i * 8000, (i + 1) * 8000, 6.02, True, 1.0) for i in range(4000)]
    segs = audio._segment_level_changes(blocks, 4000 * 8000)
    assert segs == [(0, 4000 * 8000)]


def test_signal_difference_delayed_pure_side_and_asymmetric_channel_layout(tmp_path: Path) -> None:
    """Delayed pure anti-phase stereo aligns cleanly; 2ch vs 3ch copied layout is not +3.5 dB uniform gain."""
    sr = 24000
    t = np.arange(4 * sr) / sr
    pure = 0.3 * np.sin(2.0 * np.pi * 679.23 * t) * np.hanning(t.size)
    delay = sr // 4
    delayed = np.concatenate([np.zeros(delay), pure])

    def run(name: str, a_arr: np.ndarray, b_arr: np.ndarray) -> dict[str, object]:
        pa, pb = tmp_path / f"{name}_a.wav", tmp_path / f"{name}_b.wav"
        sf.write(str(pa), a_arr, sr, subtype="FLOAT")
        sf.write(str(pb), b_arr, sr, subtype="FLOAT")
        return audio.signal_difference(_id(pa, "A", "before"), _id(pb, "B", "after")).result

    # 1. Pure anti-phase stereo delayed by 250 ms -> lag=0.25, silent B head, no bogus timbre/tail
    r_side_lag = run("pure_side_lag", np.column_stack([pure, -pure]), np.column_stack([delayed, -delayed]))
    assert r_side_lag["lag_s"] == pytest.approx(0.25, abs=0.005)
    assert r_side_lag["lag_confidence"] == "high"
    assert r_side_lag["audible_change"] is False
    assert r_side_lag["regions"] == [] and r_side_lag["diagnoses"] == []
    assert any(
        u["input"] == "B" and u["position"] == "head" and u["audible"] is False
        for u in r_side_lag["unmatched_ends"]
    )

    # 2. Pure anti-phase stereo delayed by 250 ms with audible intro in B head -> reports only B head
    intro_ch = delayed.copy()
    intro_ch[:delay] = 0.5 * np.sin(2.0 * np.pi * 1100.0 * np.arange(delay) / sr) * np.hanning(delay)
    r_side_intro = run(
        "pure_side_intro", np.column_stack([pure, -pure]), np.column_stack([intro_ch, -intro_ch])
    )
    assert r_side_intro["lag_s"] == pytest.approx(0.25, abs=0.005)
    assert r_side_intro["audible_change"] is True
    assert all(d["change_kind"] == "duration-head" for d in r_side_intro["diagnoses"])

    # 3. 2ch vs 3ch identical copied channels -> channel-layout, never +3.5 dB uniform dynamics
    ch2 = np.column_stack([pure, pure])
    ch3 = np.column_stack([pure, pure, pure])
    r_2v3 = run("layout_2v3", ch2, ch3)
    r_3v2 = run("layout_3v2", ch3, ch2)
    assert r_2v3["audible_change"] is True and len(r_2v3["diagnoses"]) == 1
    d_2v3 = r_2v3["diagnoses"][0]
    assert d_2v3["change_kind"] == "channel-layout" and d_2v3["aspect"] == "space"
    assert d_2v3["metrics"]["shared_rms_db"] == pytest.approx(0.0, abs=0.05)
    assert "Uniform" not in d_2v3["summary"] and "+3.5" not in d_2v3["summary"]
    assert r_3v2["diagnoses"][0]["change_kind"] == "channel-layout"
    assert r_3v2["diagnoses"][0]["aspect"] == "space"

    # 4. Silent extra channel stays quiet; +6 dB shared gain reports +6.0 dB (not +9.5 dB)
    r_2v3_sil = run("layout_2v3_sil", ch2, np.column_stack([pure, pure, np.zeros_like(pure)]))
    assert r_2v3_sil["audible_change"] is False and r_2v3_sil["diagnoses"] == []

    r_2v3_gain = run("layout_2v3_gain", ch2, 2.0 * ch3)
    assert r_2v3_gain["audible_change"] is True and len(r_2v3_gain["diagnoses"]) == 1
    d_g = r_2v3_gain["diagnoses"][0]
    assert d_g["change_kind"] == "dynamics"
    assert d_g["metrics"]["rms_db"] == pytest.approx(6.02, abs=0.15)
    assert d_g["metrics"]["channels_a"] == 2 and d_g["metrics"]["channels_b"] == 3
