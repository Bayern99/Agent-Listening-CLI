# Changelog

## [2.1.0] - 2026-12-07

Upgrades Agent Listening to a three-tier architecture that combines pure-NumPy DSP (Tier 0), calibrated `gemini-decision-1` active perception and atomic verification (Tier 1), and low-thinking `gemini-4-hydrogen` generation (Tier 2). Runtime dependencies stay strictly `numpy` and `soundfile`, and `evidence-1.schema.json` remains unchanged.

- **Wire transport and region selection (`audio.py`)**: Local DSP still reads raw lossless PCM. Model wire transport now encodes anti-aliased 16 kHz mono MP3 clips with MPEG sample-rate snapping and lossless FLAC fallback. Added silence-safe energy-stratified region selection (`select_roi_spans`), band envelope modulation metrics (`band_modulation_db`, `band_voice_clarity`), and `wire=True` support for `RES`, `REG_LOW|MID|HIGH`, `SIDE`, `SLOW`, and five-anchor MUSHRA transforms.
- **Tier 1 calibrated decisions (`gemini.py`, `evidence.py`, `tasks.py`)**: Added stdlib-only `urllib.request` client for `/v1beta/decisions` (`gemini-decision-1`) with clean fallback when `GEMINI_API_KEY` is unset. Implemented simplex-calibrated selective prediction (`conformal_select`, locking structural and counting questions to Tier 2), DSP and Decision-1 log-odds fusion (`fuse_log_odds`), bounded aligned-span atomic claim verification (`apply_atomic_checks`) with order-symmetry checking and dual-channel `--context` text-only stripping, reference-anchored 2-span by 5-anchor MUSHRA (`p_null = 0.0025`), and 0-output-token Pass 2 `review` scoring while keeping Pass 1 goal-blind.
- **Verified holdout, revise, and decide results (99.3 KB wheel)**: Holdout `change/H` reached 23/23 (100.0%, `d'=+3.502`, fixing `sc-canon-balance`), `change/CB` stayed 19/19 (100%), all negative controls stayed 0 FP at 0 model calls, and `choice/H` rose from 18/27 (66.7%) to 23/27 (85.2%), passing 12/12 measured criteria in `eval/thresholds.json` with 3/3 (100%) accuracy on conformal-selective picks. Median wall time dropped on `ask` (39.8 s to 12.9 s), `investigate` (80.5 s to 13.4 s), `hear` (65.2 s to 18.8 s), `review` (28.9 s to 13.1 s, 5/5 defect, 0/5 FP), and `eval/decide.py` `hidden` (57.3 s to 29.8 s, 15/15 defect, 0/15 FP). Holdout output and thought tokens fell 3.6x (139,167 to 38,738) and estimated cost fell 49.4% ($1.398 to $0.708). `mutmut` on `src/agent_listening/evidence.py` scored 82.39% (739/897).
- **Physical ceiling diagnostics (`eval/ceiling_analysis.py`)**: Added choice confusion matrices, per-family breakdowns, selective risk-coverage curves, and 16 Kbps Opus loopback survival checks for `bach10-*-investigate-articulation` (0.0 dB 1/3-oct delta surviving loopback).

## [2.0.0] - 2026-12-05

Full architecture release replacing the offline MIR stack (`0.2.0`) and upgrading the unreleased `1.0` listening baseline with the `agent-listening/evidence` v1 contract and [`Bayern99/sone`](https://github.com/Bayern99/sone) stem capture integration.

- **CLI**: `hear`, `ask`, `compare` (`--probe-mode`, `--counterbalance`, `--mushra`, `--stem`, `--stems-before`/`--stems-after`), `investigate`, `review`, `identify`, `check`, `doctor`.
- **Deterministic verification (`numpy` and `soundfile` only, 80 KB wheel)**: Streaming PCM identity, waveform and 1/12-oct spectral comparison, ERB/JND masking, stereo ILD/M-S/correlation, symmetric acoustic diagnosis, culture-neutral `acoustic-profile`, exact-locus `stl-protect` monitoring, and optional gray-box stem `ddmin` with bus-gain fitting.
- **Hard-gated model probes**: VoI-gated concurrent probes with symmetric diagnostic transforms (`RES`, `BAND_A/B`, `SIDE_A/B`, `SLOW_A/B` with `time_scale` mapping), hard interception on `order-consistency` and blind `mushra-calibration`, and goal-blind two-pass `review`.
- **Verified results**: Holdout `change/H` 22/23 (95.7%, `d'=+2.999`), `change/CB` 19/19 (100%), goal-blind `review` 5/5 vs 0/5, calibrated `eval/decide.py` `hidden` 15/15 on both `source+measurement` and `source+listening` with 0/15 control FPs, zero FPs across all negative controls, median `compare` 0.46 s (154x vs 1.0), 10-min 48 kHz stereo 320.6 MB RSS, `mutmut evidence.py` 84.15%.

## [0.2.0] - 2026-08-30

Initial local artifact-first CLI (`solo`, `stem`, `full_mix`, Music IR 0.2, JAMS, Essentia, all-in-one, Demucs, Basic Pitch). Removed in 2.0.0.

[2.1.0]: https://github.com/Bayern99/Agent-Listening-CLI/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/Bayern99/Agent-Listening-CLI/compare/v0.2.0...v2.0.0
[0.2.0]: https://github.com/Bayern99/Agent-Listening-CLI/releases/tag/v0.2.0
