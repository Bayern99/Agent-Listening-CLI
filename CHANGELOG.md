# Changelog

## [2.3.0] - 2026-12-10

Adds host-agent routing and deterministic visual probes, strengthens audio comparison and evidence verification, and hardens evaluation provenance and release checks. Runtime dependencies remain `numpy` and `soundfile`; the evidence schema remains v1.

- **Host and visual routing**: Added `--preset host` and `--visual-probe auto|always|never`, with hash-bound `SPEC`/`SPEC_DIFF` PNG measurements, explicit deferral on unresolved host queries, and hearing-provenance checks for multimodal claims. OpenAI-compatible endpoints can reject images or switch supported audio formats without silently dropping evidence.
- **Audio and review verification**: Improved streamed multi-channel comparison, anti-phase/lag handling, unmatched-head/tail detection, mixed-sample-rate behavior, long-span diagnosis, and visual-span time alignment. Counterbalanced claims, review verdicts, and STL protection failures now receive consistent deterministic checks, including on recheck.
- **Sidecar bounds and abstention**: Added source-bound cache identity, grouped-source voice accounting, culture-neutral motif measurements, explicit extractor coverage, and local/host abstention without fabricated completion. Serving gates use pilot-audited heuristic confidence/margin thresholds, not a formal route-risk guarantee.
- **Evaluation and release integrity**: Added run/slot identity checks, recording-group cross-fold separation, cache provenance, incomplete-result rejection, and uncertified legacy-result labeling. CI now runs eval tests, enforces a wheel strictly below 150,000 bytes, installs and smokes the wheel, and requires the evidence mutation score to remain at least 80%.

## [2.2.0] - 2026-12-09

Adds multi-preset execution (`--preset cloud|local|hybrid|max`), OpenAI-compatible local/LAN multimodal endpoints (`--endpoint`), an optional decoupled Tier 0.5 neural-symbolic HTTP sidecar (`--sidecar`) with Conformal Risk Control (CRC) routing, and 8–63x end-to-end DSP/CLI/MPS acceleration. Runtime dependencies stay strictly `numpy` and `soundfile`, and `evidence-1.schema.json` remains v1.

- **Presets, OpenAI-compatible endpoints, and Tier 0.5 sidecar client (`cli.py`, `gemini.py`, `tasks.py`)**: Added `--preset {cloud,local,hybrid,max}`, `--endpoint`, `--api-key-env`, `--openai-audio-mode`, and `--sidecar` (plus `doctor` endpoint/sidecar health probes). `tasks._tier05_extract` queries the decoupled HTTP sidecar on lossless PCM and sanitizes `tier05-events` measurements to strictly culture-neutral physical fields before CRC routing. `ask`/`investigate` defer `acoustic_profile` and `ffmpeg` transport until after Tier 0.5 abstention; `hear` overlaps DSP and sidecar extraction.
- **Pure-NumPy DSP acceleration (`audio.py`)**: Replaced O(N*W) stereo boxcar convolution with exact O(N) prefix-sum (`15.66 s -> 28 ms` on 96 kHz 60 s stereo, `max_abs_diff < 1e-12`), kept persistent `soundfile` handles across chunk loops (eliminating ~1,378 open/close syscalls per long `compare`), and replaced 9 overlapping `sliding_window_view` stereo passes with algebraic `cumsum` statistics.
- **Decoupled commercial-safe Tier 0.5 sidecar (`sidecar/`)**: Apache-2.0 `Dettato` (20M AMT) + MIT `Beat This!` (DBN-free) + MIT continuous-peak tuning physics with pilot-only CRC calibration (`sidecar/crc_calibration.json`). Fused BN/gamma/PitchMix native FP16 MPS inference (`99.6 ms` per 8 s window at `B=8`, `max_prob_diff = 0.00027` vs FP32), skipped unused `DrumTranscriber`, added task-aware minimal sub-extractor planning, bounded 60 s disk streaming, and single-flight request deduplication.
- **Executable enforcement (`tests/test_rules.py`, `tests/test_schema.py`)**: Added tests enforcing the `numpy`/`soundfile` runtime dependency allowlist, `pyproject.toml`/`__version__` parity, `SKILL.md` CLI command/flag parity, sidecar comment vocabulary, and Western-theory field bans across `evidence-1.schema.json` and `tier05-events`.
- **Verified 100-slot Holdout results (incl. 18 MUSE, locked `eval/thresholds.json`, 111.0 KB wheel)**:
  - Pure local `$0` Tier 0.5 sidecar (0 LLM): **13/13 criteria pass** in **36.76 s** 100% cold (`change/H` 23/23, `change/CB` 19/19, `choice/H` 36/45 = 80.0%, `MUSE` 17/18 = 94.4%, 0/10 FP; 8.6x faster cold).
  - Hybrid Tier 0.5 + Cloud CRC (0 local LLM): **13/13 criteria pass** in **10.29 s** (`choice/H` 40/45 = 88.9% at $0.2151 with Decision-1, or 39/45 = 86.7% at $0.1920; 4.0–4.5x cheaper than $0.8629 cloud baseline; 8.8x faster).
  - Unqueued single-clip cold speedup (`--no-cache`): `world-duduk-ask-family` `10.66 s -> 0.17 s` (62.7x), `world-shakuhachi-hear` `101.45 s -> 2.34 s` (43.3x), `world-pelog-ask-tuning` `9.32 s -> 0.31 s` (29.8x), `aof-cp1-ask-voices` `42.24 s -> 1.91 s` (22.1x).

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

[2.3.0]: https://github.com/Bayern99/Agent-Listening-CLI/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/Bayern99/Agent-Listening-CLI/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/Bayern99/Agent-Listening-CLI/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/Bayern99/Agent-Listening-CLI/compare/v0.2.0...v2.0.0
[0.2.0]: https://github.com/Bayern99/Agent-Listening-CLI/releases/tag/v0.2.0
