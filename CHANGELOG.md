# Changelog

## [2.0.0] - 2026-12-05

Full architecture release replacing the offline MIR stack (`0.2.0`) and upgrading the unreleased `1.0` listening baseline by 1–2 orders of magnitude while keeping `agent-listening/evidence` v1 compatible with SC Agent IDE.

- **CLI**: `hear`, `ask`, `compare` (`--probe-mode`, `--counterbalance`, `--mushra`, `--stem`, `--stems-before`/`--stems-after`), `investigate`, `review`, `identify`, `check`, `doctor`.
- **Deterministic verification (`numpy` + `soundfile` only, 80 KB wheel)**: streaming PCM identity, waveform + 1/12-oct spectral + ERB/JND masking + stereo ILD/M-S/correlation, A↔B-symmetric acoustic diagnosis (cepstral/DTW timing, log-frequency pitch, stationary narrowband resonance, HPSS/intermittency articulation, dynamics/balance/mute), culture-neutral `acoustic-profile` (octave bands, 85% rolloff, register bounds, active-span pitch contour, beating/roughness), exact-locus `stl-protect` monitoring, and optional gray-box stem `ddmin` with bus-gain fitting.
- **Hard-gated model probes**: VoI-gated concurrent probes with symmetric diagnostic audio transforms (`RES`, `BAND_A/B`, `SIDE_A/B`, `SLOW_A/B` with `time_scale` mapping), hard interception on `order-consistency` and blind `mushra-calibration` (blocking both claims and summaries), and goal-blind two-pass `review` preserving `Protection.loci`, `relation`, `basis`, and STL margins.
- **Verified results**: holdout `change/H` **22/23 (95.7%, `d'=+2.999`)**, `change/CB` **19/19 (100%)**, goal-blind `review` **5/5 vs 0/5**, calibrated `eval/decide.py` `hidden` **15/15 (100%)** on both `source+measurement` and `source+listening` with **0/15** control FPs, zero FPs across all negative controls, median `compare` **0.46 s** (**154×** vs 1.0), 10-min 48 kHz stereo **320.6 MB RSS**, `mutmut evidence.py` **84.15%**.
- **Migration**: SC Agent IDE ≤ 1.9.1 accepts only `0.2` receipts; keep `agent-listening` 0.2.0 or upgrade SC Agent IDE for `--evidence` v1.

## [0.2.0] - 2026-08-30

Initial local artifact-first CLI (`solo`/`stem`/`full_mix`, Music IR 0.2, JAMS, Essentia/all-in-one/Demucs/Basic Pitch). Removed in 2.0.0.

[2.0.0]: https://github.com/Bayern99/Agent-Listening-CLI/compare/v0.2.0...v2.0.0
[0.2.0]: https://github.com/Bayern99/Agent-Listening-CLI/releases/tag/v0.2.0
