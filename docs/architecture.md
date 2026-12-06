# Architecture

English | [中文](architecture.zh-CN.md)

Executable checks outrank prose:
- Contract: [`src/agent_listening/evidence-1.schema.json`](../src/agent_listening/evidence-1.schema.json) (`src/agent_listening/evidence.py`)
- Layering & static rules: [`pyproject.toml`](../pyproject.toml) (`import-linter`, `mypy --strict`, `ruff`), [`tests/test_rules.py`](../tests/test_rules.py)
- Thresholds & evals: [`eval/thresholds.json`](../eval/thresholds.json), [`eval/decision_registration.json`](../eval/decision_registration.json), [`eval/ceiling_analysis.py`](../eval/ceiling_analysis.py)

## Why Wrap `gemini-api` Instead of Calling It Directly

`gemini-api` ingests audio through a ~16 Kbps mono channel (32 tok/s). Prompting it directly fails on stereo image, narrowband resonance, subtle timing/pitch edits, phase-only re-renders, A/B order symmetry, and brief-leakage confirmation bias. This architecture confines `gemini-api` to a **stdlib-only leaf adapter (`gemini.py`)** behind a pure-NumPy psychoacoustic verifier (`audio.py`) and hard falsification gates (`evidence.py`), invoking the model only when VoI > 0 and feeding it diagnostic transforms (`RES`, `BAND`, `SIDE`, `SLOW`) rather than raw mixes.

## Module Graph

```text
cli ──► tasks ──► audio ────┐
             ├──► prompts ──┼──► evidence   (stdlib only)
             └──► gemini    │   (stdlib only leaf subprocess)
```

Enforced by `lint-imports` + `tests/test_rules.py`:
- Only `audio` imports `numpy`/`soundfile`; only `gemini` imports `subprocess`; only `tasks` imports `gemini`.
- `cli --help` loads neither `numpy` nor `soundfile`; disk writes are confined to `audio._write_derived` and `cli._write_evidence`.
- `prompts.build` cannot accept a `brief` (goal-blind by API); model claims can never carry `status: "verified"`.

## Core Types

| Type | Role |
| --- | --- |
| `Input` | Audio file bound by byte `sha256` and decoded `pcm_sha256` (originals are read-only) |
| `Transport` | Content-addressed lossless FLAC excerpt or diagnostic copy |
| `Measurement` | Deterministic pure-NumPy result (`signal-difference`, `acoustic-profile`, `stl-protect`, `stem-delta-debug`, `level`, `spectrum`, `stereo`, `onsets`) |
| `Claim` | Time-located statement whose `status` (`unchecked` \| `consistent` \| `ungrounded` \| `contradicted`) is derived solely by `evidence.derive_status()` |
| `Evidence` | Single JSON document (`schema: "agent-listening/evidence"`, `version: 1`) emitted by every command |

## Verification Pipeline (2.0.0)

1. **Zero-FP fast path (`audio.signal_difference`)**: PCM-identical pairs exit with 0 calls / 0 claims. Streaming waveform + phase-invariant 1/12-oct spectral + ERB/JND masking + stereo ILD/M-S/correlation keep `-100 dBFS` noise and pure-phase re-renders (`phase_only` + `duration_diff_s <= 0.1`) at 0 claims / 0 calls.
2. **Order-invariant psychoacoustic diagnosis (`audio._diagnose_arrays`)**: A↔B symmetric classification of stereo, cepstral/DTW timing, log-freq dipole pitch, stationary narrowband resonance, HPSS/intermittency articulation, dynamics, mute/entry, and balance.
3. **VoI-gated diagnostic probes (`tasks.compare`)**: Only when `voi=True` (or `--probe-mode always` / `--question`), launches concurrent probes on aligned `RES` and matched pairs (`BAND_A/B`, `SIDE_A/B`, `SLOW_A/B` with `ClipInfo.time_scale` timestamp mapping).
4. **Hard falsification gates (`evidence.filter_order_consistent`, `evidence.apply_mushra_screen`)**: `--counterbalance` drops order-inconsistent `differs` claims across main and follow-up calls; `--mushra` injects blind hidden-reference + 3.5 kHz anchors and drops all model claims + summaries on calibration failure.
5. **Goal-blind `review` & STL (`audio.acoustic_profile`, `audio.evaluate_stl_protections`)**: Pass 1 listens without `brief` alongside culture-neutral Hz/dBFS/octave-band/rolloff/cents metrics (zero Western key/meter/12-TET fields) and quantitative STL robustness over `brief.protect[].loci`; Pass 2 evaluates goals from surviving claims only.
6. **Optional gray-box stems (`audio.delta_debug_stems`)**: `--stem NAME=BEFORE:AFTER` or `--stems-before`/`--stems-after` runs Zeller `ddmin` with scalar bus-gain fitting without altering the single-file black-box path.

## Benchmarks (2026-12-05, `gemini-4-hydrogen`, `gemini-api` 0.4.6, 80 KB wheel)

| Metric | 1.0 (2026-11-15) | 2.0.0 |
| --- | --- | --- |
| Holdout `change/H` aspect-correct (n=23) | 3/23 (13.0%) `[0.045, 0.321]` | **22/23 (95.7%)** `[0.790, 0.992]` (`sc-canon-balance` left unpatched) |
| Holdout `change/H` SDT (23 sig vs 6 null/MC) | `d'=-0.263`, `c=+0.923` | **`d'=+2.999`**, `d'_2AFC=+2.121`, `c=-0.034` |
| Holdout `change/CB` order consistency | 0/10 (0%) | **19/19 (100%)** `[0.832, 1.000]` |
| Zero-FP controls (`identical`, `null/H`, `null/MC`) | 2 MC FPs | **0/4, 0/5, 0/1** (0 model calls) |
| Non-Western (`world-*`: gamelan, guqin, shakuhachi, duduk) | 7/7 `ask`, 2/2 `hear` | **7/7 `ask`**, **2/2 `compare`**, **0/1 `nearnull`**, **2/2 `hear`** |
| Goal-blind `review` (defect / control FP) | 2/5 / 2/5 | **5/5 (100%)** / **0/5 (0%)** |
| Calibrated `eval/decide.py` (`hidden`, n=15, `decide-v4`) | `source` 0/15 | `source+measurement` **15/15**, `source+listening` **15/15**, control FP **0/15** |
| Holdout `compare` median wall / cost (n=51) | 70.79 s / $4.411 | **0.46 s** (153.9×) / **$0.000** (all 82 runs: 0.68 s, 31 calls, $1.398) |
| 10-min 48 kHz stereo `compare` (+6 dB) | — | **3.74 s**, peak RSS **320.6 MB** (< 400 MB) |
| `evidence.py` mutation score (`mutmut`) | ≥ 80% | **84.15%** (600/713) |

Known model channel ceiling: ~16 Kbps mono limits single-file polyphonic instrument-register ID (`choice/H` 18/27 = 66.7%, chance 27.8%).

## Sone Integration

Files are the only seam (no MCP or runtime coupling). [`Bayern99/sone`](https://github.com/Bayern99/sone) (`sc_capture`) captures frame-aligned `mix.wav` and per-voice `stem-<voice>.wav` into an OS temp directory in `< 100 ms` with zero workspace writes; `agent-listening` consumes them read-only and binds every evidence document by `sha256` / `pcm_sha256`.

```bash
# Single live capture from Sone sc_capture (mixPath)
agent-listening review "$NEXT/mix.wav" --brief brief.json --before "$PREV/mix.wav" --out review.json

# Before/after edit with gray-box stem culprit localization (Zeller ddmin)
agent-listening compare "$PREV/mix.wav" "$NEXT/mix.wav" \
  --stem bass="$PREV/stem-bass.wav:$NEXT/stem-bass.wav" \
  --stem lead="$PREV/stem-lead.wav:$NEXT/stem-lead.wav" --out diff.json
agent-listening check diff.json
```

Evidence informs subsequent `sc_play` / `sc_control` (`xset`, per-voice `undo`) calls and never bypasses Sone human locks (`LOCK_VIOLATION`) or `read-only` authority.
