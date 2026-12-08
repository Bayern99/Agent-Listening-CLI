# Architecture

English | [中文](architecture.zh-CN.md)

Executable checks outrank prose.

- Contract: [`src/agent_listening/evidence-1.schema.json`](../src/agent_listening/evidence-1.schema.json) and `src/agent_listening/evidence.py`.
- Layering and static rules: [`pyproject.toml`](../pyproject.toml) (`import-linter`, `mypy --strict`, `ruff`) and [`tests/test_rules.py`](../tests/test_rules.py).
- Thresholds and evaluation scripts: [`eval/thresholds.json`](../eval/thresholds.json), [`eval/decision_registration.json`](../eval/decision_registration.json), and [`eval/ceiling_analysis.py`](../eval/ceiling_analysis.py).

## Why wrap `gemini-api` instead of calling it directly

The `gemini-api` CLI sends audio through a roughly 16 Kbps mono channel at 32 tokens per second. Prompting it directly fails on stereo image, narrowband resonance, subtle timing and pitch edits, phase-only re-renders, clip order symmetry, and confirmation bias from leaked goals.

This design keeps `gemini-api` inside a stdlib-only leaf adapter (`gemini.py`) behind a pure-NumPy signal verifier (`audio.py`) and deterministic falsification gates (`evidence.py`). It calls the generative model only when Value of Information is positive, and it supplies diagnostic audio transforms (`RES`, `BAND`, `SIDE`, `SLOW`) alongside compact wire excerpts instead of raw lossless uploads.

## Module graph

```text
cli --> tasks --> audio ----+
             +--> prompts --+--> evidence   (stdlib only)
             +--> gemini    |   (stdlib only leaf adapter)
```

`lint-imports` and `tests/test_rules.py` enforce these boundaries:

- Only `audio` imports `numpy` or `soundfile`. Only `gemini` imports `subprocess`. Only `tasks` imports `gemini`.
- `cli --help` loads neither `numpy` nor `soundfile`. Disk writes stay confined to `audio._write_derived` and `cli._write_evidence`.
- `prompts.build` does not accept a `brief`, which enforces goal-blind listening at the API boundary. Model claims can never carry `status: "verified"`.

## Core types

| Type | Role |
| --- | --- |
| `Input` | Audio file bound by byte `sha256` and decoded `pcm_sha256`. Originals are read-only. |
| `Transport` | Content-addressed lossless FLAC for local or dry-run paths, or an anti-aliased 16 kHz mono MP3 wire clip or diagnostic copy. |
| `Measurement` | Deterministic pure-NumPy result (`signal-difference`, `acoustic-profile`, `stl-protect`, `stem-delta-debug`, `level`, `spectrum`, `stereo`, `onsets`). |
| `Claim` | Time-located statement whose `status` (`unchecked`, `consistent`, `ungrounded`, or `contradicted`) comes only from `evidence.derive_status()`. |
| `Evidence` | Single JSON document (`schema: "agent-listening/evidence"`, `version: 1`) emitted by every command. |

## Three-tier pipeline (2.1.0)

1. **Tier 0 runs local pure-NumPy DSP and the zero-FP fast path (`audio.signal_difference`, `audio.acoustic_profile`).** Local DSP always reads raw lossless PCM. PCM-identical pairs exit with 0 model calls and 0 claims. Streaming waveform metrics, phase-invariant 1/12-oct spectra, ERB/JND masking, and stereo ILD, M/S, and correlation keep `-100 dBFS` noise and phase-only re-renders at 0 claims and 0 calls. Band envelope modulation depth (`band_modulation_db`, `band_voice_clarity`) separates active pulsed lines from steady background energy.
2. **Tier 1-Pre runs calibrated active perception (`gemini.decide_optional`, `gemini-decision-1` over `/v1beta/decisions`).** It uses stdlib `urllib.request`, spends 0 output and thought tokens, and falls back cleanly when `GEMINI_API_KEY` is unset. It builds calibrated working memory over silence-safe energy-stratified region excerpts (`audio.select_roi_spans`), fuses DSP and Decision-1 log-odds (`evidence.fuse_log_odds`) on borderline balance-vs-attack compare regions, and applies simplex-calibrated selective prediction (`p >= 0.60` and `margin >= 0.35` on 4-way choices). Structural, relational, counting, and whole-work timeline questions skip Tier 1-Pre before any API call and go directly to Tier 2 with orthogonal `REG_LOW`, `REG_MID`, `REG_HIGH`, and `0.5x SLOW` clips attached when needed.
3. **Tier 2 runs focused low-thinking generation (`gemini.listen`, `gemini-4-hydrogen` at `thinking="low"`).** It preserves open-ended musical description and relational reasoning. Model audio travels as anti-aliased 16 kHz mono MP3 clips (`audio.wire_transport`, snapping non-MPEG sample rates to valid MPEG rates), using 3x15 s energy-stratified excerpts on long non-structural tracks so full-file encoding and uploads are skipped. VoI-gated probes still attach `RES`, `BAND`, `SIDE`, and `SLOW` diagnostic transforms.
4. **Tier 1-Post runs bounded atomic verification and statistical MUSHRA (`evidence.apply_atomic_checks`, `evidence.evaluate_multi_anchor_mushra`).** It verifies emitted model claims against canonically aligned claim-locus or region excerpts capped at 35 to 40 s total. It tests clip order symmetry under A/B swaps and relabels text-only `--context` inferences to `basis="context"`. Reference-anchored 2-span by 5-anchor MUSHRA lowers the random false-pass rate from 50% to `p_null = 0.0025` (200x lower) and screens follow-up claims as well. Pass 2 `review` runs calibrated goal scoring at 0 output tokens while Pass 1 stays goal-blind.
5. **Goal-blind review, STL monitoring, and gray-box stems.** Pass 1 listens without `brief` alongside culture-neutral Hz, dBFS, octave-band, rolloff, cents, and modulation-depth metrics and quantitative STL robustness over `brief.protect[].loci`. Optional `--stem` or `--stems-before` and `--stems-after` flags run Zeller `ddmin` to localize culprit stems.

## Benchmarks (2026-12-07, wheel `67077fa0`, 99.3 KB)

| Metric | 1.0 (2026-11-15) | 2.0 baseline (`holdout-live`) | 2.1.0 three-tier (`holdout-boost-v2final`) |
| --- | --- | --- | --- |
| Holdout `change/H` aspect-correct (n=23) | 3/23 (13.0%) | 22/23 (95.7%), `d'=+2.999` | 23/23 (100.0%), `d'=+3.502` |
| Holdout `change/CB` order consistency | 0/10 (0%) | 19/19 (100%) | 19/19 (100%) |
| Zero-FP controls (`identical`, `null/H`, `null/MC`) | 2 MC FPs | 0/4, 0/5, 0/1 (0 calls) | 0/4, 0/5, 0/1 (0 calls) |
| Holdout `choice/H` overall (n=27) | n/a | 18/27 (66.7%) | 23/27 (85.2%) (`count`, `highest`, `lowest` 9/9; `texture` 2/2; `pulse` 2/2) |
| Holdout conformal-selective accuracy and risk | n/a | 0.250 risk (`p >= 0.65`) | 3/3 = 100.0% (`risk = 0.000`); `atomic-decision-check` 20/24 (83.3%) |
| Holdout `thresholds.json` measured criteria | n/a | 11/12 pass | 12/12 pass |
| Holdout median wall (`ask` / `investigate` / `hear` / `compare`) | n/a | 39.8 s / 80.5 s / 65.2 s / 0.46 s | 12.9 s / 13.4 s / 18.8 s / 0.51 s (conformal `ask` 1.9 to 2.3 s) |
| Holdout tokens (`input` / `out+thought`) and cost | n/a | 235,954 / 139,167 / $1.398 | 278,377 / 38,738 (3.6x fewer out) / $0.708 (49.4% cheaper) |
| Goal-blind `review` (defect / control FP / median wall) | 2/5 / 2/5 | 5/5 / 0/5 / 28.9 s | 5/5 / 0/5 / 13.1 s (`revision-boost-v2final`, 30/30 trials, 0 errors) |
| Calibrated `eval/decide.py` (`hidden` and `interaction`, n=180) | `source` 0/15 | `hidden` 15/15, 0/15 FP, 57.3 s, $0.105 | `hidden` 15/15, 0/15 FP, 29.8 s, $0.079; `interaction` 15/15, 6/15 FP, 29.6 s, $0.061 (`decide-boost-v2final`) |
| Statistical MUSHRA (`compare --mushra`, 2-span by 5-anchor) | n/a | 50% random pass | `p_null = 0.0025` (200x lower; Bach10 and World pass 2/2, sparse sine canon intercepted 1/2) |
| `evidence.py` mutation score (`mutmut`) | >= 80% | 84.15% (600/713) | 82.39% (739/897) |

Known physical channel ceilings are measured in `eval/ceiling_analysis.py`. The roughly 16 Kbps mono audio frontend limits single-file polyphonic articulation ID (`bach10-*-investigate-articulation` scores 1/3, with 0.0 dB 1/3-oct delta surviving 16 Kbps Opus loopback) and attenuates sub-bass below 80 Hz in `decide` `interaction` masking controls (`masked-bass` and `masked-melody`).

## Sone integration

Files are the only seam between tools, with no MCP or runtime coupling. [`Bayern99/sone`](https://github.com/Bayern99/sone) (`sc_capture`) writes frame-aligned `mix.wav` and per-voice `stem-<voice>.wav` files into an OS temp directory in under 100 ms with zero workspace writes. `agent-listening` reads them read-only and binds every evidence document by `sha256` and `pcm_sha256`.

```bash
# Single live capture from Sone sc_capture (mixPath)
agent-listening review "$NEXT/mix.wav" --brief brief.json --before "$PREV/mix.wav" --out review.json

# Before and after edit with gray-box stem culprit localization (Zeller ddmin)
agent-listening compare "$PREV/mix.wav" "$NEXT/mix.wav" \
  --stem bass="$PREV/stem-bass.wav:$NEXT/stem-bass.wav" \
  --stem lead="$PREV/stem-lead.wav:$NEXT/stem-lead.wav" --out diff.json
agent-listening check diff.json
```

Evidence informs subsequent `sc_play` and `sc_control` (`xset`, per-voice `undo`) calls. It never bypasses Sone human locks (`LOCK_VIOLATION`) or `read-only` authority.
