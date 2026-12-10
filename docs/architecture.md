# Architecture

English | [中文](architecture.zh-CN.md)

Executable checks outrank prose.

- Contract: [`src/agent_listening/evidence-1.schema.json`](../src/agent_listening/evidence-1.schema.json) and `src/agent_listening/evidence.py`.
- Layering and static rules: [`pyproject.toml`](../pyproject.toml) (`import-linter`, `mypy --strict`, `ruff`) and [`tests/test_rules.py`](../tests/test_rules.py).
- Thresholds and evaluation scripts: [`eval/thresholds.json`](../eval/thresholds.json), [`eval/decision_registration.json`](../eval/decision_registration.json), and [`eval/ceiling_analysis.py`](../eval/ceiling_analysis.py).

## Module graph

```text
cli --> tasks --> audio ----+
             +--> prompts --+--> evidence   (stdlib only)
             +--> gemini    |   (stdlib-only leaf: gemini-api, OpenAI HTTP, Tier 0.5 HTTP)
```

Boundaries are enforced by `lint-imports` and `tests/test_rules.py`.

## Selective cascade pipeline (2.3.0)

1. **Tier 0 (local pure-NumPy DSP).** Reads raw lossless PCM using O(N) prefix-sum stereo smoothing and persistent chunked `soundfile` handles. Identical, near-null, phase-only, and acoustically decidable edits finish without Tier 2 calls.
2. **Tier 0.5 (optional decoupled HTTP sidecar, `--sidecar`).** Runs [Dettato](https://github.com/kobimusic/dettato) (20M multi-instrument AMT, Apache-2.0), [Beat This!](https://github.com/CPJKU/beat_this) (20M DBN-free beat tracker, MIT), and NumPy continuous-peak tuning physics outside the core package (`sidecar/`). Skips the unused `DrumTranscriber`, fuses `BatchNorm`, `gamma`, and `PitchMix` into native FP16 MPS inference, reads bounded 60 s prefixes, deduplicates concurrent requests, sanitizes outputs to culture-neutral `tier05-events`, and gates answers via pilot-audited heuristic confidence/margin thresholds (`sidecar/crc_calibration.json`; not a formal serving-route CRC risk guarantee).
3. **Tier 1-Pre (calibrated active perception).** Calls `gemini-decision-1` (0 output or thought tokens, fallback when `GEMINI_API_KEY` is unset) for selective prediction on non-structural closed choices and DSP/model log-odds fusion. Structural, counting, and whole-work timeline choices skip directly to Tier 2 unless Tier 0.5 grounds them.
4. **Tier 2 (generative listening).** Calls `gemini-4-hydrogen` or OpenAI-compatible local endpoints (`--endpoint`) over compact anti-aliased mono audio excerpts (energy-stratified on long non-structural tracks, encoded lazily only after Tier 0 and Tier 0.5 abstain) plus VoI-gated diagnostic transforms (`RES`, `BAND`, `SIDE`, `SLOW`).
5. **Tier 1-Post (bounded verification and MUSHRA).** Checks emitted claims on bounded excerpts, tests A/B order symmetry, separates text-only `--context` inferences, runs 2-span by 5-anchor MUSHRA (`p_null = 0.0025`), and scores `review` Pass 2 goals at 0 output tokens.
6. **Goal-blind review, STL monitoring, and gray-box stems.** Computes quantitative STL robustness over `brief.protect[].loci`, and runs Zeller `ddmin` culprit stem localization when `--stem` or `--stems-before` and `--stems-after` are supplied.

## Benchmarks (historical 2026-12-09 runs + audited recomputations)

| Metric | 2.1.0 cloud (n=82) | 2.2.0 local `$0` Tier 0.5 (100-slot, 0 LLM) | 2.2.0 hybrid Tier 0.5 + cloud (100-slot) |
| --- | --- | --- | --- |
| Holdout `change/H` (n=23) and `change/CB` (n=19) | 23/23 and 19/19 | 23/23 (100%) and 19/19 (100%) | 23/23 (100%) and 19/19 (100%) |
| Zero-FP controls (`identical`, `null/H`, `null/MC`) | 0/10 (0 calls) | 0/10 (0 calls) | 0/10 (0 calls) |
| Holdout `choice/H` and `MUSE` (18 cases) | 23/27 (85.2%) | 36/45 (80.0%) and 17/18 (94.4%) | 40/45 (88.9%) and 17/18 (94.4%) |
| Holdout `thresholds.json` measured criteria (16 total) | 12/12 measured | 13/13 measured (100/100 complete) | 13/13 measured (100/100 complete) |
| Full-100 wall time, live cloud USD, and cold-cache equiv USD | `$0.708` (n=82); `$0.863` live (n=100, 122 live / 0 hit) | 36.76 s (100% cold), `$0.000` live / `$0.000` cold | `v3turbo`: 10.29 s (warm cache: 0 live / 28 hit), `$0.000` live / `$0.215` cold-equiv (`v3full`: `$0.000` live / `$0.192` cold-equiv, 0 live / 10 hit); `v1`: `$0.100` live / `$0.215` cold-equiv (8 live / 20 hit) |
| Goal-blind `review` (defect, control FP, median wall) | 5/5, 0/5, 13.1 s | Uses Tier 2 | 5/5, 0/5, 13.1 s (`revision-boost-v2final`) |

**Scope and audit notes:**
- Holdout `change/H` scoring (`eval/score.py`) evaluates **onset Hit@3s** and **broad approved aspect match** only; it does not verify exact edit mechanism, affected source identity, direction/magnitude, or full-span end-boundary/visual coverage.
- Historical 100-slot Holdout runs were not re-executed with paid cloud models during the 2026-12-10 audit.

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
