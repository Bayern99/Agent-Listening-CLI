# Architecture

Executable checks outrank prose:
- Contract: [`src/agent_listening/evidence-1.schema.json`](../src/agent_listening/evidence-1.schema.json) (`src/agent_listening/evidence.py`)
- Layering & static rules: [`pyproject.toml`](../pyproject.toml) (`import-linter`, `mypy --strict`, `ruff`) and [`tests/test_rules.py`](../tests/test_rules.py)
- Thresholds & evals: [`eval/thresholds.json`](../eval/thresholds.json), [`eval/decision_registration.json`](../eval/decision_registration.json), [`eval/ceiling_analysis.py`](../eval/ceiling_analysis.py)

## Module Graph

```text
cli ──► tasks ──► audio ────┐
             ├──► prompts ──┼──► evidence   (stdlib only)
             └──► gemini    │   (stdlib only, leaf subprocess adapter)
```

Enforced by `lint-imports` + `tests/test_rules.py`: only `audio` imports `numpy`/`soundfile`; only `gemini` imports `subprocess`; only `tasks` imports `gemini`; `cli --help` loads neither `numpy` nor `soundfile`; file writes are confined to `audio._write_derived` and `cli._write_evidence`; `prompts.build` cannot accept a `brief` (goal-blind by API).

## Vocabulary

- **Input**: audio file bound by byte `sha256` and decoded `pcm_sha256` (re-checked before any derived file).
- **Transport**: lossless FLAC full/excerpt/diagnostic copy in the content-addressed cache; originals are read-only.
- **Measurement**: deterministic pure-NumPy signal result (`pcm-identity`, `signal-difference`, `acoustic-profile`, `stl-protect`, `stem-delta-debug`, `level`, `spectrum`, `stereo`, `onsets`).
- **Claim**: time-located statement (`origin`, `aspect`, `scale`, `loci`, `relation`, `basis`, `confidence`, `checks`) whose `status` (`unchecked` | `consistent` | `ungrounded` | `contradicted`) is derived solely by `evidence.derive_status()`. Model claims are never `"verified"`.
- **Evidence**: single JSON document (`schema: "agent-listening/evidence"`, `version: 1`) emitted by every command.

## Verification Pipeline (2.0.0)

1. **Zero-FP fast path (`compare --probe-mode auto`)**: PCM-identical inputs exit with 0 model calls and 0 claims. Non-identical pairs run streaming waveform + 1/12-oct phase-invariant spectral + ERB/JND masking + stereo ILD/M-S/correlation analysis; near-null (`-100 dBFS`) and pure-phase re-renders produce 0 claims and 0 model calls.
2. **Deterministic psychoacoustic diagnosis (`audio._diagnose_arrays`)**: order-invariant (A↔B symmetric) classification of stereo, cepstral/DTW timing, log-frequency dipole pitch, stationary narrowband resonance, HPSS/intermittency articulation, uniform dynamics, voice mute/entry, and balance.
3. **VoI-gated symmetric diagnostic probes**: only when `voi=True` (or `--probe-mode always` / `--question`), `tasks.compare` launches concurrent probes with aligned `RES` and matched diagnostic pairs (`BAND_A/B`, `SIDE_A/B`, `SLOW_A/B` with `ClipInfo.time_scale` timestamp mapping).
4. **Hard interception**: `--counterbalance` runs both clip orders concurrently on main and follow-up probes and drops order-inconsistent `differs` claims (`evidence.filter_order_consistent`); `--mushra` injects blind hidden-reference + 3.5 kHz lowpass anchors and drops all model claims + summaries on calibration failure (`evidence.apply_mushra_screen`).
5. **Goal-blind `review` & STL**: Pass 1 listens without the brief alongside `acoustic-profile` (culture-neutral Hz/dBFS/octave-bands/rolloff/cents, no Western key/meter/12-TET fields) and quantitative Signal Temporal Logic monitoring (`stl-protect`) over `brief.protect[].loci`. Pass 2 assesses goals from non-contradicted claims only.
6. **Optional gray-box stems**: `--stem NAME=BEFORE:AFTER` or `--stems-before`/`--stems-after` runs Zeller `ddmin` with scalar bus-gain fitting without altering the black-box single-file path.

## Benchmarks (2026-12-05, `gemini-4-hydrogen`, `gemini-api` 0.4.6, 80 KB wheel)

| Metric | 1.0 (2026-11-15) | 2.0.0 |
| --- | --- | --- |
| Holdout `change/H` aspect-correct (n=23) | 3/23 (13.0%) `[0.045, 0.321]` | **22/23 (95.7%)** `[0.790, 0.992]` (miss: `sc-canon-balance`, left unpatched) |
| Holdout `change/H` SDT (23 sig vs 6 null/MC) | `d'=-0.263`, `c=+0.923` | **`d'=+2.999`**, `d'_2AFC=+2.121`, `c=-0.034` |
| Holdout `change/CB` order consistency | 0/10 (0%) | **19/19 (100%)** `[0.832, 1.000]` |
| Zero-FP controls (`identical`, `null/H`, `null/MC`) | 2 MC FPs | **0/4, 0/5, 0/1** (0 model calls) |
| Non-Western (`world-*`: gamelan, guqin, shakuhachi, duduk) | 7/7 `ask`, 2/2 `hear` | **7/7 `ask`**, **2/2 `compare`**, **0/1 `nearnull`**, **2/2 `hear`** |
| Goal-blind `review` (defect / control FP) | 2/5 / 2/5 | **5/5 (100%)** / **0/5 (0%)** |
| Calibrated `eval/decide.py` (`hidden`, n=15, `decide-v4`) | `source` 0/15 | `source+measurement` **15/15**, `source+listening` **15/15**, control FP **0/15** |
| Holdout `compare` median wall / cost (n=51) | 70.79 s / $4.411 | **0.46 s** (153.9×) / **$0.000** (all 82 runs: 0.68 s, 31 calls, $1.398) |
| 10-min 48 kHz stereo `compare` (+6 dB) | — | **3.74 s**, peak RSS **320.6 MB** (< 400 MB) |
| `evidence.py` mutation score (`mutmut`) | ≥ 80% | **84.15%** (600/713) |

Known model channel floor: Gemini ingests low-bitrate mono audio (32 tok/s, ~16 Kbps), limiting single-file polyphonic instrument-register ID (`choice/H` 18/27 = 66.7%, chance 27.8%).

## SC Agent IDE Contract

Files are the only seam (no MCP/runtime coupling). Consumer: `skills/sc-agent-ide-grounded/helpers/check-analysis.mjs`.

```bash
agent-listening review "$RUN/artifacts/out.wav" --brief brief.json --before "$PREV_RUN/artifacts/out.wav" \
  --out "$PROJECT/analysis/$RUN_ID/review.evidence.json"
node helpers/check-analysis.mjs --project-root "$PROJECT" --run "$RUN_ID" \
  --artifact "sha256:<hash>" --analysis-root "$PROJECT/analysis/$RUN_ID" \
  --evidence "$PROJECT/analysis/$RUN_ID/review.evidence.json"
```

Checker invariants: `schema == "agent-listening/evidence"`, `version == 1`, `status != "failed"`, `subject` (or `after` for `compare`) `sha256` matches both manifest and artifact (`SOURCE_HASH_MISMATCH` otherwise; matching only `before` fails `ARTIFACT_ROLE_MISMATCH`). `limitations` pass through. Legacy `0.2` `--receipt` path is unchanged.
