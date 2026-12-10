# Tier 0.5 Neural-Symbolic Frontend — Audited Empirical Report (v2 Constituent-Segment Splits & Strict Provenance)

> **2026-12-10 v2 Audit, Retraction & Provenance Notice:** Frozen historical artifacts in `eval/bench_v01/*.json`, `eval/thresholds.json`, `eval/decision_registration.json`, `$AGENT_LISTENING_EVAL_DIR/{bench_v01,runs}/`, and the first recomputation `$AGENT_LISTENING_EVAL_DIR/bench_v01_recomputed_20261210/` are preserved unmodified. All newly recomputed v2 artifacts live in **`$AGENT_LISTENING_EVAL_DIR/bench_v01_recomputed_20261210_v2/`** (`manifest_sha256=e32f6166342e52098c545400a600f82c4887624c082fd06021e3e9515b0c1d85`):
> 1. **MusicListenBench constituent-segment cross-fold leakage (recomputed & verified):** Historical `manifest_v01.json` (`278f20224750035b...`) leaked 10 whole-WAV `Q2_harmony` duplicate groups (36 clips) across folds. The first recomputation (`bench_v01_recomputed_20261210/`, `7f0ce0ff4c6fe2b0...`, `279` components) eliminated whole-WAV overlap, but independent PCM/embedding review found **21 same-task groups (77 clips)** and **26 cross-task groups (95 clips)** of byte-identical 24 kHz A/B half-clip constituent recordings still crossing folds, plus 1 native-SR Track A half-clip pair (`Q4_rhythm` `000018-flip` / `000038-stay`). Both historical (`87.2%` Track A, `70.3%` MERT, `87.8%` fusion) and first-pass (`86.9%` Track A, `63.7%` MERT, `88.1%` fusion) fitted MLB claims are retracted as constituent-recording-independent results. The v2 manifest merges all non-silent constituent A/B segments (native + 24 kHz, including A-matches-B and cross-task links, with silence guard `RMS >= 1e-4, peak >= 1e-3`) with `recording_group_id`, paired `item_id`, and full-WAV `sha256`/`pcm_sha256` into **`251` connected components** across 5 balanced folds (`128/128/128/128/128`), achieving **0 cross-fold repeats** across all four axes (full audio, constituent segments, pairs, recordings) on independent PCM and embedding checks.
> 2. **Cache provenance separation (Track A verified from raw audio; Track B & Fusion explicitly uncertified legacy `.npz`):**
>    - **Track A MLB (`track_a_mlb_features.json` v2):** All `640/640` clips were **freshly re-extracted from raw local WAVs** on Apple MPS (`Dettato 20M` + `Beat This!` + DSP) with per-row `sha256`, `pcm_sha256`, native & 24 kHz segment A/B PCM hashes, and extractor identity (`provenance_schema=agent-listening/track-a-mlb-features/v2`, `output_features_sha256=c4f897dbc8264102...`). Cross-checking against the frozen Dec 9 cache confirmed `max_pure_dsp_diff = 0.0` across all 4 tasks (`640/640`) while capturing minor FP16 MPS neural AMT updates (`479/640` exact on all neural+DSP keys). Track A v2 MLB results are **verified end-to-end from raw audio**.
>    - **Track B (`MERT-v2-30s`, `MuQ-large-msd-iter`) & Track A+B Fusion:** Frozen Colab `.npz` files (`bench_v01/embeddings/*.npz`) lack embedded per-clip audio/segment SHA-256 and HuggingFace checkpoint revisions, and local weights/packages are absent (paid cloud/Colab re-extraction is disallowed). Default strict mode in `run_track_b_probes.py` **rejects** these legacy `.npz` files. Refitted v2 numbers below were produced only under explicit `--allow-legacy-npz-structural-audit` (confirming exact ID/order alignment, exact `978/978` MLB 24 kHz-segment and `119/119` PitchBench equivalence-class bijections against local WAVs, and internal cos/L2 consistency, without stamping hashes onto the legacy `.npz` files). Accordingly, **Track B and Track A+B Fusion are NOT certified as audio-hash-verified recomputations** and are reported only as **legacy-cache structural-audit refits**.
> 3. **Bach10 Oracle Ladder scope (verified `1.20e-07` parity on articulation ID; unedited references for AMT/count/extrema):** Re-executed and bound to v2 `manifest_sha256` (`$AGENT_LISTENING_EVAL_DIR/bench_v01_recomputed_20261210_v2/oracle_ladder_results.json`). Exact stem-vs-mix edit identity parity (`max_abs_err = 1.20e-07` across all 4 pieces) applies specifically to the **articulation ID** task (`4/16` QA); **AMT F1** and the other three QA tasks (**voice count / highest / lowest**, `12/16` QA) evaluate against **unedited** reference mixes, stems, and aligned JAMS.
> 4. **Cloud cache accounting, Sidecar CRC qualification & Holdout scope:** Historical 100-slot Holdout runs (`100/100` complete) were not re-executed with paid cloud models. Section 5 reports **Live Cloud USD** (`hit=false`), **Cold-Equiv USD** (`live + cache-hit`), and **Live / Cache-Hit** counts separately. Runtime `sidecar/crc_calibration.json` fixes `temperatures=1.0`, was derived on 13 pilot cases via engine defaults (`max_amt_s=45.0`) rather than the serving planner, and has zero pilot observations for `entry_order`, `texture`, and `motif_return`; runtime thresholds are **pilot-audited heuristic gates**, **not** a formal serving-route CRC guarantee. `eval/score.py` evaluates `change/H` on onset Hit@3s and broad approved aspect match only.

## 1. Executive Summary & Data Provenance

- **Benchmark v0.1 (v2 Four-Axis Zero-Leakage Splits):** `839` samples across 7 datasets (`784` unique audio files), written locally to `$AGENT_LISTENING_EVAL_DIR/bench_v01_recomputed_20261210_v2/manifest.json` (`manifest_sha256=e32f6166342e5209...`, **`251`** MLB connected components across `306` recording groups, 5 folds of `128/128/128/128/128`, 0 cross-fold repeats across full audio / constituent segments / pairs / recordings).
- **Pure Local (`$0` Cloud) Tier 0.5 Frontend (`Dettato 20M` Apache-2.0 + `Beat This!` MIT + DSP):**
  - **MUSE (unfitted zero-shot, unaffected by CV splits):** `95.8%` overall (`23/24`) and **`94.4%` (`17/18`)** on locked Holdout (source: `eval/bench_v01/results_track_a.json`).
  - **MusicListenBench (640 clips / 320 FLIP+STAY pairs; freshly re-extracted from raw audio on MPS, verified v2 splits):** Zero-shot physics joint `75.6%` (`242/320`; Acc `86.6%` `554/640`, ECE `0.0545`, Brier `0.2295`); connected-component `GroupKFold(5)` calibrated + nested inner-OOF Temperature-Scaled **`85.3%`** joint (`273/320`; Acc **`91.7%`** `587/640`, FLIP `95.0%` `304/320`, STAY `88.4%` `283/320`, ECE `0.0276`, Brier `0.1389`, AURC `0.0379`; per-task joint: `Q1=90.0%` `72/80`, `Q2=97.5%` `78/80`, `Q3=65.0%` `52/80`, `Q4=88.8%` `71/80`; source: `$AGENT_LISTENING_EVAL_DIR/bench_v01_recomputed_20261210_v2/crc_calibration_report.json`, exact bit-for-bit reproducibility verified).
  - **PitchBench (zero-shot, 120 clips, unaffected by CV splits):** **`92.5%`** (`111/120`), vs legacy-`.npz` structural-audit Track B probes `MERT-v2-30s` `18.3%` (`22/120`) and `MuQ-large-msd-iter` `15.8%` (`19/120`; note `a1_single_pitch` has 30 unique classes with 1 clip/class, yielding 30 unseen validation classes under 5-fold CV).
- **100-Slot Locked Holdout Historical Runs (verified complete `100/100`, independent of MLB CV splits, NOT re-run with paid cloud):**
  - `holdout-local-tier05-v1` (`$0.0000` live / `$0.0000` cold-equiv, zero LLM): **12/13 measured criteria (16 total)**, `choice/H 35/45 (77.8%)` (85.4% on 41 answered; 4 open-vocabulary organology slots abstained as `partial`), `MUSE 17/18 (94.4%)`.
  - `holdout-hybrid-tier05-v1` (20M sidecar + cloud cascade, zero local LLM): **13/13 measured criteria (16 total)**, `choice/H 39/45 (86.7%)`, `MUSE 17/18 (94.4%)`, **`$0.1004` live incremental spend (8 live calls)** / **`$0.2151` cold-cache equivalent (20 cache hits; 4.01x cold-equiv vs baseline)**.
  - `holdout-hybrid-tier05-gemma4-v1` (20M sidecar + local `gemma-4-12B-it` Q8 + cloud cascade): **13/13 measured criteria (16 total)**, `choice/H 39/45 (86.7%)`, `MUSE 17/18 (94.4%)`, **`$0.0461` live incremental spend (11 live calls)** / **`$0.1076` cold-cache equivalent (18 cache hits; 8.02x cold-equiv vs baseline)**, only **3/100** slots escalating to `gemini-4-hydrogen`.
  - `holdout-hybrid-tier05-v3turbo` (cited in README for `10.3 s` wall time): **`$0.0000` live incremental spend (0 live calls)** / **`$0.2151` cold-cache equivalent (28/28 cache hits)** — its `10.3 s` wall time reflects warm-cache replay, not live cloud latency.
- **Stop-Loss Attribution on `$0.1076` Cold-Equiv Floor (`holdout-hybrid-tier05-gemma4-v1` `cache-ledger.jsonl`):**
  1. `$0.0541` cold-equiv (50.3%): 26 `decisions-http` calls (0 output tokens) performing pre-screen and post-atomic verification (`world-guqin-ask-family`, `world-pelog-ask-family`, `world-slendro-hear`).
  2. `$0.0535` cold-equiv (49.7%): 3 `gemini-4-hydrogen` calls across 100 slots (`world-pelog` `$0.0148`, `world-guqin` `$0.0141`, `world-slendro-hear` `$0.0246`).

## 2. Stage 1 — Contamination Matrix & License Audit

| Dataset | Protocol | `Dettato 20M` Status | License | Commercial-Safe |
|---|---|---|---|---|
| MusicListenBench | Paired FLIP/STAY counterfactual audio clips (rendered + real) | CLEAN (released Nov 2026 after Dettato; synthetic+real pairs) | Apache-2.0 | Yes |
| MUSE | 24 stimuli split 6 pilot / 18 holdout_locked (paid-tier only) | CLEAN (synthetic benchmark stimuli not in Dettato training) | Research/Benchmarking only (no training; LICENSE_DATA.md) | No (NC/Research) |
| PitchBench | Fine-grained absolute/relative pitch and polyphonic chord hearing | CLEAN (released May/Nov 2026 pitch hearing benchmark) | CC-BY-4.0 | Yes |
| URMP | ISOLATED CONTAMINATION DIAGNOSTIC for Dettato (excluded from clean aggregates) | CONTAMINATED (explicit overlap: Dettato trained using URMP CC solo tracks) | CC-BY-NC-4.0 / Research | No (NC/Research) |
| MusicNet | Clean real classical polyphonic AMT via mir_eval + JAMS | CLEAN (Dettato trained without MusicNet / benchmark recordings) | Public Domain recordings / CC-BY-4.0 annotations | Yes |
| MuSP-Bench-P | 93 audio-only P questions across 21 bundled recordings (excl. 3 external BSED) | CLEAN (released Oct 2026 classical performance QA benchmark) | CC-BY-NC-SA-4.0 | No (NC/Research) |
| Bach10 | Raw Mix -> Tier 0.5 Predicted Events -> Stems -> Oracle Aligned Note List/MIDI | CLEAN (held-out quartet recordings not in Dettato training) | Research use | No (NC/Research) |
| AgentListening-Holdout100 | STRICT BLIND HOLDOUT: zero tuning or threshold edits permitted | CLEAN (Bach10/AoF/World/SC/MUSE disjoint from Dettato training) | Mixed (MIT SC, CC0 AoF, CC-BY/SA Commons, Research Bach10/MUSE) | No (NC/Research) |

**Empirical Contamination Inflation (`mir_eval` + `JAMS`, unfitted AMT evaluation):**
- Clean `MusicNet` (`n=10`): Onset F1 = `0.7164`, Onset+Offset F1 = `0.4466`, Overlap = `0.7534`.
- Contaminated `URMP` (`n=6`, **isolated**): Onset F1 = `0.8787`, Onset+Offset F1 = `0.7888`, Overlap = `0.8992`.
- **Measured inflation**: `+0.1623` Onset F1, `+0.3422` Onset+Offset F1 — confirming URMP must never be mixed into clean AMT reporting.

## 3. Stage 2 — Dual-Track Capability, Calibration (ECE/Brier), Cost & License Matrix (v2 251-Component Zero-Leakage Splits)

Data source: `$AGENT_LISTENING_EVAL_DIR/bench_v01_recomputed_20261210_v2/{manifest.json,track_a_mlb_features.json,crc_calibration_report.json,results_track_b.json}` (all bound to `manifest_sha256=e32f6166342e5209...`, `251` MLB connected components, 0 leaks across full audio / constituent segments / pairs / recordings; nested train-only standardization and inner-OOF Temperature Scaling; unfitted Track A MUSE/PitchBench from `eval/bench_v01/results_track_a.json`).

**Provenance distinction:** Track A MusicListenBench features were freshly re-extracted from raw audio with v2 audio/segment SHA-256 binding (`certified_recomputed=True`). Track B and Track A+B Fusion rows below come from legacy Colab `.npz` caches lacking per-clip audio hashes and HF checkpoint revisions (`certified_recomputed=False`, structural bijection audit only — **NOT** certified as audio-hash-verified recomputation).

Track A MUSE, PitchBench, MusicNet and URMP scores use the frozen zero-shot baseline. The new raw-audio extraction and fit cover MusicListenBench.

| Model / Track | Params | License | MLB Acc | MLB Joint (FLIP/STAY) | MLB ECE (Cal.) | MLB Brier | MUSE Holdout | PitchBench | Cloud USD | Admitted / Provenance |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Track A: `Dettato` + `Beat This!` + DSP (Zero-Shot, fresh MPS) | ~24M | Apache-2.0 / MIT | 86.6% (554/640) | 75.6% (242/320) | 0.0545 | 0.2295 | 94.4% (17/18) | 92.5% (111/120) | \$0.00 | **YES (Production; verified from raw audio)** |
| Track A: Same + v2 `GroupKFold(5)` Calibrated | ~24M | Apache-2.0 / MIT | 91.7% (587/640) | 85.3% (273/320) | 0.0276 | 0.1389 | 94.4% (17/18) | 92.5% (111/120) | \$0.00 | **YES (Verified Recomputed from raw audio)** |
| Track B: `MERT-v2-30s` (24L Weighted Probe + TS, v2 splits) | 632M | CC-BY-NC-4.0 | 78.3% (501/640) | 60.9% (195/320) | 0.0326 | 0.2845 | 72.2% (13/18) | 18.3% (22/120) | \$0.00 (0.19 CU) | NO (NC, weaker; -9.4 pp vs leaked; **legacy `.npz` uncertified**) |
| Track B: `MuQ-large-msd-iter` (13L Weighted Probe + TS, v2 splits) | 310M | CC-BY-NC-4.0 | 83.0% (531/640) | 71.9% (230/320) | 0.0230 | 0.2328 | 44.4% (8/18) | 15.8% (19/120) | \$0.00 (0.19 CU) | NO (NC, weaker; **legacy `.npz` uncertified**) |
| Track A + `MERT-v2-30s` NC Fusion (Nested OOF, v2 splits) | 656M | CC-BY-NC-4.0 | 91.4% (585/640) | 84.4% (270/320) | 0.0370 | 0.1317 | n/a | n/a | \$0.00 | NO (-0.9 pp Joint vs Track A, loses Apache-2.0; **legacy `.npz` uncertified**) |
| Track A + `MuQ-large-msd-iter` NC Fusion (Nested OOF, v2 splits) | 334M | CC-BY-NC-4.0 | 92.2% (590/640) | 86.2% (276/320) | 0.0291 | 0.1174 | n/a | n/a | \$0.00 | NO (+0.9 pp Joint vs Track A, loses Apache-2.0; **legacy `.npz` uncertified**) |
| `MuScriptor/muscriptor-small` | 1.3B | CC-BY-NC-4.0 (Gated) | — | — | — | — | — | — | — | SKIPPED (Gated/NC) |
| Prior Local `Qwen3-Omni-30B-A3B` | 30B | Apache-2.0 | — | — | — | — | 33.3% (2/6 pilot) | — | \$0.00 | Superseded by 20M Tier 0.5 |

## 4. Four-Level Oracle Modality Ablation Ladder (Bach10, n=4 / 16 QA — Verified Same-Edit Articulation Identity)

Data source: `$AGENT_LISTENING_EVAL_DIR/bench_v01_recomputed_20261210_v2/oracle_ladder_results.json` (bound to v2 `manifest_sha256=e32f6166342e5209...`). Every piece (`01-AchGottundHerr` `e616f63dd24de269`, `03-ChristederdubistTagundLicht` `a130a337177c22ef`, `05-DieNacht` `e880d3ef3ca01e0f`, `08-FuerDeinenThron` `86d834315de9ffec`) verified SHA-256 against `build-manifest.json` and stem-mix parity (`max_abs_err = 1.20e-07`, PCM_24 precision).

**Protocol scope:** Edited-mix vs reconstructed-stem identity parity applies to the **articulation ID** task (`4/16` QA); **AMT F1** and the other three QA tasks (**voice count / highest / lowest**, `12/16` QA) evaluate against **unedited** reference mixes, stems, and aligned JAMS.

| Level | `mir_eval` Onset F1 (Unedited) | Onset+Offset F1 (Unedited) | QA Acc (16 QA) | Articulation ID (Edited) | ECE | Brier | Error Attribution |
|---|---:|---:|---:|---:|---:|---:|---|
| `L0_raw_mix_dsp` | 0.269 | 0.134 | 8/16 (50.0%) | 0/4 | 0.739 | 1.114 | Polyphonic F0 collapse without AMT (edited mix for ArtID; prior 10/16 / 2/4 used unedited mixes) |
| `L1_tier05_mix_events` | 0.856 | 0.715 | 12/16 (75.0%) | 2/4 | 0.049 | 0.342 | Solves count/register on unedited mix; residual ArtID wall = mix crosstalk (`-0.772` Brier vs L0) |
| `L2_stems_events` | 0.779 | 0.674 | 16/16 (100.0%) | 4/4 | 0.165 | 0.056 | Exact `eval/build.py` stem edit eliminates residual QA/ArtID gap (`+25.0 pp` QA, `-0.286` Brier vs L1) |
| `L3_oracle_score_midi` | 1.000 | 1.000 | 16/16 (100.0%) | 4/4 | 0.114 | 0.027 | Upper bound; confirms symbolic reasoning on exact same edit boundary |

## 5. Stage 3 — Blind 100-Slot Holdout Pareto Frontier (Historical Runs, Live vs Cold-Cache Accounting)

Pre-Holdout SHA-256 locks (preserved unmodified):
- `sidecar/crc_calibration.json`: `0e9f5508d7fde277054db3e7e4cab7e88244c3f4ac4eda65cb59f43bf25ec006` (heuristic thresholds; see Audit Notice #4)
- `dist/agent_listening-2.1.0-py3-none-any.whl` (113.7 KB): `3062665b857900dd891aec5195785a4c71581a6d496199d06f11c1da8768f82d`
- `src/agent_listening/evidence-1.schema.json` (unchanged v1): `7abc52991b04e44c0c90e74f187a1d4721339db3fb255494a266f4e722235eb3`
- `eval/thresholds.json` (unchanged): `8cb2855f67558b580522f8b836a1f18e78b78163f146af5b0176c7dfe45a27f0`

All 6 runs below were verified `100/100` complete on `eval/score.py` (`3` of `16` criteria in `thresholds.json` are `revision.*` and remain `not-measured` when `--revision` is not supplied).

| System / Preset | Criteria | Valid | change/H | change/CB | choice/H | MUSE | Null FP | Live Cloud USD | Cold-Equiv USD | Cloud Live / Hits | Cold Cost Factor |
|---|---|---|---|---|---|---|---|---:|---:|---:|---:|
| hybrid-cloud (v22 baseline) | **13/13 measured (16 total)** | 100/100 | 23/23 | 19/19 | 37/45 | 15/18 | 0 | \$0.8629 | \$0.8629 | 122 / 0 | 1.00x |
| hybrid-qwen3-30b (prior) | **12/13 measured (16 total)** | 100/100 | 23/23 | 19/19 | 33/45 | 15/18 | 0 | \$0.0922 | \$0.6081 | 48 / 103 | 1.42x |
| hybrid-gemma4-12b (prior) | **11/13 measured (16 total)** | 100/100 | 23/23 | 19/19 | 32/45 | 12/18 | 0 | \$0.4520 | \$0.6678 | 74 / 64 | 1.29x |
| local-tier05 (\$0 pure local) | **12/13 measured (16 total)** | 100/100 | 23/23 | 19/19 | 35/45 | 17/18 | 0 | \$0.0000 | \$0.0000 | n/a | inf (\$0) |
| hybrid-tier05 (20M + Cloud) | **13/13 measured (16 total)** | 100/100 | 23/23 | 19/19 | 39/45 | 17/18 | 0 | \$0.1004 | \$0.2151 | 8 / 20 | 4.01x |
| hybrid-tier05 + Gemma4-12B + Cloud | **13/13 measured (16 total)** | 100/100 | 23/23 | 19/19 | 39/45 | 17/18 | 0 | \$0.0461 | \$0.1076 | 11 / 18 | 8.02x |

### Pilot Calibration Verification (24 Slots, Historical)

| Pilot System | Valid | change/H | choice/H | MUSE | Null FP | Live Cloud USD | Cold-Equiv USD |
|---|---|---|---|---|---|---:|---:|
| pilot-hybrid-cloud (v22) | 24/24 | 7/7 | 12/13 | 6/6 | 0 | \$0.0000 | \$0.1649 |
| pilot-hybrid-qwen3-30b | 24/24 | 7/7 | 12/13 | 6/6 | 0 | \$0.0036 | \$0.1465 |
| pilot-local-tier05 (\$0) | 24/24 | 7/7 | 12/13 | 6/6 | 0 | \$0.0000 | \$0.0000 |
| pilot-hybrid-tier05 (v2) | 24/24 | 7/7 | 13/13 | 6/6 | 0 | \$0.0000 | \$0.0338 |
| pilot-hybrid-tier05+gemma4 (v2) | 24/24 | 7/7 | 13/13 | 6/6 | 0 | \$0.0032 | \$0.0193 |

## 6. Post-Hoc Diagnostic Risk-Coverage Curve on Locked Holdout Choice Slots (n=45, Historical)

- Pure Tier 0.5 `AURC = 0.0612`, `E-AURC = 0.0320` (overall `35/45 = 77.8%`; answered-only `35/41 = 85.4%`, `4` honest abstentions). This is a post-hoc diagnostic sweep on locked historical outputs and does not establish a serving-route CRC guarantee.

| Confidence Threshold $\tau$ | Tier 0.5 Coverage | Answered | Deferred | Selective Risk | Cascade `choice/H` |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 91.1% | 41 | 4 | 14.6% | 38/45 (84.4%) |
| 0.50 | 86.7% | 39 | 6 | 10.3% | 39/45 (86.7%) |
| 0.60 | 86.7% | 39 | 6 | 10.3% | 39/45 (86.7%) |
| 0.65 | 86.7% | 39 | 6 | 10.3% | 39/45 (86.7%) |
| 0.70 | 86.7% | 39 | 6 | 10.3% | 39/45 (86.7%) |
| 0.75 | 84.4% | 38 | 7 | 7.9% | 40/45 (88.9%) |
| 0.80 | 84.4% | 38 | 7 | 7.9% | 40/45 (88.9%) |
| 0.85 | 75.6% | 34 | 11 | 8.8% | 40/45 (88.9%) |
| 0.90 | 60.0% | 27 | 18 | 7.4% | 41/45 (91.1%) |
| 0.95 | 46.7% | 21 | 24 | 4.8% | 40/45 (88.9%) |
| 1.01 | 0.0% | 0 | 45 | 0.0% | 37/45 (82.2%) |

## 7. Non-Western World-Music Audit (`slendro` / `pelog` / `shakuhachi`)

- **`world-slendro`**: Pilot 3/3 (`family`, `tuning`, `pulse`) + Holdout 2/2 (`hear` 0 ungrounded, `nearnull` 0 FP) = **5/5 (zero degradation)**.
- **`world-pelog`**: Holdout 3/3 (`family`, `tuning`, `pulse`) on both `hybrid-tier05-v1` and `hybrid-tier05-gemma4-v1` = **3/3 (zero degradation)**.
- **`world-shakuhachi` (honest post-Holdout finding — NOT retroactively patched)**:
  - `world-shakuhachi-hear` (0 ungrounded claims) & `world-shakuhachi-resonance` (OK).
  - `world-shakuhachi-ask-family`: OK (`B`) on `hybrid-tier05-v1`; misclassified (`D`) by local 12B `gemma-4` in `hybrid-tier05-gemma4-v1`.
  - `world-shakuhachi-ask-pulse`: regressed (`A` steady pulse vs `B` unmetered free rhythm) on Tier 0.5. Root cause verified from locked measurement JSON: `Beat This!` detected **0 beats** (`ioi_cv=None, p98=0.1587`), while un-gated sub-threshold breath-envelope autocorrelation (`0.6029`) pushed `pulse_regularity = 0.579 > 0.50`. Per the anti-cheat lock, Holdout was NOT re-run.
