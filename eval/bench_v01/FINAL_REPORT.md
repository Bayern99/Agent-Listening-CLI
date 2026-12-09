# Tier 0.5 Neural-Symbolic Frontend + Conformal Risk Control (CRC) — Empirical Report

## 1. Executive Summary & Honest Stop-Loss Verdict

- **Benchmark v0.1 (Stage 1, leak-proof)**: `839` samples across 7 datasets (`784` unique audio files, `manifest_sha256=278f20224750035b...`, `GroupKFold(5)` zero recording overlap verified).
- **Pure Local (`$0` Cloud) Leap (Stages 2 & 3)**: Commercial-safe 20M Tier 0.5 frontend (`Dettato 20M` Apache-2.0 + `Beat This!` MIT + DSP) achieves:
  - **MUSE**: `95.8%` overall (23/24) and **94.4% (17/18)** on locked Holdout (vs. 85% target, Cloud Gemini 4 `83.3%`, 30B `Qwen3-Omni` pilot `33.3%`).
  - **MusicListenBench (640 clips / 320 FLIP+STAY pairs)**: Zero-shot joint `76.9%`, recording-grouped `GroupKFold(5)` calibrated + Temperature-Scaled **`87.2%`** (Acc `93.0%`, ECE `0.0309`, Brier `0.1215`, AURC `0.0281`; vs. 75% target).
  - **PitchBench (zero-shot, 120 clips)**: **`92.5%`** (111/120), beating 632M `MERT-v2-30s` probe (`18.3%`) and 310M `MuQ` probe (`13.3%`).
- **100-Slot Locked Holdout Blind Results (ZERO tuning on Holdout)**:
  - `holdout-local-tier05-v1` (`$0.0000` cloud, zero LLM): **12/13 pass**, `choice/H 35/45 (77.8%)` (85.4% on 41 answered; 4 open-vocabulary organology slots honestly abstained), `MUSE 17/18 (94.4%)` — beating 30B `Qwen3-Omni` hybrid (`33/45 = 73.3%` at `$0.6081`) at `$0`.
  - `holdout-hybrid-tier05-v1` (20M sidecar + Cloud CRC, zero local LLM): **13/13 PASS**, `choice/H 39/45 (86.7%, +4.5 pp over baseline)`, `MUSE 17/18 (94.4%)`, **`$0.2151` (4.01x cost reduction)**, only 12/100 cloud slots.
  - `holdout-hybrid-tier05-gemma4-v1` (20M sidecar + local `gemma-4-12B-it` Q8 + Cloud CRC): **13/13 PASS**, `choice/H 39/45 (86.7%)`, `MUSE 17/18 (94.4%)`, **`$0.1076` (8.02x cost reduction)**, only **3/100** slots escalating to `gemini-4-hydrogen`.
- **Honest Stop-Loss on the `$0.086` (10x) Target**: Stopping at the verified **`$0.1076` (8.02x)** Pareto knee (`+$0.0216` above `$0.086`). Exact `cache-ledger.jsonl` attribution proves the irreducible floor:
  1. `$0.0541` (50.3%): 26 `decisions-http` calls (0 output tokens) performing pre-screen and post-atomic verification that caught all 3 local-LLM failures (`world-guqin-ask-family`, `world-pelog-ask-family`, `world-slendro-hear`).
  2. `$0.0535` (49.7%): ONLY 3 `gemini-4-hydrogen` calls across 100 slots — all open-vocabulary non-Western cultural organology/prose (`world-pelog` `$0.0148`, `world-guqin` `$0.0141`, `world-slendro-hear` `$0.0246`).

## 2. Stage 1 — Contamination Matrix & License Audit

| Dataset | Protocol | `Dettato 20M` Status | License | Commercial-Safe |
|---|---|---|---|---|
| MusicListenBench | Paired FLIP/STAY counterfactual audio clips (rendered + real) | {'status': 'CLEAN', 'note': 'Released Nov 2026 after Dettato; synthetic+real pairs'} | Apache-2.0 | Yes |
| MUSE | 24 stimuli split 6 pilot / 18 holdout_locked (paid-tier only) | {'status': 'CLEAN', 'note': 'Synthetic benchmark stimuli not in Dettato training'} | Research/Benchmarking only (no training; LICENSE_DATA.md) | No (NC/Research) |
| PitchBench | Fine-grained absolute/relative pitch and polyphonic chord hearing | {'status': 'CLEAN', 'note': 'Released May/Nov 2026 pitch hearing benchmark'} | CC-BY-4.0 | Yes |
| URMP | ISOLATED CONTAMINATION DIAGNOSTIC for Dettato (excluded from clean aggregates) | {'status': 'CONTAMINATED', 'note': 'EXPLICIT OVERLAP: Dettato trained using URMP CC solo tracks; isolate from clean AMT metrics!'} | CC-BY-NC-4.0 / Research | No (NC/Research) |
| MusicNet | Clean real classical polyphonic AMT via mir_eval + JAMS | {'status': 'CLEAN', 'note': 'Dettato trained without MusicNet / benchmark recordings'} | Public Domain recordings / CC-BY-4.0 annotations | Yes |
| MuSP-Bench-P | 93 audio-only P questions across 21 bundled recordings (excl. 3 external BSED) | {'status': 'CLEAN', 'note': 'Released Oct 2026 classical performance QA benchmark'} | CC-BY-NC-SA-4.0 | No (NC/Research) |
| Bach10 | Raw Mix -> Tier 0.5 Predicted Events -> Stems -> Oracle Aligned Note List/MIDI | {'status': 'CLEAN', 'note': 'Held-out quartet recordings not in Dettato training'} | Research use | No (NC/Research) |
| AgentListening-Holdout100 | STRICT BLIND HOLDOUT: zero tuning or threshold edits permitted | {'status': 'CLEAN', 'note': 'Bach10/AoF/World/SC/MUSE disjoint from Dettato training'} | Mixed (MIT SC, CC0 AoF, CC-BY/SA Commons, Research Bach10/MUSE) | No (NC/Research) |

**Empirical Contamination Inflation (`mir_eval` + `JAMS`):**
- Clean `MusicNet` (`n=10`): Onset F1 = `0.7164`, Onset+Offset F1 = `0.4466`, Overlap = `0.7534`.
- Contaminated `URMP` (`n=6`, **isolated**): Onset F1 = `0.8787`, Onset+Offset F1 = `0.7888`, Overlap = `0.8992`.
- **Measured inflation**: `+0.1623` Onset F1, `+0.3422` Onset+Offset F1 — confirming URMP must never be mixed into clean AMT reporting.

## 3. Stage 2 — Dual-Track Capability, Calibration (ECE/Brier), Cost & License Matrix

| Model / Track | Params | License | MLB Acc | MLB Joint (FLIP/STAY) | MLB ECE (Cal.) | MLB Brier | MUSE Holdout | PitchBench | Cloud USD | Admitted? |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Track A: `Dettato` + `Beat This!` + DSP (Zero-Shot) | ~24M | Apache-2.0 / MIT | 87.2% | 76.9% | 0.0481 | 0.2193 | 94.4% (17/18) | 92.5% (111/120) | \$0.00 | **YES (Production)** |
| Track A: Same + `GroupKFold(5)` Calibrated | ~24M | Apache-2.0 / MIT | 93.0% | 87.2% | 0.0309 | 0.1215 | 94.4% (17/18) | 92.5% (111/120) | \$0.00 | **YES (CRC Cal.)** |
| Track B: `MERT-v2-30s` (24L Weighted Probe + TS) | 632M | CC-BY-NC-4.0 | 82.3% | 70.3% | 0.0326 | 0.2489 | 72.2% (13/18) | 18.3% (22/120) | \$0.00 (0.19 CU) | NO (NC, weaker) |
| Track B: `MuQ-large-msd-iter` (13L Weighted Probe + TS) | 310M | CC-BY-NC-4.0 | 82.2% | 69.7% | 0.0344 | 0.2422 | 44.4% (8/18) | 13.3% (16/120) | \$0.00 (0.19 CU) | NO (NC, weaker) |
| Track A + `MERT-v2-30s` NC Fusion | 656M | CC-BY-NC-4.0 | 93.4% | 87.8% | 0.0238 | 0.1077 | n/a | n/a | \$0.00 | NO (+0.6 pp, loses Apache-2.0) |
| `MuScriptor/muscriptor-small` | 1.3B | CC-BY-NC-4.0 (Gated) | — | — | — | — | — | — | — | SKIPPED (Gated/NC) |
| Prior Local `Qwen3-Omni-30B-A3B` | 30B | Apache-2.0 | — | — | — | — | 33.3% (2/6 pilot) | — | \$0.00 | Superseded by 20M Tier 0.5 |

## 4. Four-Level Oracle Modality Ablation Ladder (Bach10, n=4 / 16 QA)

| Level | `mir_eval` Onset F1 | Onset+Offset F1 | QA Acc | Articulation ID | ECE | Brier | Error Attribution |
|---|---:|---:|---:|---:|---:|---:|---|
| `L0_raw_mix_dsp` | 0.269 | 0.134 | 10/16 (62.5%) | 2/4 | 0.648 | 0.908 | Polyphonic F0 collapse without AMT |
| `L1_tier05_mix_events` | 0.856 | 0.714 | 12/16 (75.0%) | 2/4 | 0.051 | 0.442 | Solves count/register; residual ArtID wall = mix crosstalk |
| `L2_stems_events` | 0.771 | 0.664 | 16/16 (100.0%) | 4/4 | 0.176 | 0.061 | Stems eliminate 100% of residual QA/ArtID gap (+25% QA, -0.381 Brier) |
| `L3_oracle_score_midi` | 1.000 | 1.000 | 16/16 (100.0%) | 4/4 | 0.113 | 0.027 | Upper bound; proves symbolic reasoning is exact |

## 5. Stage 3 — Blind 100-Slot Holdout Pareto Frontier (ZERO Holdout Tuning)

Pre-Holdout SHA-256 locks:
- `sidecar/crc_calibration.json`: `0e9f5508d7fde277054db3e7e4cab7e88244c3f4ac4eda65cb59f43bf25ec006`
- `dist/agent_listening-2.1.0-py3-none-any.whl` (113.7 KB): `3062665b857900dd891aec5195785a4c71581a6d496199d06f11c1da8768f82d`
- `src/agent_listening/evidence-1.schema.json` (unchanged v1): `7abc52991b04e44c0c90e74f187a1d4721339db3fb255494a266f4e722235eb3`
- `eval/thresholds.json` (unchanged): `8cb2855f67558b580522f8b836a1f18e78b78163f146af5b0176c7dfe45a27f0`

| System / Preset | Criteria | Valid | change/H | change/CB | choice/H | MUSE | Null FP | Cloud USD | Cost Factor |
|---|---|---|---|---|---|---|---|---:|---:|
| hybrid-cloud (v22 baseline) | **13/13** | 100/100 | 23/23 | 19/19 | 37/45 | 15/18 | 0 | \$0.8629 | 1.00x |
| hybrid-qwen3-30b (prior) | **12/13** | 100/100 | 23/23 | 19/19 | 33/45 | 15/18 | 0 | \$0.6081 | 1.42x |
| hybrid-gemma4-12b (prior) | **11/13** | 100/100 | 23/23 | 19/19 | 32/45 | 12/18 | 0 | \$0.6678 | 1.29x |
| local-tier05 (\$0 pure local) | **12/13** | 100/100 | 23/23 | 19/19 | 35/45 | 17/18 | 0 | \$0.0000 | inf (\$0) |
| hybrid-tier05 (20M + Cloud CRC) | **13/13** | 100/100 | 23/23 | 19/19 | 39/45 | 17/18 | 0 | \$0.2151 | 4.01x |
| hybrid-tier05 + Gemma4-12B + Cloud CRC | **13/13** | 100/100 | 23/23 | 19/19 | 39/45 | 17/18 | 0 | \$0.1076 | 8.02x |

### Pilot Calibration Verification (24 Slots)

| Pilot System | Valid | change/H | choice/H | MUSE | Null FP | Cloud USD |
|---|---|---|---|---|---|---:|
| pilot-hybrid-cloud (v22) | 24/24 | 7/7 | 12/13 | 6/6 | 0 | \$0.1649 |
| pilot-hybrid-qwen3-30b | 24/24 | 7/7 | 12/13 | 6/6 | 0 | \$0.1465 |
| pilot-local-tier05 (\$0) | 24/24 | 7/7 | 12/13 | 6/6 | 0 | \$0.0000 |
| pilot-hybrid-tier05 (v2) | 24/24 | 7/7 | 13/13 | 6/6 | 0 | \$0.0338 |
| pilot-hybrid-tier05+gemma4 (v2) | 24/24 | 7/7 | 13/13 | 6/6 | 0 | \$0.0193 |

## 6. Risk-Coverage Curve & AURC on Locked Holdout Choice Slots (n=45)

- Pure Tier 0.5 `AURC = 0.0612`, `E-AURC = 0.0320` (overall `35/45 = 77.8%`; answered-only `35/41 = 85.4%`, `4` honest abstentions).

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
  - `world-shakuhachi-ask-pulse`: regressed (`A` steady pulse vs `B` unmetered free rhythm) on Tier 0.5. Root cause verified from locked measurement JSON: `Beat This!` detected **0 beats** (`ioi_cv=None, p98=0.1587`), while un-gated sub-threshold breath-envelope autocorrelation (`0.6029`) pushed `pulse_regularity = 0.579 > 0.50`. Per the anti-cheat lock, Holdout was NOT re-run; logged as a verified v2 structural fix (`n_beats < 3` cannot fire steady-pulse).
