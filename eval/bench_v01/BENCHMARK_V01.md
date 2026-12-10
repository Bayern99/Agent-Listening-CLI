# Benchmark v0.1 — Multi-Dataset Music Perception Suite (Audit & v2 Connected-Component Splits)

## Manifest Lineage (Historical Frozen vs First Pass vs v2 Constituent-Segment Recomputed)

- **Historical frozen manifest (`eval/bench_v01/manifest_v01.json`, preserved unmodified):**
  - Manifest SHA-256: `278f20224750035bcddaa0d880e62ad296a5da3e91f3f7be4c4d29933835d785`
  - Audit finding: Grouped by `recording_group_id` only; `MusicListenBench` `Q2_harmony` split **10 cross-fold SHA-256 duplicate WAV groups (36 clips)** across folds. Retracted for recording-independent fitted MLB claims.
- **First recomputation (`$AGENT_LISTENING_EVAL_DIR/bench_v01_recomputed_20261210/manifest.json`, preserved unmodified):**
  - Manifest SHA-256: `7f0ce0ff4c6fe2b0769d0d0d3eaff841006057446f0ea4e851e4e7d554fe55b1` (`279` MLB connected components)
  - Independent audit finding: Eliminated whole-WAV SHA-256 cross-fold overlap, but constituent 24 kHz A/B half-clip recordings still overlapped across folds in **21 same-task groups (77 clips)** and **26 cross-task groups (95 clips)** (e.g., `Q1_melody` `000003-flip` clip A and `000006-flip/stay` clip A share 43,680 byte-identical 24 kHz samples across folds 1 and 4), plus 1 additional native-SR Track A half-clip duplicate (`Q4_rhythm` `000018-flip` / `000038-stay`). Retracted for constituent-recording-independent MLB claims.
- **v2 constituent-segment zero-leakage manifest (`$AGENT_LISTENING_EVAL_DIR/bench_v01_recomputed_20261210_v2/manifest.json`):**
  - Manifest SHA-256: `e32f6166342e52098c545400a600f82c4887624c082fd06021e3e9515b0c1d85`
  - Split method: `connected_components(recording_group_id, paired_item_id, sha256, pcm_sha256, constituent_segments_native_and_24k_nonsilent)` via `eval/bench_v01/cv_splits.py` and `eval/bench_v01/cache_provenance.py`
  - Total Samples: **839** | Unique Audio Files: **784** | MLB Connected Components: **251** (5 folds of exactly **128 / 128 / 128 / 128 / 128** clips; `1,922` unique non-silent native+24 kHz constituent segments checked; `0` silent segments excluded on MLB)
  - Four-Axis Cross-Fold Zero-Leakage Verified (full audio `sha256`/`pcm_sha256`, constituent segments A/B native+24 kHz same-task & cross-task, paired `item_id`, `recording_group_id`): **True (0 leaks on all axes; independently verified 0/0 on PCM and both Track B `.npz` caches)**

## Dataset Breakdown (v2 Constituent-Segment Connected Components)

| Dataset | Samples | Recording Groups | Connected Components | Split Policy | Fold Sizes (CV) | Data Sufficiency Notes | License | Commercial OK | Contaminated Models |
|---|---:|---:|---:|---|---|---|---|---|---|
| `Bach10` | 4 | 4 | 4 | `holdout_locked`, `pilot` | n/a | Oracle modality ablation (`n=4`) | Research use (Bach10_v1.1) | NO (NC/Research) | None |
| `MUSE` | 24 | 24 | 24 | `holdout_locked`, `pilot` | n/a | Pilot has only 6 clips across 4 classes (insufficient for CV; unfitted Track A unaffected) | Research/Benchmarking only (no training) | NO (NC/Research) | None |
| `MuSP-Bench-P` | 35 | 8 | 8 | `cv` | `7/6/8/7/7` | Small-component categories (`Harmony`/`Interpretation` 2 comps, `Pitch` 3, `Structure` 4) flagged insufficient for nested CV | CC-BY-NC-SA-4.0 | NO (NC/Research) | None |
| `MusicListenBench` | 640 | 306 | 251 | `cv` | `128/128/128/128/128` | Sufficient for 5-fold nested CV across all 4 tasks (`Q1=75`, `Q2=33`, `Q3=78`, `Q4=71` comps; 0 warnings) | Apache-2.0 | YES | None |
| `MusicNet` | 10 | 10 | 10 | `cv` | `2/2/2/2/2` | Unfitted clean AMT benchmark | Public Domain recordings / CC-BY-4.0 annotations | YES | None |
| `PitchBench` | 120 | 120 | 119 | `cv` | `24/24/24/24/24` | `a1_single_pitch` has 30 unique MIDI classes (1 clip/class -> 30 unseen val classes in CV); `c1` 2, `c3` 1 unseen val classes; unfitted Track A unaffected | CC-BY-4.0 | YES | None |
| `URMP` | 6 | 6 | 6 | `contaminated_diagnostic` | n/a | Isolated diagnostic only | CC-BY-NC-4.0 / Research | NO (NC/Research) | `dettato-v2.0.1` |

## Anti-Leakage, Silence Guard & Cache Provenance Safeguards
1. **Four-Axis Constituent-Segment Connected-Component `GroupKFold`**: Every CV dataset groups samples by connected components of `recording_group_id`, paired `(subset, task, item_id)` (binding FLIP+STAY pairs), full-WAV `sha256` & decoded `pcm_sha256`/`pcm_24k_sha256`, and all non-silent constituent A/B segment PCM hashes (native Track A + 24 kHz Track B in shared A/B namespaces so A-matches-B and cross-task shared halves union cleanly).
2. **Silence Guard**: Constituent segments below `RMS < 1e-4` or `peak < 1e-3` are excluded from unioning and logged in `silent_segments_excluded` so silence never merges unrelated recordings.
3. **Strict Cache Provenance**: Track A (`agent-listening/track-a-mlb-features/v2`) and Track B (`agent-listening/track-b-embeddings/v0.2`) bind real audio `sha256`, PCM/segment hashes, and extractor identity at extraction time. Consumers reject duplicate IDs, missing/extra IDs, order mismatches, missing provenance, and audio/extractor mismatches; legacy unhashed caches are never retroactively stamped.
4. **Holdout Firewall & Contamination Isolation**: `MUSE` holdout (18 clips) and `Bach10` holdout (`03, 05, 08`) remain `holdout_locked` (`cv_fold: null`), and `URMP` remains isolated as `contaminated_diagnostic` for `dettato-v2.0.1`.
