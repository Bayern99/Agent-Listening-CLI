# Benchmark v0.1 — Leak-Proof Multi-Dataset Music Perception Suite

- Manifest SHA-256: `278f20224750035bcddaa0d880e62ad296a5da3e91f3f7be4c4d29933835d785`
- Total Samples: **839**
- Unique Audio Files: **784**
- GroupKFold Zero-Leakage Verified: **True**

## Dataset Breakdown

| Dataset | Samples | Unique Recordings | Split Policy | License | Commercial OK | Contaminated Models |
|---|---:|---:|---|---|---|---|
| `Bach10` | 4 | 4 | holdout_locked, pilot | Research use (Bach10_v1.1) | NO (NC/Research) | None |
| `MUSE` | 24 | 24 | holdout_locked, pilot | Research/Benchmarking only (no training) | NO (NC/Research) | None |
| `MuSP-Bench-P` | 35 | 8 | cv | CC-BY-NC-SA-4.0 | NO (NC/Research) | None |
| `MusicListenBench` | 640 | 306 | cv | Apache-2.0 | YES | None |
| `MusicNet` | 10 | 10 | cv | Public Domain recordings / CC-BY-4.0 annotations | YES | None |
| `PitchBench` | 120 | 120 | cv | CC-BY-4.0 | YES | None |
| `URMP` | 6 | 6 | contaminated_diagnostic | CC-BY-NC-4.0 / Research | NO (NC/Research) | dettato-v2.0.1 |

## Anti-Leakage & Contamination Safeguards
1. **Recording-Grouped `GroupKFold`**: Every CV dataset groups samples by `recording_group_id` (binding FLIP+STAY pairs and shared source clips to the exact same fold).
2. **Holdout Firewall**: `MUSE` holdout (18 clips) and `Bach10` holdout (`03, 05, 08`) are permanently tagged `holdout_locked` (`cv_fold: null`) and excluded from all probe training / calibration.
3. **`Dettato x URMP` Isolation**: `URMP` is tagged `split_policy: contaminated_diagnostic` and `contaminated_models: ['dettato-v2.0.1']` so it is never pooled into clean AMT metrics.
4. **Commercial/NC Labeling**: Every sample carries explicit `license` and `commercial_ok` tags.
