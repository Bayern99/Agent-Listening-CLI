# Benchmark v0.1 Pretraining Contamination & License Audit Matrix

## 1. Model License & Commercial Readiness Registry

| Model | Repo / Endpoint | Params | License | Commercial OK | Gated | Role |
|---|---|---|---|---|---|---|
| `dettato-v2.0.1` | `kobimusic/dettato` | 28.1M total (15.3M transcriber + 4.9M evidence + 2.9M grouper + 5.0M drums) | Apache-2.0 | YES (Apache/MIT/Commercial) | No | Tier 0.5 multi-instrument AMT + instrument grouping |
| `beat-this-final0` | `CPJKU/beat_this` | ~2.5M (DBN-free transformer beat/downbeat tracker) | MIT | YES (Apache/MIT/Commercial) | No | Tier 0.5 DBN-free beat/downbeat & pulse-regularity tracker |
| `muscriptor-small` | `MuScriptor/muscriptor-small` | ~100M (small); 300M (medium); 1.3B (large) | CC-BY-NC-4.0 (weights); MIT (code) | NO (NC / Research-only) | YES | AMT comparison candidate (gated on HF, NC weights) |
| `mert-v2-30s` | `m-a-p/MERT-v2-30s` | 632M (24 layers, 1024-dim, 25 Hz, 24 kHz mono) | CC-BY-NC-4.0 | NO (NC / Research-only) | No | Track B all-layer cached SSL probe (non-commercial research only) |
| `muq-large-msd-iter` | `OpenMuQ/MuQ-large-msd-iter` | ~310M (12/24 layers, 1024-dim, 25 Hz) | CC-BY-NC-4.0 (weights); MIT (code) | NO (NC / Research-only) | No | Track B all-layer cached SSL probe (non-commercial research only) |
| `qwen3-omni-30b` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | 30B MoE (3B active) | Apache-2.0 | YES (Apache/MIT/Commercial) | No | Open-weight 30B Audio-LLM baseline (cached Colab holdout) |
| `gemma4-12b` | `google/gemma-4-12B-it` | 12B | Gemma License | YES (Apache/MIT/Commercial) | No | Open-weight 12B Audio-LLM baseline (cached Colab holdout) |
| `gemini-decision-1` | `generativelanguage.googleapis.com/v1beta/decisions` | Proprietary (0 output tokens) | Proprietary API | YES (Apache/MIT/Commercial) | YES | Tier 1 calibrated cloud decision head ($1.50/M input, $0 output) |
| `gemini-4-hydrogen` | `gemini-api (gemini-4-hydrogen)` | Proprietary (low-thinking) | Proprietary API | YES (Apache/MIT/Commercial) | YES | Tier 2 cloud generative listener ($1.50/M in, $7.50/M out+thought) |

## 2. Dataset License Registry

| Dataset | Source | License | Commercial OK | Governance Protocol |
|---|---|---|---|---|
| `MusicListenBench` | amaai-lab/MusicListenBench (arxiv:2611.29375) | Apache-2.0 | YES | Paired FLIP/STAY counterfactual audio clips (rendered + real) |
| `MUSE` | brandoncarone/MUSE_music_benchmark | Research/Benchmarking only (no training; LICENSE_DATA.md) | NO (NC / Research) | 24 stimuli split 6 pilot / 18 holdout_locked (paid-tier only) |
| `PitchBench` | vaclis/PitchBench (arxiv:2605.26176) | CC-BY-4.0 | YES | Fine-grained absolute/relative pitch and polyphonic chord hearing |
| `URMP` | DreamyWanderer/URMP-Reduced (URMP validation multi-instrument mixes) | CC-BY-NC-4.0 / Research | NO (NC / Research) | ISOLATED CONTAMINATION DIAGNOSTIC for Dettato (excluded from clean aggregates) |
| `MusicNet` | DreamyWanderer/MusicNet (canonical 10-piece test split) | Public Domain recordings / CC-BY-4.0 annotations | YES | Clean real classical polyphonic AMT via mir_eval + JAMS |
| `MuSP-Bench-P` | bryel-labs/MuSP-Bench (arxiv:2608.28212, audio-only P subset) | CC-BY-NC-SA-4.0 | NO (NC / Research) | 93 audio-only P questions across 21 bundled recordings (excl. 3 external BSED) |
| `Bach10` | Bach10_v1.1 (pieces 01 pilot; 03, 05, 08 holdout) | Research use | NO (NC / Research) | Raw Mix -> Tier 0.5 Predicted Events -> Stems -> Oracle Aligned Note List/MIDI |
| `AgentListening-Holdout100` | eval/corpus.py (100 locked holdout slots, PAID_TIER=1) | Mixed (MIT SC, CC0 AoF, CC-BY/SA Commons, Research Bach10/MUSE) | NO (NC / Research) | STRICT BLIND HOLDOUT: zero tuning or threshold edits permitted |

## 3. Model x Dataset Pretraining Contamination Matrix

Legend: `CLEAN` = disjoint; **`CONTAMINATED`** = verified overlap (isolated from clean aggregates); `UNVERIFIED` = undisclosed/web corpus.

| Model | MusicListenBench | MUSE | PitchBench | URMP | MusicNet | MuSP-Bench-P | Bach10 | AgentListening-Holdout100 |
|---|---|---|---|---|---|---|---|---|
| `dettato-v2.0.1` | CLEAN | CLEAN | CLEAN | **CONTAMINATED** | CLEAN | CLEAN | CLEAN | CLEAN |
| `beat-this-final0` | CLEAN | CLEAN | CLEAN | CLEAN | CLEAN | CLEAN | CLEAN | CLEAN |
| `muscriptor-small` | CLEAN | CLEAN | CLEAN | UNVERIFIED | UNVERIFIED | CLEAN | UNVERIFIED | UNVERIFIED |
| `mert-v2-30s` | CLEAN | CLEAN | CLEAN | UNVERIFIED | UNVERIFIED | UNVERIFIED | CLEAN | UNVERIFIED |
| `muq-large-msd-iter` | CLEAN | CLEAN | CLEAN | CLEAN | UNVERIFIED | UNVERIFIED | CLEAN | CLEAN |
| `qwen3-omni-30b` | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED |
| `gemini-4-hydrogen` | UNVERIFIED | CLEAN | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED |

### Explicit Isolation Rules
1. **`dettato-v2.0.1 x URMP` = `CONTAMINATED`**: Dettato's training mix includes URMP CC solo tracks. URMP is evaluated strictly as an isolated contaminated diagnostic and NEVER pooled into clean AMT scores (use `MusicNet` + `Bach10` for clean AMT).
2. **Commercial vs. Non-Commercial Firewall**: Production Tier 0.5 sidecar defaults strictly to `COMMERCIAL_OK` models (`dettato-v2.0.1` [Apache-2.0] + `beat-this-final0` [MIT] + pure-NumPy DSP). `MERT-v2-30s` (`CC-BY-NC-4.0`), `MuQ-large-msd-iter` (`CC-BY-NC-4.0`), and `MuScriptor` (`CC-BY-NC-4.0`, gated) are strictly isolated to Track B research probes.
3. **Holdout Firewall**: `AgentListening-Holdout100` (including the 18 holdout `MUSE` clips) is strictly excluded from all probe fitting, Temperature Scaling, and CRC threshold selection.
