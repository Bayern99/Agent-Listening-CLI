# Credits and third-party notices

Agent Listening is released under the MIT License ([LICENSE](LICENSE)). It does not relicense any component below. Each keeps its own license and terms.

## Core runtime

| Component | Role | License |
| --- | --- | --- |
| [NumPy](https://numpy.org) | Deterministic signal measurements | BSD-3-Clause |
| [soundfile](https://github.com/bastibe/python-soundfile) and libsndfile | Audio decoding, hashing, lossless transport files | BSD-3-Clause and LGPL-2.1 |
| [`gemini-api`](https://github.com/google-gemini/gemini-api-cli) (external executable, not bundled) | Calls `gemini-4-hydrogen` in cloud and hybrid presets | Apache-2.0; Gemini API use is subject to Google's terms |
| Google `gemini-decision-1` (remote HTTP API) | Calibrated Tier 1 selective prediction and claim verification | Google Gemini API terms |
| [FFmpeg](https://ffmpeg.org) (optional external executable, not bundled) | Encodes 16 kHz mono MP3 wire clips when calling remote models | LGPL-2.1 or GPL depending on host build |

## Optional Tier 0.5 sidecar (not bundled; separate virtualenv)

| Component | Author | Role | License |
| --- | --- | --- | --- |
| [Dettato](https://github.com/kobimusic/dettato) (`2.0.1`) | Nathan Mills | Multi-instrument audio-to-MIDI transcription (`Transcriber`, `Repairer`, `Grouper`) | Apache-2.0 |
| [Beat This!](https://github.com/CPJKU/beat_this) (`1.1.0`) | Francesco Foscarin and Jan Schlüter (CPJKU) | DBN-free beat activation tracking | MIT |
| [PyTorch](https://pytorch.org) | PyTorch contributors | Sidecar neural inference runtime | BSD-3-Clause |
| [SciPy](https://scipy.org) | SciPy contributors | Spectral peak finding in tuning physics and evaluation scripts | BSD-3-Clause |
| [python-soxr](https://github.com/dofuuz/python-soxr) (`1.1.0`) | KEUM Myungchul | 16 kHz and 22.05 kHz resampling in the sidecar | LGPL-2.1-or-later |

## Evaluation corpus (not distributed; downloaded into `$AGENT_LISTENING_EVAL_DIR`)

| Source | License or terms |
| --- | --- |
| Bach10 (Duan and Pardo) | Research use; cite Duan, Pardo, and Zhang 2010 and Duan and Pardo 2011 |
| Kimiko Ishizaka, *The Art of the Fugue* (archive.org) | CC0 1.0 |
| Wikimedia Commons: Karawitan Marta Yogiswara (slendro, pelog) | CC BY-SA 4.0 |
| Wikimedia Commons: CharlieHuang, guqin *Yangguan Sandie* | CC BY-SA 3.0 |
| Wikimedia Commons: Araki Kodō III, *Shika no Tōne* (Victor 13029) | Public domain |
| Wikimedia Commons: SERGO.TEL, duduk improvisation | CC BY 3.0 |
| MUSE benchmark stimuli (Carone, Román, Ripollés) | Research and benchmarking only, no training |
| Benchmark v0.1 external datasets (`MusicListenBench`, `PitchBench`, `URMP`, `MusicNet`, `MuSP-Bench`) | Per-dataset research and NC licenses tracked in `eval/bench_v01/contamination_matrix.json`; never bundled |
