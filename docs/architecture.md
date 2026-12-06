# Architecture / 架构

Executable checks outrank prose / 可执行契约优先于文档：
- Schema / 证据模式：[`src/agent_listening/evidence-1.schema.json`](../src/agent_listening/evidence-1.schema.json) (`src/agent_listening/evidence.py`)
- Layering & static rules / 分层与静态规则：[`pyproject.toml`](../pyproject.toml) (`import-linter`, `mypy --strict`, `ruff`), [`tests/test_rules.py`](../tests/test_rules.py)
- Thresholds & evals / 阈值与评测：[`eval/thresholds.json`](../eval/thresholds.json), [`eval/decision_registration.json`](../eval/decision_registration.json), [`eval/ceiling_analysis.py`](../eval/ceiling_analysis.py)

## Why Wrap `gemini-api` Instead of Calling It Directly / 为何包裹而非直调 `gemini-api`

`gemini-api` ingests audio through a ~16 Kbps mono channel (32 tok/s). Directly prompting it fails on stereo image, narrowband resonance, subtle timing/pitch edits, phase-only re-renders, A/B order symmetry, and brief-leak confirmation bias. This architecture isolates `gemini-api` as a **stdlib-only leaf adapter (`gemini.py`)** behind a pure-NumPy psychoacoustic verifier (`audio.py`) and hard falsification gates (`evidence.py`), invoking the model only when VoI > 0 and feeding it diagnostic transforms (`RES`, `BAND`, `SIDE`, `SLOW`) instead of raw mixes.  
`gemini-api` 音频输入经约 16 Kbps 单声道压缩（32 tok/s），直调模型对立体声、窄带共振、微小时值/音高改动、纯相位重渲染、A/B 顺序翻转与目标泄漏偏置均不可靠。本架构将 `gemini-api` 严格隔离为**纯标准库叶节点适配器（`gemini.py`）**，前置纯 NumPy 心理声学核验（`audio.py`）与硬拦截门禁（`evidence.py`）：仅在信息增益 VoI > 0 时调用模型，并输送对齐残差/频段隔离/侧信号/保调降速等诊断变换音频。

## Module Graph / 模块依赖图

```text
cli ──► tasks ──► audio ────┐
             ├──► prompts ──┼──► evidence   (stdlib only / 纯标准库)
             └──► gemini    │   (stdlib only leaf subprocess / 叶节点适配器)
```

Enforced by `lint-imports` + `tests/test_rules.py` / 由门禁静态强制：
- Only `audio` imports `numpy`/`soundfile`; only `gemini` imports `subprocess`; only `tasks` imports `gemini`.  
  仅 `audio` 允许导入 `numpy`/`soundfile`；仅 `gemini` 允许调用 `subprocess`；仅 `tasks` 允许导入 `gemini`。
- `cli --help` loads neither `numpy` nor `soundfile`; writes are confined to `audio._write_derived` and `cli._write_evidence`.  
  `cli --help` 不加载重依赖；磁盘写入严格限定在 `audio._write_derived` 与 `cli._write_evidence`。
- `prompts.build` cannot accept a `brief` (goal-blind by API); model claims can never carry `status: "verified"`.  
  `prompts.build` 签名禁止接收 `brief`（API 层强制盲审）；模型断言永不可标记为 `"verified"`。

## Core Types / 核心概念

| Type / 概念 | Role (EN) | 职责（中文） |
| --- | --- | --- |
| `Input` | Audio bound by `sha256` + decoded `pcm_sha256` | 以字节与解码 PCM 双哈希绑定音频，原文件只读 |
| `Transport` | Content-addressed lossless FLAC excerpt/diagnostic copy | 内容寻址的无损 FLAC 切片与诊断变换缓存 |
| `Measurement` | Deterministic NumPy result (`signal-difference`, `acoustic-profile`, `stl-protect`, `stem-delta-debug`, etc.) | 确定性纯 NumPy 测量结果 |
| `Claim` | Time-located statement whose `status` is derived solely by `evidence.derive_status()` | 带时间戳的断言，状态仅由 `evidence.derive_status()` 推导 |
| `Evidence` | Single JSON (`schema: "agent-listening/evidence"`, `version: 1`) | 全部命令统一输出的单一证据 JSON |

## Verification Pipeline (2.0.0) / 核验管线

1. **Zero-FP fast path (`audio.signal_difference`)**: PCM-identical pairs exit with 0 calls / 0 claims. Streaming waveform + phase-invariant 1/12-oct spectral + ERB/JND masking + stereo ILD/M-S/correlation suppress `-100 dBFS` noise and pure-phase re-renders (`phase_only` + `duration_diff_s <= 0.1`) to 0 claims / 0 calls.  
   **零误报快路径**：PCM 一致对直接 0 调用退出；流式波形 + 相位不变 1/12 倍频程谱 + ERB/JND 掩蔽 + 立体声特征将 `-100 dBFS` 噪声与纯相位重渲染严格归零。
2. **Order-invariant psychoacoustic diagnosis (`audio._diagnose_arrays`)**: A↔B symmetric classification of stereo, cepstral/DTW timing, log-freq dipole pitch, stationary narrowband resonance, HPSS/intermittency articulation, dynamics, mute/entry, and balance.  
   **顺序不变的心理声学诊断**：对立体声、倒谱/DTW 时值、对数频域偶极子音高、平稳窄带共振、HPSS/间歇性演奏法、动态与声部进出做 A↔B 严格对称判定。
3. **VoI-gated diagnostic probes (`tasks.compare`)**: Only when `voi=True` (or `--probe-mode always` / `--question`), runs concurrent probes on aligned `RES` and matched pairs (`BAND_A/B`, `SIDE_A/B`, `SLOW_A/B` with `ClipInfo.time_scale` timestamp mapping).  
   **VoI 门控诊断探针**：仅在 VoI > 0 或显式开启时并发调用模型，输入对齐残差、频段隔离、M/S 侧信号与保调降速音频并自动映射回原时间轴。
4. **Hard falsification gates (`evidence.filter_order_consistent`, `evidence.apply_mushra_screen`)**: `--counterbalance` drops order-inconsistent `differs` claims across main and follow-up calls; `--mushra` injects blind hidden-reference + 3.5 kHz anchors and drops all model claims + summaries on calibration failure.  
   **硬拦截门禁**：`--counterbalance` 双向对照并剔除顺序矛盾断言；`--mushra` 注入隐藏参考与 3.5 kHz 锚点，校准失败则清空全部模型结论。
5. **Goal-blind `review` & STL (`audio.acoustic_profile`, `audio.evaluate_stl_protections`)**: Pass 1 listens without `brief` alongside culture-neutral Hz/dBFS/octave-band/rolloff/cents metrics (zero Western key/meter/12-TET fields) and quantitative STL robustness over `brief.protect[].loci`; Pass 2 evaluates goals from surviving claims only.  
   **双阶段盲审与 STL 监控**：Pass 1 在无 `brief` 下结合文化中立声学画像与 `brief.protect[].loci` 定量 STL 鲁棒性监控；Pass 2 仅基于未证伪证据评估目标。
6. **Optional gray-box stems (`audio.delta_debug_stems`)**: `--stem NAME=BEFORE:AFTER` or `--stems-before`/`--stems-after` runs Zeller `ddmin` with scalar bus-gain fitting without altering the black-box path.  
   **可选分轨灰盒定位**：支持分轨 Zeller `ddmin` + 总线增益拟合定位罪魁分轨，不破坏单文件黑盒路径。

## Benchmarks / 实测基准 (2026-12-05, `gemini-4-hydrogen`, `gemini-api` 0.4.6, `79 KB` wheel)

| Metric / 指标 | 1.0 (2026-11-15) | 2.0.0 |
| --- | --- | --- |
| Holdout `change/H` aspect-correct / 受控编辑类型命中 (n=23) | 3/23 (13.0%) `[0.045, 0.321]` | **22/23 (95.7%)** `[0.790, 0.992]` (`sc-canon-balance` left unpatched) |
| Holdout `change/H` SDT (23 sig vs 6 null/MC) | `d'=-0.263`, `c=+0.923` | **`d'=+2.999`**, `d'_2AFC=+2.121`, `c=-0.034` |
| Holdout `change/CB` order consistency / 顺序一致率 | 0/10 (0%) | **19/19 (100%)** `[0.832, 1.000]` |
| Zero-FP controls / 零误报对照 (`identical`, `null/H`, `null/MC`) | 2 MC FPs | **0/4, 0/5, 0/1** (0 model calls) |
| Non-Western / 非西方录音 (`world-*`: gamelan, guqin, shakuhachi, duduk) | 7/7 `ask`, 2/2 `hear` | **7/7 `ask`**, **2/2 `compare`**, **0/1 `nearnull`**, **2/2 `hear`** |
| Goal-blind `review` (defect / control FP / 缺陷命中 vs 误报) | 2/5 / 2/5 | **5/5 (100%)** / **0/5 (0%)** |
| Calibrated `eval/decide.py` (`hidden`, n=15, `decide-v4`) | `source` 0/15 | `source+measurement` **15/15**, `source+listening` **15/15**, control FP **0/15** |
| Holdout `compare` median wall / cost / 中位耗时与成本 (n=51) | 70.79 s / $4.411 | **0.46 s** (153.9×) / **$0.000** (all 82 runs: 0.68 s, 31 calls, $1.398) |
| 10-min 48 kHz stereo `compare` (+6 dB) / 长音频压测 | — | **3.74 s**, peak RSS **320.6 MB** (< 400 MB) |
| `evidence.py` mutation score / 变异测试 (`mutmut`) | ≥ 80% | **84.15%** (600/713) |

Known model channel ceiling / 已知模型信道天花板：~16 Kbps mono limits single-file polyphonic instrument-register ID (`choice/H` 18/27 = 66.7%, chance 27.8%).

## SC Agent IDE Contract / IDE 集成契约

Files are the only seam (no MCP/runtime coupling); consumer: `skills/sc-agent-ide-grounded/helpers/check-analysis.mjs`.  
仅通过文件解耦（无 MCP/运行时耦合）；消费方校验：`schema == "agent-listening/evidence"`, `version == 1`, `status != "failed"`, `subject`（`compare` 为 `after`）的 `sha256` 必须与 manifest 与产物一致，否则报 `SOURCE_HASH_MISMATCH` / `ARTIFACT_ROLE_MISMATCH`。

```bash
agent-listening review "$RUN/artifacts/out.wav" --brief brief.json --before "$PREV_RUN/artifacts/out.wav" \
  --out "$PROJECT/analysis/$RUN_ID/review.evidence.json"
node helpers/check-analysis.mjs --project-root "$PROJECT" --run "$RUN_ID" \
  --artifact "sha256:<hash>" --analysis-root "$PROJECT/analysis/$RUN_ID" \
  --evidence "$PROJECT/analysis/$RUN_ID/review.evidence.json"
```
