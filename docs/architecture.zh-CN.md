# 架构设计

[English](architecture.md) | 中文

可执行代码与门禁优先于文档说明。

- 证据契约：[`src/agent_listening/evidence-1.schema.json`](../src/agent_listening/evidence-1.schema.json) 与 `src/agent_listening/evidence.py`。
- 分层与静态规则：[`pyproject.toml`](../pyproject.toml)（`import-linter`、`mypy --strict`、`ruff`）与 [`tests/test_rules.py`](../tests/test_rules.py)。
- 阈值与评测注册：[`eval/thresholds.json`](../eval/thresholds.json)、[`eval/decision_registration.json`](../eval/decision_registration.json) 与 [`eval/ceiling_analysis.py`](../eval/ceiling_analysis.py)。

## 模块依赖图

```text
cli --> tasks --> audio ----+
             +--> prompts --+--> evidence   (纯标准库)
             +--> gemini    |   (纯标准库叶节点：gemini-api、OpenAI HTTP、Tier 0.5 HTTP)
```

边界由 `lint-imports` 与 `tests/test_rules.py` 静态强制。

## 选择性级联管线（2.3.0）

1. **Tier 0（本地纯 NumPy DSP）。** 读取原始无损 PCM，使用 O(N) 前缀和立体声平滑与分块长持 `soundfile` 句柄。同音、近零差异、纯相位变化与声学可判定编辑不调用 Tier 2。
2. **Tier 0.5（可选解耦 HTTP 侧车，`--sidecar`）。** 在核心包外运行 [Dettato](https://github.com/kobimusic/dettato)（20M 多乐器 AMT，Apache-2.0）、[Beat This!](https://github.com/CPJKU/beat_this)（20M 无 DBN 节拍追踪，MIT）与 NumPy 连续谱峰律制物理（`sidecar/`）。跳过未使用的 `DrumTranscriber`，将 `BatchNorm`、`gamma` 与 `PitchMix` 融合为原生 FP16 MPS 推理，按 60 秒前缀流式读盘并做并发去重，经白名单净化为文化中立的 `tier05-events`，再由经 pilot 审计的启发式置信度/裕度门槛（`sidecar/crc_calibration.json`；不构成生产路由上的形式化 CRC 风险保证）决定直出或弃权。
3. **Tier 1-Pre（校准主动感知）。** 调用 `gemini-decision-1`（0 output 与 thought tokens，未设 `GEMINI_API_KEY` 时回退）完成非结构闭集选择题的选择性预测与 DSP/模型对数几率融合。结构、计数与全曲时间线问题在未由 Tier 0.5 证实时直接跳至 Tier 2。
4. **Tier 2（生成式精听）。** 通过紧凑抗混叠单声道音频切片（长非结构曲目按能量分层切片，仅在 Tier 0 与 Tier 0.5 弃权后才惰性编码）与信息增益门控诊断变换（`RES`、`BAND`、`SIDE`、`SLOW`）调用 `gemini-4-hydrogen` 或本地 OpenAI 兼容端点（`--endpoint`）。
5. **Tier 1-Post（有界验真与 MUSHRA）。** 在有界切片上逐条核验断言、检验 A/B 顺序对称度、分离 `--context` 纯文本推断、执行 2 片段 × 5 锚点 MUSHRA（`p_null = 0.0025`），并以 0 output tokens 完成 `review` Pass 2 评分。
6. **目标盲审、STL 监控与灰盒分轨。** 在 `brief.protect[].loci` 上计算定量 STL 鲁棒性，传入 `--stem` 或 `--stems-before` 与 `--stems-after` 时运行 Zeller `ddmin` 定位异常分轨。

## 实测基准（2026-12-09 历史跑分 + 审计复算说明）

| 指标 | 2.1.0 纯云（n=82） | 2.2.0 纯本地 `$0` Tier 0.5（100-slot，0 LLM） | 2.2.0 Hybrid Tier 0.5 + 云端（100-slot） |
| --- | --- | --- | --- |
| Holdout `change/H` (n=23) 与 `change/CB` (n=19) | 23/23 与 19/19 | 23/23 (100%) 与 19/19 (100%) | 23/23 (100%) 与 19/19 (100%) |
| 零误报对照（`identical`、`null/H`、`null/MC`） | 0/10（0 调用） | 0/10（0 调用） | 0/10（0 调用） |
| Holdout `choice/H` 与 `MUSE`（18 题） | 23/27 (85.2%) | 36/45 (80.0%) 与 17/18 (94.4%) | 40/45 (88.9%) 与 17/18 (94.4%) |
| Holdout `thresholds.json` 已测门禁（共 16 项） | 12/12 已测 | 13/13 已测（100/100 完整） | 13/13 已测（100/100 完整） |
| 全量 100-slot 耗时、本轮新增费用与冷缓存等价量 | `$0.708` (n=82)；`$0.863` 本轮新增（100 题，122 live / 0 hit） | 36.76 s（100% 冷跑），`$0.000` 新增 / `$0.000` 冷等价 | `v3turbo`：10.29 s（热缓存：0 live / 28 hit），`$0.000` 新增 / `$0.215` 冷等价（`v3full`：`$0.000` 新增 / `$0.192` 冷等价，0 live / 10 hit）；`v1`：`$0.100` 新增 / `$0.215` 冷等价（8 live / 20 hit） |
| 目标盲审 `review`（缺陷、误报、中位耗时） | 5/5、0/5、13.1 s | 走 Tier 2 | 5/5、0/5、13.1 s（`revision-boost-v2final`） |

**口径与审计限定：**
- Holdout `change/H` 评分（`eval/score.py`）仅评 **起点容差 Hit@3s** 与 **宽类别允许表匹配**，不验证具体编辑机制、受影响乐器身份、方向幅度或整段结束边界与视觉覆盖率。
- 2026-12-10 审计未重新调用付费云端模型重跑历史 100-slot Holdout。

已知物理信道天花板已由 `eval/ceiling_analysis.py` 量化。约 16 Kbps 单声道声学前端限制了单文件复调演奏法辨识上限（`bach10-*-investigate-articulation` 为 1/3，16 Kbps Opus 环回的 1/3 倍频程谱变化为 `0.0 dB`），并在 `decide` 的 `interaction` 掩蔽对照组（`masked-bass` 与 `masked-melody`）中衰减了 80 Hz 以下超低音。

## Sone 集成

文件是两个工具之间唯一的交互边界，不存在 MCP 或运行时耦合。[`Bayern99/sone`](https://github.com/Bayern99/sone) 的 `sc_capture` 在 100 ms 内向系统临时目录写出帧对齐的 `mix.wav` 与分轨 `stem-<voice>.wav`，不写入用户工作区。`agent-listening` 只读消费这些 WAV，并以 `sha256` 和 `pcm_sha256` 绑定每份证据文档。

```bash
# 对 Sone sc_capture 捕获的 mixPath 做目标盲审
agent-listening review "$NEXT/mix.wav" --brief brief.json --before "$PREV/mix.wav" --out review.json

# 结合分轨做灰盒异常声部定位（Zeller ddmin）
agent-listening compare "$PREV/mix.wav" "$NEXT/mix.wav" \
  --stem bass="$PREV/stem-bass.wav:$NEXT/stem-bass.wav" \
  --stem lead="$PREV/stem-lead.wav:$NEXT/stem-lead.wav" --out diff.json
agent-listening check diff.json
```
