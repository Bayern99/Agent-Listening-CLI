# 架构设计

[English](architecture.md) | 中文

可执行代码与门禁优先于文档说明。

- 证据契约：[`src/agent_listening/evidence-1.schema.json`](../src/agent_listening/evidence-1.schema.json) 与 `src/agent_listening/evidence.py`。
- 分层与静态规则：[`pyproject.toml`](../pyproject.toml)（`import-linter`、`mypy --strict`、`ruff`）与 [`tests/test_rules.py`](../tests/test_rules.py)。
- 阈值与评测注册：[`eval/thresholds.json`](../eval/thresholds.json)、[`eval/decision_registration.json`](../eval/decision_registration.json) 与 [`eval/ceiling_analysis.py`](../eval/ceiling_analysis.py)。

## 为什么包裹而不直接调用 `gemini-api`

`gemini-api` 的音频输入经过约 16 Kbps 单声道编码（32 tok/s）。直接提示模型无法可靠分辨立体声场、窄带共振、细微时值与音高编辑、纯相位重渲染、片段顺序翻转以及目标泄漏带来的确认偏置。

本架构将 `gemini-api` 隔离在纯标准库叶节点适配器（`gemini.py`）内，前面放置纯 NumPy 信号核验器（`audio.py`）和确定性证伪门禁（`evidence.py`）。只有在信息增益为正时才调用生成模型，并向模型输送对齐残差（`RES`）、频段隔离（`BAND`）、立体声侧信号（`SIDE`）与保调降速（`SLOW`）等诊断变换，而非直接上传整首无损混音。

## 模块依赖图

```text
cli --> tasks --> audio ----+
             +--> prompts --+--> evidence   (纯标准库)
             +--> gemini    |   (纯标准库叶节点适配器)
```

`lint-imports` 与 `tests/test_rules.py` 静态强制以下边界：

- 只有 `audio` 可以导入 `numpy` 或 `soundfile`。只有 `gemini` 可以导入 `subprocess`。只有 `tasks` 可以导入 `gemini`。
- `cli --help` 不加载 `numpy` 或 `soundfile`。磁盘写入仅限 `audio._write_derived` 与 `cli._write_evidence`。
- `prompts.build` 签名不接收 `brief`，在 API 边界上强制目标盲审。模型断言不可标记为 `status: "verified"`。

## 核心类型

| 类型 | 职责 |
| --- | --- |
| `Input` | 以字节 `sha256` 与解码 `pcm_sha256` 双哈希绑定的输入音频，原文件只读。 |
| `Transport` | 本地或 `--dry-run` 路径使用内容寻址无损 FLAC，模型传输路径使用抗混叠 16 kHz 单声道 MP3 切片或诊断副本。 |
| `Measurement` | 确定性纯 NumPy 测量结果（`signal-difference`、`acoustic-profile`、`stl-protect`、`stem-delta-debug`、`level`、`spectrum`、`stereo`、`onsets`）。 |
| `Claim` | 带时间戳的断言，其 `status`（`unchecked`、`consistent`、`ungrounded` 或 `contradicted`）只由 `evidence.derive_status()` 推导。 |
| `Evidence` | 所有命令统一输出的单一证据 JSON（`schema: "agent-listening/evidence"`，`version: 1`）。 |

## 三层管线（2.1.0）

1. **Tier 0 执行本地纯 NumPy DSP 与零误报快路径（`audio.signal_difference`、`audio.acoustic_profile`）。** 本地 DSP 始终读取原始无损 PCM。PCM 一致对直接以 0 次模型调用和 0 条断言退出。流式波形、相位不变 1/12 倍频程谱、ERB/JND 掩蔽以及立体声 ILD、M/S 与相关性指标将 `-100 dBFS` 噪声和纯相位重渲染保持在 0 断言和 0 调用。频段包络调制深度（`band_modulation_db`、`band_voice_clarity`）用于区分活跃脉冲声部与平稳持续能量。
2. **Tier 1-Pre 执行校准主动感知（`gemini.decide_optional`，直连 `/v1beta/decisions` 上的 `gemini-decision-1`）。** 该层只依赖 Python 标准库 `urllib.request`，消耗 0 output 和 thought tokens，未设置 `GEMINI_API_KEY` 时自动回退。它基于跳过静音分段的能量分层区域选取（`audio.select_roi_spans`）构造校准工作记忆，在边界平衡与起音对比区段融合 DSP 与 Decision-1 对数几率（`evidence.fuse_log_odds`），并对闭集选择题执行单纯形校准选择性预测（4 选 1 为 `p >= 0.60` 且 `margin >= 0.35`）。结构、关系、计数与全曲时间线问题在发起 API 调用前直接跳过 Tier 1-Pre，进入 Tier 2 并在需要时附加 `REG_LOW`、`REG_MID`、`REG_HIGH` 与 `0.5x SLOW` 正交诊断片段。
3. **Tier 2 执行低思考预算局部精听生成（`gemini.listen`，`gemini-4-hydrogen` `thinking="low"`）。** 该层保留开放式音乐语义描述与关系推理能力。发往模型的音频经 `audio.wire_transport` 编码为抗混叠 16 kHz 单声道 MP3（非 MPEG 采样率自动对齐到合法 MPEG 采样率），长曲非结构问题直接切取 3x15 s 能量分层活跃切片以跳过整曲编码与上传。信息增益为正的对比探针继续附加 `RES`、`BAND`、`SIDE` 与 `SLOW` 诊断变换。
4. **Tier 1-Post 执行有界原子验真与多锚点统计 MUSHRA（`evidence.apply_atomic_checks`、`evidence.evaluate_multi_anchor_mushra`）。** 该层在总长不超过 35 到 40 s 的双轨对齐断言区间或活跃切片上逐条核验模型断言，检验音频顺序翻转下的对称度，并通过双通道 `--context` 对比将纯文本推断改标为 `basis="context"`。参考锚定 2 片段 × 5 锚点 MUSHRA 将随机误放行率从 50% 压低至 `p_null = 0.0025`（降低 200 倍），同时拦截 follow-up 断言。`review` 的 Pass 2 以 0 output tokens 完成目标校准评分，Pass 1 保持严格目标盲审。
5. **目标盲审、STL 监控与灰盒分轨定位。** Pass 1 不接收 `brief`，结合文化中立的 Hz、dBFS、倍频程带、滚降频率、音分与调制深度指标，以及针对 `brief.protect[].loci` 的定量 STL 鲁棒性。传入 `--stem` 或 `--stems-before` 与 `--stems-after` 时运行 Zeller `ddmin` 定位异常分轨。

## 实测基准（2026-12-07，wheel `67077fa0`，99.3 KB）

| 指标 | 1.0（2026-11-15） | 2.0 基线（`holdout-live`） | 2.1.0 三层版（`holdout-boost-v2final`） |
| --- | --- | --- | --- |
| Holdout 受控编辑命中（`change/H`, n=23） | 3/23 (13.0%) | 22/23 (95.7%)，`d'=+2.999` | 23/23 (100.0%)，`d'=+3.502` |
| Holdout 双向对照顺序一致率（`change/CB`） | 0/10 (0%) | 19/19 (100%) | 19/19 (100%) |
| 零误报对照（`identical`、`null/H`、`null/MC`） | 2 次误导误报 | 0/4、0/5、0/1（0 调用） | 0/4、0/5、0/1（0 调用） |
| Holdout 选择题准确率（`choice/H`, n=27） | 无 | 18/27 (66.7%) | 23/27 (85.2%)（`count`、`highest`、`lowest` 9/9；`texture` 2/2；`pulse` 2/2） |
| Holdout 共形选择性预测准确率与风险 | 无 | 0.250 风险（`p >= 0.65`） | 3/3 = 100.0%（`risk = 0.000`）；`atomic-decision-check` 20/24 (83.3%) |
| Holdout `thresholds.json` 已测门禁 | 无 | 11/12 通过 | 12/12 通过 |
| Holdout 中位耗时（`ask` / `investigate` / `hear` / `compare`） | 无 | 39.8 s / 80.5 s / 65.2 s / 0.46 s | 12.9 s / 13.4 s / 18.8 s / 0.51 s（共形直出 `ask` 1.9 到 2.3 s） |
| Holdout Token（`input` / `out+thought`）与费用 | 无 | 235,954 / 139,167 / $1.398 | 278,377 / 38,738（输出降 3.6 倍）/ $0.708（费用降 49.4%） |
| 目标盲审 `review`（缺陷命中 / 对照误报 / 中位耗时） | 2/5 / 2/5 | 5/5 / 0/5 / 28.9 s | 5/5 / 0/5 / 13.1 s（`revision-boost-v2final`，30/30 试次，0 错误） |
| 校准决策评测 `eval/decide.py`（`hidden` 与 `interaction`, n=180） | 仅源码 0/15 | `hidden` 15/15、0/15 误改、57.3 s、$0.105 | `hidden` 15/15、0/15 误改、29.8 s、$0.079；`interaction` 15/15、6/15 误改、29.6 s、$0.061（`decide-boost-v2final`） |
| 多锚点统计 MUSHRA（`compare --mushra`，2 片段 × 5 锚点） | 无 | 50% 随机放行 | `p_null = 0.0025`（压低 200 倍；Bach10 与 World 2/2 通过，稀疏正弦卡农保守拦截 1/2） |
| `evidence.py` 变异测试得分（`mutmut`） | >= 80% | 84.15% (600/713) | 82.39% (739/897) |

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

听觉证据用于指导后续的 `sc_play` 与 `sc_control`（`xset`、分轨 `undo`）调用。它绝不绕过 Sone 的人工锁定（`LOCK_VIOLATION`）或 `read-only` 权限。
