# 架构设计

[English](architecture.md) | 中文

可执行代码与门禁优先于文档：
- 证据契约：[`src/agent_listening/evidence-1.schema.json`](../src/agent_listening/evidence-1.schema.json)（`src/agent_listening/evidence.py`）
- 分层与静态规则：[`pyproject.toml`](../pyproject.toml)（`import-linter`、`mypy --strict`、`ruff`）、[`tests/test_rules.py`](../tests/test_rules.py)
- 阈值与评测注册：[`eval/thresholds.json`](../eval/thresholds.json)、[`eval/decision_registration.json`](../eval/decision_registration.json)、[`eval/ceiling_analysis.py`](../eval/ceiling_analysis.py)

## 为何包裹而非直调 `gemini-api`

`gemini-api` 的音频输入经过约 16 Kbps 单声道编码（32 tok/s），直接提示模型无法可靠分辨立体声场、窄带共振、微小时值/音高变化、纯相位重渲染、A/B 顺序翻转与目标泄漏偏置。本架构将 `gemini-api` 严格隔离为**纯标准库叶节点适配器（`gemini.py`）**，前置纯 NumPy 心理声学核验器（`audio.py`）与硬拦截门禁（`evidence.py`）：仅在信息增益 VoI > 0 时调用模型，并向模型输送对齐残差（`RES`）、频段隔离（`BAND`）、立体声侧信号（`SIDE`）与保调降速（`SLOW`）等诊断变换音频，而非原始混音。

## 模块依赖图

```text
cli ──► tasks ──► audio ────┐
             ├──► prompts ──┼──► evidence   （纯标准库）
             └──► gemini    │   （纯标准库叶节点子进程适配器）
```

由 `lint-imports` 与 `tests/test_rules.py` 静态强制：
- 仅 `audio` 可导入 `numpy`/`soundfile`；仅 `gemini` 可调用 `subprocess`；仅 `tasks` 可导入 `gemini`。
- `cli --help` 不加载 `numpy`/`soundfile`；磁盘写入严格限定于 `audio._write_derived` 与 `cli._write_evidence`。
- `prompts.build` 签名禁止接收 `brief`（API 层强制盲审）；模型断言永不可标记为 `status: "verified"`。

## 核心概念

| 类型 | 职责 |
| --- | --- |
| `Input` | 以字节 `sha256` 与解码 `pcm_sha256` 双哈希绑定的输入音频（原文件只读） |
| `Transport` | 内容寻址缓存中的无损 FLAC 切片或诊断变换副本 |
| `Measurement` | 确定性纯 NumPy 测量结果（`signal-difference`、`acoustic-profile`、`stl-protect`、`stem-delta-debug`、`level`、`spectrum`、`stereo`、`onsets`） |
| `Claim` | 带时间戳的断言，其 `status`（`unchecked` \| `consistent` \| `ungrounded` \| `contradicted`）仅由 `evidence.derive_status()` 推导 |
| `Evidence` | 所有命令统一输出的单一证据 JSON（`schema: "agent-listening/evidence"`，`version: 1`） |

## 核验管线（2.0.0）

1. **零误报快路径（`audio.signal_difference`）**：PCM 一致对直接 0 调用、0 断言退出；流式波形 + 相位不变 1/12 倍频程谱 + ERB/JND 掩蔽 + 立体声 ILD/M-S/相关性将 `-100 dBFS` 噪声与纯相位重渲染（`phase_only` 且 `duration_diff_s <= 0.1`）严格压至 0 断言、0 调用。
2. **顺序不变心理声学诊断（`audio._diagnose_arrays`）**：对立体声、倒谱/DTW 时值、对数频域偶极子音高、平稳窄带共振、HPSS/间歇性演奏法、全局动态、声部静音/进入与平衡执行 A↔B 严格对称分类。
3. **VoI 门控诊断探针（`tasks.compare`）**：仅当 `voi=True`（或显式指定 `--probe-mode always` / `--question`）时并发调用模型，输送对齐残差 `RES` 与成对诊断音频（`BAND_A/B`、`SIDE_A/B`、`SLOW_A/B`，并通过 `ClipInfo.time_scale` 自动映射回原时间轴）。
4. **硬拦截证伪门禁（`evidence.filter_order_consistent`、`evidence.apply_mushra_screen`）**：`--counterbalance` 对主调用与跟进探针双向对照，剔除顺序矛盾的 `differs` 断言；`--mushra` 注入盲测隐藏参考与 3.5 kHz 低通锚点，校准失败则清空全部模型断言与摘要。
5. **双阶段盲审与 STL 监控（`audio.acoustic_profile`、`audio.evaluate_stl_protections`）**：Pass 1 在无 `brief` 条件下监听并结合文化中立的 Hz/dBFS/倍频程带/滚降/音分指标（零西方调性/拍号/12 平均律字段）以及 `brief.protect[].loci` 的定量信号时序逻辑（STL）鲁棒性监控；Pass 2 仅依据存活断言评估目标。
6. **可选分轨灰盒定位（`audio.delta_debug_stems`）**：支持 `--stem NAME=BEFORE:AFTER` 或 `--stems-before`/`--stems-after`，通过 Zeller `ddmin` 与总线标量增益拟合定位问题分轨，不破坏单文件黑盒输入路径。

## 实测基准（2026-12-05，`gemini-4-hydrogen`，`gemini-api` 0.4.6，80 KB wheel）

| 指标 | 1.0 基线（2026-11-15） | 2.0.0 |
| --- | --- | --- |
| Holdout 受控编辑类型命中（`change/H`, n=23） | 3/23 (13.0%) `[0.045, 0.321]` | **22/23 (95.7%)** `[0.790, 0.992]`（`sc-canon-balance` 未特判） |
| Holdout SDT 灵敏度（23 信号 vs 6 空/误导对照） | `d'=-0.263`, `c=+0.923` | **`d'=+2.999`**, `d'_2AFC=+2.121`, `c=-0.034` |
| Holdout 双向对照顺序一致率（`change/CB`） | 0/10 (0%) | **19/19 (100%)** `[0.832, 1.000]` |
| 零误报对照（`identical`、`null/H`、`null/MC`） | 2 次误导误报 | **0/4、0/5、0/1**（0 次模型调用） |
| 非西方录音（`world-*`：甘美兰、古琴、尺八、duduk） | 7/7 `ask`, 2/2 `hear` | **7/7 `ask`**、**2/2 `compare`**、**0/1 `nearnull`**、**2/2 `hear`** |
| 目标盲审 `review`（缺陷命中 / 修复对照误报） | 2/5 / 2/5 | **5/5 (100%)** / **0/5 (0%)** |
| 校准决策评测 `eval/decide.py`（`hidden`, n=15, `decide-v4`） | 仅源码 0/15 | `source+measurement` **15/15**、`source+listening` **15/15**、对照误改 **0/15** |
| Holdout `compare` 中位耗时与成本（n=51） | 70.79 s / $4.411 | **0.46 s**（153.9×）/ **$0.000**（全部 82 次：0.68 s、31 次调用、$1.398） |
| 10 分钟 48 kHz 立体声 `compare`（+6 dB） | — | **3.74 s**，峰值 RSS **320.6 MB**（< 400 MB） |
| `evidence.py` 变异测试得分（`mutmut`） | ≥ 80% | **84.15%**（600/713） |

已知模型信道天花板：约 16 Kbps 单声道限制了单文件复调织体的乐器音区辨识上限（`choice/H` 18/27 = 66.7%，随机基线 27.8%）。

## Sone 集成

文件是唯一边界（无 MCP 或运行时耦合）。[`Bayern99/sone`](https://github.com/Bayern99/sone) 的 `sc_capture` 在 `< 100 ms` 内向系统临时目录写出帧对齐的 `mix.wav` 与分轨 `stem-<voice>.wav`（不污染用户工作区）；`agent-listening` 以只读方式消费这些 WAV，并以 `sha256` / `pcm_sha256` 绑定每份证据文档。

```bash
# 对 Sone sc_capture 捕获的 mixPath 做目标盲审
agent-listening review "$NEXT/mix.wav" --brief brief.json --before "$PREV/mix.wav" --out review.json

# 结合分轨做灰盒罪魁声部定位（Zeller ddmin）
agent-listening compare "$PREV/mix.wav" "$NEXT/mix.wav" \
  --stem bass="$PREV/stem-bass.wav:$NEXT/stem-bass.wav" \
  --stem lead="$PREV/stem-lead.wav:$NEXT/stem-lead.wav" --out diff.json
agent-listening check diff.json
```

听觉证据用于指导后续 `sc_play` / `sc_control`（`xset`、分轨 `undo`），绝不绕过 Sone 的人工锁定（`LOCK_VIOLATION`）与 `read-only` 权限。
