# Agent Listening

[English](README.md) | 中文

Agent Listening 是面向作曲与音频 Agent 的多层级听觉感知与核验 CLI。它将原始音频转化为带时间定位、双哈希绑定、经确定性校验的 [`agent-listening/evidence` v1](src/agent_listening/evidence-1.schema.json) JSON。它支持纯本地 `$0` 运行、共形风险控制（CRC）混合级联以及全云端运行。核心 wheel 仅 111 KB，运行时只依赖 `numpy` 与 `soundfile`。

## 分层构成与上游组件

| 层级 | 使用的上游组件 | 我们做的改造与优化 |
| --- | --- | --- |
| Tier 0（无损 DSP） | 原始 PCM 上的 [NumPy](https://numpy.org) 与 [soundfile](https://github.com/bastibe/python-soundfile) | 精确 O(N) 前缀和立体声平滑（96 kHz 立体声从 15.66 s 降至 28 ms）、分块长持文件句柄、ERB 与 JND 掩蔽、STL 保护监测与分轨 `ddmin`。同音、近零、纯相位与声学可判定编辑在 0 次模型调用内直接结束。 |
| Tier 0.5（`--sidecar`） | [Dettato](https://github.com/kobimusic/dettato)（20M 多乐器 AMT，Apache-2.0）、[Beat This!](https://github.com/CPJKU/beat_this)（20M 节拍追踪，MIT）与 NumPy 律制物理 | 作为独立 HTTP 侧车解耦在核心包外。跳过未使用的 `DrumTranscriber`，将 `BatchNorm`、通道 `gamma` 与 `PitchMix` 融合为原生 FP16 MPS 推理（每 8 秒窗 99.6 ms），计算无 DBN 节拍周期性与 100 音分圆集中度，剥离西方调性/拍号字段，按 60 秒前缀流式读盘并做并发去重，经 pilot 校准的共形风险控制决定直出或弃权。 |
| Tier 1（校准决策验证） | Google `gemini-decision-1`（`/v1beta/decisions`） | 零输出 token 选择性预测、有界原子断言验真、A/B 顺序对称检验、双通道 `--context` 纯文本剥离与 2 片段 × 5 锚点 MUSHRA 盲检。 |
| Tier 2（生成式精听） | [`gemini-api`](https://github.com/google-gemini/gemini-api-cli)（`gemini-4-hydrogen`）或任意 OpenAI 兼容服务端（`--endpoint`） | 信息增益门控、惰性 `ffmpeg` MP3 编码（Tier 0 或 Tier 0.5 已答完时跳过）、诊断变换（`RES`、`BAND`、`SIDE`、`SLOW`）与 API 层强制目标盲审 `review`。 |

预设（`--preset`）：`local`（`$0`，配合 `--sidecar` 或 `--endpoint`）、`hybrid`（本地或侧车 + 云端 CRC 级联）、`cloud`（默认）、`max`（更高思考预算）。完整架构与第三方许可见 [docs/architecture.zh-CN.md](docs/architecture.zh-CN.md) 与 [CREDITS.md](CREDITS.md)。

## 为什么不直接问音频大模型

直接向音频大模型输入音轨通常经过低码率单声道编码（约 16 Kbps，32 tok/s）。模型容易丢失立体声场、窄带共振、细微时值与音高编辑、纯相位重渲染与片段顺序对称性，并因目标泄漏产生确认偏置。

| 典型失效场景 | 直调音频大模型 | `agent-listening` 2.2.0 |
| --- | --- | --- |
| 单声部受控编辑诊断（`change/H`, n=23） | 约 13%（单声道低码率抹平立体声、共振、时值与音高） | 100.0% (23/23)，`d'=+3.50`，0 误报 |
| 同音、`-100 dBFS` 噪声、纯相位或误导上下文 | 照常耗时付费，容易误报差异 | 0 次调用、0 误报、$0.00（PCM 与 ERB/JND 门控） |
| 片段顺序翻转（`change/CB`） | 0/10 (0%) 顺序一致 | 19/19 (100%)（对称 DSP 与 `--counterbalance` 硬拦截） |
| 100-slot Holdout（`choice/H` n=45，含 18 题 MUSE） | 纯云基线 37/45 (82.2%)、MUSE 13/18 (72.2%)、$0.863 | 纯本地 `$0` 侧车（0 LLM）36/45 (80.0%)、MUSE 17/18 (94.4%)、13/13 过线（36.8 s 冷跑）。Hybrid CRC 40/45 (88.9%)、MUSE 17/18、$0.215（10.3 s） |
| 对照目标审查（`review`） | 目标泄漏导致确认偏置（1.0 为 2/5 命中、2/5 误报） | 5/5 命中、0/5 误报、中位耗时 13.1 s（API 层强制盲审与 STL） |
| 校准决策评测（`eval/decide.py`, hidden, n=15） | 仅源码 0/15 | `source+measurement` 15/15，`source+listening` 15/15，0 误改，中位耗时 29.8 s |
| 盲检校准（`compare --mushra`） | 随机放行率 50% | `p_null = 0.0025`（压低 200 倍，2 片段 × 5 锚点筛选） |
| 可审计证据契约 | 非结构化自然语言 | `evidence-1.schema.json`、`sha256` 与 `pcm_sha256`、`check` |

## 安装

需要 Python 3.11 及以上版本。云端模式使用 `gemini-api` 0.4.x（`gemini-api auth login` 配置 Tier 2，可选 `GEMINI_API_KEY` 启用 Tier 1）。本地与混合模式通过 `--preset local|hybrid` 搭配 `--sidecar URL`（`sidecar/` 解耦 Tier 0.5 服务）和/或 `--endpoint URL`（OpenAI 兼容多模态服务端）运行。

```bash
uv tool install git+https://github.com/Bayern99/Agent-Listening-CLI
agent-listening doctor
```

## 复制给你的 Agent

将下面整段提示词直接复制给你的编程 Agent，它会自动完成 CLI 与技能安装、环境检查、零费用离线冒烟验证，并按规则在后续音频任务中调用。

````text
在当前工作区配置 `agent-listening` 并完成端到端验证。按顺序执行第 1 到第 4 步，每一步必须满足完成标准后再进入下一步。

1. 安装 CLI 与技能文件。
   - 安装或升级 CLI：
     `uv tool install --upgrade git+https://github.com/Bayern99/Agent-Listening-CLI`
     若安装后找不到 `agent-listening`，将 `uv` 的工具目录（默认 `~/.local/bin`）加入 `PATH` 或运行 `uv tool update-shell`。
   - 安装工作区技能文件：
     `mkdir -p .agents/skills/agent-listening && curl -fsSL https://raw.githubusercontent.com/Bayern99/Agent-Listening-CLI/main/.agents/skills/agent-listening/SKILL.md -o .agents/skills/agent-listening/SKILL.md`
   - 完成标准：`agent-listening --version` 输出 `agent-listening 2.`，且 `.agents/skills/agent-listening/SKILL.md` 非空。

2. 检查模型工具与凭证状态。
   - 运行 `agent-listening doctor`。
   - 如果缺少 `gemini-api` 或版本不受支持，安装 `gemini-api` 0.4.x（`curl -fsSL https://raw.githubusercontent.com/google-gemini/gemini-api-cli/main/scripts/install.sh | bash`）后重新运行 `agent-listening doctor`。
   - 不打印密钥值，用布尔命令检查 Tier 1 状态：`test -n "${GEMINI_API_KEY:-}" && echo "tier1=enabled" || echo "tier1=fallback"`。`doctor` 检查 Tier 2；设置 `GEMINI_API_KEY` 会同时启用 Tier 1。
   - 完成标准：`agent-listening doctor` 退出码为 0，且输出 `"supported": true` 与 `"credential": "configured"`。若缺少凭证，请停下来请用户运行 `gemini-api auth login`（并按需导出 `GEMINI_API_KEY`），不要把密钥写入仓库。

3. 执行零 API 费用的离线冒烟验证。
   - 创建 `SMOKE_DIR=$(mktemp -d)` 并设置 `AGENT_LISTENING_CACHE="$SMOKE_DIR/cache"`，用 Python 标准库（`wave`、`struct`、`math`）在 `"$SMOKE_DIR/tone.wav"` 生成 1 秒 440 Hz 16-bit 单声道 44.1 kHz WAV 文件，并依次运行：
     - `agent-listening identify "$SMOKE_DIR/tone.wav"`
     - `agent-listening compare "$SMOKE_DIR/tone.wav" "$SMOKE_DIR/tone.wav" --out "$SMOKE_DIR/diff.json"`
     - `agent-listening check "$SMOKE_DIR/diff.json"`
     - `agent-listening hear "$SMOKE_DIR/tone.wav" --dry-run --out "$SMOKE_DIR/hear.json"`
     - `agent-listening check "$SMOKE_DIR/hear.json"`
   - 验证完成后删除 `"$SMOKE_DIR"`。
   - 完成标准：上述每条命令退出码均为 0，`diff.json` 为 `"status": "complete"` 且包含 0 条断言，`hear.json` 为 `"status": "partial"`，两次 `check` 均通过。

4. 后续音频任务执行规范。
   - 凡涉及听取渲染音频、就某个乐段提问、对比两个版本、检查指定时间区间或对照简报审查音频时，先读取 `.agents/skills/agent-listening/SKILL.md`。具体参数通过 `agent-listening <cmd> --help` 查询。
   - 最后汇报已安装版本、`doctor` 结果、当前环境是否已启用 Tier 1（`GEMINI_API_KEY`）以及离线冒烟验证结果。
````

## 命令速查

```bash
agent-listening hear render.wav --out hear.json
agent-listening ask render.wav "Which voice carries the melody? A. upper B. middle C. lower" [--preset cloud|local|hybrid|max] [--sidecar URL] [--endpoint URL]
agent-listening compare before.wav after.wav [--probe-mode auto|always|never] [--counterbalance] [--mushra] [--stem NAME=A:B]
agent-listening investigate render.wav --focus 1:02-1:10 --question "Is the low voice attack clipped?"
agent-listening review render.wav --brief brief.json [--before previous.wav]
agent-listening identify render.wav
agent-listening check diff.json
```

退出码：`0` 表示完成，`1` 表示输入或哈希校验错误，`2` 表示参数错误，`3` 表示模型调用失败（仍会输出 `status: failed` JSON）。运行 `agent-listening <cmd> --help` 查看全部参数。

## 可执行门禁与文档索引

```bash
uv sync --locked && uv run ruff check && uv run ruff format --check && uv run mypy src && uv run lint-imports && uv run pytest -q
```

- 架构与 [Sone](https://github.com/Bayern99/sone) 集成：[docs/architecture.zh-CN.md](docs/architecture.zh-CN.md)
- Agent 技能文档：[.agents/skills/agent-listening/SKILL.md](.agents/skills/agent-listening/SKILL.md)
- 变更日志与许可：[CHANGELOG.md](CHANGELOG.md)、[CREDITS.md](CREDITS.md)、MIT [LICENSE](LICENSE)
