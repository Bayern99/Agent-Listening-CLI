# Agent Listening

[English](README.md) | 中文

Agent Listening 为作曲 Agent 生成带时间定位、经确定性核验的听觉证据。它将纯 `numpy` 与 `soundfile` 信号核验器、可选本地 Tier 0.5 神经符号侧车、`gemini-decision-1` 校准验证以及 [`gemini-api`](https://github.com/google-gemini/gemini-api-cli) 或本地 OpenAI 兼容端点组合成选择性级联管线。

证据契约：[`src/agent_listening/evidence-1.schema.json`](src/agent_listening/evidence-1.schema.json)。

## 为什么包裹而不直接调用 `gemini-api`

`gemini-api` CLI 的音频输入走约 16 Kbps 单声道通道（32 tok/s）。直接提问无法可靠分辨立体声差异、窄带共振、细微时值与音高编辑、纯相位重渲染、音频顺序翻转以及目标泄漏带来的确认偏置。

Agent Listening 在原始音频外层执行选择性级联：Tier 0 在本地无损 PCM 上运行纯 NumPy 心理声学分析（同音、近零差异、纯相位或声学可判定编辑以 0 次模型调用结束），可选 Tier 0.5 本地神经符号侧车（`--sidecar`）+ 共形风险控制（CRC），Tier 1 用 `gemini-decision-1` 做高置信选择与断言验真，Tier 2 用 `gemini-4-hydrogen` 或本地 OpenAI 兼容端点（`--endpoint`）处理开放式音乐描述与关系推理。

| 典型失效场景 | 直调 `gemini-api` CLI | `agent-listening` 2.2.0 |
| --- | --- | --- |
| 单声部受控编辑诊断（`change/H`, n=23） | ~13%（单声道低码率抹平立体声、共振、时值与音高） | 100.0% (23/23)，`d'=+3.50`，0 误报 |
| 同音、`-100 dBFS` 噪声、纯相位或误导上下文 | 照常耗时付费，容易误报差异 | 0 次调用、0 误报、$0.00（PCM 与 ERB/JND 门控） |
| 片段顺序翻转（`change/CB`） | 0/10 (0%) 顺序一致 | 19/19 (100%)（对称 DSP 与 `--counterbalance` 硬拦截） |
| 100-slot Holdout（`choice/H` n=45，含 18 MUSE） | 纯云基线 37/45 (82.2%)、MUSE 13/18 (72.2%)、$0.863 | 纯本地 `$0` 侧车（0 LLM）36/45 (80.0%)、MUSE 17/18 (94.4%)、**13/13 过线**（36.8 s 冷跑）；Hybrid CRC **40/45 (88.9%)**、MUSE 17/18、$0.215（**10.3 s**） |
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
