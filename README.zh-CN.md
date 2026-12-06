# Agent Listening

[English](README.md) | 中文

面向作曲 Agent 的可定位、确定性核验听觉证据工具（纯 `numpy` + `soundfile` 心理声学引擎 + 按信息价值门控的 [`gemini-api`](https://github.com/google-gemini/gemini-api-cli) 探针）。  
证据契约：[`src/agent_listening/evidence-1.schema.json`](src/agent_listening/evidence-1.schema.json)

## 已有 `gemini-api` CLI，为什么还需要它？

`gemini-api` 只是底层模型通道（约 16 Kbps 单声道、32 tok/s）。`agent-listening` 是包在它外层的**纯 NumPy 确定性心理声学核验器、诊断音频前处理器、防幻觉硬拦截门禁与 SHA-256 证据契约**——仅在信息增益（VoI > 0）时才触发模型调用。

| 典型失效场景 | 直调 `gemini-api` CLI | `agent-listening` 2.0.0 |
| --- | --- | --- |
| 单声部受控编辑诊断（`change/H`, n=23） | ~13%（单声道低码率抹平立体声、共振、时值与微音高） | **95.7% (22/23)**，`d'=+3.00`，0 误报 |
| 同音 / `-100 dBFS` 噪声 / 纯相位 / 误导上下文 | 照常耗时付费，易在诱导下误报差异 | **0 次调用、0 误报、$0.00**（PCM + ERB/JND 拦截） |
| A/B 片段顺序翻转（`change/CB`） | 0/10 (0%) 顺序一致 | **19/19 (100%)**（对称 DSP + `--counterbalance` 硬门禁） |
| 对照目标审查（`review`） | 目标泄漏导致确认偏置（1.0：2/5 命中、2/5 误报） | **5/5 命中、0/5 误报**（API 层强制盲审 + STL 监控） |
| 校准决策净增益（`eval/decide.py`, n=15） | 仅源码：0/15 | `source+measurement` **15/15**、`source+listening` **15/15**、0 误改 |
| `compare` 中位耗时与成本（51 次 holdout） | 70.79 s / 126 次调用 / $4.41 | **0.46 s（提速 154×）** / **0 次调用** / **$0.00** |
| 可审计证据契约 | 非结构化自然语言 | `evidence-1.schema.json` + `sha256`/`pcm_sha256` + `check` |

## 安装

需要 Python ≥ 3.11、`PATH` 中的 `gemini-api` 0.4.x 及 Gemini API Key（`GEMINI_API_KEY` 或 `gemini-api auth login`）。

```bash
uv tool install git+https://github.com/Bayern99/Agent-Listening-CLI
agent-listening doctor
```

## 命令速查

```bash
agent-listening hear render.wav --out hear.json
agent-listening ask render.wav "Which voice carries the melody? A. upper B. middle C. lower"
agent-listening compare before.wav after.wav [--probe-mode auto|always|never] [--counterbalance] [--mushra] [--stem NAME=A:B]
agent-listening investigate render.wav --focus 1:02-1:10 --question "Is the low voice attack clipped?"
agent-listening review render.wav --brief brief.json [--before previous.wav]
agent-listening identify render.wav
agent-listening check diff.json
```

退出码：`0` 完成，`1` 输入或哈希校验错误，`2` 参数用法错误，`3` 模型调用失败（仍输出 `status: failed` JSON）。所有参数见 `agent-listening <cmd> --help`。

## 可执行门禁与文档索引

```bash
uv sync --locked && uv run ruff check && uv run ruff format --check && uv run mypy src && uv run lint-imports && uv run pytest -q
```

- 架构与 [Sone](https://github.com/Bayern99/sone) 集成：[docs/architecture.zh-CN.md](docs/architecture.zh-CN.md)
- Agent 技能文档：[.agents/skills/agent-listening/SKILL.md](.agents/skills/agent-listening/SKILL.md)
- 变更日志与许可：[CHANGELOG.md](CHANGELOG.md) · [CREDITS.md](CREDITS.md) · MIT [LICENSE](LICENSE)
