# Agent Listening

Time-located, deterministically verified audio evidence for composing agents (`numpy` + `soundfile` signal engine + VoI-gated [`gemini-api`](https://github.com/google-gemini/gemini-api-cli) probes).  
面向作曲 Agent 的可定位、确定性核验听觉证据工具（纯 `numpy` + `soundfile` 心理声学引擎 + 按信息价值门控的 `gemini-api` 探针）。

Contract / 证据契约：[`src/agent_listening/evidence-1.schema.json`](src/agent_listening/evidence-1.schema.json)

## Why not raw `gemini-api` CLI? / 已有 `gemini-api` CLI，为什么还需要它？

`gemini-api` is the raw model transport (~16 Kbps mono, 32 tok/s). `agent-listening` is the **deterministic psychoacoustic verifier, diagnostic audio preprocessor, anti-hallucination gate, and SHA-256 evidence contract** wrapped around it — calling `gemini-api` only when Value of Information > 0.  
`gemini-api` 只是底层模型通道（约 16 Kbps 单声道、32 tok/s）；`agent-listening` 是包在它外层的**纯 NumPy 确定性心理声学核验器、诊断音频前处理器、防幻觉硬拦截门禁与 SHA-256 证据契约**——仅在确有信息增益（VoI > 0）时才触发模型调用。

| Failure mode / 痛点 | Raw `gemini-api` CLI / 直调 `gemini-api` | `agent-listening` 2.0.0 (`79 KB` wheel) |
| --- | --- | --- |
| Single-voice edits / 单声部编辑 (`change/H`, n=23) | ~13% (mono codec drops stereo, resonance, timing, pitch) | **95.7% (22/23)**, `d'=+3.00`, 0 FP |
| Identical / `-100 dBFS` / phase-only / 同音与纯相位 | Pays latency & tokens; false `differs` under misleading text | **0 calls, 0 FP, $0.00** (PCM + ERB/JND gate) |
| A/B order flip / 顺序翻转幻觉 (`change/CB`) | 0/10 (0%) consistent / 顺序完全不一致 | **19/19 (100%)** (symmetric DSP + `--counterbalance`) |
| Goal-blind review / 目标审查偏置 (`review`) | Brief leaks confirmation bias (1.0: 2/5 hit, 2/5 FP) | **5/5 hit, 0/5 FP** (API-enforced goal-blind + STL) |
| Calibrated decisions / 决策净增益 (`decide.py`, n=15) | `source` only: 0/15 | `source+measurement` **15/15**, `source+listening` **15/15**, 0 FP |
| Speed & cost / 速度与成本 (`compare` median) | 70.79 s / 126 calls / $4.41 (51 holdout runs) | **0.46 s (154×)** / **0 calls** / **$0.00** |
| Auditable output / 可审计契约 | Unstructured prose / 非结构化文本 | `evidence-1.schema.json` + `sha256`/`pcm_sha256` + `check` |

## Install / 安装

Requires Python ≥ 3.11, `gemini-api` 0.4.x on `PATH`, and a Gemini API key (`GEMINI_API_KEY` or `gemini-api auth login`).  
需要 Python ≥ 3.11、`PATH` 中的 `gemini-api` 0.4.x 及 Gemini API Key（环境变量或 `gemini-api auth login`）。

```bash
uv tool install git+https://github.com/Bayern99/Agent-Listening-CLI
agent-listening doctor
```

## CLI / 命令速查

```bash
agent-listening hear render.wav --out hear.json
agent-listening ask render.wav "Which voice carries the melody? A. upper B. middle C. lower"
agent-listening compare before.wav after.wav [--probe-mode auto|always|never] [--counterbalance] [--mushra] [--stem NAME=A:B]
agent-listening investigate render.wav --focus 1:02-1:10 --question "Is the low voice attack clipped?"
agent-listening review render.wav --brief brief.json [--before previous.wav]
agent-listening identify render.wav
agent-listening check diff.json
```

Exit codes / 退出码：`0` complete 完成，`1` input/identity error 输入或校验错误，`2` usage 参数错误，`3` provider failed 模型失败（仍输出 `status: failed` JSON）。Run `agent-listening <cmd> --help` for all flags.

## Gate & Docs / 可执行门禁与索引

```bash
uv sync --locked && uv run ruff check && uv run ruff format --check && uv run mypy src && uv run lint-imports && uv run pytest -q
```

- Architecture & SC Agent IDE contract / 架构与 IDE 契约：[docs/architecture.md](docs/architecture.md)
- Agent Skill / Agent 技能文档：[.agents/skills/agent-listening/SKILL.md](.agents/skills/agent-listening/SKILL.md)
- Changelog & Notices / 变更与许可：[CHANGELOG.md](CHANGELOG.md) · [CREDITS.md](CREDITS.md) · MIT [LICENSE](LICENSE)
