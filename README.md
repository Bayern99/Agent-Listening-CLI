# Agent Listening

English | [中文](README.zh-CN.md)

Time-located, deterministically verified audio evidence for composing agents (`numpy` + `soundfile` psychoacoustic engine + VoI-gated [`gemini-api`](https://github.com/google-gemini/gemini-api-cli) probes).  
Contract: [`src/agent_listening/evidence-1.schema.json`](src/agent_listening/evidence-1.schema.json)

## Why not raw `gemini-api` CLI?

`gemini-api` is the model transport (~16 Kbps mono, 32 tok/s). `agent-listening` wraps it with a **pure-NumPy psychoacoustic verifier, diagnostic audio preprocessor, anti-hallucination gate, and SHA-256 evidence contract** — calling `gemini-api` only when Value of Information > 0.

| Failure mode | Raw `gemini-api` CLI | `agent-listening` 2.0.0 |
| --- | --- | --- |
| Single-voice edit diagnosis (`change/H`, n=23) | ~13% (mono codec drops stereo, resonance, timing, pitch) | **95.7% (22/23)**, `d'=+3.00`, 0 FP |
| Identical / `-100 dBFS` / phase-only / misleading context | Pays latency & tokens; false `differs` claims | **0 calls, 0 FP, $0.00** (PCM + ERB/JND gate) |
| A/B clip order flip (`change/CB`) | 0/10 (0%) consistent | **19/19 (100%)** (symmetric DSP + `--counterbalance`) |
| Goal-blind review (`review`) | Brief leaks confirmation bias (1.0: 2/5 hit, 2/5 FP) | **5/5 hit, 0/5 FP** (API-enforced goal-blind + STL) |
| Calibrated decision gain (`eval/decide.py`, n=15) | `source` only: 0/15 | `source+measurement` **15/15**, `source+listening` **15/15**, 0 FP |
| Median `compare` speed & cost (51 holdout runs) | 70.79 s / 126 calls / $4.41 | **0.46 s (154×)** / **0 calls** / **$0.00** |
| Auditable contract | Unstructured prose | `evidence-1.schema.json` + `sha256`/`pcm_sha256` + `check` |

## Install

Requires Python ≥ 3.11, `gemini-api` 0.4.x on `PATH`, and a Gemini API key (`GEMINI_API_KEY` or `gemini-api auth login`).

```bash
uv tool install git+https://github.com/Bayern99/Agent-Listening-CLI
agent-listening doctor
```

## CLI

```bash
agent-listening hear render.wav --out hear.json
agent-listening ask render.wav "Which voice carries the melody? A. upper B. middle C. lower"
agent-listening compare before.wav after.wav [--probe-mode auto|always|never] [--counterbalance] [--mushra] [--stem NAME=A:B]
agent-listening investigate render.wav --focus 1:02-1:10 --question "Is the low voice attack clipped?"
agent-listening review render.wav --brief brief.json [--before previous.wav]
agent-listening identify render.wav
agent-listening check diff.json
```

Exit codes: `0` complete, `1` input/identity error, `2` usage, `3` provider failed (`status: failed` still emitted). Run `agent-listening <cmd> --help` for all flags.

## Gate & Links

```bash
uv sync --locked && uv run ruff check && uv run ruff format --check && uv run mypy src && uv run lint-imports && uv run pytest -q
```

- Architecture & [Sone](https://github.com/Bayern99/sone) integration: [docs/architecture.md](docs/architecture.md)
- Agent Skill: [.agents/skills/agent-listening/SKILL.md](.agents/skills/agent-listening/SKILL.md)
- Changelog & Notices: [CHANGELOG.md](CHANGELOG.md) · [CREDITS.md](CREDITS.md) · MIT [LICENSE](LICENSE)
