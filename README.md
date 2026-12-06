# Agent Listening

Time-located, deterministically checked audio evidence for composing agents. Pure `numpy` + `soundfile` signal verification with VoI-gated [`gemini-api`](https://github.com/google-gemini/gemini-api-cli) (`gemini-4-hydrogen`) listening probes. Evidence contract: [`src/agent_listening/evidence-1.schema.json`](src/agent_listening/evidence-1.schema.json).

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

## Measured 2.0.0 Results (`eval/`)

| Benchmark | 1.0 baseline | 2.0.0 (`80 KB` wheel) |
| --- | --- | --- |
| Holdout single-voice edits (`change/H`, n=23) | 3/23 (13.0%), `d'=-0.26` | **22/23 (95.7%)**, `d'=+3.00`, 0 FP |
| Counterbalanced order consistency (`change/CB`) | 0/10 (0%) | **19/19 (100%)** |
| Goal-blind `review` (defect flagged / control FP) | 2/5 / 2/5 | **5/5 / 0/5** |
| Calibrated `eval/decide.py` (`hidden`, n=15) | `source` 0/15 | `source+measurement` **15/15**, `source+listening` **15/15**, control FP **0/15** |
| Holdout `compare` median wall / calls / cost | 70.79 s / 126 / $4.41 | **0.46 s** (154×) / **0** / **$0.00** |

## Gate & Docs

```bash
uv sync --locked && uv run ruff check && uv run ruff format --check && uv run mypy src && uv run lint-imports && uv run pytest -q
```

- Architecture & SC Agent IDE contract: [docs/architecture.md](docs/architecture.md)
- Agent Skill: [.agents/skills/agent-listening/SKILL.md](.agents/skills/agent-listening/SKILL.md)
- Changelog & Notices: [CHANGELOG.md](CHANGELOG.md) · [CREDITS.md](CREDITS.md) · MIT [LICENSE](LICENSE)
