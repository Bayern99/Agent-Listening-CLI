# Agent Listening

English | [中文](README.zh-CN.md)

Agent Listening produces time-located, deterministically checked audio evidence for composing agents. It pairs a `numpy` and `soundfile` signal verifier with calibrated `gemini-decision-1` verification and [`gemini-api`](https://github.com/google-gemini/gemini-api-cli) probes.

Schema contract: [`src/agent_listening/evidence-1.schema.json`](src/agent_listening/evidence-1.schema.json).

## Why wrap `gemini-api`

The `gemini-api` CLI sends audio through a roughly 16 Kbps mono channel at 32 tokens per second. Calling it directly misses stereo differences, narrowband resonance, subtle timing and pitch edits, phase-only re-renders, clip order flips, and confirmation bias from leaked goals.

Agent Listening runs three tiers around the raw audio. Tier 0 runs local pure-NumPy signal analysis on the lossless PCM and stops at zero model calls when audio is identical, near-null, phase-only, or acoustically decidable. Tier 1 calls `gemini-decision-1` over `/v1beta/decisions` with standard-library `urllib.request` to select high-confidence closed answers, verify model claims on bounded excerpts, test order symmetry, separate text-only context claims, and run five-anchor MUSHRA checks. Tier 2 calls `gemini-4-hydrogen` at `thinking="low"` over anti-aliased 16 kHz mono MP3 clips for open musical descriptions and relational reasoning.

| Failure mode | Raw `gemini-api` CLI | `agent-listening` 2.1.0 |
| --- | --- | --- |
| Single-voice edit diagnosis (`change/H`, n=23) | ~13% (mono codec drops stereo, resonance, timing, pitch) | 100.0% (23/23), `d'=+3.50`, 0 FP |
| Identical, `-100 dBFS`, phase-only, or misleading context | Pays latency and tokens, emits false `differs` claims | 0 calls, 0 FP, $0.00 (PCM and ERB/JND gate) |
| Clip order flip (`change/CB`) | 0/10 (0%) consistent | 19/19 (100%) (symmetric DSP and `--counterbalance`) |
| Multiple-choice perception (`choice/H`, n=27) | 18/27 (66.7%) in 2.0.0 | 23/27 (85.2%), 12/12 threshold criteria pass, 3/3 (100%) conformal-selective |
| Goal-blind review (`review`) | Brief leaks confirmation bias (1.0: 2/5 hit, 2/5 FP) | 5/5 hit, 0/5 FP, 13.1 s median (API-enforced goal-blind and STL) |
| Calibrated decision gain (`eval/decide.py`, hidden, n=15) | Source only: 0/15 | `source+measurement` 15/15, `source+listening` 15/15, 0 FP, 29.8 s median |
| Holdout speed and cost (`ask` / `investigate` / `hear` / `compare`) | 39.8 s / 80.5 s / 65.2 s / 0.46 s ($1.398 in 2.0.0) | 12.9 s / 13.4 s / 18.8 s / 0.51 s ($0.708, 3.6x fewer output and thought tokens) |
| Blind calibration (`compare --mushra`) | 50% random pass rate | `p_null = 0.0025` (200x lower, 2-span by 5-anchor screen) |
| Auditable contract | Unstructured prose | `evidence-1.schema.json`, `sha256` and `pcm_sha256`, `check` |

## Install

Agent Listening requires Python 3.11 or newer, `gemini-api` 0.4.x on `PATH`, and a Gemini API key. Run `gemini-api auth login` for Tier 2, and set `GEMINI_API_KEY` to enable Tier 1 `gemini-decision-1` checks. When `GEMINI_API_KEY` is unset, Tier 1 falls back cleanly to Tier 0 and Tier 2.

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

Exit codes are `0` for complete, `1` for input or identity error, `2` for usage error, and `3` for provider failure. Even on exit code `3`, the command writes a `status: failed` JSON document. Run `agent-listening <cmd> --help` to list all flags.

## Gate and links

```bash
uv sync --locked && uv run ruff check && uv run ruff format --check && uv run mypy src && uv run lint-imports && uv run pytest -q
```

- Architecture and [Sone](https://github.com/Bayern99/sone) integration: [docs/architecture.md](docs/architecture.md)
- Agent skill: [.agents/skills/agent-listening/SKILL.md](.agents/skills/agent-listening/SKILL.md)
- Changelog and notices: [CHANGELOG.md](CHANGELOG.md), [CREDITS.md](CREDITS.md), MIT [LICENSE](LICENSE)
