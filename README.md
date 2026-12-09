# Agent Listening

English | [中文](README.zh-CN.md)

Agent Listening is a multi-tier audio perception and verification CLI for composing agents. It turns raw audio into time-located, hash-bound, deterministically checked [`agent-listening/evidence` v1](src/agent_listening/evidence-1.schema.json) JSON. It runs fully local at `$0`, hybrid with Conformal Risk Control, or in cloud mode. The core wheel is 111 KB and depends only on `numpy` and `soundfile`.

## Layers and upstream components

| Layer | Upstream components | What we built and optimized |
| --- | --- | --- |
| Tier 0 (Lossless DSP) | [NumPy](https://numpy.org) and [soundfile](https://github.com/bastibe/python-soundfile) on raw PCM | Exact O(N) prefix-sum stereo smoothing (15.66 s down to 28 ms on 96 kHz stereo), persistent chunked file handles, ERB and JND masking, STL protection monitoring, and stem `ddmin`. Resolves identical, near-null, phase-only, and acoustically decidable edits with 0 model calls. |
| Tier 0.5 (`--sidecar`) | [Dettato](https://github.com/kobimusic/dettato) (20M multi-instrument AMT, Apache-2.0) and [Beat This!](https://github.com/CPJKU/beat_this) (20M beat tracker, MIT), plus NumPy tuning physics | Isolated HTTP sidecar outside the core package. Skips the unused `DrumTranscriber`, fuses `BatchNorm`, channel `gamma`, and `PitchMix` into native FP16 MPS inference (99.6 ms per 8 s window), computes DBN-free pulse periodicity and 100-cent circular tuning concentration, strips Western key and meter fields, reads bounded 60 s prefixes, deduplicates concurrent requests, and routes answers through pilot-calibrated Conformal Risk Control. |
| Tier 1 (Calibrated decisions) | Google `gemini-decision-1` over `/v1beta/decisions` | Zero-output-token selective choice prediction, bounded atomic claim verification, A/B order-symmetry tests, dual-channel `--context` text separation, and 2-span by 5-anchor MUSHRA blind screening. |
| Tier 2 (Generative listening) | [`gemini-api`](https://github.com/google-gemini/gemini-api-cli) (`gemini-4-hydrogen`) or any OpenAI-compatible server (`--endpoint`) | Value-of-information gating, lazy `ffmpeg` MP3 transport (skipped when Tier 0 or Tier 0.5 answers), diagnostic transforms (`RES`, `BAND`, `SIDE`, `SLOW`), and API-enforced goal-blind `review`. |

Presets (`--preset`): `local` (`$0` via `--sidecar`, `--endpoint`, or both), `hybrid` (local or sidecar with cloud CRC cascade), `cloud` (default), and `max` (higher reasoning budget). Full architecture and third-party licenses: [docs/architecture.md](docs/architecture.md) and [CREDITS.md](CREDITS.md).

## Why not prompt an audio LLM directly

Direct audio-LLM prompts ingest low-bitrate mono streams (about 16 Kbps at 32 tokens per second). They miss stereo image, narrowband resonance, subtle timing and pitch edits, phase-only re-renders, and clip-order flips, and they leak confirmation bias from stated goals.

| Failure mode | Raw audio LLM | `agent-listening` 2.2.0 |
| --- | --- | --- |
| Single-voice edit diagnosis (`change/H`, n=23) | About 13% (mono codec drops stereo, resonance, timing, pitch) | 100.0% (23/23), `d'=+3.50`, 0 FP |
| Identical, `-100 dBFS`, phase-only, or misleading context | Pays latency and tokens, emits false `differs` claims | 0 calls, 0 FP, $0.00 (PCM and ERB/JND gate) |
| Clip order flip (`change/CB`) | 0/10 (0%) consistent | 19/19 (100%) (symmetric DSP and `--counterbalance`) |
| 100-slot Holdout (`choice/H` n=45, including 18 MUSE) | Cloud baseline: 37/45 (82.2%), MUSE 13/18 (72.2%), $0.863 | Local `$0` sidecar (0 LLM): 36/45 (80.0%), MUSE 17/18 (94.4%), 13/13 pass in 36.8 s cold. Hybrid CRC: 40/45 (88.9%), MUSE 17/18, $0.215 in 10.3 s |
| Goal-blind review (`review`) | Brief leaks confirmation bias (1.0: 2/5 hit, 2/5 FP) | 5/5 hit, 0/5 FP, 13.1 s median (API-enforced goal-blind and STL) |
| Calibrated decision gain (`eval/decide.py`, hidden, n=15) | Source only: 0/15 | `source+measurement` 15/15, `source+listening` 15/15, 0 FP, 29.8 s median |
| Blind calibration (`compare --mushra`) | 50% random pass rate | `p_null = 0.0025` (200x lower, 2-span by 5-anchor screen) |
| Auditable contract | Unstructured prose | `evidence-1.schema.json`, `sha256` and `pcm_sha256`, `check` |

## Install

Agent Listening requires Python 3.11 or newer. Cloud mode uses `gemini-api` 0.4.x (`gemini-api auth login` for Tier 2, optional `GEMINI_API_KEY` for Tier 1). Local and hybrid modes work with `--preset local|hybrid` plus `--sidecar URL` (decoupled Tier 0.5 server in `sidecar/`) and/or `--endpoint URL` (OpenAI-compatible multimodal server).

```bash
uv tool install git+https://github.com/Bayern99/Agent-Listening-CLI
agent-listening doctor
```

## Give this to your agent

Copy and paste the block below to have a coding agent install the CLI, install the skill, verify the environment offline, and learn when to invoke it.

````text
Set up `agent-listening` in this workspace and verify it works end to end. Execute steps 1 through 4 in order. Do not skip a step until its completion criterion passes.

1. Install the CLI and skill.
   - Install or upgrade the CLI:
     `uv tool install --upgrade git+https://github.com/Bayern99/Agent-Listening-CLI`
     If `agent-listening` is not on `PATH` afterward, add `uv`'s tool bin directory (typically `~/.local/bin`) to `PATH` or run `uv tool update-shell`.
   - Install the workspace skill:
     `mkdir -p .agents/skills/agent-listening && curl -fsSL https://raw.githubusercontent.com/Bayern99/Agent-Listening-CLI/main/.agents/skills/agent-listening/SKILL.md -o .agents/skills/agent-listening/SKILL.md`
   - Done when: `agent-listening --version` prints `agent-listening 2.` and `.agents/skills/agent-listening/SKILL.md` is non-empty.

2. Check provider tools and credentials.
   - Run `agent-listening doctor`.
   - If `gemini-api` is missing or unsupported, install `gemini-api` 0.4.x (`curl -fsSL https://raw.githubusercontent.com/google-gemini/gemini-api-cli/main/scripts/install.sh | bash`) and re-run `agent-listening doctor`.
   - Check Tier 1 readiness without printing any secret: `test -n "${GEMINI_API_KEY:-}" && echo "tier1=enabled" || echo "tier1=fallback"`. `doctor` checks Tier 2; setting `GEMINI_API_KEY` also activates Tier 1.
   - Done when: `agent-listening doctor` exits 0 with `"supported": true` and `"credential": "configured"`. If credentials are missing, stop and ask the user to run `gemini-api auth login` (and optionally export `GEMINI_API_KEY`) instead of writing keys into the repository.

3. Run an offline end-to-end smoke check (zero API calls).
   - Create `SMOKE_DIR=$(mktemp -d)`, export `AGENT_LISTENING_CACHE="$SMOKE_DIR/cache"`, write a 1-second 440 Hz 16-bit mono 44.1 kHz WAV at `"$SMOKE_DIR/tone.wav"` using Python stdlib (`wave`, `struct`, `math`), and run:
     - `agent-listening identify "$SMOKE_DIR/tone.wav"`
     - `agent-listening compare "$SMOKE_DIR/tone.wav" "$SMOKE_DIR/tone.wav" --out "$SMOKE_DIR/diff.json"`
     - `agent-listening check "$SMOKE_DIR/diff.json"`
     - `agent-listening hear "$SMOKE_DIR/tone.wav" --dry-run --out "$SMOKE_DIR/hear.json"`
     - `agent-listening check "$SMOKE_DIR/hear.json"`
   - Remove `"$SMOKE_DIR"` after verification.
   - Done when: every command exits 0, `diff.json` has `"status": "complete"` and zero claims, `hear.json` has `"status": "partial"`, and both `check` calls pass.

4. Operating rules for future audio tasks.
   - Read `.agents/skills/agent-listening/SKILL.md` whenever you need to hear a render, ask about a passage, compare two versions, inspect a time span, or review audio against a brief. Use `agent-listening <cmd> --help` for flags.
   - Report the installed version, `doctor` status, whether `GEMINI_API_KEY` is active for Tier 1, and the smoke check results.
````

## CLI

```bash
agent-listening hear render.wav --out hear.json
agent-listening ask render.wav "Which voice carries the melody? A. upper B. middle C. lower" [--preset cloud|local|hybrid|max] [--sidecar URL] [--endpoint URL]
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
