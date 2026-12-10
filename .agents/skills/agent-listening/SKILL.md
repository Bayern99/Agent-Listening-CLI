---
name: agent-listening
description: Listen to real rendered or recorded audio with the agent-listening CLI and get time-located, deterministically checked evidence. Use to hear a render, ask a question about a passage, compare two versions, investigate a sound or voice, or review a render against artistic goals. Not for generating or editing audio.
---

# Agent Listening

`agent-listening` (2.x) emits `agent-listening/evidence` v1 JSON. It combines pure-NumPy signal verification (Tier 0), optional decoupled Tier 0.5 neural-symbolic HTTP sidecar (`--sidecar`), calibrated `gemini-decision-1` checks (Tier 1, enabled when `GEMINI_API_KEY` is set), and VoI-gated `gemini-4-hydrogen` or OpenAI-compatible local/LAN probes (Tier 2). Check setup once with `agent-listening doctor` (exit code 0 means ready).

## Commands

| Need | Command |
| --- | --- |
| Describe render | `agent-listening hear AUDIO [--focus S-E]` |
| Targeted question | `agent-listening ask AUDIO "QUESTION" [--focus S-E]` |
| Compare versions | `agent-listening compare A B [--probe-mode auto\|always\|never] [--counterbalance] [--mushra] [--stem NAME=A:B]` |
| Inspect passage | `agent-listening investigate AUDIO --focus S-E [--question Q]` |
| Review against brief | `agent-listening review AUDIO --brief brief.json [--before PREV]` |

Use `--out FILE.json` to write without clobbering existing files. Select execution mode with `--preset cloud|local|hybrid|max|host`, `--endpoint URL` (OpenAI-compatible server), and `--sidecar URL` (Tier 0.5 local sidecar). Supplying only `--sidecar` leaves `--preset` at `cloud`; set `--preset local` (or `AGENT_LISTENING_PRESET=local`) explicitly to guarantee zero built-in cloud calls. Pass `--context FILE` only after listening blind, and use lettered options for comparable `ask` answers. Briefs carry human intent only:

```json
{"goals": ["Second voice answers first in imitation"],
 "protect": [{"text": "Low drone stays continuous", "loci": [{"start": 0, "end": 30}]}]}
```

## Reading evidence

- `status` is `complete`, `partial`, or `failed` (identity hashes and local measurements remain valid; check `error`).
- Claim `status` is derived deterministically. Discard `contradicted`. Treat `ungrounded` as unlocated. `consistent` agrees with a check, though it is not ground truth. `unchecked` has no deterministic check.
- `--counterbalance` and `--mushra` hard-intercept inconsistent or uncalibrated model claims, including follow-ups.
- With `--context`, text-only inferences are relabeled `basis="context"`.
- `review` runs Pass 1 goal-blind with `acoustic-profile` metrics (octave bands, rolloff, entries, tuning, resonance) and quantitative `stl-protect` monitoring over `brief.protect[].loci`. Pass 2 evaluates goals (`unclear` means unaddressed).
- Check `limitations` for `MODEL_INPUT_MONO`, `MODEL_INPUT_REDUCED_RESOLUTION`, `MODEL_TIME_APPROXIMATE`, `CONTEXT_SUPPLIED`, `ORDER_INCONSISTENT_INTERCEPTED`, and `MUSHRA_CALIBRATION_FAILED`.

## Host-Agent Routing

Multimodal IDE host agents should prefer `--preset host` (or `AGENT_LISTENING_PRESET=host`, optionally paired with `--sidecar`). On abstention, inspect the emitted PNG and audio natively before falling back to `--preset cloud`. Verify host readiness with `agent-listening doctor --preset host`.

## Sone integration

With [`Bayern99/sone`](https://github.com/Bayern99/sone), pass `sc_capture` outputs (`mixPath` and `stem-<voice>.wav`) directly as files to `hear`, `review`, or `compare --stem NAME=BEFORE:AFTER`. Verify hashes with `agent-listening check <file>`. Machine evidence informs `sc_play` and `sc_control` and never overrides Sone human locks (`LOCK_VIOLATION`) or human judgment.
