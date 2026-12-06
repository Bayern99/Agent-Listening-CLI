---
name: agent-listening
description: Listen to real rendered or recorded audio with the agent-listening CLI and get time-located, deterministically checked evidence. Use to hear a render, ask a question about a passage, compare two versions, investigate a sound or voice, or review a render against artistic goals. Not for generating or editing audio.
---

# Agent Listening

`agent-listening` (2.x) emits `agent-listening/evidence` v1 JSON using pure-NumPy signal verification plus VoI-gated `gemini-4-hydrogen` (`gemini-api`) probes. Check setup once with `agent-listening doctor` (exit 0 = ready).

## Commands

| Need | Command |
| --- | --- |
| Describe render | `agent-listening hear AUDIO [--focus S-E]` |
| Targeted question | `agent-listening ask AUDIO "QUESTION" [--focus S-E]` |
| Compare versions | `agent-listening compare A B [--probe-mode auto\|always\|never] [--counterbalance] [--mushra] [--stem NAME=A:B]` |
| Inspect passage | `agent-listening investigate AUDIO --focus S-E [--question Q]` |
| Review vs brief | `agent-listening review AUDIO --brief brief.json [--before PREV]` |

Use `--out FILE.json` (no-clobber), `--context FILE` only after listening blind, and lettered options for comparable `ask` answers. Briefs carry human intent only:

```json
{"goals": ["Second voice answers first in imitation"],
 "protect": [{"text": "Low drone stays continuous", "loci": [{"start": 0, "end": 30}]}]}
```

## Reading Evidence

- `status`: `complete` | `partial` (`--dry-run`) | `failed` (check `error`; identity & measurements stay valid).
- Claim `status` (derived deterministically): discard `contradicted`; treat `ungrounded` as unlocated; `consistent` agrees with a check (still not ground truth); `unchecked` has no deterministic check.
- `compare` (`--probe-mode auto`): PCM-identical, near-null, phase-only, and acoustically decidable edits finish deterministically at $0 (< 1 s). VoI > 0 triggers diagnostic-transformed probes (`RES`, `BAND_A/B`, `SIDE_A/B`, `SLOW_A/B`). `--counterbalance` and `--mushra` hard-intercept inconsistent or uncalibrated model claims.
- `review`: Pass 1 is goal-blind with `acoustic-profile` (octave bands, rolloff, entries, tuning, resonance) and quantitative `stl-protect` monitoring over `brief.protect[].loci`; Pass 2 assesses goals (`unclear` = unaddressed).
- `limitations`: check `MODEL_INPUT_MONO`, `MODEL_INPUT_REDUCED_RESOLUTION`, `MODEL_TIME_APPROXIMATE`, `CONTEXT_SUPPLIED`, `ORDER_INCONSISTENT_INTERCEPTED`, `MUSHRA_CALIBRATION_FAILED`.

## Sone Integration

With [`Bayern99/sone`](https://github.com/Bayern99/sone), pass `sc_capture` outputs (`mixPath` and `stem-<voice>.wav`) directly over files to `hear` / `review` / `compare --stem NAME=BEFORE:AFTER`, and verify hashes with `agent-listening check <file>`. Machine evidence informs `sc_play` / `sc_control` and never overrides Sone human locks (`LOCK_VIOLATION`) or human judgment.
