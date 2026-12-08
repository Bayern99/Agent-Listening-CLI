---
name: agent-listening
description: Listen to real rendered or recorded audio with the agent-listening CLI and get time-located, deterministically checked evidence. Use to hear a render, ask a question about a passage, compare two versions, investigate a sound or voice, or review a render against artistic goals. Not for generating or editing audio.
---

# Agent Listening

`agent-listening` (2.x) emits `agent-listening/evidence` v1 JSON. It combines pure-NumPy signal verification (Tier 0), calibrated `gemini-decision-1` active perception and atomic claim checks (Tier 1, enabled when `GEMINI_API_KEY` is set), and VoI-gated `gemini-4-hydrogen` probes through `gemini-api` (Tier 2). Check setup once with `agent-listening doctor` (exit code 0 means ready).

## Commands

| Need | Command |
| --- | --- |
| Describe render | `agent-listening hear AUDIO [--focus S-E]` |
| Targeted question | `agent-listening ask AUDIO "QUESTION" [--focus S-E]` |
| Compare versions | `agent-listening compare A B [--probe-mode auto\|always\|never] [--counterbalance] [--mushra] [--stem NAME=A:B]` |
| Inspect passage | `agent-listening investigate AUDIO --focus S-E [--question Q]` |
| Review against brief | `agent-listening review AUDIO --brief brief.json [--before PREV]` |

Use `--out FILE.json` to write without clobbering existing files. Pass `--context FILE` only after listening blind, and use lettered options for comparable `ask` answers. Briefs carry human intent only:

```json
{"goals": ["Second voice answers first in imitation"],
 "protect": [{"text": "Low drone stays continuous", "loci": [{"start": 0, "end": 30}]}]}
```

## Reading evidence

- `status` is `complete`, `partial` (`--dry-run`), or `failed`. Even when `status` is `failed`, `error` explains why and the identity hashes and local measurements remain valid.
- Claim `status` is derived deterministically. Discard `contradicted`. Treat `ungrounded` as unlocated. `consistent` agrees with a check, though it is not ground truth. `unchecked` has no deterministic check.
- `compare` with `--probe-mode auto` finishes deterministically at $0 in under 1 s for PCM-identical, near-null, phase-only, and acoustically decidable edits. Positive VoI triggers diagnostic transforms (`RES`, `BAND_A/B`, `SIDE_A/B`, `SLOW_A/B`). `--counterbalance` and `--mushra` (2-span by 5-anchor screen, `p_null = 0.0025`) hard-intercept inconsistent or uncalibrated model claims, including follow-ups.
- `ask` and `investigate` run Tier 1 conformal selective prediction on non-structural closed choices (`conformal-selective`), escalate structural or uncertain items to Tier 2 with register-band and `0.5x SLOW` clips, and verify emitted claims on bounded excerpts (`atomic-decision-check`). Dual-channel `--context` checks relabel text-only inferences to `basis="context"`.
- `review` runs Pass 1 goal-blind with `acoustic-profile` metrics (octave bands, rolloff, entries, tuning, resonance, band modulation depth) and quantitative `stl-protect` monitoring over `brief.protect[].loci`. Pass 2 evaluates goals (`unclear` means unaddressed).
- Check `limitations` for `MODEL_INPUT_MONO`, `MODEL_INPUT_REDUCED_RESOLUTION`, `MODEL_TIME_APPROXIMATE`, `CONTEXT_SUPPLIED`, `ORDER_INCONSISTENT_INTERCEPTED`, and `MUSHRA_CALIBRATION_FAILED`.

## Sone integration

With [`Bayern99/sone`](https://github.com/Bayern99/sone), pass `sc_capture` outputs (`mixPath` and `stem-<voice>.wav`) directly as files to `hear`, `review`, or `compare --stem NAME=BEFORE:AFTER`. Verify hashes with `agent-listening check <file>`. Machine evidence informs `sc_play` and `sc_control` and never overrides Sone human locks (`LOCK_VIOLATION`) or human judgment.
