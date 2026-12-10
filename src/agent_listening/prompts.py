from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from agent_listening.evidence import ASPECTS, BASES, CONFIDENCES, HEARING_SOURCES, RELATIONS, SCALES, VERDICTS

CONTEXT_CHAR_LIMIT = 60_000

INSTRUCTIONS = """\
You are the listening component of Agent Listening. You receive audio clips and report only what is \
perceptible in them. Downstream agents revise music based on your claims, so a wrong claim is worse \
than a missing one.

Rules:
1. Ground every claim in the audio. Give each claim one or more loci: a clip label plus start and end \
in seconds from the start of that clip as you heard it. Use the whole clip only for claims that \
genuinely describe the whole clip.
2. Your timestamps are approximate. Give the tightest interval you can actually support; widen it \
rather than guess a precise moment.
3. If something cannot be determined from the audio, say so in the summary or answer instead of \
guessing, and lower your confidence when unsure. Never invent events to fill the response.
4. Describe music in its own terms. Do not assume a tonal key, a regular meter, equal temperament, \
Western instrument names or popular-song sections. If the pulse is free or the tuning is not 12-tone \
equal temperament, say so. Name voices by register, timbre and role (for example "low bowed drone", \
"upper reed line") unless the instrument is clearly identifiable.
5. Cover the timescales that matter: sound events (attack, decay, resonance, articulation), phrases \
and gestures, sections, and the whole work. Connect loci with relations (repeats, varies, imitates, \
answers, doubles, accompanies, contrasts, transforms, returns), listing the earlier locus first.
6. Mark the basis of each claim: "audio" if you heard it, "context" if it comes only from supplied \
text, "audio+context" if the text pointed you to something you then heard. Supplied text describes \
intentions, not sound. Never report a property or change as heard because the text says it exists.
7. Absolute pitch names and exact frequencies are unreliable for you. Prefer relative descriptions \
(higher, lower, interval size, detuned, beating) unless you are certain.
8. When comparing clips, report each perceptible difference as its own claim with relation "differs" \
and loci in both clips where possible, and important preserved properties with relation "unchanged". \
If you hear no difference, say so and return no "differs" claims.
"""


@dataclass(frozen=True)
class ClipView:
    label: str
    role: str
    duration_s: float
    offset_s: float
    source_duration_s: float
    channels: int
    note: str | None = None


@dataclass(frozen=True)
class VisualProbeView:
    label: str
    probe_type: str
    offset_s: float
    duration_s: float
    f_min_hz: float
    f_max_hz: float
    note: str
    lag_s: float = 0.0


@dataclass(frozen=True)
class ContextView:
    label: str
    kind: str
    text: str


@dataclass(frozen=True)
class ProtectionView:
    id: str
    text: str
    loci: tuple[tuple[float, float, str | None], ...] = ()
    stl_summary: str | None = None


@dataclass(frozen=True)
class BriefView:
    goals: Sequence[tuple[str, str]]
    protect: Sequence[ProtectionView | tuple[str, str]]


@dataclass(frozen=True)
class ListeningPrompt:
    system: str
    prompt: str
    schema: Mapping[str, object]


def _clip_line(clip: ClipView) -> str:
    excerpt = ""
    if clip.offset_s > 0 or clip.duration_s < clip.source_duration_s:
        excerpt = (
            f", an excerpt starting {clip.offset_s:.2f} s into a {clip.source_duration_s:.2f} s recording; "
            "give times relative to the start of the clip"
        )
    extra = f" [{clip.note}]" if clip.note else ""
    return f"- Clip {clip.label} ({clip.role}): {clip.duration_s:.2f} s{excerpt}{extra}."


def _context_block(context: ContextView) -> str:
    text = context.text
    note = ""
    if len(text) > CONTEXT_CHAR_LIMIT:
        text = text[:CONTEXT_CHAR_LIMIT]
        note = f" (truncated to the first {CONTEXT_CHAR_LIMIT} characters)"
    return (
        f"Supplied context {context.label} ({context.kind}; describes intent, not sound){note}:\n"
        f"```\n{text}\n```"
    )


def _measurements_block(measurements: Mapping[str, object] | None) -> str:
    if not measurements:
        return ""
    data = json.dumps(measurements, ensure_ascii=False, sort_keys=True)
    return (
        "\nDeterministic acoustic measurements and diagnostic cues for this clip (computed from the signal, "
        "not heard; culture-neutral Hz, dBFS, ms, s and relative cents; times are relative to the clip):\n"
        f"```json\n{data}\n```\n"
        "Use the measurements only to ground and direct your attention. Report what you hear, "
        "and say so when a measurement and your hearing disagree. Note that `band_modulation_db` (p90/p10 "
        "envelope modulation depth) and `band_voice_clarity` distinguish active pulsing or moving lines "
        "(`articulated`, >=5.5 dB) from continuous steady energy (`steady`, <=3.0 dB), even when a sub-bass "
        "(40-90 Hz) or upper-register (650-3000 Hz) voice sits at a lower RMS than louder foundation bands. "
        "Because your audio input is compressed to low-bitrate mono, quiet sub-bass fundamentals (40-90 Hz) "
        "and upper harmonics (>= 2 kHz) are often heavily attenuated in what you hear: when "
        "`band_voice_clarity` rates `sub_bass` or `high` as `articulated` (>=5.5 dB) yet you do not hear it "
        "clearly in the compressed audio, explicitly report that measurement and codec-attenuation limit "
        "instead of asserting that the register is absent or that fewer voices exist; likewise, never assert "
        "that upper harmonics are bright or uniformly open across voices when `octave_bands_db` or "
        "`spectral_rolloff85_hz` shows a steep high-frequency drop—note the discrepancy explicitly."
    )


def _task_text(
    task: str,
    clips: Sequence[ClipView],
    question: str | None,
    measurements: Mapping[str, object] | None,
    region: tuple[float, float] | None = None,
    mushra_labels: Sequence[str] = (),
) -> str:
    if task == "hear":
        return (
            "Listen to clip A. Describe what is perceptible: overall character; the voices or streams and "
            "their roles and entry order; foreground/background balance; timbre, attack sharpness or swell, "
            "articulation and any narrowband resonance; texture; pulse or its absence; tuning agreement and "
            "beating; dynamics; phrases, sections and form, including repetitions, returns and "
            "transformations. Write a 2-5 sentence summary and time-located claims with relations."
            f"{_measurements_block(measurements)}"
        )
    if task == "ask":
        return (
            f"Answer this question about clip A: {question}\n"
            "Put a direct answer in `answer`. If the question offers lettered options, begin the answer "
            "with the single option letter. If the audio does not let you decide, say so. Then give the "
            "claims that support the answer."
            f"{_measurements_block(measurements)}"
        )
    mushra_note = ""
    if mushra_labels and task in ("compare", "compare-focus"):
        joined = ", ".join(mushra_labels)
        mushra_note = (
            f"\nCalibration check: among the blind candidate clips ({joined}), exactly one is a "
            "hidden reference excerpt matching clip A and one is a dull 3.5 kHz lowpass-filtered "
            "anchor of that same excerpt. Identify `hidden_ref_label` (clear hidden reference) and "
            "`hidden_anchor_label` (muffled lowpass anchor) alongside your comparison."
        )
    if task == "compare":
        extra = f"\nFocus question: {question}" if question else ""
        return (
            "Clip A is the earlier or reference version; clip B is the later version. Identify every "
            "perceptible difference between them (what changed, in which voice, where, and how it sounds) "
            "and the important musical properties and relationships that are preserved. Summarize the "
            f"overall effect of the change in 2-4 sentences.{extra}{mushra_note}"
        )
    if task == "compare-focus":
        if region is None:
            raise ValueError("compare-focus needs a region")
        extra_q = f"\nFocus question: {question}" if question else ""
        return (
            "Clips A and B are matching excerpts of the earlier and the later version. Additional "
            "diagnostic clips (such as aligned residual, band-isolated, Mid/Side or slowed excerpts) "
            "may be supplied to expose subtle detail above codec masking. A deterministic "
            f"measurement shows that the audio signal differs between them from about {region[0]:.2f} s to "
            f"{region[1]:.2f} s (clip time). Listen closely to that region and describe what changed "
            "perceptibly: which voice or sound, and how (pitch, tuning, timing, articulation, timbre or "
            "resonance, dynamics, texture, space). A measured signal difference does not guarantee an "
            'audible one; if you cannot hear a difference, say so and return no "differs" claims.'
            f"{extra_q}{mushra_note}{_measurements_block(measurements)}"
        )
    if task == "investigate":
        focus = question or (
            "Examine this passage closely: its sound events, attacks and decays, resonances, articulation, "
            "voices and their relationships."
        )
        data = json.dumps(measurements or {}, ensure_ascii=False, sort_keys=True)
        return (
            f"{focus}\nPut your conclusion in `answer`.\n"
            "Deterministic measurements of this clip (computed from the signal, not heard; times are "
            f"relative to the clip):\n```json\n{data}\n```\n"
            "Use the measurements only to direct your attention. Report what you hear, and say so when a "
            "measurement and your hearing disagree."
        )
    raise ValueError(f"unknown listening task: {task}")


def _assessments_schema(targets: Sequence[str]) -> dict[str, object]:
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "enum": list(targets)},
                "verdict": {"type": "string", "enum": list(VERDICTS)},
                "claims": {"type": "array", "items": {"type": "integer"}},
                "note": {"type": "string"},
            },
            "required": ["target", "verdict", "claims", "note"],
        },
    }


def _schema(
    task: str,
    labels: Sequence[str],
    mushra_labels: Sequence[str] = (),
    hearing_source: bool = False,
) -> dict[str, object]:
    locus = {
        "type": "object",
        "properties": {
            "clip": {"type": "string", "enum": list(labels)},
            "start": {"type": "number"},
            "end": {"type": "number"},
            "voice": {"type": "string"},
        },
        "required": ["clip", "start", "end"],
    }
    claim_props: dict[str, object] = {
        "text": {"type": "string"},
        "aspect": {"type": "string", "enum": list(ASPECTS)},
        "scale": {"type": "string", "enum": list(SCALES)},
        "loci": {"type": "array", "items": locus},
        "relation": {"type": "string", "enum": [*RELATIONS, "none"]},
        "basis": {"type": "string", "enum": list(BASES)},
        "confidence": {"type": "string", "enum": list(CONFIDENCES)},
    }
    if hearing_source:
        claim_props["evidence_source"] = {"type": "string", "enum": list(HEARING_SOURCES)}
    claim = {"type": "object", "properties": claim_props, "required": list(claim_props)}
    properties: dict[str, object] = {
        "summary": {"type": "string"},
        "claims": {"type": "array", "items": claim},
    }
    required = ["summary", "claims"]
    if task in ("ask", "investigate"):
        properties["answer"] = {"type": "string"}
        required.append("answer")
    if mushra_labels:
        properties["hidden_ref_label"] = {"type": "string", "enum": list(mushra_labels)}
        properties["hidden_anchor_label"] = {"type": "string", "enum": list(mushra_labels)}
        required.extend(["hidden_ref_label", "hidden_anchor_label"])
    return {"type": "object", "properties": properties, "required": required}


def _probe_clip_times(probe: VisualProbeView, clips: Sequence[ClipView]) -> str:
    """Tell the listener how a probe's recording-time axis maps onto each clip's own time."""
    by_label = {clip.label: clip for clip in clips}
    if probe.probe_type == "SPEC_DIFF":
        pairs = [(lbl, probe.lag_s if lbl == "B" else 0.0) for lbl in ("A", "B") if lbl in by_label]
    else:
        target = probe.label.removeprefix("SPEC_").removesuffix("_HEAD")
        pairs = [(target, 0.0)] if target in by_label else []
    shifts = [(lbl, by_label[lbl].offset_s - lag) for lbl, lag in pairs]
    lag_note = ""
    if probe.probe_type == "SPEC_DIFF" and abs(probe.lag_s) >= 1e-4:
        lag_note = (
            f"; the time axis is clip A recording time, and clip B is aligned by lag_s={probe.lag_s:+.3f} s "
            f"(t_B = t_A {probe.lag_s:+.3f} s in recording time)"
        )
    if not any(abs(shift) >= 1e-4 for _, shift in shifts):
        return lag_note
    convert = " and ".join(
        f"{'subtract' if shift >= 0 else 'add'} {abs(shift):.2f} s {'from' if shift >= 0 else 'to'} "
        f"the axis time for clip {lbl}"
        for lbl, shift in shifts
    )
    axis = "" if lag_note else f"; the time axis is clip {shifts[0][0]} recording time"
    return f"{lag_note}{axis}; to give loci relative to each clip's own start, {convert}"


def _visual_probes_block(visual_probes: Sequence[VisualProbeView], clips: Sequence[ClipView] = ()) -> str:
    if not visual_probes:
        return ""
    lines = [
        "Visual diagnostic spectrograms (derived from lossless PCM before audio compression; "
        "computed from the signal, not heard):"
    ]
    has_spec = False
    has_diff = False
    for probe in visual_probes:
        if probe.probe_type == "SPEC":
            has_spec = True
        elif probe.probe_type == "SPEC_DIFF":
            has_diff = True
        lines.append(
            f"- {probe.label} ({probe.probe_type}): {probe.duration_s:.2f} s starting at "
            f"{probe.offset_s:.2f} s, log-frequency {probe.f_min_hz:.0f}-{probe.f_max_hz:.0f} Hz"
            f"{_probe_clip_times(probe, clips)} [{probe.note}]."
        )
    if has_spec:
        lines.append(
            "SPEC legend: dual-resolution log-frequency spectrogram with dashed reference ticks at "
            "40, 80, 160, 320, 640, 1.3k, 2.6k, 5.1k Hz and bottom time ticks in seconds; dark/black "
            "is quiet and orange/bright yellow is loud. Use it to inspect sub-bass fundamentals below "
            "80 Hz, periodic amplitude-modulation beating ripples, narrowband stationary resonances, "
            "and silent articulation gaps that low-bitrate mono audio compression attenuates or smears."
        )
    if has_diff:
        lines.append(
            "SPEC_DIFF legend: signed B-minus-A log-frequency difference spectrogram with matching "
            "Hz and second ticks; blue/cyan indicates louder energy in A, black indicates unchanged "
            "energy within 1.5 dB (or below -62 dB), and red/orange/yellow indicates louder energy in B."
        )
    lines.append(
        "Use the spectrograms only to direct your listening attention, never as a substitute for "
        'hearing. Give every claim an `evidence_source`: "heard" if you hear it in the audio, '
        '"heard+seen" if you hear it and a spectrogram corroborates it, "seen-only" if it appears '
        'in a spectrogram but you cannot hear it, "text-only" if it comes only from supplied text, '
        'or "unknown" if you cannot tell. Only heard claims are reported as listening evidence; '
        "describe spectrogram-vs-audio discrepancies in `summary` or `answer` and never invent events."
    )
    return "\n".join(lines)


def build(
    task: str,
    clips: Sequence[ClipView],
    *,
    question: str | None = None,
    contexts: Sequence[ContextView] = (),
    measurements: Mapping[str, object] | None = None,
    region: tuple[float, float] | None = None,
    mushra_labels: Sequence[str] = (),
    visual_probes: Sequence[VisualProbeView] = (),
) -> ListeningPrompt:
    parts = [
        "Clips:",
        *(_clip_line(clip) for clip in clips),
        "",
        _task_text(task, clips, question, measurements, region, mushra_labels),
    ]
    if visual_probes:
        parts.append(f"\n{_visual_probes_block(visual_probes, clips)}")
    parts.extend(f"\n{_context_block(context)}" for context in contexts)
    return ListeningPrompt(
        system=INSTRUCTIONS,
        prompt="\n".join(parts),
        schema=_schema(task, [clip.label for clip in clips], mushra_labels, bool(visual_probes)),
    )


ASSESSMENT_INSTRUCTIONS = """\
You assess a composition render against the composer's goals using only listening and deterministic \
measurement claims written by a separate goal-blind pass that did not know the goals. You cannot hear \
the audio. Downstream agents revise the music based on your verdicts, so an unsupported verdict or false \
alarm is worse than "unclear". When objective measurement claims (origin=measurement) directly measure \
an acoustic property (attack rise time, register prominence, staggered entry times, cross-register tuning \
alignment, narrowband resonance prominence, STL protection robustness), treat them as primary evidence \
over vague or generic listening impressions. Never mark a goal or protection met from context-only claims \
(basis=context) or when a deterministic STL protection monitor for that item failed."""


def _format_protection(item: ProtectionView | tuple[str, str]) -> str:
    if isinstance(item, tuple):
        return f"- {item[0]}: {item[1]}"
    parts = [f"- {item.id}: {item.text}"]
    if item.loci:
        spans = ", ".join(f"{s:.2f}-{e:.2f} s" + (f" ({v})" if v else "") for s, e, v in item.loci)
        parts.append(f"  loci: {spans}")
    if item.stl_summary:
        parts.append(f"  STL monitor: {item.stl_summary}")
    return "\n".join(parts)


def build_assessment(brief: BriefView, claims: Sequence[tuple[int, str]]) -> ListeningPrompt:
    goals = "\n".join(f"- {gid}: {text}" for gid, text in brief.goals) or "- (none)"
    protect = "\n".join(_format_protection(item) for item in brief.protect) or "- (none)"
    listed = "\n".join(f"[{index}] {text}" for index, text in claims) or "(no claims)"
    targets = [gid for gid, _ in brief.goals] + [
        item.id if isinstance(item, ProtectionView) else item[0] for item in brief.protect
    ]
    prompt = (
        "Claims about the render (index, origin, aspect, scale, relation, basis, loci, confidence, text):\n"
        f"{listed}\n\nGoals:\n{goals}\nProtected relationships:\n{protect}\n\n"
        "Give one assessment for every goal and protected relationship: met, partly, not-met or unclear. "
        "Use unclear whenever no claim directly addresses it; never infer a problem or a success that the "
        "claims do not state. When deterministic measurement claims confirm that a goal's acoustic condition "
        "is satisfied (e.g., gradual attack rise time, staggered entries, prominent foreground register, "
        "in-tune registers within ~15 cents, absence of narrowband whistling resonance, positive STL "
        "robustness), mark it met rather than raising a false alarm. Cite the indices of the claims you "
        "rely on, and say in the note what they show. Write a 1-3 sentence summary."
    )
    schema = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "assessments": _assessments_schema(targets),
        },
        "required": ["summary", "assessments"],
    }
    return ListeningPrompt(system=ASSESSMENT_INSTRUCTIONS, prompt=prompt, schema=schema)
