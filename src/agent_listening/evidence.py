"""Evidence contract types, validation, grounding checks and serialization.

Stdlib only. Times are seconds in the original input's time base.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, dataclass, fields, is_dataclass, replace
from types import UnionType
from typing import Any, Union, cast, get_args, get_origin, get_type_hints

SCHEMA = "agent-listening/evidence"
VERSION = 1
TASKS = ("hear", "ask", "compare", "investigate", "review", "identify")
ROLES = ("subject", "before", "after")
ASPECTS = (
    "timbre",
    "articulation",
    "dynamics",
    "pitch",
    "tuning",
    "rhythm",
    "texture",
    "voice",
    "motif",
    "form",
    "space",
    "gesture",
    "production",
    "other",
)
SCALES = ("event", "phrase", "section", "work")
RELATIONS = (
    "repeats",
    "varies",
    "imitates",
    "answers",
    "doubles",
    "accompanies",
    "contrasts",
    "transforms",
    "returns",
    "differs",
    "unchanged",
)
BASES = ("audio", "context", "audio+context")
HEARING_SOURCES = ("heard", "heard+seen", "seen-only", "text-only", "unknown")
CONFIDENCES = ("low", "medium", "high")
ORIGINS = ("model", "measurement", "human")
STATUSES = ("unchecked", "consistent", "ungrounded", "contradicted")
VERDICTS = ("met", "partly", "not-met", "unclear")
CHECK_RESULTS = ("pass", "fail", "n/a")
EVIDENCE_STATUSES = ("complete", "partial", "failed")
THINKING_LEVELS = ("minimal", "low", "medium", "high")

DIFFERENCE_TOLERANCE_S = 2.0
DIFFERS_SUPPORT_FRACTION = 0.25
DIFFERS_SUPPORT_MAX_S = 0.5
LOCUS_TOLERANCE_S = 0.5

LOCUS_CHECK = "locus-in-range"
IDENTITY_CHECK = "pcm-identity"
DIFFERENCE_CHECK = "signal-difference"
ORDER_CHECK = "order-consistency"
MUSHRA_CHECK = "mushra-calibration"
STL_CHECK = "stl-protect"
ATOMIC_CHECK = "atomic-decision-check"
CONTEXT_CHECK = "context-attribution"
CONFORMAL_CHECK = "conformal-selective"

DETERMINISTIC_CHECKS = (IDENTITY_CHECK, DIFFERENCE_CHECK)


class ContractError(Exception):
    """Evidence contract violation."""


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ContractError(message)


def _enum(value: str, allowed: tuple[str, ...], field_name: str) -> None:
    _require(value in allowed, f"{field_name} {value!r} not in {allowed}")


def _sha256(value: str, field_name: str) -> None:
    _require(
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
        f"{field_name} must be a lowercase sha256 hex digest",
    )


@dataclass(frozen=True)
class AudioFormat:
    container: str
    subtype: str
    sample_rate: int
    channels: int
    frames: int
    duration_s: float

    def __post_init__(self) -> None:
        _require(self.sample_rate > 0, "sample_rate must be positive")
        _require(self.channels > 0, "channels must be positive")
        _require(self.frames >= 0, "frames must be non-negative")


@dataclass(frozen=True)
class Input:
    label: str
    role: str
    path: str
    sha256: str
    pcm_sha256: str
    format: AudioFormat

    def __post_init__(self) -> None:
        _require(bool(self.label), "input label must be non-empty")
        _enum(self.role, ROLES, "role")
        _sha256(self.sha256, "sha256")
        _sha256(self.pcm_sha256, "pcm_sha256")


@dataclass(frozen=True)
class ContextFile:
    label: str
    kind: str
    path: str
    sha256: str
    bytes: int

    def __post_init__(self) -> None:
        _require(bool(self.label), "context label must be non-empty")
        _sha256(self.sha256, "sha256")
        _require(self.bytes >= 0, "bytes must be non-negative")


@dataclass(frozen=True)
class BriefLocus:
    start: float
    end: float
    voice: str | None = None

    def __post_init__(self) -> None:
        _require(self.end >= self.start >= 0, "brief locus must satisfy 0 <= start <= end")


@dataclass(frozen=True)
class Goal:
    id: str
    text: str

    def __post_init__(self) -> None:
        _require(bool(self.id), "goal id must be non-empty")


@dataclass(frozen=True)
class Protection:
    id: str
    text: str
    loci: tuple[BriefLocus, ...] = ()

    def __post_init__(self) -> None:
        _require(bool(self.id), "protection id must be non-empty")
        _require(isinstance(self.loci, tuple), "protect loci must be a tuple")


@dataclass(frozen=True)
class Brief:
    path: str
    sha256: str
    goals: tuple[Goal, ...]
    protect: tuple[Protection, ...]

    def __post_init__(self) -> None:
        _sha256(self.sha256, "sha256")
        _require(
            isinstance(self.goals, tuple) and isinstance(self.protect, tuple), "brief fields must be tuples"
        )


@dataclass(frozen=True)
class Focus:
    start: float
    end: float

    def __post_init__(self) -> None:
        _require(self.end > self.start >= 0, "focus must satisfy 0 <= start < end")


@dataclass(frozen=True)
class Request:
    question: str | None
    focus: Focus | None
    measures: tuple[str, ...]
    counterbalance: bool
    follow_up: int = 0

    def __post_init__(self) -> None:
        _require(isinstance(self.measures, tuple), "measures must be a tuple")
        _require(self.follow_up >= 0, "follow_up must be non-negative")


@dataclass(frozen=True)
class Locus:
    input: str
    start: float
    end: float
    voice: str | None = None

    def __post_init__(self) -> None:
        _require(bool(self.input), "locus input label must be non-empty")
        _require(self.end >= self.start >= 0, "locus must satisfy 0 <= start <= end")


@dataclass(frozen=True)
class Check:
    name: str
    result: str
    detail: str
    measurement: str | None = None

    def __post_init__(self) -> None:
        _require(bool(self.name), "check name must be non-empty")
        _enum(self.result, CHECK_RESULTS, "check result")


@dataclass(frozen=True)
class Claim:
    id: str
    origin: str
    text: str
    aspect: str
    scale: str
    loci: tuple[Locus, ...]
    relation: str | None
    basis: str
    confidence: str
    checks: tuple[Check, ...]
    status: str

    def __post_init__(self) -> None:
        _require(bool(self.id), "claim id must be non-empty")
        _enum(self.origin, ORIGINS, "origin")
        _enum(self.aspect, ASPECTS, "aspect")
        _enum(self.scale, SCALES, "scale")
        if self.relation is not None:
            _enum(self.relation, RELATIONS, "relation")
        _enum(self.basis, BASES, "basis")
        _enum(self.confidence, CONFIDENCES, "confidence")
        _enum(self.status, STATUSES, "status")
        _require(
            isinstance(self.loci, tuple) and isinstance(self.checks, tuple), "claim fields must be tuples"
        )
        expected = derive_status(self.loci, self.checks)
        _require(self.status == expected, f"claim status {self.status!r} != derived {expected!r}")


def derive_status(loci: Sequence[Locus], checks: Sequence[Check]) -> str:
    """Derive claim status from loci and deterministic checks; never set freely.

    locus-in-range is a precondition, never corroboration; only deterministic
    measurements (DETERMINISTIC_CHECKS) can contradict or corroborate a claim.
    Any other check name (e.g. order-consistency self-agreement) is informational.
    """
    if any(c.name in DETERMINISTIC_CHECKS and c.result == "fail" for c in checks):
        return "contradicted"
    if not loci or any(c.name == LOCUS_CHECK and c.result == "fail" for c in checks):
        return "ungrounded"
    if any(c.name in DETERMINISTIC_CHECKS and c.result == "pass" for c in checks):
        return "consistent"
    return "unchecked"


def make_claim(
    *,
    id: str,
    origin: str,
    text: str,
    aspect: str,
    scale: str,
    loci: Sequence[Locus],
    relation: str | None,
    basis: str,
    confidence: str,
    checks: Sequence[Check] = (),
) -> Claim:
    loc = tuple(loci)
    chk = tuple(checks)
    return Claim(
        id=id,
        origin=origin,
        text=text,
        aspect=aspect,
        scale=scale,
        loci=loc,
        relation=relation,
        basis=basis,
        confidence=confidence,
        checks=chk,
        status=derive_status(loc, chk),
    )


@dataclass(frozen=True)
class Transport:
    input: str
    path: str
    sha256: str
    operation: str
    offset_s: float
    duration_s: float
    sample_rate: int
    channels: int

    def __post_init__(self) -> None:
        _require(bool(self.input), "transport input label must be non-empty")
        _sha256(self.sha256, "sha256")
        _require(self.operation in ("full", "excerpt"), "operation must be 'full' or 'excerpt'")
        _require(self.offset_s >= 0 and self.duration_s > 0, "bad transport span")
        _require(self.sample_rate > 0 and self.channels > 0, "bad transport format")


@dataclass(frozen=True)
class Measurement:
    id: str
    kind: str
    inputs: tuple[str, ...]
    method: str
    params: Mapping[str, Any]
    result: Mapping[str, Any]

    def __post_init__(self) -> None:
        _require(bool(self.id) and bool(self.kind), "measurement id/kind must be non-empty")
        _require(isinstance(self.inputs, tuple), "measurement inputs must be a tuple")


@dataclass(frozen=True)
class Assessment:
    target: str
    verdict: str
    claims: tuple[str, ...]
    note: str

    def __post_init__(self) -> None:
        _require(bool(self.target), "assessment target must be non-empty")
        _enum(self.verdict, VERDICTS, "verdict")
        _require(isinstance(self.claims, tuple), "assessment claims must be a tuple")


@dataclass(frozen=True)
class Producer:
    provider: str
    cli_version: str
    model: str
    thinking: str
    instructions_sha256: str
    interaction_ids: tuple[str, ...]
    usage: Mapping[str, int]
    latency_s: float
    attempts: int

    def __post_init__(self) -> None:
        _enum(self.thinking, THINKING_LEVELS, "thinking")
        _sha256(self.instructions_sha256, "instructions_sha256")
        _require(isinstance(self.interaction_ids, tuple), "interaction_ids must be a tuple")
        _require(self.attempts >= 0, "attempts must be non-negative")


@dataclass(frozen=True)
class Tool:
    name: str
    version: str


@dataclass(frozen=True)
class ErrorBody:
    code: str
    message: str


@dataclass(frozen=True)
class Evidence:
    schema: str
    version: int
    task: str
    status: str
    tool: Tool
    created_at: str
    inputs: tuple[Input, ...]
    context: tuple[ContextFile, ...]
    brief: Brief | None
    request: Request
    transport: tuple[Transport, ...]
    measurements: tuple[Measurement, ...]
    claims: tuple[Claim, ...]
    assessments: tuple[Assessment, ...]
    answer: str | None
    summary: str
    producer: Producer | None
    limitations: tuple[str, ...]
    error: ErrorBody | None

    def __post_init__(self) -> None:
        _require(self.schema == SCHEMA, f"schema must be {SCHEMA!r}")
        _require(self.version == VERSION, f"version must be {VERSION}")
        _enum(self.task, TASKS, "task")
        _enum(self.status, EVIDENCE_STATUSES, "status")
        for field_name in (
            "inputs",
            "context",
            "transport",
            "measurements",
            "claims",
            "assessments",
            "limitations",
        ):
            _require(isinstance(getattr(self, field_name), tuple), f"{field_name} must be a tuple")


_SPAN_RE = re.compile(
    r"^\s*(\d+(?::\d{1,2})?(?::\d{1,2})?(?:\.\d+)?)\s*-\s*(\d+(?::\d{1,2})?(?::\d{1,2})?(?:\.\d+)?)\s*$"
)


def _clock_seconds(part: str) -> float:
    pieces = part.split(":")
    if len(pieces) == 1:
        value = float(pieces[0])
    elif len(pieces) == 2:
        value = int(pieces[0]) * 60 + float(pieces[1])
    elif len(pieces) == 3:
        value = int(pieces[0]) * 3600 + int(pieces[1]) * 60 + float(pieces[2])
    else:
        raise ValueError(f"bad span part: {part!r}")
    if value < 0:
        raise ValueError(f"negative span part: {part!r}")
    return value


def parse_span(text: str) -> tuple[float, float]:
    """Parse 'S-E', 'M:SS-M:SS' or 'H:MM:SS-H:MM:SS' into (start, end) seconds."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty span")
    m = _SPAN_RE.match(text)
    if m is None:
        raise ValueError(f"cannot parse span: {text!r}")
    start, end = _clock_seconds(m.group(1)), _clock_seconds(m.group(2))
    if start >= end:
        raise ValueError(f"span start must precede end: {text!r}")
    return start, end


@dataclass(frozen=True)
class ClipInfo:
    label: str
    input: str
    offset_s: float
    duration_s: float
    input_duration_s: float
    time_scale: float = 1.0

    def __post_init__(self) -> None:
        _require(
            not isinstance(self.time_scale, bool) and math.isfinite(self.time_scale) and self.time_scale > 0,
            "time_scale must be finite and positive",
        )


def _locus_in_range(clip_loci: Sequence[tuple[ClipInfo, float, float]]) -> Check:
    for clip, start, end in clip_loci:
        limit = clip.duration_s + LOCUS_TOLERANCE_S
        if not (0 <= start <= end and end <= limit):
            return Check(
                name=LOCUS_CHECK,
                result="fail",
                detail=f"locus {clip.input} {start:.3f}-{end:.3f} outside clip bounds {limit:.3f}",
            )
    return Check(name=LOCUS_CHECK, result="pass", detail="all loci within clip bounds")


def claims_from_model(
    payload: object,
    clips: Mapping[str, ClipInfo],
    *,
    id_prefix: str = "c",
) -> tuple[tuple[Claim, ...], tuple[str, ...]]:
    """Convert a model reply payload into claims, repairing or dropping bad parts."""
    problems: list[str] = []
    out: list[Claim] = []
    raw_claims = payload.get("claims") if isinstance(payload, dict) else None
    if not isinstance(raw_claims, list):
        return (), ("payload.claims missing or not a list",)
    first_clip = next(iter(clips.values()), None)
    for index, item in enumerate(raw_claims):
        cid = f"{id_prefix}{index}"
        if not isinstance(item, dict):
            problems.append(f"{cid}: claim is not an object")
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            problems.append(f"{cid}: missing text")
            continue
        aspect = item.get("aspect")
        if aspect not in ASPECTS:
            problems.append(f"{cid}: unknown aspect {aspect!r} mapped to 'other'")
            aspect = "other"
        scale = item.get("scale")
        if scale not in SCALES:
            problems.append(f"{cid}: unknown scale {scale!r} mapped to 'event'")
            scale = "event"
        basis = item.get("basis")
        if basis not in BASES:
            problems.append(f"{cid}: unknown basis {basis!r} mapped to 'audio'")
            basis = "audio"
        confidence = item.get("confidence")
        if confidence not in CONFIDENCES:
            problems.append(f"{cid}: unknown confidence {confidence!r} mapped to 'low'")
            confidence = "low"
        relation = item.get("relation")
        if relation == "none":
            relation = None
        elif relation is not None and relation not in RELATIONS:
            problems.append(f"{cid}: unknown relation {relation!r} dropped")
            relation = None

        clip_loci: list[tuple[ClipInfo, float, float, str | None]] = []
        raw_loci = item.get("loci")
        if not isinstance(raw_loci, list):
            problems.append(f"{cid}: loci missing or not a list")
            raw_loci = []
        for li, raw_loc in enumerate(raw_loci):
            if not isinstance(raw_loc, dict):
                problems.append(f"{cid}: locus {li} is not an object")
                continue
            clip_label = raw_loc.get("clip")
            clip = clips.get(clip_label) if isinstance(clip_label, str) else None
            if clip is None:
                problems.append(f"{cid}: locus {li} names unknown clip {clip_label!r}")
                continue
            try:
                cstart, cend = float(raw_loc["start"]), float(raw_loc["end"])
            except (KeyError, TypeError, ValueError):
                problems.append(f"{cid}: locus {li} has non-numeric times")
                continue
            if not (math.isfinite(cstart) and math.isfinite(cend)):
                problems.append(f"{cid}: locus {li} has non-finite times")
                continue
            voice = raw_loc.get("voice")
            clip_loci.append((clip, cstart, cend, voice if isinstance(voice, str) else None))

        check: Check
        if scale == "work" and not clip_loci:
            if first_clip is None:
                problems.append(f"{cid}: work-scale claim has no clip to ground")
                continue
            clip_loci = [(first_clip, 0.0, first_clip.duration_s, None)]
            check = Check(name=LOCUS_CHECK, result="pass", detail="implicit whole-clip locus")
        elif not clip_loci:
            check = Check(name=LOCUS_CHECK, result="fail", detail="no locus")
        else:
            check = _locus_in_range([(c, s, e) for c, s, e, _ in clip_loci])

        loci = tuple(
            Locus(
                input=clip.input,
                start=max(0.0, s * clip.time_scale + clip.offset_s),
                end=max(0.0, e * clip.time_scale + clip.offset_s),
                voice=v,
            )
            for clip, s, e, v in clip_loci
            if e >= 0 and e >= s
        )
        out.append(
            make_claim(
                id=cid,
                origin="model",
                text=text,
                aspect=aspect,
                scale=scale,
                loci=loci,
                relation=relation,
                basis=basis,
                confidence=confidence,
                checks=(check,),
            )
        )
    return tuple(out), tuple(problems)


@dataclass(frozen=True)
class HearingProvenance:
    claims: tuple[Claim, ...]
    seen_only: int
    unconfirmed: int


def apply_hearing_provenance(
    claims: Sequence[Claim],
    payload: object,
    *,
    id_prefix: str = "c",
) -> HearingProvenance:
    """Map each model claim's `evidence_source` onto `basis`; withhold claims hearing does not confirm."""
    raw_claims = payload.get("claims") if isinstance(payload, dict) else None
    raw_list = raw_claims if isinstance(raw_claims, list) else []
    kept: list[Claim] = []
    seen_only = 0
    unconfirmed = 0
    for claim in claims:
        if claim.origin != "model":
            kept.append(claim)
            continue
        suffix = claim.id[len(id_prefix) :] if claim.id.startswith(id_prefix) else ""
        index = int(suffix) if suffix.isdigit() else -1
        item = raw_list[index] if 0 <= index < len(raw_list) else None
        source = item.get("evidence_source") if isinstance(item, dict) else None
        if source in ("heard", "heard+seen"):
            basis = "audio+context" if claim.basis == "context" else claim.basis
            kept.append(replace(claim, basis=basis))
        elif source == "text-only":
            kept.append(replace(claim, basis="context"))
        elif source == "seen-only":
            seen_only += 1
        elif claim.basis == "context":
            kept.append(claim)
        else:
            unconfirmed += 1
    return HearingProvenance(tuple(kept), seen_only, unconfirmed)


def _with_check(claim: Claim, check: Check) -> Claim:
    checks = (*claim.checks, check)
    return replace(claim, checks=checks, status=derive_status(claim.loci, checks))


def _map_claims(claims: Sequence[Claim], check_for: Callable[[Claim], Check | None]) -> tuple[Claim, ...]:
    out = []
    for claim in claims:
        extra = check_for(claim)
        out.append(_with_check(claim, extra) if extra is not None else claim)
    return tuple(out)


def apply_identity_check(
    claims: Sequence[Claim],
    *,
    identical: bool,
    measurement_id: str,
) -> tuple[Claim, ...]:
    """PCM identity: 'differs' contradicted, 'unchanged' corroborated, only when identical."""
    if not identical:
        return tuple(claims)

    def check_for(claim: Claim) -> Check | None:
        if claim.relation == "differs":
            return Check(IDENTITY_CHECK, "fail", "inputs are PCM-identical", measurement_id)
        if claim.relation == "unchanged":
            return Check(IDENTITY_CHECK, "pass", "inputs are PCM-identical", measurement_id)
        return None

    return _map_claims(claims, check_for)


def _overlaps(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def apply_difference_check(
    claims: Sequence[Claim],
    *,
    regions: Mapping[str, Sequence[tuple[float, float]]],
    global_change: bool,
    measurement_id: str,
    spectral_regions: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    spectral_global: bool = False,
    tolerance_s: float = DIFFERENCE_TOLERANCE_S,
    available: bool = True,
    unavailable_reason: str | None = None,
) -> tuple[Claim, ...]:
    """Cross-check differs/unchanged claims against measured difference regions.

    Waveform regions are phase-sensitive: they support "differs" and contradict
    "unchanged" only when the waveform change is local; a global waveform
    residual cannot contradict perceptual sameness. Spectral regions
    (phase-invariant) do both, including when global. When the measurement is
    unavailable, claims receive an "n/a" check and remain unchecked."""

    def check_for(claim: Claim) -> Check | None:
        if claim.relation not in ("differs", "unchanged"):
            return None
        if not available:
            detail = (
                f"signal-difference unavailable: {unavailable_reason}"
                if unavailable_reason
                else "signal-difference unavailable"
            )
            return Check(DIFFERENCE_CHECK, "n/a", detail, measurement_id)
        spectral = spectral_regions is not None
        if claim.relation == "differs":
            if global_change and (not spectral or spectral_global):
                return Check(
                    DIFFERENCE_CHECK,
                    "n/a",
                    "global change: region check not applicable",
                    measurement_id,
                )
            # a global region set covers everything and cannot support a
            # localized "differs"; global spectral still contradicts "unchanged"
            sets: tuple[tuple[Mapping[str, Sequence[tuple[float, float]]], str], ...] = ()
            if not global_change:
                sets += ((regions, "waveform"),)
            if spectral and not spectral_global:
                sets += ((spectral_regions or {}, "spectral"),)
            hit: tuple[str, float, float] | None = None
            for region_map, name in sets:
                for loc in claim.loci:
                    coverage = sum(
                        _overlaps(loc.start - tolerance_s, loc.end + tolerance_s, rs, re_)
                        for rs, re_ in region_map.get(loc.input, ())
                    )
                    required = min(DIFFERS_SUPPORT_FRACTION * (loc.end - loc.start), DIFFERS_SUPPORT_MAX_S)
                    supported = coverage > 0 if loc.end <= loc.start else coverage >= required
                    if supported:
                        hit = (name, coverage, required)
                        break
                if hit is not None:
                    break
            if hit is not None:
                name, coverage, required = hit
                return Check(
                    DIFFERENCE_CHECK,
                    "pass",
                    f"measured {name} difference covers a locus by {coverage:.2f}s "
                    f"(required {required:.2f}s, tolerance {tolerance_s}s)",
                    measurement_id,
                )
            return Check(
                DIFFERENCE_CHECK,
                "fail",
                f"measured difference covers no locus by the required "
                f"min({DIFFERS_SUPPORT_FRACTION} x locus duration, {DIFFERS_SUPPORT_MAX_S}s) "
                f"(tolerance {tolerance_s}s)",
                measurement_id,
            )
        if not spectral:
            # without spectral data the waveform set decides alone
            if global_change:
                return Check(
                    DIFFERENCE_CHECK,
                    "n/a",
                    "global change: region check not applicable",
                    measurement_id,
                )
            breach = any(
                _overlaps(loc.start, loc.end, rs, re_) > 0.5
                for loc in claim.loci
                for rs, re_ in regions.get(loc.input, ())
            )
            if breach:
                return Check(
                    DIFFERENCE_CHECK,
                    "fail",
                    "locus overlaps a measured difference region by >0.5s",
                    measurement_id,
                )
            return Check(
                DIFFERENCE_CHECK,
                "pass",
                "no measured difference region overlaps any locus",
                measurement_id,
            )
        breach = any(
            _overlaps(loc.start, loc.end, rs, re_) > 0.5
            for loc in claim.loci
            for rs, re_ in (spectral_regions or {}).get(loc.input, ())
        )
        if breach:
            return Check(
                DIFFERENCE_CHECK,
                "fail",
                "locus overlaps a measured spectral difference region by >0.5s",
                measurement_id,
            )
        if not global_change and any(
            _overlaps(loc.start, loc.end, rs, re_) > 0.5
            for loc in claim.loci
            for rs, re_ in regions.get(loc.input, ())
        ):
            return Check(
                DIFFERENCE_CHECK,
                "fail",
                "locus overlaps a measured waveform difference region by >0.5s",
                measurement_id,
            )
        return Check(
            DIFFERENCE_CHECK,
            "pass",
            "no measured spectral or local waveform difference region overlaps any locus by >0.5s",
            measurement_id,
        )

    return _map_claims(claims, check_for)


def _clip_tok(lbl: str) -> str:
    return rf"(?<![A-Za-z0-9_]){lbl}(?![A-Za-z0-9_])"


def _cmp_re(subj: str, ref: str) -> re.Pattern[str]:
    s, r = _clip_tok(subj), _clip_tok(ref)
    return re.compile(
        rf"(?:[Cc]lip\s+)?{s}.{{0,48}}\bthan\s+(?:(?:in|for|on)\s+)?(?:[Cc]lip\s+)?{r}"
        rf"|{s}\s*比\s*{r}"
        rf"|(?:与|和|跟|相比于?|相较于?|比起)\s*(?:[Cc]lip\s*|片段\s*)?{r}"
        rf"\s*(?:相比|相较|比)?[\uff0c,\s]{{0,6}}.{{0,16}}{s}"
        rf"|\bfrom\s+(?:[Cc]lip\s+)?{r}\s+to\s+(?:[Cc]lip\s+)?{s}"
        rf"|{r}\s*->\s*{s}|从\s*{r}\s*到\s*{s}"
    )


def _subj_re(lbl: str) -> re.Pattern[str]:
    t = _clip_tok(lbl)
    return re.compile(
        rf"(?:(?:[Cc]lip|[Ii]n|[Ff]or|[Oo]n)\s+{t}"
        rf"|{t}\s+(?:is|was|sounds?|gets?|becomes?|has|had|seems?)\b"
        rf"|{t}\s*(?:更|变|很|比较|略|稍|的|中|里)|(?:在|片段)\s*{t})"
    )


def _compile_dims(
    specs: Sequence[tuple[str, str, str]],
) -> tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...]:
    return tuple((d, re.compile(p, re.IGNORECASE), re.compile(n, re.IGNORECASE)) for d, p, n in specs)


_NEG_PREFIX_RE = re.compile(
    r"(?:\b(?:not|no\s+longer|never|without|no|neither|nor|hardly|avoid(?:s|ing|ed)?)"
    r"\s+(?:(?:a|an|the|any)\s+)?"
    r"|不再|不是|并非|并无|没更|没有更|并未|并不|毫不|没有任何|没有|无|未|不要|避免)\s*$",
    re.IGNORECASE,
)
_CMP_A_VS_B_RE = _cmp_re("A", "B")
_CMP_B_VS_A_RE = _cmp_re("B", "A")
_SUBJ_A_RE = _subj_re("A")
_SUBJ_B_RE = _subj_re("B")
_CLAUSE_SPLIT_RE = re.compile(
    r"[;。]|(?:\s*,\s*(?:while|whereas|but)\s+)|(?:\uff0c\s*(?:但|但是|不过|而|同时))",
    re.IGNORECASE,
)
_DELTA_SIGN_RE = re.compile(r"([+-])\s*(\d+(?:\.\d+)?)\s*(db|hz|cents?|st|ms)\b", re.IGNORECASE)
_DIRECTION_DIMS = _compile_dims(
    (
        (
            "attack",
            r"(?:\b(?:sharper|faster|harder|crisper)\s+(?:attack|onset|strike)\b|\bmore\s+percussive\b"
            r"|起音更快|起音更硬|起音更干脆|起音更尖锐)",
            r"(?:\b(?:softer|slower|gentler|smoother)\s+(?:attack|onset)\b|起音更慢|起音更柔和|起音更平缓)",
        ),
        (
            "articulation_length",
            r"(?:\bmore\s+(?:staccato|detached)\b|\b(?:shorter\s+notes?|shortened)\b|更断奏|更短促)",
            r"(?:\bmore\s+(?:legato|connected)\b|\b(?:longer\s+notes?|lengthened)\b|更连奏|更连贯)",
        ),
        (
            "loudness",
            r"(?:\b(?:louder|raised|stronger|crescendo)\b|(?<!resonance\s)\bboost(?:ed)?\b"
            r"|\bmore\s+prominent\b|\b(?:higher|increased)\s+(?:level|volume)\b"
            r"|更响|更大声|变响|响了|增大|增益|提升|更突出)",
            r"(?:\b(?:quieter|attenuated|reduced|lowered|weaker|buried|diminuendo)\b"
            r"|\bsofter\b(?!\s+(?:attack|onset))|\b(?:lower|decreased)\s+(?:level|volume)\b"
            r"|更轻|更小声|变轻|轻了|变弱|更弱|减小|衰减|降低)",
        ),
        (
            "pitch",
            r"(?:\bhigher(?:\s+pitch|-pitched)?\b(?!\s+(?:register|voice|part|band|end|range|freq|harmon|level|volume))"
            r"|\b(?:sharper?\b(?!\s+(?:attack|onset))|shifted\s+up\b|upward\b|ascending\b)"
            r"|音高更高|更高(?!音区|频段|声部)|偏高|升高)",
            r"(?:\blower(?:\s+pitch|-pitched)?\b(?!\s+(?:register|voice|part|band|end|range|freq|harmon|level|volume))"
            r"|\b(?:flatter?|shifted\s+down|downward|descending)\b"
            r"|音高更低|更低(?!音区|频段|声部)|偏低)",
        ),
        (
            "brightness",
            r"(?:\b(?:brighter|harsher|crisper\b(?!\s+(?:attack|onset)))\b|\bmore\s+treble\b"
            r"|更亮|更明亮|更尖锐|更清脆)",
            r"(?:\b(?:duller|darker|warmer|muffled|low-?pass)\b|\b(?:less\s+bright|rolled\s+off)\b"
            r"|更暗|偏暗|更闷|发闷|更浑浊)",
        ),
        (
            "resonance",
            r"(?:\bmore\s+resonant\b|\bresonance\s+boost\b|共振更强|共振增强)",
            r"(?:\bless\s+resonant\b|\bresonance\s+cut\b|共振减弱|共振减少)",
        ),
        (
            "tempo",
            r"(?:\bfaster\b(?!\s+(?:attack|onset))|\b(?:quicker|sped\s+up|rushing|accelerated)\b|更快|加速)",
            r"(?:\bslower\b(?!\s+(?:attack|onset))|\b(?:lagging|dragging|stretched|decelerated)\b|更慢|减速)",
        ),
        ("timing", r"(?:\b(?:earlier|ahead)\b|提前|更早)", r"(?:\b(?:later|delayed)\b|延迟|延后|更晚)"),
        (
            "stereo_width",
            r"(?:\b(?:wider|more\s+spacious|more\s+stereo)\b|更宽|声场更宽)",
            r"(?:\b(?:narrower|more\s+mono)\b|更窄|声场更窄)",
        ),
        (
            "pan",
            r"(?:\b(?:panned|shifted)\s+(?:to\s+the\s+|further\s+)?right\b|\bfurther\s+right\b|偏右|向右)",
            r"(?:\b(?:panned|shifted)\s+(?:to\s+the\s+|further\s+)?left\b|\bfurther\s+left\b|偏左|向左)",
        ),
        (
            "reverb",
            r"(?:\b(?:wetter|more\s+(?:reverb|reverberant|wet))\b|更湿|混响更多)",
            r"(?:\b(?:drier|less\s+(?:reverb|reverberant)|more\s+dry)\b|更干|混响更少)",
        ),
        (
            "presence",
            r"(?:\b(?:added|entered|inserted|appears?)\b|\bpresent\s+only\s+in\b|新增|加入|出现|多出)",
            r"(?:\b(?:removed|dropped(?:\s+out)?|muted|deleted|absent|missing)\b|移除|消失|静音|删去|缺失)",
        ),
    )
)
_ABSOLUTE_DIMS = _compile_dims(
    (
        (
            "attack",
            r"(?:\b(?:hard|sharp|percussive)\s+(?:strike|attack|onset)\b|硬起音|强起音)",
            r"(?:\b(?:gentle|gradual|soft|smooth)\s+(?:swell|attack|onset)\b"
            r"|\bgradual\s+swell\b|柔和起音|渐强起音)",
        ),
        (
            "loudness",
            r"(?:\b(?:loud|prominent|foreground)\b|响亮|突出)",
            r"(?:\b(?:quiet|subdued)\b|\bsoft\b(?!\s+(?:attack|onset|swell))|轻柔|安静|较轻)",
        ),
        (
            "brightness",
            r"(?:\b(?:bright|crisp|harsh)\b|明亮)",
            r"(?:\b(?:dark|dull|muffled|warm)\b|暗淡|发闷)",
        ),
        ("articulation_length", r"(?:\b(?:staccato|detached)\b|断奏)", r"(?:\b(?:legato|connected)\b|连奏)"),
        (
            "pan",
            r"(?:\bon\s+the\s+right\b|\bright\s+channel\b|右侧)",
            r"(?:\bon\s+the\s+left\b|\bleft\s+channel\b|左侧)",
        ),
        ("reverb", r"(?:\b(?:wet|reverberant)\b|湿润)", r"(?:\bdry\b|干声)"),
    )
)
_DIAG_SIGNED_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("dynamics", "loudness", ("dl_mean", "rms_db")),
    ("balance", "loudness", ("rms_db",)),
    ("pitch", "pitch", ("pitch_cents",)),
    ("attack", "attack", ("rise_diff_db",)),
    ("articulation", "articulation_length", ("rms_db",)),
)


@dataclass(frozen=True)
class _DimAssertion:
    sign: int
    negated: bool


@dataclass(frozen=True)
class _NumericDelta:
    unit: str
    value: float
    negated: bool


@dataclass(frozen=True)
class _ClaimSemantics:
    dims: Mapping[str, _DimAssertion]
    ambiguous_dims: frozenset[str]
    deltas: Mapping[str, _NumericDelta]
    explicit_identity: bool


def _direction_orientation_info(text: str) -> tuple[int, bool]:
    """Return (sign, explicit_identity): +1 for B-vs-A, -1 for A-vs-B."""
    if _CMP_A_VS_B_RE.search(text):
        return -1, True
    if _CMP_B_VS_A_RE.search(text):
        return 1, True
    has_a, has_b = bool(_SUBJ_A_RE.search(text)), bool(_SUBJ_B_RE.search(text))
    if has_a != has_b:
        return (-1 if has_a else 1), True
    return 1, False


def _merge_dim_assertions(items: set[_DimAssertion]) -> _DimAssertion | None:
    if len(items) == 1:
        return next(iter(items))
    if len(items) == 2:
        a, b = tuple(items)
        if a.negated != b.negated and a.sign == -b.sign:
            return b if a.negated else a
    return None


def _delta_unit_info(unit: str) -> tuple[str, float]:
    if unit == "db":
        return "loudness", 3.0
    if unit == "cents":
        return "pitch", 25.0
    if unit == "st":
        return "pitch", 1.0
    if unit == "ms":
        return "timing", 30.0
    return "pitch", 20.0


def _magnitudes_compatible(unit: str, v1: float, v2: float) -> bool:
    _, abs_tol = _delta_unit_info(unit)
    return abs(v1 - v2) <= max(abs_tol, 0.5 * max(abs(v1), abs(v2)))


def _extract_claim_semantics(text: str, *, include_absolute: bool = False) -> _ClaimSemantics:
    """Extract canonical per-dimension polarity and signed numeric deltas (B relative to A)."""
    full_orient, any_explicit = _direction_orientation_info(text)
    clauses = [c for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()] or [text]
    tables = (*_DIRECTION_DIMS, *_ABSOLUTE_DIMS) if include_absolute else _DIRECTION_DIMS
    raw_dims: dict[str, set[_DimAssertion]] = {}
    deltas: dict[str, _NumericDelta] = {}
    ambiguous: set[str] = set()

    for clause in clauses:
        c_orient, c_explicit = _direction_orientation_info(clause)
        orient = c_orient if c_explicit else full_orient
        any_explicit = any_explicit or c_explicit
        for dim, pos_re, neg_re in tables:
            for pat, base_sign in ((pos_re, 1), (neg_re, -1)):
                for m in pat.finditer(clause):
                    negated = bool(_NEG_PREFIX_RE.search(clause[max(0, m.start() - 28) : m.start()]))
                    raw_dims.setdefault(dim, set()).add(_DimAssertion(base_sign * orient, negated))
        for dm in _DELTA_SIGN_RE.finditer(clause):
            mag = float(dm.group(2))
            if mag <= 0.0:
                continue
            low = dm.group(3).lower()
            unit = "cents" if low.startswith("cent") else low
            negated = bool(_NEG_PREFIX_RE.search(clause[max(0, dm.start() - 28) : dm.start()]))
            val = (mag if dm.group(1) == "+" else -mag) * orient
            prev = deltas.get(unit)
            if prev is None:
                deltas[unit] = _NumericDelta(unit, val, negated)
            elif prev.value * val < 0 or prev.negated != negated:
                ambiguous.add(_delta_unit_info(unit)[0])
                deltas.pop(unit, None)

    dims: dict[str, _DimAssertion] = {}
    for dim, items in raw_dims.items():
        merged = _merge_dim_assertions(items)
        if merged is None:
            ambiguous.add(dim)
        else:
            dims[dim] = merged
    return _ClaimSemantics(dims, frozenset(ambiguous), deltas, any_explicit)


def extract_text_dimensions(
    text: str, *, include_absolute: bool = False
) -> tuple[dict[str, tuple[int, bool]], frozenset[str]]:
    """Return canonical (dimension -> (sign, negated), ambiguous_dims) for text."""
    sem = _extract_claim_semantics(text, include_absolute=include_absolute)
    return {dim: (a.sign, a.negated) for dim, a in sem.dims.items()}, sem.ambiguous_dims


def _flip_semantics(sem: _ClaimSemantics) -> _ClaimSemantics:
    if sem.explicit_identity:
        return sem
    return _ClaimSemantics(
        {d: _DimAssertion(-a.sign, a.negated) for d, a in sem.dims.items()},
        sem.ambiguous_dims,
        {u: _NumericDelta(d.unit, -d.value, d.negated) for u, d in sem.deltas.items()},
        False,
    )


def _pair_polarity_status(s1: int, n1: bool, s2: int, n2: bool) -> str:
    if not n1 and not n2:
        return "match" if s1 == s2 else "fail"
    if n1 != n2 and s1 == s2:
        return "fail"
    return "na"


def _compare_semantics(s1: _ClaimSemantics, s2: _ClaimSemantics) -> str:
    """Compare two canonical semantics: pass, fail_opposite, fail_magnitude, fail_dimension, or na."""
    shared_dims = set(s1.dims) & set(s2.dims)
    shared_units = set(s1.deltas) & set(s2.deltas)
    confirmed_dims: set[str] = set()
    confirmed_units: set[str] = set()
    has_unconfirmed = False
    cross_linked = False

    for dim in shared_dims:
        a1, a2 = s1.dims[dim], s2.dims[dim]
        st = _pair_polarity_status(a1.sign, a1.negated, a2.sign, a2.negated)
        if st == "fail":
            return "fail_opposite"
        if st == "match":
            confirmed_dims.add(dim)
        else:
            has_unconfirmed = True

    for unit in shared_units:
        d1, d2 = s1.deltas[unit], s2.deltas[unit]
        st = _pair_polarity_status(
            1 if d1.value > 0 else -1, d1.negated, 1 if d2.value > 0 else -1, d2.negated
        )
        if st == "fail":
            return "fail_opposite"
        if st == "match":
            if not _magnitudes_compatible(unit, d1.value, d2.value):
                return "fail_magnitude"
            confirmed_units.add(unit)
        else:
            has_unconfirmed = True

    for deltas_src, dims_dst, record_set, record_unit in (
        (s1.deltas, s2.dims, confirmed_units, True),
        (s2.deltas, s1.dims, confirmed_dims, False),
    ):
        for unit, d in deltas_src.items():
            u_dim = _delta_unit_info(unit)[0]
            if u_dim not in dims_dst:
                continue
            a = dims_dst[u_dim]
            cross_linked = True
            st = _pair_polarity_status(1 if d.value > 0 else -1, d.negated, a.sign, a.negated)
            if st == "fail":
                return "fail_opposite"
            if st == "match":
                record_set.add(unit if record_unit else u_dim)
            else:
                has_unconfirmed = True

    if (not s1.dims and not s1.deltas) or (not s2.dims and not s2.deltas):
        return "na"
    if not shared_dims and not shared_units and not cross_linked:
        return "fail_dimension"
    if has_unconfirmed or s1.ambiguous_dims:
        return "na"
    if s1.dims:
        return "pass" if all(d in confirmed_dims for d in s1.dims) else "na"
    return "pass" if all(u in confirmed_units for u in s1.deltas) else "na"


def _voices_compatible(v1: str | None, v2: str | None) -> bool:
    if not v1 or not v2:
        return True
    a, b = v1.strip().lower(), v2.strip().lower()
    return a == b or a in b or b in a


def _claims_overlap_compatible(c1: Claim, c2: Claim, tolerance_s: float) -> bool:
    overlapping = [
        (loc, oloc)
        for loc in c1.loci
        for oloc in c2.loci
        if loc.input == oloc.input
        and _overlaps(loc.start, loc.end, oloc.start - tolerance_s, oloc.end + tolerance_s) > 0
    ]
    return bool(overlapping) and any(_voices_compatible(loc.voice, oloc.voice) for loc, oloc in overlapping)


def _order_check_outcome(
    *,
    found_opposite: bool,
    found_magnitude: bool,
    found_pass: bool,
    found_na: bool,
    found_dimension: bool,
) -> Check:
    if found_opposite:
        return Check(ORDER_CHECK, "fail", "counterbalanced run states opposite direction")
    if found_magnitude:
        return Check(ORDER_CHECK, "fail", "counterbalanced run states incompatible magnitude")
    if found_pass:
        return Check(ORDER_CHECK, "pass", "matching differs-claim in counterbalanced run")
    if found_na:
        return Check(ORDER_CHECK, "n/a", "time and aspect match in counterbalanced run; direction unchecked")
    if found_dimension:
        return Check(ORDER_CHECK, "fail", "counterbalanced run describes a different physical dimension")
    return Check(ORDER_CHECK, "fail", "no matching differs-claim in counterbalanced run")


def apply_order_check(
    first: Sequence[Claim],
    second: Sequence[Claim],
    tolerance_s: float = DIFFERENCE_TOLERANCE_S,
    *,
    second_inverted: bool = False,
) -> tuple[tuple[Claim, ...], tuple[Claim, ...]]:
    """Verify counterbalanced differs-claims by aspect, time, voice, dimension, and canonical direction."""
    sem_first = [_extract_claim_semantics(c.text) for c in first]
    sem_second = [
        _flip_semantics(_extract_claim_semantics(c.text))
        if second_inverted
        else _extract_claim_semantics(c.text)
        for c in second
    ]

    def stable(
        idx: int,
        own: Sequence[Claim],
        own_sems: Sequence[_ClaimSemantics],
        others: Sequence[Claim],
        other_sems: Sequence[_ClaimSemantics],
    ) -> Check | None:
        claim = own[idx]
        if claim.relation != "differs":
            return None
        s1 = own_sems[idx]
        flags = [False, False, False, False, False]  # opp, mag, pass, na, dim
        for j, peer in enumerate(own):
            if (
                j != idx
                and peer.relation == "differs"
                and peer.aspect == claim.aspect
                and _claims_overlap_compatible(claim, peer, tolerance_s)
            ):
                cmp_p = _compare_semantics(s1, own_sems[j])
                if cmp_p == "fail_opposite":
                    flags[0] = True
                elif cmp_p == "fail_magnitude":
                    flags[1] = True
        for j, other in enumerate(others):
            if other.relation != "differs" or other.aspect != claim.aspect:
                continue
            if not _claims_overlap_compatible(claim, other, tolerance_s):
                continue
            cmp = _compare_semantics(s1, other_sems[j])
            if cmp == "fail_opposite":
                flags[0] = True
            elif cmp == "fail_magnitude":
                flags[1] = True
            elif cmp == "pass":
                flags[2] = True
            elif cmp == "fail_dimension":
                flags[4] = True
            else:
                flags[3] = True
        return _order_check_outcome(
            found_opposite=flags[0],
            found_magnitude=flags[1],
            found_pass=flags[2],
            found_na=flags[3],
            found_dimension=flags[4],
        )

    return (
        tuple(
            _with_check(c, chk) if (chk := stable(i, first, sem_first, second, sem_second)) is not None else c
            for i, c in enumerate(first)
        ),
        tuple(
            _with_check(c, chk) if (chk := stable(i, second, sem_second, first, sem_first)) is not None else c
            for i, c in enumerate(second)
        ),
    )


@dataclass(frozen=True)
class _DiagFact:
    only_in: str | None
    position: str | None
    orig_aspect: str
    dim: str | None
    value: float | None
    value_range: tuple[float, float] | None
    layout_owner: str | None
    fallback_sem: _ClaimSemantics


def _float_metric(metrics: Mapping[str, Any], key: str) -> float | None:
    raw = metrics.get(key)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
        return float(raw)
    return None


def _diagnosis_fact(
    claim: Claim,
    diag: Mapping[str, Any] | None,
    *,
    pair: tuple[str, str],
    flip: int,
) -> _DiagFact:
    raw_sem = _extract_claim_semantics(claim.text)
    fallback_sem = _flip_semantics(raw_sem) if flip < 0 else raw_sem
    if not isinstance(diag, Mapping):
        return _DiagFact(None, None, claim.aspect, None, None, None, None, fallback_sem)
    raw_metrics = diag.get("metrics")
    metrics: Mapping[str, Any] = raw_metrics if isinstance(raw_metrics, Mapping) else {}
    raw_owner = diag.get("only_in") or metrics.get("only_in")
    only_in = str(raw_owner) if isinstance(raw_owner, str) and raw_owner else None
    kind = str(diag.get("change_kind") or "")
    raw_pos = diag.get("position") or metrics.get("position")
    position = (
        str(raw_pos)
        if isinstance(raw_pos, str) and raw_pos
        else ("head" if kind == "duration-head" else ("tail" if kind == "duration-tail" else None))
    )
    orig_aspect = str(diag.get("aspect") or claim.aspect)
    if only_in is not None:
        return _DiagFact(only_in, position, orig_aspect, None, None, None, None, fallback_sem)

    dim: str | None = None
    val: float | None = None
    val_range: tuple[float, float] | None = None
    layout_owner: str | None = None
    for spec_kind, spec_dim, keys in _DIAG_SIGNED_SPECS:
        if kind == spec_kind:
            v = next((mv for k in keys if (mv := _float_metric(metrics, k)) is not None), None)
            if v is not None and v != 0.0:
                dim, val = spec_dim, flip * v
            break
    else:
        if kind == "resonance":
            pk, rm = _float_metric(metrics, "peak_ddb"), _float_metric(metrics, "rms_db")
            v = pk if (pk is not None and abs(pk) >= 0.5) else rm
            if v is not None and v != 0.0:
                dim, val = "resonance", flip * v
        elif kind in ("entry", "mute"):
            dim, val = "presence", float(flip if kind == "entry" else -flip)
        elif kind == "time-varying-dynamics":
            lo, hi = _float_metric(metrics, "rms_db_min"), _float_metric(metrics, "rms_db_max")
            if lo is not None and hi is not None:
                dim, val_range = "loudness_range", ((lo, hi) if flip > 0 else (-hi, -lo))
        elif kind == "channel-layout":
            raw_lo = metrics.get("extra_channel_owner")
            layout_owner = pair[0] if raw_lo == "A" else (pair[1] if raw_lo == "B" else None)
    return _DiagFact(None, None, orig_aspect, dim, val, val_range, layout_owner, fallback_sem)


def _compare_diag_facts(
    c1: Claim,
    f1: _DiagFact,
    c2: Claim,
    f2: _DiagFact,
    tolerance_s: float,
) -> str | None:
    if f1.only_in is not None or f2.only_in is not None:
        if f1.only_in is None or f2.only_in is None:
            return None
        if f1.only_in != f2.only_in:
            return "fail_opposite" if (f1.position is not None and f1.position == f2.position) else None
        if f1.position is not None and f2.position is not None and f1.position != f2.position:
            return None
        owner_overlap = any(
            loc.input == f1.only_in
            and oloc.input == f2.only_in
            and _overlaps(loc.start, loc.end, oloc.start - tolerance_s, oloc.end + tolerance_s) > 0
            for loc in c1.loci
            for oloc in c2.loci
        )
        return "pass" if owner_overlap else None
    if c1.aspect != c2.aspect and f1.orig_aspect != f2.orig_aspect:
        return None
    if not _claims_overlap_compatible(c1, c2, tolerance_s):
        return None
    if f1.layout_owner is not None and f2.layout_owner is not None:
        return "pass" if f1.layout_owner == f2.layout_owner else "fail_opposite"
    if f1.dim == "loudness_range" and f2.dim == "loudness_range" and f1.value_range and f2.value_range:
        lo1, hi1 = f1.value_range
        lo2, hi2 = f2.value_range
        return "fail_opposite" if ((hi1 < 0 and lo2 > 0) or (lo1 > 0 and hi2 < 0)) else "pass"
    if f1.dim is not None and f2.dim is not None:
        if f1.dim != f2.dim:
            return "fail_dimension"
        if f1.value is not None and f2.value is not None:
            return "pass" if f1.value * f2.value > 0 else "fail_opposite"
    return _compare_semantics(f1.fallback_sem, f2.fallback_sem)


def apply_measurement_order_check(
    first: Sequence[Claim],
    second: Sequence[Claim],
    *,
    first_diagnoses: Mapping[str, Mapping[str, Any]],
    second_diagnoses: Mapping[str, Mapping[str, Any]],
    first_pair: tuple[str, str] = ("A", "B"),
    second_pair: tuple[str, str] = ("B", "A"),
    tolerance_s: float = DIFFERENCE_TOLERANCE_S,
) -> tuple[tuple[Claim, ...], tuple[Claim, ...]]:
    """Verify deterministic counterbalanced diagnoses using structured owner, timebase, and signed metrics."""
    flip_second = -1 if second_pair == (first_pair[1], first_pair[0]) else 1
    facts_first = [_diagnosis_fact(c, first_diagnoses.get(c.id), pair=first_pair, flip=1) for c in first]
    facts_second = [
        _diagnosis_fact(c, second_diagnoses.get(c.id), pair=second_pair, flip=flip_second) for c in second
    ]

    def check_one(
        claim: Claim,
        fact: _DiagFact,
        others: Sequence[Claim],
        other_facts: Sequence[_DiagFact],
    ) -> Check | None:
        if claim.relation != "differs":
            return None
        flags = [False, False, False, False]  # opp, pass, na, dim
        for other, ofact in zip(others, other_facts, strict=True):
            if other.relation != "differs":
                continue
            cmp = _compare_diag_facts(claim, fact, other, ofact, tolerance_s)
            if cmp is None:
                continue
            if cmp == "fail_opposite":
                flags[0] = True
            elif cmp == "pass":
                flags[1] = True
            elif cmp == "fail_dimension":
                flags[3] = True
            else:
                flags[2] = True
        return _order_check_outcome(
            found_opposite=flags[0],
            found_magnitude=False,
            found_pass=flags[1],
            found_na=flags[2],
            found_dimension=flags[3],
        )

    return (
        tuple(
            _with_check(c, chk) if (chk := check_one(c, f, second, facts_second)) is not None else c
            for c, f in zip(first, facts_first, strict=True)
        ),
        tuple(
            _with_check(c, chk) if (chk := check_one(c, f, first, facts_first)) is not None else c
            for c, f in zip(second, facts_second, strict=True)
        ),
    )


def filter_order_consistent(
    claims: Sequence[Claim],
) -> tuple[tuple[Claim, ...], tuple[Claim, ...]]:
    """Hard-intercept model differs-claims that failed order-consistency."""
    kept: list[Claim] = []
    intercepted: list[Claim] = []
    for claim in claims:
        failed_order = (
            claim.origin == "model"
            and claim.relation == "differs"
            and any(c.name == ORDER_CHECK and c.result == "fail" for c in claim.checks)
        )
        if failed_order:
            intercepted.append(claim)
        else:
            kept.append(claim)
    return tuple(kept), tuple(intercepted)


def apply_mushra_screen(
    claims: Sequence[Claim],
    *,
    hidden_ref_ok: bool,
    hidden_anchor_ok: bool,
    detail: str,
    measurement_id: str | None = None,
) -> tuple[tuple[Claim, ...], tuple[Claim, ...]]:
    """Hard-intercept model claims when MUSHRA hidden-reference or anchor screening fails."""
    passed = hidden_ref_ok and hidden_anchor_ok
    result = "pass" if passed else "fail"
    screen = Check(MUSHRA_CHECK, result, detail, measurement_id)
    kept: list[Claim] = []
    intercepted: list[Claim] = []
    for claim in claims:
        if claim.origin != "model":
            kept.append(claim)
            continue
        tagged = _with_check(claim, screen)
        if passed:
            kept.append(tagged)
        else:
            intercepted.append(tagged)
    return tuple(kept), tuple(intercepted)


def fuse_log_odds(dsp_logit: float, decision_prob: float, *, weight: float = 1.0) -> float:
    """Bayesian log-odds fusion of a DSP logit with a calibrated Decision-1 probability."""
    raw_p = float(decision_prob)
    raw_l = float(dsp_logit)
    p = min(max(raw_p if math.isfinite(raw_p) else 0.5, 0.01), 0.99)
    base_l = raw_l if math.isfinite(raw_l) else 0.0
    logit = base_l + float(weight) * math.log(p / (1.0 - p))
    clipped = min(max(logit, -30.0), 30.0)
    return 1.0 / (1.0 + math.exp(-clipped))


def conformal_select(
    probs: Mapping[str, float],
    *,
    min_confidence: float = 0.58,
    min_margin: float = 0.20,
    default: str = "unclear",
) -> tuple[str, float, float, bool]:
    """Selective prediction over calibrated probabilities; abstains to `default` below threshold."""
    if not probs:
        return default, 0.0, 0.0, False
    ranked = sorted(probs.items(), key=lambda kv: (-float(kv[1]), kv[0]))
    top_label, top_prob = ranked[0][0], float(ranked[0][1])
    second_prob = float(ranked[1][1]) if len(ranked) > 1 else 0.0
    margin = round(top_prob - second_prob, 9)
    accepted = top_prob + 1e-12 >= min_confidence and margin >= min_margin
    return (top_label if accepted else default), round(top_prob, 4), round(margin, 4), accepted


def apply_atomic_checks(
    claims: Sequence[Claim],
    scores: Mapping[str, Mapping[str, float]],
    *,
    support_threshold: float = 0.35,
    symmetry_tol: float = 0.25,
    context_margin: float = 0.20,
) -> tuple[tuple[Claim, ...], tuple[str, ...]]:
    """Attach orthogonal Decision-1 atomic checks, A<->B symmetry, and dual-channel context attribution."""
    out: list[Claim] = []
    notes: list[str] = []
    for claim in claims:
        if claim.origin != "model" or claim.id not in scores:
            out.append(claim)
            continue
        entry = scores[claim.id]
        raw_audio = entry.get("p_audio")
        if raw_audio is None or not math.isfinite(float(raw_audio)):
            chk_tuple = (*claim.checks, Check(ATOMIC_CHECK, "n/a", "decision-1 p_audio unavailable"))
            out.append(replace(claim, checks=chk_tuple, status=derive_status(claim.loci, chk_tuple)))
            continue
        p_audio = float(raw_audio)
        checks = list(claim.checks)
        basis = claim.basis
        p_text = entry.get("p_text_only")
        if p_text is not None and basis != "context":
            pt = float(p_text)
            if p_audio < support_threshold and (pt - p_audio) >= context_margin:
                basis = "context"
                checks.append(
                    Check(
                        CONTEXT_CHECK,
                        "fail",
                        f"context-only support (audio={p_audio:.2f}, text={pt:.2f})",
                    )
                )
                notes.append(f"{claim.id}: basis downgraded to context (audio={p_audio:.2f}, text={pt:.2f})")
            else:
                checks.append(
                    Check(
                        CONTEXT_CHECK,
                        "pass",
                        f"audio support retained (audio={p_audio:.2f}, text={pt:.2f})",
                    )
                )
        p_swap = entry.get("p_swap")
        sym_ok = True
        sym_detail = ""
        if p_swap is not None:
            ps = float(p_swap)
            delta = abs(p_audio - ps)
            sym_ok = delta <= symmetry_tol
            sym_detail = f", swap={ps:.2f}, |delta|={delta:.2f}"
        passed = p_audio >= support_threshold and sym_ok
        checks.append(
            Check(
                ATOMIC_CHECK,
                "pass" if passed else "fail",
                f"decision-1 p_audio={p_audio:.2f}{sym_detail}",
            )
        )
        conf = (
            "high" if (passed and p_audio >= 0.78) else ("medium" if (passed and p_audio >= 0.50) else "low")
        )
        chk_tuple = tuple(checks)
        out.append(
            replace(
                claim,
                basis=basis,
                confidence=conf,
                checks=chk_tuple,
                status=derive_status(claim.loci, chk_tuple),
            )
        )
    return tuple(out), tuple(notes)


def evaluate_multi_anchor_mushra(
    span_scores: Sequence[Mapping[str, Mapping[str, float]]],
) -> tuple[bool, float, str]:
    """Statistical multi-anchor MUSHRA screen across independent spans (exact permutation null rate)."""
    if not span_scores:
        return False, 1.0, "no MUSHRA anchor spans evaluated"
    p_null = 1.0
    span_ok = 0
    details: list[str] = []
    for idx, scores in enumerate(span_scores):
        k = len(scores)
        if k < 4 or "ref" not in scores or "hp_1800" not in scores:
            return False, 1.0, f"span {idx}: incomplete anchor set (k={k})"
        fids = {name: float(vals.get("fidelity", 0.0)) for name, vals in scores.items()}
        ref_fid = fids["ref"]
        hp_fid = fids["hp_1800"]
        ref_top = all(ref_fid > val for name, val in fids.items() if name != "ref")
        hp_bot = all(hp_fid < val for name, val in fids.items() if name != "hp_1800")
        p_null *= 1.0 / (k * (k - 1))
        ok = ref_top and hp_bot
        if ok:
            span_ok += 1
        details.append(f"s{idx}:ref={ref_fid:.2f}/hp={hp_fid:.2f}/{'ok' if ok else 'fail'}")
    passed = span_ok == len(span_scores)
    return (
        passed,
        round(p_null, 6),
        f"multi-anchor MUSHRA {span_ok}/{len(span_scores)} (p_null={p_null:.4f}; {'; '.join(details)})",
    )


def stl_robustness(
    windows: Sequence[tuple[float, float, float]],
    start: float,
    end: float,
    threshold: float,
    *,
    upper_bound: bool = True,
) -> dict[str, Any]:
    """Signal Temporal Logic quantitative robustness for G_[start, end](v <= threshold or v >= threshold)."""
    if end < start or start < 0:
        raise ContractError("STL monitor interval must satisfy 0 <= start <= end")
    overlapping = [
        (w_start, w_end, val)
        for w_start, w_end, val in windows
        if w_end >= start and w_start <= end and (w_end > start or start == end)
    ]
    if not overlapping:
        return {
            "satisfied": False,
            "robustness": None,
            "worst_t": None,
            "worst_value": None,
            "samples": 0,
        }
    margins = [
        ((threshold - val) if upper_bound else (val - threshold), w_start, val)
        for w_start, _, val in overlapping
    ]
    worst_margin, worst_t, worst_val = min(margins, key=lambda item: item[0])
    satisfied = worst_margin >= 0.0
    rounded_margin = round(worst_margin, 3)
    if not satisfied and rounded_margin >= 0.0:
        rounded_margin = -0.001
    elif rounded_margin == 0.0:
        rounded_margin = 0.0
    return {
        "satisfied": satisfied,
        "robustness": rounded_margin,
        "worst_t": round(worst_t, 3),
        "worst_value": round(worst_val, 3),
        "samples": len(overlapping),
    }


def _round_floats(value: object) -> object:
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, Mapping):
        return {k: _round_floats(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_floats(v) for v in value]
    return value


_OMIT_IF_NONE: tuple[tuple[type, str], ...] = (
    (Locus, "voice"),
    (BriefLocus, "voice"),
    (Check, "measurement"),
)


def _positive_ndigits(value: float, base: int = 3) -> int | None:
    for ndigits in range(base, 10):
        if round(value, ndigits) > 0.0:
            return ndigits
    return None


def _round_positive(value: float, base: int = 3) -> float:
    if value <= 0.0:
        return round(value, base)
    ndigits = _positive_ndigits(value, base)
    return round(value, ndigits) if ndigits is not None else value


def _round_strict_span(start: float, end: float, base: int = 3) -> tuple[float, float]:
    if end <= start:
        return round(start, base), round(end, base)
    for ndigits in range(base, 10):
        rs, re_ = round(start, ndigits), round(end, ndigits)
        if re_ > rs:
            return rs, re_
    return start, end


def _encode_value(value: object) -> object:
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, (tuple, list)):
        return [_encode_value(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _encode_value(v) for k, v in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return _encode_record(value)
    return value


def _encode_record(obj: object) -> dict[str, Any]:
    cls = type(obj)
    span_override: tuple[float, float] | None = None
    if isinstance(obj, (Focus, Locus, BriefLocus)) and obj.end > obj.start:
        span_override = _round_strict_span(obj.start, obj.end)
    out: dict[str, Any] = {}
    for field in fields(cast(Any, type(obj))):
        value = getattr(obj, field.name)
        if value is None and (cls, field.name) in _OMIT_IF_NONE:
            continue
        if span_override is not None and field.name == "start":
            out[field.name] = span_override[0]
        elif span_override is not None and field.name == "end":
            out[field.name] = span_override[1]
        elif (
            isinstance(obj, (Transport, AudioFormat))
            and field.name == "duration_s"
            and isinstance(value, float)
        ):
            out[field.name] = _round_positive(value)
        elif (
            isinstance(obj, Transport)
            and field.name == "offset_s"
            and isinstance(value, float)
            and 0.0 < obj.duration_s < 0.001
        ):
            nd = _positive_ndigits(obj.duration_s)
            out[field.name] = round(value, nd) if nd is not None else value
        else:
            out[field.name] = _encode_value(value)
    return out


def to_json(evidence: Evidence) -> dict[str, Any]:
    """Serialize an Evidence to a deterministic dict (key order fixed, seconds 3dp)."""
    return _encode_record(evidence)


def _need(cond: bool, message: str) -> None:
    if not cond:
        raise ContractError(message)


def _need_type(value: object, typ: type | tuple[type, ...], field_name: str) -> Any:
    name = typ.__name__ if isinstance(typ, type) else "|".join(t.__name__ for t in typ)
    _need(isinstance(value, typ), f"{field_name}: expected {name}, got {type(value).__name__}")
    return value


def _decode_record(cls: type, raw: object, fname: str) -> Any:
    d = _need_type(raw, dict, fname)
    hints = get_type_hints(cls)
    unknown = sorted(set(d) - set(hints))
    _need(not unknown, f"{fname}: unknown keys {unknown}")
    defaults = {f.name: f.default for f in fields(cls) if f.default is not MISSING}
    kwargs = {
        name: (
            defaults[name]
            if name not in d and name in defaults
            else _decode_value(tp, d.get(name), f"{fname}.{name}")
        )
        for name, tp in hints.items()
    }
    return cls(**kwargs)


def _decode_value(tp: object, value: object, fname: str) -> Any:
    if tp is Any:
        return value
    origin = get_origin(tp)
    if isinstance(tp, UnionType) or origin is Union:
        args = [a for a in get_args(tp) if a is not type(None)]
        if value is None:
            return None
        _need(len(args) == 1, f"{fname}: unsupported union {tp}")
        return _decode_value(args[0], value, fname)
    if isinstance(tp, type) and is_dataclass(tp):
        return _decode_record(tp, value, fname)
    if tp is str:
        return _need_type(value, str, fname)
    if tp is bool:
        return _need_type(value, bool, fname)
    if tp is int:
        return int(_need_type(value, int, fname))
    if tp is float:
        return float(_need_type(value, (int, float), fname))
    if origin is tuple:
        elem = get_args(tp)[0]
        return tuple(_decode_value(elem, item, fname) for item in _need_type(value, list, fname))
    if origin in (Mapping, dict):
        d = _need_type(value, dict, fname)
        map_args = get_args(tp)
        value_type = map_args[1] if len(map_args) == 2 else Any
        return {str(k): _decode_value(value_type, v, f"{fname}.{k}") for k, v in d.items()}
    _need(False, f"{fname}: unsupported field type {tp!r}")
    return None


def from_json(data: object) -> Evidence:
    """Parse a serialized evidence dict; ContractError on any contract violation."""
    d = _need_type(data, dict, "evidence")
    _need(d.get("schema") == SCHEMA, f"schema must be {SCHEMA!r}")
    _need(d.get("version") == VERSION, f"version must be {VERSION}")
    result: Evidence = _decode_record(Evidence, d, "evidence")
    return result


def dumps(evidence: Evidence) -> str:
    return json.dumps(to_json(evidence), indent=2, ensure_ascii=False)
