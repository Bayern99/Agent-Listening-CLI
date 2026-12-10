"""Task orchestration: the five listening tasks plus identify and check."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_listening import __version__, audio, evidence, gemini, prompts
from agent_listening.evidence import (
    SCHEMA,
    VERSION,
    Assessment,
    Brief,
    BriefLocus,
    ClipInfo,
    ContextFile,
    ErrorBody,
    Evidence,
    Focus,
    Goal,
    Input,
    Measurement,
    Producer,
    Protection,
    Request,
    Tool,
)

TOOL = Tool(name="agent-listening", version=__version__)

SC_EXTS = frozenset({".scd", ".sc"})
SCORE_EXTS = frozenset({".musicxml", ".xml", ".krn", ".abc", ".mei"})
MEASURE_KINDS = ("level", "spectrum", "stereo", "onsets")

LIM_MONO = "MODEL_INPUT_MONO"
LIM_RESOLUTION = "MODEL_INPUT_REDUCED_RESOLUTION"
LIM_TIME = "MODEL_TIME_APPROXIMATE"
LIM_CONTEXT = "CONTEXT_SUPPLIED"
LIM_DIFF_UNAVAILABLE = "DIFFERENCE_CHECK_UNAVAILABLE"
LIM_DRY_RUN = "DRY_RUN_NO_MODEL_CALL"
LIM_FOLLOW_UP = "MEASUREMENT_GUIDED_FOLLOW_UP"
LIM_GOAL_BLIND = "GOAL_BLIND_LISTENING"
LIM_DETERMINISTIC = "DETERMINISTIC_PRE_SCREEN_NO_MODEL_CALL"
LIM_ORDER_INTERCEPTED = "ORDER_INCONSISTENT_INTERCEPTED"
LIM_MUSHRA_FAILED = "MUSHRA_CALIBRATION_FAILED"
LIM_DECISION_PRE = "DECISION_PRE_ACTIVE_PERCEPTION"
LIM_DECISION_POST = "DECISION_POST_ATOMIC_CHECK"
LIM_CONFORMAL_SELECTIVE = "CONFORMAL_SELECTIVE_PREDICTION"
LIM_WIRE_TRANSPORT = "WIRE_MONO_COMPRESSED_TRANSPORT"
LIM_HYBRID_LOCAL = "HYBRID_LOCAL_ACCEPTED"
LIM_HYBRID_ESCALATED = "HYBRID_CLOUD_ESCALATED"
LIM_SCHEMA_UNCONSTRAINED = "MODEL_SCHEMA_UNCONSTRAINED"
LIM_TIER05 = "TIER05_NEURAL_SYMBOLIC_SIDECAR"
LIM_VISUAL_PROBE = "VISUAL_PROBE_ATTACHED"
LIM_VISUAL_TRUNCATED = "VISUAL_PROBE_TRUNCATED"
LIM_VISUAL_ONLY_INTERCEPTED = "VISUAL_ONLY_CLAIM_INTERCEPTED"
LIM_HOST_DEFERRED = "HOST_MULTIMODAL_DEFERRED"
LIM_HEARING_UNCONFIRMED = "HEARING_UNCONFIRMED_WITHHELD"
PROBE_MODES = ("auto", "always", "never")
VISUAL_PROBE_MODES = ("auto", "always", "never")
PRESETS = ("cloud", "local", "hybrid", "max", "host")
OPENAI_AUDIO_MODES = ("auto", "input_audio", "audio_url")
_HYBRID_ATOMIC_MIN_PASS_RATE = 0.50
_LETTER_ANS_RE = re.compile(r"^\s*([A-D])\b")

_CONFORMAL_ASK_CONF = 0.60
_CONFORMAL_ASK_MARGIN = 0.35
_CONFORMAL_REVIEW_FLAG_CONF = 0.60
_CONFORMAL_REVIEW_FLAG_MARGIN = 0.15
_ATOMIC_SUPPORT_PROB = 0.35
_ATOMIC_SYMMETRY_TOL = 0.25
_ATOMIC_CONTEXT_MARGIN = 0.20
_OPTION_RE = re.compile(r"\b([A-D])\.\s+")
_TIMESTAMP_HINT_RE = re.compile(r"\b\d+:\d{2}\b")
_FORM_TIMELINE_RE = re.compile(
    r"\b(return|theme|entries|opening|ending|how many times|fugue|form|fullest|when does|at what time)\b",
    re.IGNORECASE,
)
_STRUCTURAL_CHOICE_RE = re.compile(
    r"\b(texture|counterpoint|imitative|fugue|canon|form|how many|count|voices|entries|return|theme)\b",
    re.IGNORECASE,
)
_BAND_HINT_WORDS = (
    "highest",
    "lowest",
    "instrument",
    "voice",
    "line",
    "articulation",
    "detached",
    "short",
    "staccato",
)
_VISUAL_HINT_WORDS: tuple[str, ...] = (
    "mask",
    "cover",
    "follow",
    "separate",
    "bass",
    "sub",
    "beat",
    "waver",
    "ring",
    "boom",
    "reson",
    "harsh",
    "dull",
    "bright",
    "balance",
    "staccato",
    "detached",
    "legato",
    "articulation",
    "vibrato",
    "tuning",
    "drift",
    "entry",
    "highest",
    "lowest",
    "voice",
    "line",
)


class UsageError(Exception):
    """Bad caller input; maps to exit code 2."""


def validate_http_url(url: str, label: str = "URL") -> str:
    """Validate an http:// or https:// URL; raises UsageError on bad input."""
    try:
        return gemini.validate_http_url(url, label=label)
    except gemini.ProviderError as exc:
        raise UsageError(exc.message) from exc


@dataclass(frozen=True)
class Options:
    model: str = "gemini-4-hydrogen"
    thinking: str = "low"
    cache_dir: Path | str = "~/.cache/agent-listening"
    dry_run: bool = False
    executable: str = "gemini-api"
    preset: str = "cloud"
    endpoint: str | None = None
    api_key_env: str | None = None
    openai_audio_mode: str = "auto"
    cloud_model: str = "gemini-4-hydrogen"
    sidecar: str | None = None
    visual_probe: str = "auto"

    def __post_init__(self) -> None:
        if self.thinking not in evidence.THINKING_LEVELS:
            raise UsageError(f"thinking must be one of {evidence.THINKING_LEVELS}")
        if self.preset not in PRESETS:
            raise UsageError(f"preset must be one of {PRESETS}")
        if self.openai_audio_mode not in OPENAI_AUDIO_MODES:
            raise UsageError(f"openai_audio_mode must be one of {OPENAI_AUDIO_MODES}")
        if self.visual_probe not in VISUAL_PROBE_MODES:
            raise UsageError(f"visual_probe must be one of {VISUAL_PROBE_MODES}")
        if self.endpoint is not None and self.endpoint.strip():
            validate_http_url(self.endpoint, "--endpoint")
        if self.sidecar is not None and self.sidecar.strip():
            validate_http_url(self.sidecar, "--sidecar")
        if self.preset == "local" and not (self.endpoint or "").strip() and not (self.sidecar or "").strip():
            raise UsageError("preset 'local' requires --endpoint or --sidecar")
        expanded = Path(os.path.expandvars(str(self.cache_dir))).expanduser()
        object.__setattr__(self, "cache_dir", expanded)


def _decisions_enabled(options: Options) -> bool:
    if options.dry_run or options.preset in ("local", "host"):
        return False
    return gemini.decisions_available(options.executable)


def _use_openai_primary(options: Options) -> bool:
    if not (options.endpoint or "").strip():
        return False
    return options.preset in ("local", "hybrid", "max")


def _use_hybrid_cascade(options: Options) -> bool:
    return options.preset == "hybrid" and bool((options.endpoint or "").strip())


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _contexts(paths: Sequence[str]) -> tuple[tuple[ContextFile, ...], tuple[prompts.ContextView, ...]]:
    files = []
    views = []
    for index, raw in enumerate(paths):
        p = Path(raw)
        data = p.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise UsageError(f"context file is not UTF-8 text: {p}") from exc
        suffix = p.suffix.lower()
        kind = "sc-source" if suffix in SC_EXTS else "score" if suffix in SCORE_EXTS else "notes"
        label = f"S{index + 1}"
        files.append(
            ContextFile(
                label=label, kind=kind, path=str(p), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)
            )
        )
        views.append(prompts.ContextView(label=label, kind=kind, text=text))
    return tuple(files), tuple(views)


def _renumber(measurements: Sequence[Measurement]) -> tuple[Measurement, ...]:
    return tuple(replace(m, id=f"m{i + 1}") for i, m in enumerate(measurements))


def _remap_measurement_refs(claim: evidence.Claim, id_map: Mapping[str, str]) -> evidence.Claim:
    if not any(c.measurement in id_map for c in claim.checks):
        return claim
    checks = tuple(
        replace(c, measurement=id_map[c.measurement])
        if c.measurement is not None and c.measurement in id_map
        else c
        for c in claim.checks
    )
    return replace(claim, checks=checks)


def _clip_info(inp: Input, tr: evidence.Transport) -> ClipInfo:
    return ClipInfo(
        label=inp.label,
        input=inp.label,
        offset_s=tr.offset_s,
        duration_s=tr.duration_s,
        input_duration_s=inp.format.duration_s,
    )


def _clip_view(inp: Input, tr: evidence.Transport) -> prompts.ClipView:
    return prompts.ClipView(
        label=inp.label,
        role=inp.role,
        duration_s=tr.duration_s,
        offset_s=tr.offset_s,
        source_duration_s=inp.format.duration_s,
        channels=tr.channels,
    )


def _derived_clip(
    label: str,
    inp: Input,
    tr: evidence.Transport,
    *,
    note: str | None = None,
    role: str | None = None,
    time_scale: float = 1.0,
) -> tuple[prompts.ClipView, evidence.Transport, ClipInfo]:
    view = prompts.ClipView(
        label=label,
        role=inp.role if role is None else role,
        duration_s=tr.duration_s,
        offset_s=tr.offset_s,
        source_duration_s=inp.format.duration_s,
        channels=tr.channels,
        note=note,
    )
    info = ClipInfo(
        label, inp.label, tr.offset_s, tr.duration_s, inp.format.duration_s, time_scale=time_scale
    )
    return view, tr, info


def _build_prompt_pair(
    task: str,
    clips: Sequence[prompts.ClipView],
    *,
    question: str | None = None,
    contexts: Sequence[prompts.ContextView] = (),
    measurements: Mapping[str, object] | None = None,
    region: tuple[float, float] | None = None,
    mushra_labels: Sequence[str] = (),
    visual_probes: Sequence[prompts.VisualProbeView] = (),
) -> tuple[prompts.ListeningPrompt, prompts.ListeningPrompt | None]:
    built = prompts.build(
        task,
        clips,
        question=question,
        contexts=contexts,
        measurements=measurements,
        region=region,
        mushra_labels=mushra_labels,
        visual_probes=visual_probes,
    )
    if not visual_probes:
        return built, None
    return (
        built,
        prompts.build(
            task,
            clips,
            question=question,
            contexts=contexts,
            measurements=measurements,
            region=region,
            mushra_labels=mushra_labels,
        ),
    )


def _roi_clip_bundle(
    inp: Input,
    transports: Sequence[evidence.Transport],
) -> tuple[list[prompts.ClipView], dict[str, ClipInfo]]:
    views: list[prompts.ClipView] = []
    clips: dict[str, ClipInfo] = {}
    for idx_s, tr in enumerate(transports):
        lbl_s = inp.label if idx_s == 0 else f"ROI_{idx_s + 1}"
        note = None if idx_s == 0 else f"active excerpt {idx_s + 1} of clip A"
        view, _tr, info = _derived_clip(lbl_s, inp, tr, note=note)
        views.append(view)
        clips[lbl_s] = info
    return views, clips


def _roi_spec_spans(
    roi_sp: Sequence[tuple[float, float]],
) -> list[tuple[str, tuple[float, float] | None, str]]:
    return [
        (
            "SPEC_A" if idx_s == 0 else f"SPEC_ROI_{idx_s + 1}",
            sp,
            (
                "lossless dual-resolution log-frequency spectrogram of active excerpt "
                f"{idx_s + 1} (clip {'A' if idx_s == 0 else f'ROI_{idx_s + 1}'})"
            ),
        )
        for idx_s, sp in enumerate(roi_sp)
    ]


def _append_register_bands(
    inp: Input,
    span: tuple[float, float],
    options: Options,
    views: list[prompts.ClipView],
    trs: list[evidence.Transport],
    clips: dict[str, ClipInfo],
    *,
    note_suffix: str,
) -> None:
    try:
        bands = audio.diagnostic_register_bands(inp, span, options.cache_dir, wire=True)
        for lbl, btr in bands.items():
            view, _tr, info = _derived_clip(
                lbl, inp, btr, role="subject", note=f"bandpass-isolated {lbl} {note_suffix}"
            )
            views.append(view)
            trs.append(btr)
            clips[lbl] = info
    except audio.AudioError:
        pass


def _attach_visual_probes(
    probes: Sequence[tuple[prompts.VisualProbeView, Measurement, Path]],
    views: list[prompts.VisualProbeView],
    imgs: list[Path],
    measurements: list[Measurement],
    extra: list[str],
    *,
    unique: bool = False,
) -> None:
    for v_view, v_meas, v_path in probes:
        views.append(v_view)
        imgs.append(v_path)
        if unique:
            _append_unique_measurements(measurements, (v_meas,))
        else:
            measurements.append(v_meas)
        if bool(v_meas.result.get("truncated")):
            cov = v_meas.result.get("coverage_fraction")
            extra.append(
                f"{LIM_VISUAL_TRUNCATED}: coverage={cov}"
                if isinstance(cov, (int, float))
                else LIM_VISUAL_TRUNCATED
            )
    if imgs:
        extra.append(LIM_VISUAL_PROBE)


def _append_band_modulation(
    ev: Evidence,
    inp: Input,
    tr: evidence.Transport,
    focus: tuple[float, float] | None,
) -> Evidence:
    prof_num = next((m for m in ev.measurements if m.kind == "acoustic-profile"), None)
    if prof_num is None:
        return ev
    mod_claim = _band_modulation_claim(
        prof_num,
        inp.label,
        inp.format.duration_s,
        start_s=tr.offset_s,
        end_s=tr.offset_s + tr.duration_s,
        scale="phrase" if focus is not None else "work",
    )
    return replace(ev, claims=(*ev.claims, mod_claim)) if mod_claim is not None else ev


def _direct_choice_evidence(
    *,
    task: str,
    request: Request,
    inputs: Sequence[Input],
    contexts: Sequence[ContextFile],
    transports: Sequence[evidence.Transport],
    measurements: Sequence[Measurement],
    claims: Sequence[evidence.Claim],
    answer: str,
    producer: Producer,
    called_model: bool,
    extra_lims: Sequence[str],
) -> tuple[Evidence, int]:
    return (
        _evidence(
            task=task,
            status="complete",
            request=request,
            inputs=inputs,
            contexts=contexts,
            transports=transports,
            measurements=measurements,
            claims=claims,
            answer=answer,
            summary=claims[0].text if claims else answer,
            producer=producer,
            limitations=_limitations(transports, contexts, inputs, called_model, extra_lims),
        ),
        0,
    )


def _apply_stat_mushra(
    ref_input: Input,
    claims: tuple[evidence.Claim, ...],
    options: Options,
    diff_id: str,
    d_replies: list[gemini.DecisionReply],
    transports: list[evidence.Transport],
    lims: list[str],
) -> tuple[tuple[evidence.Claim, ...], bool]:
    stat_m = _tier1_multi_anchor_mushra(ref_input, options)
    if stat_m is None:
        return claims, True
    m_pass, _p_null, m_detail, m_d_reps, m_trs = stat_m
    d_replies.extend(m_d_reps)
    transports.extend(m_trs)
    updated, m_drop = evidence.apply_mushra_screen(
        claims,
        hidden_ref_ok=m_pass,
        hidden_anchor_ok=m_pass,
        detail=m_detail,
        measurement_id=diff_id,
    )
    if not m_pass:
        lims.append(f"{LIM_MUSHRA_FAILED}: intercepted {len(m_drop)} claims ({m_detail})")
    return updated, m_pass


def _limitations(
    transports: Sequence[evidence.Transport],
    contexts: Sequence[ContextFile],
    inputs: Sequence[Input],
    called_model: bool,
    extra: Sequence[str],
) -> tuple[str, ...]:
    out: list[str] = []
    sources = {i.label: i.path for i in inputs}
    derived = [t for t in transports if sources.get(t.input) != t.path]
    host_deferred = LIM_HOST_DEFERRED in extra
    if not host_deferred and (
        any(t.channels > 1 for t in derived) or (bool(derived) and any(i.format.channels > 1 for i in inputs))
    ):
        out.append(LIM_MONO)
    if any(Path(t.path).suffix.lower() in (".mp3", ".ogg", ".opus") for t in derived):
        out.append(LIM_WIRE_TRANSPORT)
    for inp in inputs:
        if not inp.format.subtype.startswith("PCM") and any(t.input == inp.label for t in derived):
            out.append(f"TRANSPORT_QUANTIZED_TO_PCM24: {inp.label}")
    if called_model:
        out += [LIM_RESOLUTION, LIM_TIME]
    if contexts:
        out.append(LIM_CONTEXT)
    out.extend(extra)
    return tuple(out)


def _run_parallel(fn: Callable[[Any], Any], items: Sequence[Any], max_workers: int = 4) -> list[Any]:
    if len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
        return list(pool.map(fn, items))


def _valid_aspect(raw: object) -> str:
    aspect = str(raw or "other")
    return aspect if aspect in evidence.ASPECTS else "other"


def _clip_transport(
    inp: Input, span: tuple[float, float] | None, options: Options, *, wire: bool
) -> evidence.Transport:
    return (
        audio.wire_transport(inp, options.cache_dir, span)
        if wire
        else audio.transport(inp, options.cache_dir, span)
    )


def _centered_slow_span(span: tuple[float, float], max_s: float = 10.0) -> tuple[float, float]:
    if span[1] - span[0] <= max_s:
        return span
    mid = 0.5 * (span[0] + span[1])
    return max(span[0], mid - 0.5 * max_s), min(span[1], mid + 0.5 * max_s)


def _producer(
    opts: Options,
    replies: Sequence[gemini.Reply],
    system: str,
    prompt: str,
    schema: Mapping[str, object],
    extra_instructions: Sequence[tuple[str, str, Mapping[str, object]]] = (),
    decision_replies: Sequence[gemini.DecisionReply] = (),
) -> Producer:
    instructions = "\n".join(
        f"{sys_s}\n{prm_s}\n{json.dumps(sch, sort_keys=True, ensure_ascii=False)}"
        for sys_s, prm_s, sch in ((system, prompt, schema), *extra_instructions)
    )
    usage = {
        key: sum(r.usage.get(key, 0) for r in replies) + sum(d.usage.get(key, 0) for d in decision_replies)
        for key in ("input_tokens", "audio_tokens", "output_tokens", "thought_tokens")
    }
    cli_ver = replies[0].cli_version if replies else ("decisions-v1beta" if decision_replies else "unknown")
    if replies:
        providers = {r.provider for r in replies}
        if opts.preset == "hybrid" and (opts.endpoint or len(providers) > 1):
            provider_name = "hybrid"
        elif len(providers) == 1:
            provider_name = next(iter(providers))
        else:
            provider_name = "hybrid"
        model_name = replies[-1].model or opts.model or opts.cloud_model
    else:
        provider_name = "gemini-api"
        model_name = decision_replies[0].model if decision_replies else (opts.model or opts.cloud_model)
    return Producer(
        provider=provider_name,
        cli_version=cli_ver,
        model=model_name,
        thinking=opts.thinking,
        instructions_sha256=hashlib.sha256(instructions.encode()).hexdigest(),
        interaction_ids=tuple(r.interaction_id for r in replies if r.interaction_id is not None),
        usage=usage,
        latency_s=sum(r.latency_s for r in replies) + sum(d.latency_s for d in decision_replies),
        attempts=sum(r.attempts for r in replies) + sum(d.attempts for d in decision_replies),
    )


def _build_batch_producer(
    opts: Options,
    replies: Sequence[gemini.Reply],
    prompts_seq: Sequence[prompts.ListeningPrompt],
    decision_replies: Sequence[gemini.DecisionReply] = (),
) -> Producer:
    p0 = prompts_seq[0]
    return _producer(
        opts,
        replies,
        p0.system,
        p0.prompt,
        p0.schema,
        extra_instructions=[(p.system, p.prompt, p.schema) for p in prompts_seq[1:]],
        decision_replies=decision_replies,
    )


def _evidence(
    *,
    task: str,
    status: str,
    request: Request,
    inputs: Sequence[Input] = (),
    contexts: Sequence[ContextFile] = (),
    brief: Brief | None = None,
    transports: Sequence[evidence.Transport] = (),
    measurements: Sequence[Measurement] = (),
    claims: Sequence[evidence.Claim] = (),
    assessments: Sequence[Assessment] = (),
    answer: str | None = None,
    summary: str = "",
    producer: Producer | None = None,
    limitations: Sequence[str] = (),
    error: ErrorBody | None = None,
) -> Evidence:
    numbered = _renumber(measurements)
    raw_ids = [m.id for m in measurements]
    id_map = {
        old: new.id
        for old, new in zip(raw_ids, numbered, strict=True)
        if raw_ids.count(old) == 1 and old != new.id
    }
    if id_map:
        claims = [_remap_measurement_refs(c, id_map) for c in claims]
    return Evidence(
        schema=SCHEMA,
        version=VERSION,
        task=task,
        status=status,
        tool=TOOL,
        created_at=_now(),
        inputs=tuple(inputs),
        context=tuple(contexts),
        brief=brief,
        request=request,
        transport=tuple(transports),
        measurements=numbered,
        claims=tuple(claims),
        assessments=tuple(assessments),
        answer=answer,
        summary=summary,
        producer=producer,
        limitations=tuple(limitations),
        error=error,
    )


def _failed_evidence(
    *,
    task: str,
    inputs: Sequence[Input],
    contexts: Sequence[ContextFile],
    brief: Brief | None,
    request: Request,
    transports: Sequence[evidence.Transport],
    measurements: Sequence[Measurement],
    error: gemini.ProviderError,
    limitations: Sequence[str],
) -> Evidence:
    return _evidence(
        task=task,
        status="failed",
        request=request,
        inputs=inputs,
        contexts=contexts,
        brief=brief,
        transports=transports,
        measurements=measurements,
        limitations=limitations,
        error=ErrorBody(code=error.code, message=error.message),
    )


def _problems_limitations(problems: Sequence[str]) -> tuple[str, ...]:
    return tuple(f"MODEL_OUTPUT_ADJUSTED: {p}" for p in problems)


def _identify_inputs(specs: Sequence[tuple[str, str, str]]) -> tuple[Input, ...]:
    return tuple(audio.identify(path, label, role) for path, label, role in specs)


def _transports(
    inputs: Sequence[Input], opts: Options, focuses: Mapping[str, tuple[float, float]]
) -> tuple[evidence.Transport, ...]:
    if opts.preset == "host" and not opts.dry_run:
        out_host: list[evidence.Transport] = []
        for inp in inputs:
            span = focuses.get(inp.label)
            if span is None:
                out_host.append(
                    evidence.Transport(
                        input=inp.label,
                        path=inp.path,
                        sha256=inp.sha256,
                        operation="full",
                        offset_s=0.0,
                        duration_s=inp.format.duration_s,
                        sample_rate=inp.format.sample_rate,
                        channels=inp.format.channels,
                    )
                )
            else:
                out_host.append(audio.transport(inp, opts.cache_dir, span))
        return tuple(out_host)
    if opts.dry_run:
        return tuple(audio.transport(inp, opts.cache_dir, focuses.get(inp.label)) for inp in inputs)
    if opts.preset == "max":
        max_lossless_s = 45.0 if opts.endpoint else 30.0
        out: list[evidence.Transport] = []
        for inp in inputs:
            span = focuses.get(inp.label)
            dur = (span[1] - span[0]) if span is not None else inp.format.duration_s
            if dur <= max_lossless_s:
                out.append(audio.transport(inp, opts.cache_dir, span))
            else:
                out.append(audio.wire_transport(inp, opts.cache_dir, span))
        return tuple(out)
    return tuple(audio.wire_transport(inp, opts.cache_dir, focuses.get(inp.label)) for inp in inputs)


def _call_cloud(
    opts: Options,
    built: prompts.ListeningPrompt,
    transports: Sequence[evidence.Transport],
    images: Sequence[Path] = (),
) -> gemini.Reply:
    cloud_model = opts.cloud_model if opts.endpoint else (opts.model or opts.cloud_model)
    return gemini.listen(
        executable=opts.executable,
        model=cloud_model,
        thinking=opts.thinking,
        system=built.system,
        prompt=built.prompt,
        audio=[Path(t.path) for t in transports],
        images=images,
        schema=built.schema,
    )


def _call_openai(
    opts: Options,
    built: prompts.ListeningPrompt,
    transports: Sequence[evidence.Transport],
    images: Sequence[Path] = (),
) -> gemini.Reply:
    assert opts.endpoint is not None
    return gemini.listen_openai(
        base_url=opts.endpoint,
        model=opts.model or None,
        thinking=opts.thinking,
        system=built.system,
        prompt=built.prompt,
        audio=[Path(t.path) for t in transports],
        images=images,
        schema=built.schema,
        api_key=gemini.resolve_openai_api_key(opts.api_key_env),
        audio_mode=opts.openai_audio_mode,
    )


def _can_retry_openai_without_images(exc: gemini.ProviderError) -> bool:
    if exc.code == "OPENAI_IMAGE_UNSUPPORTED":
        return True
    if exc.code in ("OPENAI_HTTP_400", "OPENAI_HTTP_415", "OPENAI_HTTP_422"):
        return gemini.classify_openai_rejection(exc.code, exc.message) not in ("audio-limit", "audio-format")
    return False


def _call_openai_with_visual_fallback(
    opts: Options,
    built: prompts.ListeningPrompt,
    built_no_visual: prompts.ListeningPrompt | None,
    transports: Sequence[evidence.Transport],
    images: Sequence[Path] = (),
) -> tuple[gemini.Reply, prompts.ListeningPrompt, bool]:
    try:
        return _call_openai(opts, built, transports, images=images), built, bool(images)
    except gemini.ProviderError as exc:
        if (
            opts.visual_probe == "auto"
            and images
            and built_no_visual is not None
            and _can_retry_openai_without_images(exc)
        ):
            fallback = _call_openai(opts, built_no_visual, transports, images=())
            if exc.attempts > 0:
                fallback = replace(fallback, attempts=fallback.attempts + exc.attempts)
            return fallback, built_no_visual, False
        raise


def _listen_or_dry_with_visual(
    opts: Options,
    built: prompts.ListeningPrompt,
    built_no_visual: prompts.ListeningPrompt | None,
    transports: Sequence[evidence.Transport],
    images: Sequence[Path] = (),
) -> tuple[gemini.Reply | None, prompts.ListeningPrompt, bool]:
    if opts.dry_run or opts.preset == "host":
        return None, built, bool(images)
    if opts.preset == "local" and not (opts.endpoint or "").strip():
        return None, built, bool(images)
    if _use_hybrid_cascade(opts):
        try:
            return _call_openai_with_visual_fallback(opts, built, built_no_visual, transports, images=images)
        except gemini.ProviderError:
            return _call_cloud(opts, built, transports, images=images), built, bool(images)
    if _use_openai_primary(opts):
        return _call_openai_with_visual_fallback(opts, built, built_no_visual, transports, images=images)
    return _call_cloud(opts, built, transports, images=images), built, bool(images)


def _listen_or_dry(
    opts: Options,
    built: prompts.ListeningPrompt,
    transports: Sequence[evidence.Transport],
    images: Sequence[Path] = (),
) -> gemini.Reply | None:
    reply, _, _ = _listen_or_dry_with_visual(opts, built, None, transports, images=images)
    return reply


def _visual_path(m: Measurement) -> str:
    return str(m.result.get("path") or "") if m.kind == "visual-probe" else ""


def _settle_visual(
    measurements: Sequence[Measurement],
    limitations: Sequence[str],
    used: Sequence[Measurement],
) -> tuple[list[Measurement], list[str]]:
    kept = [m for m in measurements if m.kind != "visual-probe"]
    _append_unique_measurements(kept, used)
    lims = list(limitations)
    pos = lims.index(LIM_VISUAL_PROBE) if LIM_VISUAL_PROBE in lims else len(lims)
    lims = [lim for lim in lims if lim != LIM_VISUAL_PROBE]
    if any(m.kind == "visual-probe" for m in kept):
        lims.insert(min(pos, len(lims)), LIM_VISUAL_PROBE)
    return kept, lims


def _apply_hearing_provenance(
    claims: Sequence[evidence.Claim],
    payload: object,
    *,
    visual_used: bool,
    id_prefix: str = "c",
) -> tuple[tuple[evidence.Claim, ...], list[str]]:
    if not visual_used:
        return tuple(claims), []
    prov = evidence.apply_hearing_provenance(claims, payload, id_prefix=id_prefix)
    lims: list[str] = []
    if prov.seen_only:
        lims.append(f"{LIM_VISUAL_ONLY_INTERCEPTED}: {prov.seen_only}")
    if prov.unconfirmed:
        lims.append(f"{LIM_HEARING_UNCONFIRMED}: {prov.unconfirmed}")
    return prov.claims, lims


def _has_tier2_provider(options: Options) -> bool:
    if options.dry_run or options.preset == "host":
        return False
    return not (options.preset == "local" and not (options.endpoint or "").strip())


def _clamped_span_duration(duration_s: float, focus: tuple[float, float] | None) -> float:
    if focus is None:
        return max(0.0, duration_s)
    lo = max(0.0, focus[0])
    hi = min(duration_s, focus[1])
    return max(0.0, hi - lo)


def _deferred_limitation(options: Options) -> str:
    return LIM_HOST_DEFERRED if (options.preset == "host" and not options.dry_run) else LIM_DRY_RUN


def _profile_has_active_sub_bass(profile: Measurement | None) -> bool:
    if profile is None or not profile.result.get("available"):
        return False
    clarity = profile.result.get("band_voice_clarity")
    sub_clr = clarity.get("sub_bass") if isinstance(clarity, Mapping) else None
    if isinstance(clarity, Mapping) and sub_clr in (None, "quiet"):
        return False
    lvls = profile.result.get("band_level_db")
    overall = profile.result.get("overall_level_db")
    if not (isinstance(lvls, Mapping) and isinstance(lvls.get("sub_bass"), (int, float))):
        return False
    sub_db = float(lvls["sub_bass"])
    headroom = (float(overall) - sub_db) if isinstance(overall, (int, float)) else 0.0
    if sub_clr == "articulated":
        return sub_db >= -34.0 and headroom <= 16.0
    return sub_db >= -28.0 and headroom <= 12.0


def _should_attach_visual(
    task: str,
    options: Options,
    *,
    duration_s: float,
    question: str | None = None,
    wm: Mapping[str, object] | None = None,
    profile: Measurement | None = None,
    is_voi_probe: bool = False,
    explicit_measures: bool = False,
) -> bool:
    if options.visual_probe == "never":
        return False
    if options.visual_probe == "always":
        return True
    if options.dry_run:
        return False
    if options.preset == "host":
        return True
    if task == "hear":
        return duration_s <= 15.0 and _profile_has_active_sub_bass(profile)
    if task == "investigate":
        return duration_s <= 25.0 and (question is not None or not explicit_measures)
    if task in ("compare", "compare-focus") and is_voi_probe:
        return duration_s <= 25.0
    if task == "ask":
        if duration_s > 45.0:
            return False
        if options.preset == "local":
            return True
        if _profile_has_active_sub_bass(profile):
            return True
        preds = wm.get("calibrated_predicates") if isinstance(wm, Mapping) else None
        if isinstance(preds, Mapping):
            needs_vis = preds.get("needs_spectral_visual_probe")
            if isinstance(needs_vis, (int, float)) and float(needs_vis) >= 0.50:
                return True
            voices_dist = preds.get("all_voices_distinct")
            if isinstance(voices_dist, (int, float)) and float(voices_dist) < 0.70:
                return True
            non_12tet = preds.get("non_12tet_or_detuned")
            return isinstance(non_12tet, (int, float)) and 0.25 <= float(non_12tet) <= 0.85
        q_low = (question or "").lower()
        return any(cue in q_low for cue in _VISUAL_HINT_WORDS)
    return False


def _visual_span(
    duration_s: float,
    focus: tuple[float, float] | None,
    *,
    max_s: float = 30.0,
) -> tuple[float, float] | None:
    if focus is not None:
        lo = max(0.0, focus[0])
        hi = min(duration_s, focus[1])
        if hi - lo > max_s:
            hi = min(duration_s, lo + max_s)
        return (lo, hi) if hi > lo else focus
    if duration_s > max_s:
        return (0.0, max_s)
    return None


def _region_visual_span(
    duration_s: float,
    region: Mapping[str, Any],
    *,
    pad_s: float = 2.0,
    max_s: float = 30.0,
) -> tuple[float, float] | None:
    lo = max(0.0, float(region["start"]) - pad_s)
    hi = min(duration_s, float(region["end"]) + pad_s)
    return _visual_span(duration_s, (lo, hi), max_s=max_s)


def _visual_view_from_measurement(meas: Measurement, label: str, note: str) -> prompts.VisualProbeView:
    res = meas.result
    return prompts.VisualProbeView(
        label=label,
        probe_type=str(res.get("probe_type") or "SPEC"),
        offset_s=float(res.get("offset_s") or 0.0),
        duration_s=float(res.get("duration_s") or 0.0),
        f_min_hz=float(res.get("f_min_hz") or 25.0),
        f_max_hz=float(res.get("f_max_hz") or 6400.0),
        note=note,
        lag_s=float(res.get("lag_s") or 0.0),
    )


def _wrap_visual_probe(
    make_meas: Callable[[], Measurement], label: str, note: str
) -> tuple[prompts.VisualProbeView, Measurement, Path] | None:
    try:
        meas = make_meas()
    except audio.AudioError:
        return None
    return _visual_view_from_measurement(meas, label, note), meas, Path(str(meas.result["path"]))


def _build_spec_probe(
    inp: Input,
    span: tuple[float, float] | None,
    options: Options,
    *,
    label: str = "SPEC_A",
    note: str = "lossless dual-resolution log-frequency spectrogram",
) -> tuple[prompts.VisualProbeView, Measurement, Path] | None:
    return _wrap_visual_probe(lambda: audio.diagnostic_visual_spec(inp, span, options.cache_dir), label, note)


def _build_spec_diff_probe(
    inp_a: Input,
    inp_b: Input,
    span: tuple[float, float] | None,
    lag_s: float,
    options: Options,
    *,
    label: str = "SPEC_DIFF",
    note: str = "lossless signed B-minus-A log-frequency difference spectrogram",
) -> tuple[prompts.VisualProbeView, Measurement, Path] | None:
    return _wrap_visual_probe(
        lambda: audio.diagnostic_visual_diff(inp_a, inp_b, span, options.cache_dir, lag_s=lag_s), label, note
    )


def _attach_spec_spans(
    inp: Input,
    spans: Sequence[tuple[str, tuple[float, float] | None, str]],
    options: Options,
    views: list[prompts.VisualProbeView],
    imgs: list[Path],
    measurements: list[Measurement],
    extra: list[str],
) -> None:
    probes = [
        p
        for v_lbl, v_sp, v_note in spans
        if (p := _build_spec_probe(inp, v_sp, options, label=v_lbl, note=v_note)) is not None
    ]
    _attach_visual_probes(probes, views, imgs, measurements, extra)


def _region_has_voi(diff: Measurement, region: Mapping[str, Any]) -> bool:
    diags = diff.result.get("diagnoses")
    if not isinstance(diags, Sequence):
        return False
    r_lo = float(region["start"])
    r_hi = float(region["end"])
    for diag in diags:
        if not isinstance(diag, Mapping) or not bool(diag.get("voi")):
            continue
        d_lo = float(diag.get("start", 0.0))
        d_hi = float(diag.get("end", 0.0))
        if d_hi >= r_lo - 0.25 and d_lo <= r_hi + 0.25:
            return True
    return False


def _build_pair_visual_probes(
    inp_a: Input,
    inp_b: Input,
    *,
    diff_m: Measurement | None,
    options: Options,
    voi_regions: Sequence[Mapping[str, Any]] = (),
) -> list[tuple[prompts.VisualProbeView, Measurement, Path]]:
    has_diff = diff_m is not None and bool(diff_m.result.get("available"))
    lag_s = float(diff_m.result.get("lag_s", 0.0)) if (diff_m is not None and has_diff) else 0.0
    dur_a = inp_a.format.duration_s
    dur_b = inp_b.format.duration_s
    ov_a_lo = max(0.0, -lag_s)
    ov_a_hi = min(dur_a, dur_b - lag_s)
    ov_dur = max(0.0, ov_a_hi - ov_a_lo)
    ov_b_lo = max(0.0, lag_s)
    ov_b_hi = min(dur_b, dur_a + lag_s)

    overlap_regions: list[Mapping[str, Any]] = []
    raw_regions: list[Mapping[str, Any]] = []
    overlap_differs = True
    if has_diff and diff_m is not None:
        raw_regions = [
            r
            for r in (diff_m.result.get("regions") or ())
            if isinstance(r, Mapping) and "start" in r and "end" in r
        ]
        overlap_regions = [r for r in raw_regions if not r.get("only_in")]
        overlap_differs = (
            bool(overlap_regions)
            or bool(diff_m.result.get("global_change"))
            or any(
                isinstance(sub, Mapping) and (bool(sub.get("regions")) or bool(sub.get("global_change")))
                for sub in (diff_m.result.get(k) for k in ("spectral", "erb", "stereo"))
            )
        )

    extra_segs: list[tuple[Input, str, tuple[float, float], str]] = []

    def _add_extra_seg(seg_inp: Input, pos_tag: str, span: tuple[float, float], has_tail: bool) -> None:
        seg_lbl = (
            f"SPEC_{seg_inp.label}_HEAD" if (pos_tag == "head" and has_tail) else f"SPEC_{seg_inp.label}"
        )
        lead = "leading " if pos_tag == "head" else ""
        extra_segs.append(
            (
                seg_inp,
                seg_lbl,
                span,
                f"lossless spectrogram of non-overlapping {lead}segment present only in clip {seg_inp.label}",
            )
        )

    if (
        has_diff
        and diff_m is not None
        and ("unmatched_ends" in diff_m.result or any(r.get("only_in") for r in raw_regions))
    ):
        grouped: dict[tuple[str, str], list[tuple[float, float]]] = {}
        for r in raw_regions:
            owner = r.get("only_in")
            if owner not in (inp_a.label, inp_b.label):
                continue
            pos_tag = str(r.get("position") or "tail")
            r_s, r_e = float(r["start"]), float(r["end"])
            if r.get("time_base") != owner and owner == inp_b.label:
                r_s, r_e = r_s + lag_s, r_e + lag_s
            owner_dur = dur_a if owner == inp_a.label else dur_b
            c_s = max(0.0, min(owner_dur, r_s))
            c_e = max(c_s, min(owner_dur, r_e))
            if c_e - c_s > 0.01:
                grouped.setdefault((str(owner), pos_tag), []).append((c_s, c_e))
        for (owner_lbl, pos_tag), spans in grouped.items():
            owner_inp = inp_a if owner_lbl == inp_a.label else inp_b
            _add_extra_seg(
                owner_inp,
                pos_tag,
                (min(s for s, _ in spans), max(e for _, e in spans)),
                (owner_lbl, "tail") in grouped,
            )
    else:
        for seg_inp, ov_lo, ov_hi, seg_dur in (
            (inp_b, ov_b_lo, ov_b_hi, dur_b),
            (inp_a, ov_a_lo, ov_a_hi, dur_a),
        ):
            has_tail = seg_dur - ov_hi > 0.1
            if has_tail:
                _add_extra_seg(seg_inp, "tail", (ov_hi, seg_dur), True)
            if ov_lo > 0.1:
                _add_extra_seg(seg_inp, "head", (0.0, ov_lo), has_tail)

    probes: list[tuple[prompts.VisualProbeView, Measurement, Path]] = []
    if ov_dur > 0.05 and (overlap_differs or not extra_segs):
        raw_hint = diff_m.result.get("visual_span_hint") if (has_diff and diff_m is not None) else None
        hint_map = raw_hint if isinstance(raw_hint, Mapping) else None
        hint_span = _coerce_span_pair(hint_map.get("span")) if hint_map is not None else None
        cmp_span: tuple[float, float] | None
        used_hint = False
        if hint_span is not None and hint_span[1] > hint_span[0]:
            h_lo = max(ov_a_lo, min(ov_a_hi, hint_span[0]))
            h_hi = max(h_lo, min(ov_a_hi, hint_span[1]))
            if h_hi > h_lo:
                cmp_span = _visual_span(dur_a, (h_lo, h_hi), max_s=30.0)
                used_hint = True
            else:
                cmp_span = _visual_span(dur_a, (ov_a_lo, ov_a_hi), max_s=30.0)
        elif voi_regions:
            cmp_span = _region_visual_span(dur_a, voi_regions[0], max_s=30.0)
        elif ov_dur > 30.0 and overlap_regions:
            cmp_span = _region_visual_span(dur_a, overlap_regions[0], max_s=30.0)
        elif ov_a_lo <= 1e-6 and abs(ov_a_hi - dur_a) <= 1e-6 and dur_a <= 30.0:
            cmp_span = None
        else:
            cmp_span = _visual_span(dur_a, (ov_a_lo, ov_a_hi), max_s=30.0)
        diff_note = "signed B-minus-A log-frequency difference spectrogram"
        if used_hint and hint_map is not None and bool(hint_map.get("truncated")):
            cov_f = float(hint_map.get("coverage_fraction") or 0.0)
            omitted = hint_map.get("omitted_regions")
            om_desc = ""
            if isinstance(omitted, list) and omitted:
                spans_txt = ", ".join(
                    f"{float(o['start']):.2f}-{float(o['end']):.2f} s"
                    for o in omitted[:4]
                    if isinstance(o, Mapping) and "start" in o and "end" in o
                )
                if spans_txt:
                    om_desc = f"; omitted regions: {spans_txt}"
            diff_note = f"{diff_note} (truncated: covers {cov_f:.0%} of measured overlap change{om_desc})"
        diff_probe = _build_spec_diff_probe(inp_a, inp_b, cmp_span, lag_s, options, note=diff_note)
        if diff_probe is not None:
            v_view, v_meas, v_path = diff_probe
            if used_hint and hint_map is not None:
                res_ext = dict(v_meas.result)
                for hk in (
                    "coverage_fraction",
                    "truncated",
                    "omitted_regions",
                    "covered_regions",
                    "total_regions",
                ):
                    if hk in hint_map:
                        res_ext[hk] = hint_map[hk]
                v_meas = replace(v_meas, result=res_ext)
            probes.append((v_view, v_meas, v_path))

    extra_segs.sort(key=lambda item: item[2][1] - item[2][0], reverse=True)
    for seg_inp, seg_lbl, seg_span, seg_note in extra_segs[:2]:
        clamped = _visual_span(seg_inp.format.duration_s, seg_span, max_s=30.0)
        spec_probe = _build_spec_probe(seg_inp, clamped, options, label=seg_lbl, note=seg_note)
        if spec_probe is not None:
            probes.append(spec_probe)
    return probes


def _append_unique_measurements(target: list[Measurement], extras: Sequence[Measurement]) -> None:
    seen_paths = {
        str(m.result.get("path"))
        for m in target
        if m.kind == "visual-probe" and isinstance(m.result.get("path"), str)
    }
    for m in extras:
        if m.kind == "visual-probe":
            p = str(m.result.get("path") or "")
            if p and p in seen_paths:
                continue
            if p:
                seen_paths.add(p)
        target.append(m)


def _profile_is_silent(res: Mapping[str, Any]) -> bool:
    if res.get("has_signal") is False:
        return True
    overall = res.get("overall_level_db")
    if isinstance(overall, (int, float)) and not isinstance(overall, bool):
        return float(overall) <= -90.0
    b_lvl = res.get("band_level_db")
    if isinstance(b_lvl, Mapping) and b_lvl:
        vals = [float(v) for v in b_lvl.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return bool(vals) and max(vals) <= -90.0
    return False


def _profile_effective_span(
    profile: Measurement,
    duration_s: float,
    span: tuple[float, float] | None = None,
) -> tuple[float, float]:
    res = profile.result
    for key in ("analyzed_span_s", "coverage_s"):
        raw_span = res.get(key)
        if (
            isinstance(raw_span, (list, tuple))
            and len(raw_span) == 2
            and isinstance(raw_span[0], (int, float))
            and isinstance(raw_span[1], (int, float))
        ):
            lo = max(0.0, min(duration_s, float(raw_span[0])))
            hi = max(lo, min(duration_s, float(raw_span[1])))
            return lo, hi
    lo = max(0.0, min(duration_s, span[0])) if span is not None else 0.0
    hi = max(lo, min(duration_s, span[1]) if span is not None else duration_s)
    analyzed_first = res.get("analyzed_first_s")
    if isinstance(analyzed_first, (int, float)) and analyzed_first > 0:
        hi = min(hi, lo + float(analyzed_first))
    else:
        prof_dur = res.get("duration_s")
        if isinstance(prof_dur, (int, float)) and prof_dur > 0:
            hi = min(hi, lo + float(prof_dur))
    return lo, max(lo, min(duration_s, hi))


def _profile_claims(
    profile: Measurement,
    input_label: str,
    duration_s: float,
    *,
    id_prefix: str = "m",
    span: tuple[float, float] | None = None,
) -> tuple[evidence.Claim, ...]:
    res = profile.result
    if not res.get("available") or _profile_is_silent(res):
        return ()
    out: list[evidence.Claim] = []
    span_start, span_end = _profile_effective_span(profile, duration_s, span)
    work_scale = "section" if (span_end - span_start) < duration_s - 0.5 else "work"
    whole = (evidence.Locus(input=input_label, start=span_start, end=span_end),)
    chk = (
        evidence.Check(
            name=evidence.LOCUS_CHECK,
            result="pass",
            detail="deterministic signal measurement over input",
            measurement=profile.id,
        ),
    )

    def add(aspect: str, scale: str, text: str, loci: Sequence[evidence.Locus] = whole) -> None:
        out.append(
            evidence.make_claim(
                id=f"{id_prefix}{len(out)}",
                origin="measurement",
                text=text,
                aspect=aspect,
                scale=scale,
                loci=loci,
                relation=None,
                basis="audio",
                confidence="high",
                checks=chk,
            )
        )

    # 1. Register and stereo entry order (requires at least two active registers)
    c_ent = res.get("coarse_register_entries_s")
    st_info = res.get("stereo")
    if isinstance(c_ent, Mapping):
        lo_t, mid_t, hi_t = c_ent.get("low"), c_ent.get("mid"), c_ent.get("high")
        valid_ts = [float(t) for t in (lo_t, mid_t, hi_t) if isinstance(t, (int, float))]
        if len(valid_ts) >= 2:
            spread = max(valid_ts) - min(valid_ts)
            st_note = ""
            if isinstance(st_info, Mapping) and st_info.get("available"):
                z_ent = st_info.get("zone_entries_s")
                if isinstance(z_ent, Mapping) and z_ent:
                    st_note = f"; stereo zone entries: {dict(z_ent)}"
            if spread >= 1.0:
                order_desc = f"staggered sequential voice entries (spread {spread:.2f} s)"
            else:
                order_desc = (
                    f"simultaneous register entries (spread {spread:.2f} s; no staggered canon entries)"
                )
            add(
                "texture",
                "phrase",
                f"Measured register entry times: low={lo_t} s, mid={mid_t} s, high={hi_t} s — "
                f"{order_desc}{st_note}.",
            )

    # 2. Register balance and opening-voice prominence
    hi_bal = res.get("high_vs_lower_db")
    jump_db = res.get("opening_to_middle_jump_db")
    reg_lvls = res.get("register_levels_db")
    if isinstance(hi_bal, (int, float)) and isinstance(jump_db, (int, float)):
        if hi_bal <= 4.0 and jump_db >= 6.0:
            bal_desc = (
                "opening upper voice is buried beneath louder lower/mid voices "
                f"(high-vs-lower {hi_bal:+.1f} dB, full-texture level jump {jump_db:+.1f} dB)"
            )
        elif hi_bal >= 7.0:
            bal_desc = (
                "upper register stays clearly prominent in front of lower/mid registers "
                f"(high-vs-lower {hi_bal:+.1f} dB, full-texture jump {jump_db:+.1f} dB)"
            )
        else:
            bal_desc = (
                f"register balance high-vs-lower {hi_bal:+.1f} dB, "
                f"opening-to-middle level jump {jump_db:+.1f} dB"
            )
        add(
            "dynamics", work_scale, f"Measured loudness balance: {bal_desc}; register levels dBFS={reg_lvls}."
        )

    # 3. Opening note attack rise time
    rise_ms = res.get("opening_attack_rise_ms")
    if isinstance(rise_ms, (int, float)):
        if rise_ms <= 20.0:
            att_desc = f"hard percussive strike onset (10%-90% attack rise time {rise_ms:.1f} ms)"
        elif rise_ms >= 35.0:
            att_desc = (
                f"gentle gradual swell onset without a hard strike "
                f"(10%-90% attack rise time {rise_ms:.1f} ms)"
            )
        else:
            att_desc = f"moderate note onset (10%-90% attack rise time {rise_ms:.1f} ms)"
        add(
            "articulation",
            "event",
            f"Measured opening note envelope: {att_desc}.",
            loci=(evidence.Locus(input=input_label, start=span_start, end=min(span_end, span_start + 3.0)),),
        )

    # 4. Stationary narrowband resonance prominence
    sr_info = res.get("stationary_resonance")
    if isinstance(sr_info, Mapping):
        prom = float(sr_info.get("prominence_db") or 0.0)
        freq = float(sr_info.get("freq_hz") or 0.0)
        ch = str(sr_info.get("channel") or "mono")
        frac = float(sr_info.get("high_band_fraction") or 0.0)
        if prom >= 8.0:
            res_desc = (
                f"strong stationary narrowband whistling resonance peak detected "
                f"(+{prom:.1f} dB two-sided prominence near {freq:.0f} Hz in {ch}, "
                f"{frac:.0%} of energy above 1 kHz)"
            )
        else:
            res_desc = (
                "no stationary narrowband whistling resonance peak detected above 1 kHz "
                f"(max two-sided prominence {prom:.1f} dB; smooth upper spectral rolloff)"
            )
        add("timbre", work_scale, f"Measured narrowband spectral resonance: {res_desc}.")

    # 5. Cross-register tuning alignment, pitch contour, and beating
    tb = res.get("tuning_and_beating")
    if isinstance(tb, Mapping):
        cr = tb.get("cross_register_cents")
        oct_err = tb.get("opening_octave_err_cents")
        contour = tb.get("pitch_contour")
        rough = float(tb.get("roughness") or 0.0)
        beat = float(tb.get("beating_mod_p90") or 0.0)
        max_detune = 0.0
        supported: list[float] = []
        has_oct_err = False
        has_contour = False
        detail_parts: list[str] = []
        if isinstance(cr, Mapping):
            pairs = [
                (abs(float(cr.get(k) or 0.0)), float(cr.get(f"{k}_corr") or 0.0))
                for k in ("low_mid", "low_high", "mid_high")
            ]
            supported = [off for off, corr in pairs if corr >= 0.45]
            strong_det = [off for off, corr in pairs if corr >= 0.45 and off >= 25.0]
            if len(strong_det) >= 2:
                max_detune = max(strong_det)
            elif any(corr >= 0.65 and off >= 35.0 for off, corr in pairs):
                max_detune = max(off for off, corr in pairs if corr >= 0.65 and off >= 35.0)
            elif supported:
                # Require triangle-consistency before flagging moderate offset from one noisy pair
                max_detune = sorted(supported)[len(supported) // 2]
            detail_parts.append(
                f"octave-folded cross-register offset low-high={cr.get('low_high')}c, "
                f"mid-high={cr.get('mid_high')}c, low-mid={cr.get('low_mid')}c"
            )
        if isinstance(oct_err, Mapping):
            for k_e in ("low_to_mid", "mid_to_high"):
                v_e = oct_err.get(k_e)
                if isinstance(v_e, (int, float)) and abs(float(v_e)) <= 120.0:
                    has_oct_err = True
                    detail_parts.append(f"opening {k_e} octave offset={v_e:+.1f}c")
        if isinstance(contour, Mapping) and contour.get("drift_semitones") is not None:
            has_contour = True
            detail_parts.append(
                f"upper-register start-to-end pitch drift={contour.get('drift_semitones')} semitones "
                f"({contour.get('start_hz')} Hz -> {contour.get('end_hz')} Hz)"
            )
        if supported or has_oct_err or has_contour:
            if max_detune >= 30.0:
                tune_verdict = (
                    f"clear cross-register out-of-tune detuning detected (~{max_detune:.0f} cents offset)"
                )
            elif supported and max_detune <= 15.0:
                tune_verdict = "voices mutually aligned in tune across registers (offset within 15 cents)"
            elif supported:
                tune_verdict = f"moderate cross-register pitch offset (~{max_detune:.0f} cents)"
            else:
                tune_verdict = "single-register pitch contour / octave measurement"
            add(
                "tuning",
                work_scale,
                f"Measured tuning and beating: {tune_verdict} ({'; '.join(detail_parts)}; "
                f"roughness={rough:.3f}, 3.5-25 Hz beating mod={beat:.3f}).",
            )

    b_mod = res.get("band_modulation_db")
    b_clr = res.get("band_voice_clarity")
    if isinstance(b_mod, Mapping) and isinstance(b_clr, Mapping) and b_mod:
        parts_b = [
            f"{k}={b_mod[k]} dB ({b_clr.get(k, 'n/a')})"
            for k in ("sub_bass", "low", "mid", "high")
            if k in b_mod
        ]
        if parts_b:
            add(
                "texture",
                work_scale,
                f"Measured band envelope modulation depth (p90/p10): {', '.join(parts_b)}.",
            )

    return tuple(out)


def _stl_claims(
    stl_m: Measurement, subject_label: str, *, id_prefix: str = "stl_"
) -> tuple[evidence.Claim, ...]:
    out: list[evidence.Claim] = []
    prots = stl_m.result.get("protections")
    if not isinstance(prots, list):
        return ()
    for item in prots:
        if not isinstance(item, Mapping) or not item.get("loci_monitored"):
            continue
        pid = str(item.get("id") or "")
        sat = bool(item.get("satisfied"))
        raw_rho = item.get("robustness_db")
        rho_txt = f"{float(raw_rho):+.2f} dB" if isinstance(raw_rho, (int, float)) else "n/a"
        mode = str(item.get("mode") or "")
        raw_loci = item.get("loci") or []
        loci = tuple(
            evidence.Locus(
                input=subject_label,
                start=float(loc["start"]),
                end=float(loc["end"]),
                voice=loc.get("voice") if isinstance(loc.get("voice"), str) else None,
            )
            for loc in raw_loci
            if isinstance(loc, Mapping)
        )
        if not loci:
            continue
        relation = (
            "unchanged"
            if (mode == "compare-change" and sat)
            else ("differs" if mode == "compare-change" else None)
        )
        verdict_txt = "satisfied" if sat else "violated"
        chk = evidence.Check(
            name=evidence.STL_CHECK,
            result="pass" if sat else "fail",
            detail=f"STL protection {pid} {verdict_txt} (robustness {rho_txt})",
            measurement=stl_m.id,
        )
        out.append(
            evidence.make_claim(
                id=f"{id_prefix}{len(out)}",
                origin="measurement",
                text=(
                    f"STL quantitative monitor for protected item {pid} ({mode}): {verdict_txt} "
                    f"with robustness margin {rho_txt}."
                ),
                aspect="other",
                scale="phrase",
                loci=loci,
                relation=relation,
                basis="audio",
                confidence="high",
                checks=(chk,),
            )
        )
    return tuple(out)


def _bounded_locus(label: str, start: float, end: float, duration_s: float | None) -> evidence.Locus | None:
    if duration_s is not None:
        if start > duration_s or end < 0.0:
            return None
        lo = max(0.0, min(duration_s, start))
        hi = max(lo, min(duration_s, end))
        if hi <= lo and end > start:
            return None
        return evidence.Locus(input=label, start=lo, end=hi)
    if end < 0.0:
        return None
    lo = max(0.0, start)
    hi = max(lo, end)
    return evidence.Locus(input=label, start=lo, end=hi)


def _diagnosis_claims(
    diff: Measurement,
    diff_id: str,
    *,
    label_a: str = "A",
    label_b: str = "B",
    id_prefix: str = "m",
    duration_a: float | None = None,
    duration_b: float | None = None,
) -> tuple[evidence.Claim, ...]:
    diags = diff.result.get("diagnoses")
    if not isinstance(diags, list):
        return ()
    lag = float(diff.result.get("lag_s", 0.0))
    out: list[evidence.Claim] = []
    for idx, diag in enumerate(diags):
        if not isinstance(diag, Mapping):
            continue
        start = float(diag["start"])
        end = float(diag["end"])
        aspect = _valid_aspect(diag.get("aspect"))
        conf = str(diag.get("confidence") or "medium")
        if conf not in evidence.CONFIDENCES:
            conf = "medium"
        dur = max(0.0, end - start)
        scale = "phrase" if dur >= 3.0 else "event"
        kind = str(diag.get("change_kind") or "acoustic")
        erb_m = float(diag.get("erb_margin_db") or 0.0)
        raw_metrics = diag.get("metrics")
        metrics: Mapping[str, Any] = raw_metrics if isinstance(raw_metrics, Mapping) else {}
        only_in = diag.get("only_in") or metrics.get("only_in")
        time_base = diag.get("time_base") or metrics.get("time_base")
        loci_list: list[evidence.Locus] = []
        if only_in == label_a:
            loc_a = _bounded_locus(label_a, start, end, duration_a)
            if loc_a is not None:
                loci_list.append(loc_a)
        elif only_in == label_b:
            b_s, b_e = (start, end) if time_base == label_b else (start + lag, end + lag)
            loc_b = _bounded_locus(label_b, b_s, b_e, duration_b)
            if loc_b is not None:
                loci_list.append(loc_b)
        else:
            loc_a = _bounded_locus(label_a, start, end, duration_a)
            loc_b = _bounded_locus(label_b, start + lag, end + lag, duration_b)
            if loc_a is not None:
                loci_list.append(loc_a)
            if loc_b is not None:
                loci_list.append(loc_b)
        if not loci_list:
            continue
        loci = tuple(loci_list)
        checks: list[evidence.Check] = [
            evidence.Check(
                name=evidence.DIFFERENCE_CHECK,
                result="pass",
                detail=f"deterministic psychoacoustic diagnosis ({kind}, ERB margin {erb_m:.1f} dB)",
                measurement=diff_id,
            )
        ]
        out.append(
            evidence.make_claim(
                id=f"{id_prefix}{idx}",
                origin="measurement",
                text=str(diag.get("summary") or f"Measured {aspect} change ({start:.2f}-{end:.2f} s)."),
                aspect=aspect,
                scale=scale,
                loci=loci,
                relation="differs",
                basis="audio",
                confidence=conf,
                checks=checks,
            )
        )
    return tuple(out)


def _diagnosis_meta_map(
    diff: Measurement,
    claims: Sequence[evidence.Claim],
    *,
    id_prefix: str,
) -> dict[str, Mapping[str, Any]]:
    diags = diff.result.get("diagnoses")
    if not isinstance(diags, list):
        return {}
    out: dict[str, Mapping[str, Any]] = {}
    for claim in claims:
        if not claim.id.startswith(id_prefix):
            continue
        suffix = claim.id[len(id_prefix) :]
        if suffix.isdigit():
            idx = int(suffix)
            if 0 <= idx < len(diags) and isinstance(diags[idx], Mapping):
                out[claim.id] = diags[idx]
    return out


def _stem_claims(stem_m: Measurement, *, id_prefix: str = "s") -> tuple[evidence.Claim, ...]:
    per_stem = stem_m.result.get("per_stem_diagnosis")
    if not isinstance(per_stem, Mapping):
        return ()
    out: list[evidence.Claim] = []
    for stem_name, info in per_stem.items():
        if not isinstance(info, Mapping):
            continue
        stem_lag = float(info.get("lag_s") or 0.0)
        for diag in info.get("diagnoses") or ():
            if not isinstance(diag, Mapping):
                continue
            start, end = float(diag["start"]), float(diag["end"])
            aspect = _valid_aspect(diag.get("aspect"))
            loci = (
                evidence.Locus(input="A", start=start, end=end, voice=str(stem_name)),
                evidence.Locus(
                    input="B",
                    start=max(0.0, start + stem_lag),
                    end=max(0.0, end + stem_lag),
                    voice=str(stem_name),
                ),
            )
            chk = evidence.Check(
                name=evidence.DIFFERENCE_CHECK,
                result="pass",
                detail=f"gray-box ddmin culprit stem {stem_name} ({diag.get('change_kind')})",
                measurement=stem_m.id,
            )
            out.append(
                evidence.make_claim(
                    id=f"{id_prefix}{len(out)}",
                    origin="measurement",
                    text=f"Stem '{stem_name}': {diag.get('summary')}",
                    aspect=aspect,
                    scale="phrase" if (end - start) >= 3.0 else "event",
                    loci=loci,
                    relation="differs",
                    basis="audio",
                    confidence=str(diag.get("confidence") or "high"),
                    checks=(chk,),
                )
            )
    return tuple(out)


def _compact_profile(profile: Measurement, offset_s: float) -> Mapping[str, object] | None:
    if not profile.result.get("available"):
        return None
    raw = _clip_relative(profile.result, offset_s)
    return raw if isinstance(raw, Mapping) else None


def _parse_lettered_options(question: str) -> tuple[str, dict[str, str]] | None:
    matches = list(_OPTION_RE.finditer(question))
    if len(matches) < 2:
        return None
    stem = question[: matches[0].start()].strip()
    if not stem:
        return None
    opts: dict[str, str] = {}
    for idx, m in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(question)
        text = question[m.end() : end].strip()
        if text:
            opts[m.group(1)] = text
    return (stem, opts) if len(opts) >= 2 else None


def _answer_prob_opt(ans: Mapping[str, object] | None) -> float | None:
    if not isinstance(ans, Mapping):
        return None
    val = ans.get("noul")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _answer_prob(ans: Mapping[str, object] | None, default: float = 0.5) -> float:
    parsed = _answer_prob_opt(ans)
    return parsed if parsed is not None else default


def _band_modulation_claim(
    profile: Measurement,
    input_label: str,
    duration_s: float,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    scale: str = "work",
) -> evidence.Claim | None:
    res = profile.result
    if not res.get("available") or _profile_is_silent(res):
        return None
    b_mod = res.get("band_modulation_db")
    b_clr = res.get("band_voice_clarity")
    b_lvl = res.get("band_level_db")
    if not isinstance(b_mod, Mapping) or not isinstance(b_clr, Mapping) or not b_mod:
        return None
    band_labels = (
        ("sub_bass", "sub_bass (40-90 Hz)"),
        ("low", "low (90-200 Hz)"),
        ("mid", "mid (200-650 Hz)"),
        ("high", "high (650-3000 Hz)"),
    )
    parts: list[str] = []
    for k, lbl in band_labels:
        if k not in b_mod:
            continue
        lvl_str = f", {b_lvl[k]} dBFS" if isinstance(b_lvl, Mapping) and k in b_lvl else ""
        parts.append(f"{lbl}={b_mod[k]} dB ({b_clr.get(k, 'n/a')}{lvl_str})")
    if not parts:
        return None
    lo, hi = _profile_effective_span(profile, duration_s, (start_s, duration_s if end_s is None else end_s))
    eff_scale = "section" if (scale == "work" and (hi - lo) < duration_s - 0.5) else scale
    sub_note = (
        " Sub-bass (40-90 Hz) is articulated on lossless PCM even though low-bitrate mono codecs "
        "attenuate <80 Hz."
        if b_clr.get("sub_bass") == "articulated"
        else ""
    )
    return evidence.make_claim(
        id="m_mod",
        origin="measurement",
        text=(
            f"Measured per-band envelope modulation depth (p90/p10) on lossless PCM: {', '.join(parts)}. "
            "Articulated bands (>=5.5 dB) exhibit distinct note-level pulsing or movement within "
            "their own frequency band even at lower RMS than louder adjacent bands; steady bands "
            "(<=3.0 dB) are dominated by continuous unmodulated energy within that band."
            f"{sub_note}"
        ),
        aspect="texture",
        scale=eff_scale,
        loci=(evidence.Locus(input=input_label, start=lo, end=hi),),
        relation=None,
        basis="audio",
        confidence="high",
        checks=(
            evidence.Check(
                name=evidence.LOCUS_CHECK,
                result="pass",
                detail="deterministic band envelope modulation measurement over input",
                measurement=profile.id,
            ),
        ),
    )


def _tier1_pre_working_memory(
    inp: Input,
    wire_tr: evidence.Transport,
    profile: Measurement | None,
    options: Options,
    *,
    focus: tuple[float, float] | None = None,
) -> tuple[dict[str, object] | None, list[gemini.DecisionReply]]:
    if not _decisions_enabled(options):
        return None, []
    if (
        options.preset == "hybrid"
        and options.endpoint is None
        and profile is not None
        and profile.result.get("available")
    ):
        return None, []
    probe_tr = wire_tr
    roi_spans: tuple[tuple[float, float], ...] = ()
    if focus is None and inp.format.duration_s > 25.0:
        max_sp = 2 if inp.format.duration_s > 60.0 else 1
        roi_spans = audio.select_roi_spans(inp, max_spans=max_sp, window_s=20.0)
        if roi_spans:
            probe_tr = audio.wire_transport(inp, options.cache_dir, roi_spans[0])
    dsp_hint: dict[str, object] = {}
    if profile is not None and profile.result.get("available"):
        for k in (
            "band_modulation_db",
            "band_voice_clarity",
            "coarse_register_entries_s",
            "high_vs_lower_db",
        ):
            if k in profile.result:
                dsp_hint[k] = profile.result[k]
    blocks: list[Mapping[str, object]] = [
        {"type": "audio_path", "path": probe_tr.path},
        {
            "type": "text",
            "text": (
                f"\nClip A ({probe_tr.duration_s:.1f}s, offset {probe_tr.offset_s:.1f}s). "
                f"DSP summary: {json.dumps(dsp_hint, ensure_ascii=False, sort_keys=True)}"
            ),
        },
    ]
    questions: dict[str, Mapping[str, object]] = {
        "polyphonic_multi_voice": {
            "type": "noul",
            "instructions": "Are multiple independent musical voices or lines sounding concurrently?",
        },
        "steady_pulse": {
            "type": "noul",
            "instructions": "Does the music have a steady, regular rhythmic pulse?",
        },
        "non_12tet_or_detuned": {
            "type": "noul",
            "instructions": (
                "Does the tuning depart noticeably from standard 12-tone equal temperament "
                "or sound out of tune?"
            ),
        },
        "all_voices_distinct": {
            "type": "noul",
            "instructions": "Are all audible musical lines clearly separated and individually followable?",
        },
        "needs_spectral_visual_probe": {
            "type": "noul",
            "instructions": (
                "Could sub-bass masking (<90 Hz), subtle beating, narrowband resonance, or rapid "
                "articulation gaps obscured by compressed mono audio matter here?"
            ),
        },
    }
    d_reply = gemini.decide_optional(
        executable=options.executable, input_blocks=blocks, questions=questions, timeout_s=20.0
    )
    if d_reply is None:
        return None, []
    wm: dict[str, object] = {
        "calibrated_predicates": {k: round(_answer_prob(d_reply.answers.get(k)), 3) for k in questions},
    }
    if roi_spans:
        wm["roi_spans_s"] = [[round(s, 2), round(e, 2)] for s, e in roi_spans]
    return wm, [d_reply]


def _tier05_extract(
    inp: Input,
    options: Options,
    *,
    task: str,
    focus: tuple[float, float] | None = None,
    question: str | None = None,
) -> tuple[Measurement | None, Mapping[str, object] | None, float]:
    if not (options.sidecar or "").strip() or options.dry_run:
        return None, None, 0.0
    raw = gemini.extract_sidecar(
        base_url=str(options.sidecar),
        audio_path=Path(inp.path),
        task=task,
        focus=focus,
        question=question,
    )
    if raw is None or not isinstance(raw, Mapping):
        return None, None, 0.0
    phys = raw.get("physical")
    if not isinstance(phys, Mapping):
        return None, None, 0.0
    # Strip any non-physical keys so evidence v1 measurements remain strictly culture-neutral.
    allowed_keys = (
        "engine_version",
        "license",
        "commercial_ok",
        "duration_s",
        "offset_s",
        "loaded_start_s",
        "loaded_end_s",
        "analyzed_duration_s",
        "analyzed_span_s",
        "coverage_s",
        "extractor_spans_s",
        "time_base",
        "loci_time_base",
        "loci_absolute",
        "beats",
        "tuning_physics",
        "pitch_contour",
        "polyphony",
        "motif_recurrence",
        "voice_articulation",
    )
    clean_phys: dict[str, object] = {k: phys[k] for k in allowed_keys if k in phys}
    method = str(clean_phys.get("engine_version") or "tier05-sidecar")
    params: dict[str, object] = {"task": task}
    if focus is not None:
        params["focus"] = [round(focus[0], 3), round(focus[1], 3)]
    meas = Measurement(
        id="t05",
        kind="tier05-events",
        inputs=(inp.label,),
        method=method,
        params=params,
        result=clean_phys,
    )
    raw_lat = raw.get("latency_s")
    lat = float(raw_lat) if isinstance(raw_lat, (int, float)) else 0.0
    return meas, raw, lat


def _tier05_producer(
    options: Options,
    *,
    method: str,
    question: str,
    latency_s: float,
) -> Producer:
    digest = hashlib.sha256(f"{method}\n{question}".encode()).hexdigest()
    return Producer(
        provider="tier05-sidecar",
        cli_version="sidecar-http-v1",
        model=method,
        thinking=options.thinking,
        instructions_sha256=digest,
        interaction_ids=(),
        usage={"input_tokens": 0, "audio_tokens": 0, "output_tokens": 0, "thought_tokens": 0},
        latency_s=round(latency_s, 3),
        attempts=1,
    )


def _is_recording_time_base(mapping: Mapping[str, object] | None) -> bool | None:
    if not isinstance(mapping, Mapping):
        return None
    for flag in ("loci_absolute", "absolute"):
        val = mapping.get(flag)
        if isinstance(val, bool):
            return val
    for key in ("loci_time_base", "time_base", "coordinates"):
        raw = mapping.get(key)
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in ("recording", "absolute", "input", "original"):
                return True
            if low in ("local", "excerpt", "relative", "focus", "window"):
                return False
    return None


def _coerce_span_pair(raw: object) -> tuple[float, float] | None:
    if (
        isinstance(raw, (list, tuple))
        and len(raw) == 2
        and isinstance(raw[0], (int, float))
        and isinstance(raw[1], (int, float))
        and not isinstance(raw[0], bool)
        and not isinstance(raw[1], bool)
    ):
        lo, hi = float(raw[0]), float(raw[1])
        if math.isfinite(lo) and math.isfinite(hi) and hi >= lo:
            return lo, hi
    return None


def _map_sidecar_interval(
    lo: float,
    hi: float,
    *,
    off: float,
    span_end: float,
    inp_dur: float,
    is_absolute: bool | None,
) -> tuple[float, float]:
    dur = max(0.0, span_end - off)
    if is_absolute is True:
        abs_lo, abs_hi = lo, hi
    elif is_absolute is False:
        abs_lo, abs_hi = off + lo, off + hi
    elif off > 0.0 and lo >= off - 1e-3 and hi > dur + 1e-3 and hi <= inp_dur + 1e-3:
        # Interval already lies in recording time; avoid adding focus offset twice.
        abs_lo, abs_hi = lo, hi
    else:
        abs_lo, abs_hi = off + lo, off + hi
    bound_lo = off if off > 0.0 else 0.0
    bound_hi = min(inp_dur, span_end) if span_end > bound_lo else inp_dur
    clamped_lo = max(bound_lo, min(bound_hi, abs_lo))
    clamped_hi = max(clamped_lo, min(bound_hi, abs_hi))
    return clamped_lo, clamped_hi


def _extract_mapping_span(
    mapping: Mapping[str, object],
    *,
    off: float,
    span_end: float,
    inp_dur: float,
    is_abs: bool | None,
    pair_keys: Sequence[tuple[str, str, bool | None]],
    span_keys: Sequence[str] = ("analyzed_span_s", "coverage_s", "window_s", "span_s"),
) -> tuple[float, float] | None:
    for s_k, e_k, force_abs in pair_keys:
        s_v, e_v = mapping.get(s_k), mapping.get(e_k)
        if (
            isinstance(s_v, (int, float))
            and isinstance(e_v, (int, float))
            and not isinstance(s_v, bool)
            and not isinstance(e_v, bool)
        ):
            return _map_sidecar_interval(
                float(s_v), float(e_v), off=off, span_end=span_end, inp_dur=inp_dur, is_absolute=force_abs
            )
    for key in span_keys:
        pair = _coerce_span_pair(mapping.get(key))
        if pair is not None:
            return _map_sidecar_interval(
                pair[0], pair[1], off=off, span_end=span_end, inp_dur=inp_dur, is_absolute=is_abs
            )
    return None


def _extractor_coverage_span(
    phys_map: Mapping[str, object],
    extractor_key: str | None,
    *,
    off: float,
    span_end: float,
    inp_dur: float,
    default_absolute: bool | None,
) -> tuple[float, float] | None:
    if not extractor_key:
        return None
    sub = phys_map.get(extractor_key)
    if isinstance(sub, Mapping):
        sub_abs = _is_recording_time_base(sub)
        eff_abs = default_absolute if sub_abs is None else sub_abs
        found = _extract_mapping_span(
            sub,
            off=off,
            span_end=span_end,
            inp_dur=inp_dur,
            is_abs=eff_abs,
            pair_keys=(
                ("analyzed_start_s", "analyzed_end_s", True),
                ("local_start_s", "local_end_s", False),
                ("coverage_start_s", "coverage_end_s", eff_abs),
                ("window_start_s", "window_end_s", eff_abs),
            ),
        )
        if found is not None:
            return found
    ex_spans = phys_map.get("extractor_spans_s")
    if isinstance(ex_spans, Mapping) and extractor_key in ex_spans:
        pair = _coerce_span_pair(ex_spans.get(extractor_key))
        if pair is not None:
            return _map_sidecar_interval(
                pair[0], pair[1], off=off, span_end=span_end, inp_dur=inp_dur, is_absolute=default_absolute
            )
    return None


def _sidecar_beats_silent(phys_map: Mapping[str, object]) -> bool:
    bt = phys_map.get("beats")
    if not isinstance(bt, Mapping) or not bt.get("available"):
        return False
    if bt.get("has_signal") is False:
        return True
    cnt = bt.get("beat_count")
    p98 = bt.get("beat_prob_p98")
    return isinstance(cnt, (int, float)) and cnt == 0 and isinstance(p98, (int, float)) and float(p98) <= 0.01


_SIDECAR_FAMILY_TO_EXTRACTOR: tuple[tuple[str, str], ...] = (
    ("pulse", "beats"),
    ("rhythm", "beats"),
    ("beats", "beats"),
    ("tuning", "tuning_physics"),
    ("pitch_contour", "pitch_contour"),
    ("pitch", "pitch_contour"),
    ("polyphony", "polyphony"),
    ("voices", "polyphony"),
    ("entry_order", "polyphony"),
    ("texture", "polyphony"),
    ("articulation", "polyphony"),
    ("motif", "motif_recurrence"),
    ("motif_recurrence", "motif_recurrence"),
)


def _sidecar_extractor_for(key: str) -> str | None:
    for name, extractor in _SIDECAR_FAMILY_TO_EXTRACTOR:
        if name == key:
            return extractor
    return None


def _tier05_conformal_choice(
    inp: Input,
    question: str,
    t05_meas: Measurement,
    t05_raw: Mapping[str, object],
    options: Options,
    *,
    focus: tuple[float, float] | None = None,
) -> tuple[str | None, tuple[evidence.Claim, ...], dict[str, object] | None]:
    parsed = _parse_lettered_options(question)
    if parsed is None:
        return None, (), None
    _, opt_map = parsed
    dec = t05_raw.get("choice_decision")
    if not isinstance(dec, Mapping):
        return None, (), None
    raw_probs = dec.get("probs")
    if not isinstance(raw_probs, Mapping) or not raw_probs:
        return None, (), None
    probs = {
        str(k): float(v) for k, v in raw_probs.items() if str(k) in opt_map and isinstance(v, (int, float))
    }
    if not probs:
        return None, (), None
    raw_min_conf = dec.get("min_confidence")
    raw_min_margin = dec.get("min_margin")
    min_conf = float(raw_min_conf) if isinstance(raw_min_conf, (int, float)) else 0.72
    min_margin = float(raw_min_margin) if isinstance(raw_min_margin, (int, float)) else 0.35
    selected, top_p, margin, accepted = evidence.conformal_select(
        probs,
        min_confidence=min_conf,
        min_margin=min_margin,
        default="unclear",
    )
    phys = t05_raw.get("physical")
    phys_map = phys if isinstance(phys, Mapping) else {}
    task_family = str(dec.get("task_family") or "unknown")
    if task_family in ("pulse", "rhythm", "beats") and _sidecar_beats_silent(phys_map):
        accepted = False
        selected = "unclear"
    threshold_basis = dec.get("threshold_basis")
    risk_guarantee = dec.get("risk_guarantee")
    pilot_family_n = dec.get("pilot_family_n")
    best_candidate = max(sorted(probs), key=lambda k: probs[k])
    wm: dict[str, object] = {
        "tier05_task_family": task_family,
        "tier05_choice_probabilities": {k: round(v, 3) for k, v in sorted(probs.items())},
        "tier05_conformal_accepted": accepted,
        "tier05_best_candidate": best_candidate,
        "tier05_top_confidence": top_p,
        "tier05_margin": margin,
        "tier05_crc_min_confidence": min_conf,
        "tier05_crc_min_margin": min_margin,
    }
    if isinstance(threshold_basis, str) and threshold_basis:
        wm["tier05_threshold_basis"] = threshold_basis
    if isinstance(risk_guarantee, bool):
        wm["tier05_risk_guarantee"] = risk_guarantee
    if isinstance(pilot_family_n, int) and not isinstance(pilot_family_n, bool):
        wm["tier05_pilot_family_n"] = pilot_family_n
    if not accepted or selected not in opt_map:
        return None, (), wm
    ans_text = f"{selected}. {opt_map[selected]}"
    aspect = _valid_aspect(dec.get("aspect"))
    default_desc = (
        f"Tier 0.5 physical measurement (heuristic threshold) selects {ans_text}."
        if risk_guarantee is False
        else f"Tier 0.5 calibrated physical measurement selects {ans_text}."
    )
    detail = str(dec.get("detail") or default_desc)
    inp_dur = inp.format.duration_s
    off = focus[0] if focus is not None else 0.0
    span_end = focus[1] if focus is not None else inp_dur
    base_abs = _is_recording_time_base(dec)
    if base_abs is None:
        base_abs = _is_recording_time_base(phys_map)
    if base_abs is None:
        base_abs = _is_recording_time_base(t05_raw)
    lo, hi = max(0.0, min(inp_dur, off)), max(0.0, min(inp_dur, span_end))
    dec_span = _extract_mapping_span(
        dec,
        off=off,
        span_end=span_end,
        inp_dur=inp_dur,
        is_abs=base_abs,
        pair_keys=(
            ("analyzed_start_s", "analyzed_end_s", True),
            ("start_s", "end_s", False if base_abs is None else base_abs),
        ),
    )
    if dec_span is None:
        ex_key = _sidecar_extractor_for(task_family) or _sidecar_extractor_for(aspect)
        dec_span = _extractor_coverage_span(
            phys_map, ex_key, off=off, span_end=span_end, inp_dur=inp_dur, default_absolute=base_abs
        )
    if dec_span is not None:
        lo, hi = dec_span
    loc = evidence.Locus(input=inp.label, start=round(lo, 3), end=round(max(lo, hi), 3))
    chk_loc = evidence.Check(
        name=evidence.LOCUS_CHECK,
        result="pass",
        detail="within lossless input bounds",
        measurement=t05_meas.id,
    )
    basis_meta = ""
    if isinstance(threshold_basis, str) and threshold_basis:
        basis_meta += f", basis={threshold_basis}"
    if isinstance(risk_guarantee, bool):
        basis_meta += f", risk_guarantee={risk_guarantee}"
    if isinstance(pilot_family_n, int) and not isinstance(pilot_family_n, bool):
        basis_meta += f", pilot_n={pilot_family_n}"
    chk_crc = evidence.Check(
        name=evidence.CONFORMAL_CHECK,
        result="pass",
        detail=(
            f"tier05 CRC choice={selected} (p={top_p:.3f}, margin={margin:.3f}, "
            f"tau={min_conf:.3f}{basis_meta})"
        ),
        measurement=t05_meas.id,
    )
    claim_scale = "phrase" if (focus is not None or (hi - lo) < inp_dur - 0.5) else "work"
    claim = evidence.make_claim(
        id="t05_c0",
        origin="measurement",
        text=f"{detail} Selected {ans_text} (p={top_p:.2f}, margin={margin:.2f}).",
        aspect=aspect,
        scale=claim_scale,
        loci=(loc,),
        relation=None,
        basis="audio",
        confidence="high" if top_p >= 0.80 else "medium",
        checks=(chk_loc, chk_crc),
    )
    return ans_text, (claim,), wm


def _tier05_hear_claims(
    inp: Input,
    t05_meas: Measurement,
    t05_raw: Mapping[str, object],
    *,
    focus: tuple[float, float] | None = None,
    profile: Measurement | None = None,
) -> tuple[tuple[evidence.Claim, ...], str]:
    if profile is not None and profile.result.get("available") and _profile_is_silent(profile.result):
        return (), ""
    raw_claims = t05_raw.get("hear_claims")
    out: list[evidence.Claim] = []
    phys = t05_raw.get("physical")
    phys_map = phys if isinstance(phys, Mapping) else {}
    inp_dur = inp.format.duration_s
    raw_off = phys_map.get("offset_s")
    raw_dur = phys_map.get("duration_s")
    off = float(raw_off) if isinstance(raw_off, (int, float)) else (focus[0] if focus is not None else 0.0)
    off = max(0.0, min(inp_dur, off))
    span_end = focus[1] if focus is not None else inp_dur
    if isinstance(raw_dur, (int, float)) and raw_dur > 0:
        span_end = min(span_end, off + float(raw_dur))
    span_end = max(off, min(inp_dur, span_end))
    top_abs = _is_recording_time_base(phys_map)
    if top_abs is None:
        top_abs = _is_recording_time_base(t05_raw)
    beats_silent = _sidecar_beats_silent(phys_map)
    poly_map = phys_map.get("polyphony")
    poly_empty = (
        isinstance(poly_map, Mapping)
        and bool(poly_map.get("available"))
        and isinstance(poly_map.get("n_notes"), (int, float))
        and int(poly_map["n_notes"]) == 0
    )
    if isinstance(raw_claims, list):
        for idx, item in enumerate(raw_claims[:10]):
            if not isinstance(item, Mapping):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            aspect = _valid_aspect(item.get("aspect"))
            if aspect == "rhythm" and beats_silent:
                continue
            if aspect in ("texture", "articulation") and poly_empty:
                continue
            scale = str(item.get("scale") or "work")
            if scale not in evidence.SCALES:
                scale = "work"
            rel_raw = item.get("relation")
            rel = str(rel_raw) if isinstance(rel_raw, str) and rel_raw in evidence.RELATIONS else None
            item_abs = _is_recording_time_base(item)
            eff_abs = top_abs if item_abs is None else item_abs
            ex_key = str(item.get("extractor") or "") or _sidecar_extractor_for(aspect)
            ex_span = _extractor_coverage_span(
                phys_map, ex_key, off=off, span_end=span_end, inp_dur=inp_dur, default_absolute=eff_abs
            )
            raw_loci = item.get("loci")
            loci_list: list[evidence.Locus] = []
            if isinstance(raw_loci, list):
                for loc_item in raw_loci:
                    if isinstance(loc_item, Mapping):
                        loc_abs = _is_recording_time_base(loc_item)
                        use_abs = eff_abs if loc_abs is None else loc_abs
                        raw_s = loc_item.get("start")
                        raw_e = loc_item.get("end")
                        s_val = float(raw_s) if isinstance(raw_s, (int, float)) else 0.0
                        e_val = (
                            float(raw_e) if isinstance(raw_e, (int, float)) else max(s_val, span_end - off)
                        )
                        m_lo, m_hi = _map_sidecar_interval(
                            s_val, e_val, off=off, span_end=span_end, inp_dur=inp_dur, is_absolute=use_abs
                        )
                        loci_list.append(
                            evidence.Locus(input=inp.label, start=round(m_lo, 3), end=round(m_hi, 3))
                        )
            if not loci_list:
                item_span = _extract_mapping_span(
                    item,
                    off=off,
                    span_end=span_end,
                    inp_dur=inp_dur,
                    is_abs=eff_abs,
                    pair_keys=(("analyzed_start_s", "analyzed_end_s", True), ("start_s", "end_s", eff_abs)),
                    span_keys=(),
                )
                d_lo, d_hi = item_span or ex_span or (off, span_end)
                loci_list.append(evidence.Locus(input=inp.label, start=round(d_lo, 3), end=round(d_hi, 3)))
            elif ex_span is not None and len(loci_list) == 1:
                loc0 = loci_list[0]
                if (
                    loc0.start <= off + 1e-3
                    and loc0.end >= span_end - 1e-3
                    and (ex_span[1] - ex_span[0]) < (span_end - off) - 0.5
                ):
                    loci_list[0] = evidence.Locus(
                        input=inp.label, start=round(ex_span[0], 3), end=round(ex_span[1], 3)
                    )
            if scale == "work" and loci_list and (loci_list[0].end - loci_list[0].start) < inp_dur - 0.5:
                scale = "section"
            chk = evidence.Check(
                name=evidence.LOCUS_CHECK,
                result="pass",
                detail="Tier 0.5 culture-neutral physical measurement",
                measurement=t05_meas.id,
            )
            out.append(
                evidence.make_claim(
                    id=f"t05_h{idx}",
                    origin="measurement",
                    text=text,
                    aspect=aspect,
                    scale=scale,
                    loci=tuple(loci_list),
                    relation=rel,
                    basis="audio",
                    confidence="high",
                    checks=(chk,),
                )
            )
    if not out:
        return (), ""
    summary = str(t05_raw.get("hear_summary") or "").strip() or " ".join(c.text for c in out[:3])
    return tuple(out), summary


def _tier1_pre_choice(
    inp: Input,
    wire_tr: evidence.Transport,
    question: str,
    profile: Measurement | None,
    options: Options,
    *,
    focus: tuple[float, float] | None = None,
    include_bands: bool = False,
    include_slow: bool = False,
    tier05_hint: Mapping[str, object] | None = None,
) -> tuple[
    str | None,
    tuple[evidence.Claim, ...],
    dict[str, object] | None,
    list[gemini.DecisionReply],
    list[evidence.Transport],
]:
    parsed = _parse_lettered_options(question)
    if parsed is None or not _decisions_enabled(options):
        return None, (), None, [], []
    stem, opt_map = parsed
    if tier05_hint is None and (
        _STRUCTURAL_CHOICE_RE.search(question)
        or _TIMESTAMP_HINT_RE.search(stem)
        or _FORM_TIMELINE_RE.search(stem)
    ):
        return None, (), None, [], []
    primary_trs: list[evidence.Transport] = [wire_tr]
    extra_trs: list[evidence.Transport] = []
    if focus is None and inp.format.duration_s > 60.0:
        spans = audio.select_roi_spans(inp, max_spans=2, window_s=20.0)
        if spans:
            primary_trs = [audio.wire_transport(inp, options.cache_dir, sp) for sp in spans]
    blocks: list[Mapping[str, object]] = []
    for idx_t, ptr in enumerate(primary_trs):
        lbl_t = "Clip A" if idx_t == 0 else f"Clip A (active excerpt {idx_t + 1}, {ptr.offset_s:.1f}s)"
        blocks.append({"type": "text", "text": f"{lbl_t} ({ptr.duration_s:.1f}s):"})
        blocks.append({"type": "audio_path", "path": ptr.path})
    if tier05_hint is not None:
        compact_t05 = json.dumps(tier05_hint, ensure_ascii=False, sort_keys=True)[:2400]
        blocks.append(
            {
                "type": "text",
                "text": (
                    "\nLossless Tier 0.5 physical/event measurements (Hz, cents, onset/offset seconds, "
                    f"IOI, polyphony, duty cycle): {compact_t05}"
                ),
            }
        )
    span = focus if focus is not None else (0.0, min(inp.format.duration_s, 15.0))
    if include_bands and (span[1] - span[0]) <= 20.0:
        try:
            bands = audio.diagnostic_register_bands(inp, span, options.cache_dir, wire=True)
            for lbl, btr in bands.items():
                blocks.append({"type": "text", "text": f"\nIsolated {lbl}:"})
                blocks.append({"type": "audio_path", "path": btr.path})
                extra_trs.append(btr)
        except audio.AudioError:
            pass
    if include_slow and 0.5 <= (span[1] - span[0]) <= 12.0:
        try:
            tr_slow = audio.diagnostic_time_stretch(
                inp, _centered_slow_span(span), 0.5, options.cache_dir, wire=True
            )
            blocks.append({"type": "text", "text": "\nClip SLOW (0.5x pitch-preserving slowed playback):"})
            blocks.append({"type": "audio_path", "path": tr_slow.path})
            extra_trs.append(tr_slow)
        except audio.AudioError:
            pass
    questions: dict[str, Mapping[str, object]] = {
        "choice_q": {
            "type": "choice",
            "instructions": stem,
            "criteria": opt_map,
        },
    }
    used_trs = [*primary_trs, *extra_trs]
    d_reply = gemini.decide_optional(
        executable=options.executable, input_blocks=blocks, questions=questions, timeout_s=25.0
    )
    if d_reply is None:
        return None, (), None, [], used_trs
    ans = d_reply.answers.get("choice_q")
    raw_probs = ans.get("probabilities") if isinstance(ans, Mapping) else None
    if not isinstance(raw_probs, Mapping):
        return None, (), None, [d_reply], used_trs
    probs = {str(k): float(v) for k, v in raw_probs.items() if isinstance(v, (int, float))}
    k_opts = max(2, len(opt_map))
    if options.preset == "hybrid" and options.endpoint is None:
        eff_min_conf = 0.70 if k_opts == 2 else max(0.55, (1.0 / k_opts) + 0.30)
        eff_min_margin = 0.40 if k_opts == 2 else 0.25
    else:
        eff_min_conf = 0.75 if k_opts == 2 else max(_CONFORMAL_ASK_CONF, (1.0 / k_opts) + 0.35)
        eff_min_margin = 0.50 if k_opts == 2 else _CONFORMAL_ASK_MARGIN
    selected, top_p, margin, accepted = evidence.conformal_select(
        probs,
        min_confidence=eff_min_conf,
        min_margin=eff_min_margin,
        default="unclear",
    )
    wm: dict[str, object] = {
        "choice_probabilities": {k: round(v, 3) for k, v in sorted(probs.items())},
        "conformal_accepted": accepted,
        "top_confidence": top_p,
        "margin": margin,
    }
    if not accepted or selected not in opt_map:
        return None, (), wm, [d_reply], used_trs
    ans_text = f"{selected}. {opt_map[selected]}"
    first_tr = primary_trs[0]
    last_tr = primary_trs[-1]
    loc = evidence.Locus(
        input=inp.label,
        start=first_tr.offset_s,
        end=min(inp.format.duration_s, last_tr.offset_s + last_tr.duration_s),
    )
    chk = evidence.Check(
        name=evidence.CONFORMAL_CHECK,
        result="pass",
        detail=f"decision-1 calibrated choice={selected} (p={top_p:.3f}, margin={margin:.3f})",
    )
    claim = evidence.make_claim(
        id="d0",
        origin="model",
        text=f"Calibrated audio decision selects {ans_text} (p={top_p:.2f}, margin={margin:.2f}).",
        aspect="other",
        scale="phrase" if focus is not None else "work",
        loci=(loc,),
        relation=None,
        basis="audio",
        confidence="high" if top_p >= 0.78 else "medium",
        checks=(evidence.Check(evidence.LOCUS_CHECK, "pass", "within clip bounds"), chk),
    )
    return ans_text, (claim,), wm, [d_reply], used_trs


def _localized_claim_spans(
    inp: Input,
    claims: Sequence[evidence.Claim],
    *,
    max_spans: int,
    window_s: float,
) -> tuple[tuple[float, float], ...]:
    dur = inp.format.duration_s
    if dur <= window_s * 1.2:
        return ((0.0, dur),)
    raw: list[tuple[float, float]] = []
    for c in claims:
        for loc in c.loci:
            if loc.input != inp.label:
                continue
            span_len = loc.end - loc.start
            if span_len <= 0.0 or span_len >= 0.5 * dur:
                continue
            lo = max(0.0, loc.start - 1.0)
            hi = min(dur, loc.end + 1.0)
            if hi - lo > window_s:
                mid = 0.5 * (lo + hi)
                lo = max(0.0, mid - 0.5 * window_s)
                hi = min(dur, lo + window_s)
            if hi > lo:
                raw.append((lo, hi))
    if not raw:
        return ()
    raw.sort()
    merged: list[tuple[float, float]] = [raw[0]]
    for s0, s1 in raw[1:]:
        p0, p1 = merged[-1]
        if s0 <= p1 + 1.0 and (max(p1, s1) - p0) <= window_s:
            merged[-1] = (p0, max(p1, s1))
        else:
            merged.append((s0, s1))
    return tuple(merged[:max_spans])


def _claim_focus_spans(
    inp: Input,
    claims: Sequence[evidence.Claim],
    *,
    max_spans: int,
    window_s: float,
) -> tuple[tuple[float, float], ...]:
    local = _localized_claim_spans(inp, claims, max_spans=max_spans, window_s=window_s)
    if local:
        return local
    return audio.select_roi_spans(inp, max_spans=max_spans, window_s=window_s)


def _clamp_spans(spans: Sequence[tuple[float, float]], duration_s: float) -> tuple[tuple[float, float], ...]:
    out: list[tuple[float, float]] = []
    for s0, s1 in spans:
        lo = max(0.0, min(s0, duration_s))
        hi = max(lo, min(s1, duration_s))
        if hi > lo:
            out.append((lo, hi))
    return tuple(out)


def _is_diagnostic_transport(tr: evidence.Transport) -> str | None:
    parts = Path(tr.path).stem.split("-")
    if len(parts) >= 3 and parts[1] not in ("wire", "full", "excerpt"):
        return parts[1]
    return None


def _bounded_atomic_transports(
    trs: Sequence[evidence.Transport],
    claims: Sequence[evidence.Claim],
    inputs_by_label: Mapping[str, Input],
    options: Options,
) -> list[evidence.Transport]:
    primaries: list[evidence.Transport] = []
    diags: list[tuple[str, evidence.Transport]] = []
    for t in trs:
        dtag = _is_diagnostic_transport(t)
        if dtag is None:
            primaries.append(t)
        else:
            diags.append((dtag, t))
    if not primaries:
        return list(trs[:2])

    distinct_inputs = len({t.input for t in primaries})
    max_per_input = 15.0 if distinct_inputs >= 2 else 30.0
    max_spans = 1 if distinct_inputs >= 2 else 2
    max_total = 40.0 if distinct_inputs >= 2 else 35.0
    win_s = 15.0

    by_label: dict[str, list[evidence.Transport]] = {}
    label_order: list[str] = []
    for t in primaries:
        if t.input not in by_label:
            label_order.append(t.input)
            by_label[t.input] = []
        by_label[t.input].append(t)

    # Precompute aligned spans for long paired inputs in canonical label order (order-invariant under A<->B)
    canon_labels = sorted(by_label)
    local_by_label: dict[str, tuple[tuple[float, float], ...]] = {}
    for lbl in canon_labels:
        inp_c = inputs_by_label.get(lbl)
        if inp_c is not None and sum(t.duration_s for t in by_label[lbl]) > max_per_input:
            local_by_label[lbl] = _localized_claim_spans(inp_c, claims, max_spans=max_spans, window_s=win_s)
    shared_fallback: tuple[tuple[float, float], ...] = ()
    if distinct_inputs >= 2 and local_by_label:
        shared_fallback = next((lsp for lbl in canon_labels if (lsp := local_by_label.get(lbl))), ())
        if not shared_fallback:
            canon_inp = next((inputs_by_label[lbl] for lbl in canon_labels if lbl in inputs_by_label), None)
            if canon_inp is not None:
                shared_fallback = audio.select_roi_spans(canon_inp, max_spans=max_spans, window_s=win_s)

    selected: list[evidence.Transport] = []
    used_s = 0.0
    for lbl in label_order:
        grp = by_label[lbl]
        grp_dur = sum(t.duration_s for t in grp)
        inp = inputs_by_label.get(lbl)
        if grp_dur <= max_per_input or inp is None:
            for t in grp:
                if used_s + t.duration_s <= max_total or not selected:
                    selected.append(t)
                    used_s += t.duration_s
        else:
            spans = local_by_label.get(lbl) or ()
            if not spans and shared_fallback:
                spans = _clamp_spans(shared_fallback, inp.format.duration_s)
            if not spans:
                spans = _claim_focus_spans(inp, claims, max_spans=max_spans, window_s=win_s)
            for sp in spans:
                rtr = audio.wire_transport(inp, options.cache_dir, sp)
                selected.append(rtr)
                used_s += rtr.duration_s

    for dtag, dtr in diags:
        if dtag.startswith("reg_") or dtag.startswith("mushra"):
            continue
        if used_s + dtr.duration_s <= max_total:
            selected.append(dtr)
            used_s += dtr.duration_s
            break
    return selected


def _tier1_post_atomic_check(
    claims: Sequence[evidence.Claim],
    wire_transports: Sequence[evidence.Transport],
    ctx_views: Sequence[prompts.ContextView],
    profile: Measurement | None,
    options: Options,
    *,
    swapped_transports: Sequence[evidence.Transport] | None = None,
    inputs: Sequence[Input] = (),
) -> tuple[tuple[evidence.Claim, ...], list[gemini.DecisionReply], list[str]]:
    if not _decisions_enabled(options):
        return tuple(claims), [], []
    model_claims = [c for c in claims if c.origin == "model" and c.status != "contradicted"][:16]
    if not model_claims or not wire_transports:
        return tuple(claims), [], []

    inputs_by_label = {inp.label: inp for inp in inputs}
    bounded_trs = _bounded_atomic_transports(wire_transports, model_claims, inputs_by_label, options)
    bounded_swap = (
        _bounded_atomic_transports(swapped_transports, model_claims, inputs_by_label, options)
        if swapped_transports
        else None
    )

    questions: dict[str, Mapping[str, object]] = {
        f"q_{idx}": {
            "type": "noul",
            "instructions": (
                f"Is the following perceptual claim directly supported by the supplied audio? "
                f"Claim ({c.aspect}, {c.scale}): {c.text}"
            ),
        }
        for idx, c in enumerate(model_claims)
    }
    dsp_note = ""
    if profile is not None and profile.result.get("available"):
        slim = {
            k: profile.result[k]
            for k in (
                "band_modulation_db",
                "band_voice_clarity",
                "high_vs_lower_db",
                "opening_attack_rise_ms",
            )
            if k in profile.result
        }
        if slim:
            dsp_note = f"\nDSP metrics: {json.dumps(slim, ensure_ascii=False, sort_keys=True)}"

    def _build_audio_blocks(trs: Sequence[evidence.Transport]) -> list[Mapping[str, object]]:
        blks: list[Mapping[str, object]] = []
        for t in trs:
            dtag = _is_diagnostic_transport(t)
            diag_hint = f" [{dtag}]" if dtag else ""
            off_hint = f", offset {t.offset_s:.1f}s" if t.offset_s > 0.0 else ""
            blks.append(
                {"type": "text", "text": f"\nClip {t.input}{diag_hint} ({t.duration_s:.1f}s{off_hint}):"}
            )
            blks.append({"type": "audio_path", "path": t.path})
        if dsp_note:
            blks.append({"type": "text", "text": dsp_note})
        return blks

    jobs: list[tuple[str, list[Mapping[str, object]]]] = [("audio", _build_audio_blocks(bounded_trs))]
    if bounded_swap:
        jobs.append(("swap", _build_audio_blocks(bounded_swap)))
    if ctx_views:
        ctx_text = "\n\n".join(f"[{cv.label} ({cv.kind})]\n{cv.text[:8000]}" for cv in ctx_views)
        jobs.append(
            (
                "text_only",
                [
                    {
                        "type": "text",
                        "text": (
                            "Supplied text context ONLY (no audio is present). Judge whether the claim can "
                            f"be inferred purely from this text:\n{ctx_text}"
                        ),
                    }
                ],
            )
        )

    raw_res = _run_parallel(
        lambda item: (
            item[0],
            gemini.decide_optional(
                executable=options.executable, input_blocks=item[1], questions=questions, timeout_s=25.0
            ),
        ),
        jobs,
        max_workers=len(jobs),
    )

    by_tag: dict[str, gemini.DecisionReply] = {tag: rep for tag, rep in raw_res if rep is not None}
    if "audio" not in by_tag:
        return tuple(claims), list(by_tag.values()), []

    scores: dict[str, dict[str, float]] = {}
    scored_any = False
    for idx, c in enumerate(model_claims):
        qk = f"q_{idx}"
        p_audio = _answer_prob_opt(by_tag["audio"].answers.get(qk))
        if p_audio is None:
            scores[c.id] = {}
            continue
        scored_any = True
        entry: dict[str, float] = {"p_audio": p_audio}
        if "swap" in by_tag and c.relation == "differs":
            p_swap = _answer_prob_opt(by_tag["swap"].answers.get(qk))
            if p_swap is not None:
                entry["p_swap"] = p_swap
        if "text_only" in by_tag:
            p_text = _answer_prob_opt(by_tag["text_only"].answers.get(qk))
            if p_text is not None:
                entry["p_text_only"] = p_text
        scores[c.id] = entry

    updated, notes = evidence.apply_atomic_checks(
        claims,
        scores,
        support_threshold=_ATOMIC_SUPPORT_PROB,
        symmetry_tol=_ATOMIC_SYMMETRY_TOL,
        context_margin=_ATOMIC_CONTEXT_MARGIN,
    )
    lims = [*([LIM_DECISION_POST] if scored_any else []), *(f"MODEL_OUTPUT_ADJUSTED: {n}" for n in notes)]
    return updated, list(by_tag.values()), lims


def _tier1_multi_anchor_mushra(
    ref_input: Input,
    options: Options,
) -> tuple[bool, float, str, list[gemini.DecisionReply], list[evidence.Transport]] | None:
    if not _decisions_enabled(options):
        return None
    dur = ref_input.format.duration_s
    if dur < 2.0:
        return None
    win = min(3.5, max(1.0, dur * 0.35))
    roi = audio.select_roi_spans(ref_input, max_spans=2, window_s=win)
    spans: list[tuple[float, float]] = list(roi)
    if len(spans) < 2:
        s0_a = min(max(0.0, dur * 0.1), max(0.0, dur - win))
        s1_a = min(max(s0_a + win, dur * 0.55), max(0.0, dur - win))
        spans = [(s0_a, min(dur, s0_a + win))]
        if s1_a > s0_a + 0.5 and (s1_a + win) <= dur + 0.05:
            spans.append((s1_a, min(dur, s1_a + win)))
    anchor_sets: list[dict[str, evidence.Transport]] = []
    all_trs: list[evidence.Transport] = []
    for sp in spans:
        try:
            aset = audio.diagnostic_mushra_anchor_set(ref_input, sp, options.cache_dir, wire=True)
            anchor_sets.append(aset)
            all_trs.extend(aset.values())
        except audio.AudioError:
            return None

    mushra_qs: dict[str, Mapping[str, object]] = {
        "full_fidelity": {
            "type": "score",
            "instructions": (
                "Compare Candidate X against Reference R. Rate how faithful Candidate X is to Reference R "
                "in full frequency range, bass/mid warmth, and upper clarity."
            ),
            "criteria": [
                "Severely degraded, thin, hollow, or heavily muffled compared to Reference R",
                "Clearly degraded compared to Reference R",
                "Moderately degraded compared to Reference R",
                "Slightly degraded compared to Reference R",
                "Indistinguishable from Reference R (full-band faithful match)",
            ],
        },
        "is_muffled": {
            "type": "noul",
            "instructions": (
                "Does Candidate X sound heavily muffled or low-pass filtered compared to Reference R?"
            ),
        },
    }
    tasks_m = [
        (si, name, aset["ref"], tr)
        for si, aset in enumerate(anchor_sets)
        for name, tr in aset.items()
        if "ref" in aset
    ]

    def _score_one(
        item: tuple[int, str, evidence.Transport, evidence.Transport],
    ) -> tuple[int, str, gemini.DecisionReply | None]:
        si, name, ref_tr, tr = item
        rep = gemini.decide_optional(
            executable=options.executable,
            input_blocks=[
                {"type": "text", "text": "Reference R:"},
                {"type": "audio_path", "path": ref_tr.path},
                {"type": "text", "text": "\nCandidate X:"},
                {"type": "audio_path", "path": tr.path},
            ],
            questions=mushra_qs,
            timeout_s=20.0,
        )
        return si, name, rep

    with ThreadPoolExecutor(max_workers=min(10, len(tasks_m))) as pool:
        results_m = list(pool.map(_score_one, tasks_m))

    replies_m: list[gemini.DecisionReply] = []
    span_scores: list[dict[str, dict[str, float]]] = [{} for _ in anchor_sets]
    for si, name, rep in results_m:
        if rep is None:
            return None
        replies_m.append(rep)
        fid_a = rep.answers.get("full_fidelity")
        muf_a = rep.answers.get("is_muffled")
        fid_raw = fid_a.get("score") if isinstance(fid_a, Mapping) else None
        fid = float(fid_raw) if isinstance(fid_raw, (int, float)) else 0.0
        muf = _answer_prob(muf_a, 0.5)
        span_scores[si][name] = {"fidelity": fid, "muffled": muf}

    passed, p_null, detail = evidence.evaluate_multi_anchor_mushra(span_scores)
    return passed, p_null, detail, replies_m, all_trs


_IMITATION_TARGET_RE = re.compile(
    r"\b(?:imitat\w*|canon\w*|counterpoint|contrapunt\w*|fugue|fugal|"
    r"call[- ]and[- ]response|answer(?:s|ing)?\s+(?:each|one)|echo(?:es|ing)?)\b"
    r"|模仿|卡农|复调|对位|赋格|呼应",
    re.IGNORECASE,
)
_IMITATION_CLAIM_RE = re.compile(
    r"\b(?:imitat\w*|canon\w*|staggered|counterpoint|contrapunt\w*|fugue|motif|recur\w*|echo(?:es|ing)?|answer(?:s|ing)?)\b"
    r"|模仿|卡农|复调|对位|交替进入|主题再现",
    re.IGNORECASE,
)
_IMITATION_DENY_RE = re.compile(
    r"\bno\s+staggered\s+canon\b|\bsimultaneous\s+register\s+entries\b|\bunrelated\s+melod\w*\b"
    r"|\b(?:never|no|not|without|neither|nor|lacks?|lacking|absent|none|fails?\s+to"
    r"|do(?:es)?\s+not|did\s+not|don't|doesn't|didn't)\b.{0,28}"
    r"\b(?:imitat\w*|canon\w*|counterpoint|contrapunt\w*|fugue|fugal|echo(?:es|ing)?|answer(?:s|ing)?|staggered)\b"
    r"|(?:没有任何|没有|从未|从不|并未|并无|并不|毫不|缺乏|缺少|不存在|无).{0,12}"
    r"(?:模仿|卡农|复调|对位|交替进入|呼应|赋格)"
    r"|(?:模仿|卡农|复调|对位).{0,6}(?:缺失|不存在|消失)",
    re.IGNORECASE,
)
_PRESERVE_TARGET_RE = re.compile(
    r"\b(?:unchanged|intact|preserved?|untouched)\b"
    r"|\b(?:stay|stays|remain|remains|keep)\b.{0,30}\b(?:unchanged|intact|the\s+same)\b"
    r"|保持不变|维持不变|不变|原样|未变",
    re.IGNORECASE,
)
_PRESERVE_CLAIM_POS_RE = re.compile(
    r"\b(?:unchanged|intact|preserved?|untouched|identical|retained|the\s+same)\b|保持不变|未变|无变化|保留",
    re.IGNORECASE,
)
_CHANGE_CLAIM_RE = re.compile(
    r"\b(?:changed|altered|modified|shifted|violated|louder|quieter|brighter|darker|faster|slower|muted|removed)\b"
    r"|改变|变化|违反|更响|更轻|更亮|更暗|静音|移除",
    re.IGNORECASE,
)
_AVOID_TARGET_RE = re.compile(
    r"\b(?:avoid\w*|no|not|without|free\s+of|clean\s+of|prevent\w*|eliminat\w*|absence\s+of|never)\b"
    r"|避免|不要|不得|不可|勿|无|没有|防止|消除|去除|杜绝",
    re.IGNORECASE,
)
_ABSENCE_CLAIM_RE = re.compile(
    r"\b(?:no|not|never|without|free\s+of|clean\s+of|absent|none\s+detected|no\s+sign\s+of|clean)\b"
    r"|无|没有|未听到|未检测到|未出现|不存在|干净|纯净|清晰",
    re.IGNORECASE,
)
_RESONANCE_TARGET_RE = re.compile(r"\b(?:resonanc\w*|whistl\w*)\b|啸叫|共振", re.IGNORECASE)
_TUNING_TARGET_RE = re.compile(
    r"\b(?:in[- ]tune|out[- ]of[- ]tune|tun(?:e|ed|ing)|inton\w*|detun\w*|beating)\b|音准|走音|跑调|拍音",
    re.IGNORECASE,
)
_OUT_OF_TUNE_CLAIM_RE = re.compile(
    r"\b(?:out[- ]of[- ]tune|detun(?:ed|ing)|mistun\w*)\b|走音|跑调|偏音",
    re.IGNORECASE,
)
_IN_TUNE_CLAIM_RE = re.compile(
    r"\b(?:in[- ]tune|mutually\s+aligned|no\s+detun\w*|no\s+beating)\b|音准良好|合拍|无走音|准确",
    re.IGNORECASE,
)
_TARGET_DOMAIN_ASPECTS: tuple[tuple[re.Pattern[str], frozenset[str]], ...] = (
    (
        re.compile(
            r"\b(?:loud\w*|quiet\w*|soft\w*|volume|level|dynamic\w*|balance|prominent|buried|gain|crescendo|diminuendo)\b|响度|音量|平衡|轻|响",
            re.IGNORECASE,
        ),
        frozenset({"dynamics"}),
    ),
    (
        re.compile(
            r"\b(?:attack|onset|strike|swell|staccato|legato|detached|articulat\w*|percussive)\b|起音|奏法|断奏|连奏",
            re.IGNORECASE,
        ),
        frozenset({"articulation"}),
    ),
    (
        re.compile(
            r"\b(?:timbre|tone|clean|bright\w*|dark\w*|warm\w*|harsh\w*|muffled|resonanc\w*|whistl\w*"
            r"|rolloff|color|colour|distort\w*|clip(?:ping|ped)?|noise|hiss)\b"
            r"|音色|明亮|发闷|共振|啸叫|失真|削波|底噪|噪音",
            re.IGNORECASE,
        ),
        frozenset({"timbre", "production"}),
    ),
    (
        re.compile(
            r"\b(?:tun(?:e|ed|ing)|pitch\w*|detun\w*|inton\w*|beating|cents?|octave|sharp|flat)\b|音准|音高|拍音|走音",
            re.IGNORECASE,
        ),
        frozenset({"tuning", "pitch"}),
    ),
    (
        re.compile(
            r"\b(?:rhythm\w*|pulse|tempo|beat\w*|meter|steady|groove|timing)\b|节奏|节拍|律动|速度",
            re.IGNORECASE,
        ),
        frozenset({"rhythm"}),
    ),
    (
        re.compile(
            r"\b(?:stereo|pan(?:ned|ning)?|width|wide|narrow|reverb|space|spatial|room)\b|声场|立体声|混响|声像",
            re.IGNORECASE,
        ),
        frozenset({"space"}),
    ),
    (
        re.compile(
            r"\b(?:texture|polyphon\w*|voices?|registers?|entr(?:y|ies)|layers?|"
            r"sub[- ]?bass|bass|upper|lower)\b|织体|声部|音区|进入",
            re.IGNORECASE,
        ),
        frozenset({"texture", "voice", "dynamics"}),
    ),
    (
        re.compile(
            r"\b(?:form|section\w*|intro|ending|return\w*|motif|theme|phrase|passage|structur\w*)\b|曲式|段落|主题|动机",
            re.IGNORECASE,
        ),
        frozenset({"form", "motif", "texture"}),
    ),
)
_REVIEW_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "onto",
        "over",
        "each",
        "one",
        "two",
        "all",
        "whole",
        "part",
        "parts",
        "another",
        "other",
        "keep",
        "stay",
        "stays",
        "remain",
        "remains",
        "should",
        "must",
        "sound",
        "audio",
        "music",
        "clip",
        "render",
        "passage",
        "avoid",
        "without",
        "free",
        "应该",
        "需要",
        "保持",
        "声音",
        "音频",
        "声部",
        "不能",
        "不要",
        "避免",
        "没有",
        "任何",
    }
)


def _claim_is_credible_support(claim: evidence.Claim) -> bool:
    if claim.status in ("contradicted", "ungrounded"):
        return False
    if claim.basis == "context":
        return False
    if any(
        ch.name in (evidence.ATOMIC_CHECK, evidence.CONTEXT_CHECK) and ch.result == "fail"
        for ch in claim.checks
    ):
        return False
    return not (claim.origin == "model" and claim.confidence == "low" and claim.status != "consistent")


def _stl_claim_target_and_result(claim: evidence.Claim) -> tuple[str, str] | None:
    if claim.origin != "measurement":
        return None
    stl_chk = next((ch for ch in claim.checks if ch.name == evidence.STL_CHECK), None)
    if stl_chk is None:
        return None
    m = re.fullmatch(
        r"STL protection (.+) (?:satisfied|violated) \(robustness [^()]*\)", stl_chk.detail, re.S
    )
    if m is None:
        m = re.search(
            r"protected item (.+) \([^()]*\): (?:satisfied|violated) with robustness margin ",
            claim.text,
            re.S,
        )
    if m is None:
        return None
    return m.group(1), stl_chk.result


def _target_domain_aspects(ttext: str) -> set[str]:
    matched: set[str] = set()
    for pat, aspects in _TARGET_DOMAIN_ASPECTS:
        if pat.search(ttext):
            matched.update(aspects)
    return matched


def _content_tokens(text: str) -> set[str]:
    toks = {tok for tok in re.findall(r"[a-z]{3,}", text.lower()) if tok not in _REVIEW_STOPWORDS}
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in _REVIEW_STOPWORDS:
                toks.add(bg)
    return toks


def _voices_match(v1: str | None, v2: str | None) -> bool:
    if not v1 or not v2:
        return True
    a, b = v1.strip().lower(), v2.strip().lower()
    return a == b or a in b or b in a


def _token_negated_in_text(tok: str, text: str) -> bool:
    low = text.lower()
    if re.search(
        rf"\b(?:no|not|never|without|lacks?|lacking|absent|missing)\b.{{0,24}}\b{re.escape(tok)}\w*\b",
        low,
    ):
        return True
    return bool(
        re.search(rf"(?:没有任何|没有|未|并未|并无|无|缺乏|缺少|不存在).{{0,8}}{re.escape(tok)}", text)
    )


def _dim_aspects(dim: str) -> frozenset[str]:
    if dim == "loudness":
        return frozenset({"dynamics"})
    if dim in ("attack", "articulation_length"):
        return frozenset({"articulation"})
    if dim == "pitch":
        return frozenset({"pitch", "tuning"})
    if dim in ("brightness", "resonance"):
        return frozenset({"timbre", "production"})
    if dim in ("tempo", "timing"):
        return frozenset({"rhythm"})
    if dim in ("stereo_width", "pan", "reverb"):
        return frozenset({"space"})
    return frozenset({"texture", "voice", "form"})


def _evaluate_claim_against_target(
    tid: str,
    ttext: str,
    protect_loci: Sequence[tuple[float, float, str | None]],
    claim: evidence.Claim,
) -> str:
    """Classify claim against target as 'supports', 'contradicts', or 'irrelevant'."""
    stl_info = _stl_claim_target_and_result(claim)
    if stl_info is not None:
        if stl_info[0] != tid:
            return "irrelevant"
        if stl_info[1] == "pass":
            return "supports"
        if stl_info[1] == "fail":
            return "contradicts"
        return "irrelevant"

    overlaps: list[tuple[evidence.Locus, str | None]] = []
    if protect_loci:
        overlaps = [
            (loc, pvoice)
            for loc in claim.loci
            for ps, pe, pvoice in protect_loci
            if min(loc.end, pe) > max(loc.start, ps)
        ]
        if overlaps and not any(_voices_match(loc.voice, pv) for loc, pv in overlaps):
            return "irrelevant"

    if _PRESERVE_TARGET_RE.search(ttext):
        if protect_loci and not overlaps:
            return "irrelevant"
        if claim.relation == "differs":
            return "contradicts"
        if claim.relation == "unchanged":
            return "supports"
        if claim.origin == "measurement":
            return "irrelevant"
        if _PRESERVE_CLAIM_POS_RE.search(claim.text) and not re.search(
            r"\b(?:not|no\s+longer|never)\b|不再|未能|并未|没有", claim.text, re.IGNORECASE
        ):
            return "supports"
        if _CHANGE_CLAIM_RE.search(claim.text):
            return "contradicts"
        return "irrelevant"

    if _IMITATION_TARGET_RE.search(ttext):
        target_wants_presence = not bool(_AVOID_TARGET_RE.search(ttext))
        is_imit_claim = (
            claim.relation in ("imitates", "answers", "repeats", "varies", "returns", "doubles")
            or claim.aspect == "motif"
            or bool(_IMITATION_CLAIM_RE.search(claim.text))
            or (claim.origin == "measurement" and "register entry" in claim.text.lower())
        )
        if not is_imit_claim:
            return "irrelevant"
        claim_present = not bool(_IMITATION_DENY_RE.search(claim.text))
        return "supports" if claim_present == target_wants_presence else "contradicts"

    if _RESONANCE_TARGET_RE.search(ttext):
        wants_absence = bool(_AVOID_TARGET_RE.search(ttext))
        if not (claim.aspect in ("timbre", "production") or _RESONANCE_TARGET_RE.search(claim.text)):
            return "irrelevant"
        if _RESONANCE_TARGET_RE.search(claim.text):
            claim_absent = bool(_ABSENCE_CLAIM_RE.search(claim.text))
            return "supports" if claim_absent == wants_absence else "contradicts"
        return "irrelevant"

    if _TUNING_TARGET_RE.search(ttext):
        if not (claim.aspect in ("tuning", "pitch") or _TUNING_TARGET_RE.search(claim.text)):
            return "irrelevant"
        target_mentions_defect = bool(
            _OUT_OF_TUNE_CLAIM_RE.search(ttext) or re.search(r"\bbeating\b|拍音", ttext, re.IGNORECASE)
        )
        target_wants_in_tune = (
            bool(_IN_TUNE_CLAIM_RE.search(ttext))
            or (target_mentions_defect and bool(_AVOID_TARGET_RE.search(ttext)))
            or (not target_mentions_defect and not bool(_AVOID_TARGET_RE.search(ttext)))
        )
        if _IN_TUNE_CLAIM_RE.search(claim.text):
            return "supports" if target_wants_in_tune else "contradicts"
        if _OUT_OF_TUNE_CLAIM_RE.search(claim.text) and not _ABSENCE_CLAIM_RE.search(claim.text):
            return "contradicts" if target_wants_in_tune else "supports"
        if _ABSENCE_CLAIM_RE.search(claim.text) and (
            _OUT_OF_TUNE_CLAIM_RE.search(claim.text)
            or re.search(r"\bbeating\b|拍音", claim.text, re.IGNORECASE)
        ):
            return "supports" if target_wants_in_tune else "contradicts"

    t_dims, _ = evidence.extract_text_dimensions(ttext, include_absolute=True)
    if t_dims:
        if claim.origin == "measurement":
            allowed_aspects = frozenset().union(*(_dim_aspects(d) for d in t_dims))
            if claim.aspect not in allowed_aspects:
                return "irrelevant"
        c_dims, c_amb = evidence.extract_text_dimensions(claim.text, include_absolute=True)
        shared = set(t_dims) & set(c_dims)
        for dim in shared:
            t_sign, t_neg = t_dims[dim]
            c_sign, c_neg = c_dims[dim]
            if not t_neg:
                if (not c_neg and c_sign != t_sign) or (c_neg and c_sign == t_sign):
                    return "contradicts"
            elif not c_neg and c_sign == t_sign:
                return "contradicts"
        all_supported = True
        for dim, (t_sign, t_neg) in t_dims.items():
            if dim in c_amb or dim not in c_dims:
                all_supported = False
                break
            c_sign, c_neg = c_dims[dim]
            if not t_neg:
                if c_neg or c_sign != t_sign:
                    all_supported = False
                    break
            elif not ((not c_neg and c_sign == -t_sign) or (c_neg and c_sign == t_sign)):
                all_supported = False
                break
        return "supports" if all_supported else "irrelevant"

    domain_aspects = _target_domain_aspects(ttext)
    t_toks = _content_tokens(ttext)
    c_toks = _content_tokens(claim.text)
    shared_toks = t_toks & c_toks
    relevant = bool((domain_aspects and claim.aspect in domain_aspects) or shared_toks)
    if not relevant:
        return "irrelevant"

    if _AVOID_TARGET_RE.search(ttext):
        return "supports" if _ABSENCE_CLAIM_RE.search(claim.text) else "contradicts"
    if shared_toks and any(_token_negated_in_text(tok, claim.text) for tok in shared_toks):
        return "contradicts"
    return "supports"


def _gate_review_assessment(
    tid: str,
    ttext: str,
    protect_loci: Sequence[tuple[float, float, str | None]],
    proposed_verdict: str,
    candidate_claims: Sequence[evidence.Claim],
    all_assessable: Sequence[evidence.Claim],
    *,
    use_all_for_citations: bool,
) -> tuple[str, tuple[str, ...], str | None]:
    """Enforce hard STL protection failures, audio-grounding, and directional/polarity alignment."""
    stl_fails = [
        c
        for c in all_assessable
        if (info := _stl_claim_target_and_result(c)) is not None and info == (tid, "fail")
    ]
    if stl_fails:
        fail_ids = tuple(c.id for c in stl_fails)
        if proposed_verdict != "not-met":
            return "not-met", fail_ids, f"STL protection {tid} violated"
        extra_contra = [
            c.id
            for c in candidate_claims
            if c.id not in fail_ids
            and _claim_is_credible_support(c)
            and _evaluate_claim_against_target(tid, ttext, protect_loci, c) == "contradicts"
        ]
        return "not-met", (*fail_ids, *extra_contra), None

    raw_ids = () if use_all_for_citations else tuple(c.id for c in candidate_claims)
    credible = [c for c in candidate_claims if _claim_is_credible_support(c)]
    supporting: list[evidence.Claim] = []
    contradicting: list[evidence.Claim] = []
    for c in credible:
        rel = _evaluate_claim_against_target(tid, ttext, protect_loci, c)
        if rel == "supports":
            supporting.append(c)
        elif rel == "contradicts":
            contradicting.append(c)
    has_stl_pass = any(
        (info := _stl_claim_target_and_result(c)) is not None and info == (tid, "pass") for c in credible
    )

    if proposed_verdict == "met":
        if not candidate_claims:
            return "unclear", (), "no supporting claims cited"
        if not credible:
            return "unclear", raw_ids, "cited claims lack audio grounding or confidence"
        if not supporting:
            reason = (
                "cited claims contradict target" if contradicting else "cited claims do not address target"
            )
            return "unclear", raw_ids, reason
        if contradicting and not has_stl_pass:
            return "unclear", raw_ids, "credible counter-evidence contradicts target"
        if not has_stl_pass and any(
            c.origin == "measurement"
            and _claim_is_credible_support(c)
            and _evaluate_claim_against_target(tid, ttext, protect_loci, c) == "contradicts"
            for c in all_assessable
        ):
            return "unclear", raw_ids, "measured evidence contradicts target"
        cited = tuple(c.id for c in supporting[:6]) if use_all_for_citations else raw_ids
        return "met", cited, None

    if proposed_verdict in ("partly", "not-met"):
        if not candidate_claims:
            return "unclear", (), "no supporting claims cited"
        if not credible:
            return "unclear", raw_ids, "cited claims lack audio grounding or confidence"
        rel_pool = contradicting if proposed_verdict == "not-met" else [*supporting, *contradicting]
        if use_all_for_citations and not rel_pool:
            return "unclear", (), "insufficient relevant supporting claims"
        cited = tuple(c.id for c in rel_pool[:6]) if use_all_for_citations else raw_ids
        return proposed_verdict, cited, None

    cited = tuple(c.id for c in [*supporting, *contradicting][:6]) if use_all_for_citations else raw_ids
    return "unclear", cited, None


def _review_adjusted_summary(assessments: Sequence[Assessment]) -> str:
    parts = [f"{a.target}={a.verdict}" for a in assessments]
    return f"Review assessments adjusted after evidence gating: {', '.join(parts)}."


def _tier1_review_pass2(
    brief: Brief,
    brief_view: prompts.BriefView,
    assessable: Sequence[evidence.Claim],
    options: Options,
) -> tuple[tuple[Assessment, ...], str, list[gemini.DecisionReply]] | None:
    if not _decisions_enabled(options):
        return None
    listed = (
        "\n".join(f"[{idx}] ({c.id}) {_format_claim_for_assessment(c)}" for idx, c in enumerate(assessable))
        or "(no claims)"
    )
    targets: list[tuple[str, str, str, tuple[tuple[float, float, str | None], ...]]] = [
        (g.id, g.text, g.text, ()) for g in brief.goals
    ]
    for item in brief_view.protect:
        if isinstance(item, tuple):
            targets.append((item[0], item[1], item[1], ()))
        else:
            extra = f" [STL monitor: {item.stl_summary}]" if item.stl_summary else ""
            targets.append((item.id, item.text, f"{item.text}{extra}", item.loci))
    if not targets:
        return None

    criteria: dict[str, str] = {
        "met": (
            "Objective measurement claims and/or listening claims directly confirm "
            "the goal or protection is satisfied."
        ),
        "partly": "Evidence shows the goal is only partially met or mildly compromised.",
        "not-met": (
            "Objective measurement claims or corroborated listening claims clearly show "
            "the goal is violated or defective."
        ),
        "unclear": "No claim directly addresses this goal, or evidence is ambiguous/insufficient.",
    }
    questions: dict[str, Mapping[str, object]] = {
        f"v_{idx}": {
            "type": "choice",
            "instructions": (
                f"Assess target {tid}: {prompt_text}\n"
                "Treat deterministic measurement claims (origin=measurement, STL robustness) "
                "as primary evidence over vague impressions. Choose the single best verdict."
            ),
            "criteria": criteria,
        }
        for idx, (tid, _raw_text, prompt_text, _ploci) in enumerate(targets)
    }
    d_reply = gemini.decide_optional(
        executable=options.executable,
        input_blocks=[
            {
                "type": "text",
                "text": (
                    f"Goal-blind claims and deterministic measurements about the audio render:\n{listed}\n"
                ),
            }
        ],
        questions=questions,
        timeout_s=20.0,
    )
    if d_reply is None:
        return None

    assessments: list[Assessment] = []
    notes_sum: list[str] = []
    for idx, (tid, raw_text, _prompt_text, ploci) in enumerate(targets):
        ans = d_reply.answers.get(f"v_{idx}")
        raw_probs = ans.get("probabilities") if isinstance(ans, Mapping) else None
        if not isinstance(raw_probs, Mapping):
            return None
        probs = {str(k): float(v) for k, v in raw_probs.items() if isinstance(v, (int, float))}
        top_v = max(probs.items(), key=lambda kv: kv[1])[0] if probs else "unclear"
        verdict, conf, margin, ok = evidence.conformal_select(
            probs,
            min_confidence=_CONFORMAL_REVIEW_FLAG_CONF,
            min_margin=_CONFORMAL_REVIEW_FLAG_MARGIN,
            default="unclear",
        )
        if verdict not in evidence.VERDICTS:
            verdict = "unclear"
        final_verdict, cited_ids, adjust_reason = _gate_review_assessment(
            tid,
            raw_text,
            ploci,
            verdict,
            assessable,
            assessable,
            use_all_for_citations=True,
        )
        if adjust_reason is not None:
            note = (
                f"Calibrated conformal assessment: {final_verdict} (p={conf:.2f}, margin={margin:.2f}; "
                f"raw_top={top_v}, {adjust_reason})."
            )
        else:
            note = (
                f"Calibrated conformal assessment: {final_verdict} (p={conf:.2f}, margin={margin:.2f}; "
                f"raw_top={top_v}, gate={'accepted' if ok else 'abstained'})."
            )
        assessments.append(Assessment(target=tid, verdict=final_verdict, claims=cited_ids, note=note))
        notes_sum.append(f"{tid}={final_verdict} ({conf:.2f})")
    summary = f"Conformal goal-blind review assessments: {', '.join(notes_sum)}."
    return tuple(assessments), summary, [d_reply]


def _tier1_fuse_compare_diagnoses(
    inputs: Sequence[Input],
    diff: Measurement,
    det_claims: Sequence[evidence.Claim],
    options: Options,
) -> tuple[tuple[evidence.Claim, ...], list[gemini.DecisionReply]]:
    if not _decisions_enabled(options):
        return tuple(det_claims), []
    diags = diff.result.get("diagnoses")
    if not isinstance(diags, list) or not diags or not det_claims:
        return tuple(det_claims), []
    lag = float(diff.result.get("lag_s", 0.0))
    updated = list(det_claims)
    d_replies: list[gemini.DecisionReply] = []
    qs: dict[str, Mapping[str, object]] = {
        "is_balance": {
            "type": "noul",
            "instructions": (
                "Between Clip A and Clip B, is the primary change a sustained loudness or mix-balance "
                "level shift of a voice (rather than only a sharper/softer note attack envelope)?"
            ),
        }
    }
    for idx, (claim, diag) in enumerate(zip(det_claims, diags, strict=False)):
        if not isinstance(diag, Mapping):
            continue
        raw_m = diag.get("metrics")
        metrics: Mapping[str, Any] = raw_m if isinstance(raw_m, Mapping) else {}
        rms_db = abs(float(metrics.get("rms_db") or 0.0))
        onset_r = float(metrics.get("onset_res_ratio") or 0.0)
        borderline_bal = rms_db >= 2.0 and onset_r >= 1.8 and diag.get("change_kind") in ("attack", "balance")
        if not (borderline_bal or bool(diag.get("voi"))):
            continue
        start, end = float(diag["start"]), float(diag["end"])
        wa = (max(0.0, start), min(inputs[0].format.duration_s, max(start + 1.0, end)))
        wb = (max(0.0, wa[0] + lag), min(inputs[1].format.duration_s, wa[1] + lag))
        if wa[1] <= wa[0] or wb[1] <= wb[0]:
            continue
        tr_a = audio.wire_transport(inputs[0], options.cache_dir, wa)
        tr_b = audio.wire_transport(inputs[1], options.cache_dir, wb)
        blks_pair = [
            [
                {"type": "text", "text": "Clip A:"},
                {"type": "audio_path", "path": first.path},
                {"type": "text", "text": "\nClip B:"},
                {"type": "audio_path", "path": second.path},
            ]
            for first, second in ((tr_a, tr_b), (tr_b, tr_a))
        ]
        reps_pair = _run_parallel(
            lambda blks: gemini.decide_optional(
                executable=options.executable, input_blocks=blks, questions=qs
            ),
            blks_pair,
            max_workers=2,
        )
        probs_bal = []
        for rep in reps_pair:
            if rep is not None:
                d_replies.append(rep)
                probs_bal.append(_answer_prob(rep.answers.get("is_balance"), 0.5))
        if not probs_bal or not borderline_bal:
            continue
        p_d1 = sum(probs_bal) / len(probs_bal)
        dsp_logit = (rms_db - 2.4) * 1.2 - max(0.0, onset_r - 2.8) * 0.4
        p_fused = evidence.fuse_log_odds(dsp_logit, p_d1, weight=1.0)
        if p_fused >= 0.55 and claim.aspect != "dynamics":
            chk = evidence.Check(
                name=evidence.ATOMIC_CHECK,
                result="pass",
                detail=(
                    f"DSP+Decision-1 log-odds fusion balance p={p_fused:.2f} "
                    f"(d1={p_d1:.2f}, rms={rms_db:.1f} dB)"
                ),
            )
            chks = (*claim.checks, chk)
            updated[idx] = replace(
                claim,
                aspect="dynamics",
                text=f"Voice level / mix balance shift ({start:.2f}-{end:.2f} s, fused p={p_fused:.2f}).",
                checks=chks,
                status=evidence.derive_status(claim.loci, chks),
            )
    return tuple(updated), d_replies


def _with_tier05(
    local_fn: Callable[[], Any],
    inp: Input,
    options: Options,
    *,
    task: str,
    focus: tuple[float, float] | None,
    question: str | None = None,
) -> tuple[Any, tuple[Measurement | None, Mapping[str, object] | None, float]]:
    if (options.sidecar or "").strip() and not options.dry_run:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_loc = pool.submit(local_fn)
            f_t05 = pool.submit(_tier05_extract, inp, options, task=task, focus=focus, question=question)
            return f_loc.result(), f_t05.result()
    return local_fn(), _tier05_extract(inp, options, task=task, focus=focus, question=question)


def _base_tier_lims(t05_meas: Measurement | None, pre_replies: Sequence[gemini.DecisionReply]) -> list[str]:
    lims: list[str] = []
    if t05_meas is not None:
        lims.append(LIM_TIER05)
    if pre_replies:
        lims.append(LIM_DECISION_PRE)
    return lims


def _try_tier05_choice(
    task: str,
    request: Request,
    inputs: Sequence[Input],
    ctx_files: Sequence[ContextFile],
    measurements: Sequence[Measurement],
    question: str,
    t05: tuple[Measurement | None, Mapping[str, object] | None, float],
    options: Options,
    focus: tuple[float, float] | None,
) -> tuple[tuple[Evidence, int] | None, dict[str, object] | None]:
    t05_meas, t05_raw, t05_lat = t05
    if t05_meas is None or t05_raw is None:
        return None, None
    t05_ans, t05_claims, t05_wm = _tier05_conformal_choice(
        inputs[0], question, t05_meas, t05_raw, options, focus=focus
    )
    if t05_ans is None:
        return None, t05_wm
    return (
        _direct_choice_evidence(
            task=task,
            request=request,
            inputs=inputs,
            contexts=ctx_files,
            transports=(),
            measurements=measurements,
            claims=t05_claims,
            answer=t05_ans,
            producer=_tier05_producer(options, method=t05_meas.method, question=question, latency_s=t05_lat),
            called_model=False,
            extra_lims=(LIM_TIER05, LIM_CONFORMAL_SELECTIVE),
        ),
        t05_wm,
    )


def _try_tier1_choice(
    task: str,
    request: Request,
    inputs: Sequence[Input],
    transports: Sequence[evidence.Transport],
    ctx_files: Sequence[ContextFile],
    measurements: Sequence[Measurement],
    question: str,
    profile: Measurement | None,
    options: Options,
    focus: tuple[float, float] | None,
    has_t05: bool,
    *,
    include_bands: bool = False,
    include_slow: bool = False,
) -> tuple[tuple[Evidence, int] | None, dict[str, object] | None, list[gemini.DecisionReply]]:
    direct_ans, direct_claims, choice_wm, pre_replies, used_trs = _tier1_pre_choice(
        inputs[0],
        transports[0],
        question,
        profile,
        options,
        focus=focus,
        include_bands=include_bands,
        include_slow=include_slow,
    )
    if direct_ans is None:
        return None, choice_wm, pre_replies
    return (
        _direct_choice_evidence(
            task=task,
            request=request,
            inputs=inputs,
            contexts=ctx_files,
            transports=tuple(used_trs) if used_trs else transports,
            measurements=measurements,
            claims=direct_claims,
            answer=direct_ans,
            producer=_producer(
                options, (), "gemini-decision-1", question, {"type": "choice"}, decision_replies=pre_replies
            ),
            called_model=True,
            extra_lims=(
                (LIM_TIER05, LIM_DECISION_PRE, LIM_CONFORMAL_SELECTIVE)
                if has_t05
                else (LIM_DECISION_PRE, LIM_CONFORMAL_SELECTIVE)
            ),
        ),
        choice_wm,
        pre_replies,
    )


def hear(
    audio_path: str,
    *,
    focus: tuple[float, float] | None,
    contexts: Sequence[str],
    options: Options,
) -> tuple[Evidence, int]:
    inputs = _identify_inputs([(audio_path, "A", "subject")])
    ctx_files, ctx_views = _contexts(contexts)
    focuses = {"A": focus} if focus is not None else {}
    profile, (t05_meas, t05_raw, t05_lat) = _with_tier05(
        lambda: audio.acoustic_profile(inputs[0], focus), inputs[0], options, task="hear", focus=focus
    )
    base_measurements: tuple[Measurement, ...] = (profile, t05_meas) if t05_meas is not None else (profile,)
    request = Request(
        question=None, focus=Focus(*focus) if focus else None, measures=(), counterbalance=False
    )

    if (
        t05_meas is not None
        and t05_raw is not None
        and not options.dry_run
        and (options.preset == "host" or (options.preset == "local" and not (options.endpoint or "").strip()))
    ):
        t05_claims, t05_summary = _tier05_hear_claims(
            inputs[0], t05_meas, t05_raw, focus=focus, profile=profile
        )
        if t05_claims or (options.preset == "local" and not (options.endpoint or "").strip()):
            prof_claims = _profile_claims(
                profile, inputs[0].label, inputs[0].format.duration_s, id_prefix="p", span=focus
            )
            span_start, span_end = _profile_effective_span(profile, inputs[0].format.duration_s, focus)
            mod_claim = _band_modulation_claim(
                profile,
                inputs[0].label,
                inputs[0].format.duration_s,
                start_s=span_start,
                end_s=span_end,
                scale="phrase" if focus is not None else "work",
            )
            all_claims = (*t05_claims, *prof_claims, *((mod_claim,) if mod_claim is not None else ()))
            if t05_claims:
                summary = t05_summary or all_claims[0].text
                producer = _tier05_producer(
                    options, method=t05_meas.method, question="hear", latency_s=t05_lat
                )
                hear_status = "complete"
            else:
                summary = (
                    "Tier 0.5 sidecar returned no active musical claims under local preset; "
                    "no cloud model called."
                )
                producer = None
                hear_status = "partial"
            lims = _limitations((), ctx_files, inputs, False, (LIM_TIER05,))
            return (
                _evidence(
                    task="hear",
                    status=hear_status,
                    request=request,
                    inputs=inputs,
                    contexts=ctx_files,
                    transports=(),
                    measurements=base_measurements,
                    claims=all_claims,
                    summary=summary,
                    producer=producer,
                    limitations=lims,
                ),
                0,
            )

    use_long_roi = (
        t05_meas is not None
        and focus is None
        and not options.dry_run
        and options.preset not in ("max", "host")
        and inputs[0].format.duration_s > 90.0
    )
    roi_sp = audio.select_roi_spans(inputs[0], max_spans=3, window_s=15.0) if use_long_roi else ()
    if roi_sp:
        transports: tuple[evidence.Transport, ...] = tuple(
            audio.wire_transport(inputs[0], options.cache_dir, sp) for sp in roi_sp
        )
        tier2_views, clips = _roi_clip_bundle(inputs[0], transports)
    else:
        transports = _transports(inputs, options, focuses)
        tier2_views = [_clip_view(inp, tr) for inp, tr in zip(inputs, transports, strict=True)]
        clips = {inp.label: _clip_info(inp, tr) for inp, tr in zip(inputs, transports, strict=True)}

    prompt_m = _compact_profile(profile, 0.0 if roi_sp else transports[0].offset_s)
    wm, pre_replies = _tier1_pre_working_memory(inputs[0], transports[0], profile, options, focus=focus)
    prompt_bundle: dict[str, object] = {}
    if prompt_m:
        prompt_bundle["acoustic_profile"] = prompt_m
    if wm:
        prompt_bundle["decision_working_memory"] = wm
    hear_measurements = list(base_measurements)
    hear_v_views: list[prompts.VisualProbeView] = []
    hear_v_imgs: list[Path] = []
    base_lims = _base_tier_lims(t05_meas, pre_replies)
    hear_dur = _clamped_span_duration(inputs[0].format.duration_s, focus)
    if _should_attach_visual("hear", options, duration_s=hear_dur, wm=wm, profile=profile):
        hear_v_spans = (
            _roi_spec_spans(roi_sp)
            if roi_sp
            else [
                (
                    "SPEC_A",
                    _visual_span(inputs[0].format.duration_s, focus, max_s=30.0),
                    "lossless dual-resolution log-frequency spectrogram",
                )
            ]
        )
        _attach_spec_spans(
            inputs[0], hear_v_spans, options, hear_v_views, hear_v_imgs, hear_measurements, base_lims
        )
    built, built_no_visual = _build_prompt_pair(
        "hear",
        tier2_views,
        contexts=ctx_views,
        measurements=prompt_bundle or None,
        visual_probes=hear_v_views,
    )
    ev, code = _run_single(
        task="hear",
        inputs=inputs,
        contexts=ctx_files,
        brief=None,
        request=request,
        transports=transports,
        measurements=hear_measurements,
        clips=clips,
        built=built,
        built_no_visual=built_no_visual,
        options=options,
        post=None,
        base_limitations=tuple(base_lims),
        pre_decision_replies=pre_replies,
        ctx_views=ctx_views,
        profile=profile,
        images=hear_v_imgs,
    )
    if code == 0 and ev.status == "complete":
        ev = _append_band_modulation(ev, inputs[0], transports[0], focus)
    return ev, code


def ask(
    audio_path: str,
    question: str,
    *,
    focus: tuple[float, float] | None,
    contexts: Sequence[str],
    options: Options,
) -> tuple[Evidence, int]:
    inputs = _identify_inputs([(audio_path, "A", "subject")])
    ctx_files, ctx_views = _contexts(contexts)
    focuses = {"A": focus} if focus is not None else {}
    parsed_q = _parse_lettered_options(question)
    q_stem = parsed_q[0] if parsed_q is not None else question
    request = Request(
        question=question, focus=Focus(*focus) if focus else None, measures=(), counterbalance=False
    )
    t05 = _tier05_extract(inputs[0], options, task="ask", focus=focus, question=question)
    t05_meas = t05[0]

    direct_t05, t05_wm = _try_tier05_choice(
        "ask",
        request,
        inputs,
        ctx_files,
        (t05_meas,) if t05_meas is not None else (),
        question,
        t05,
        options,
        focus,
    )
    if direct_t05 is not None:
        return direct_t05

    if (
        t05_meas is not None
        and options.preset == "local"
        and not (options.endpoint or "").strip()
        and not options.dry_run
    ):
        lims = _limitations((), ctx_files, inputs, False, (LIM_TIER05,))
        abstain_summary = "Tier 0.5 sidecar abstained under local preset; no cloud model called."
        if isinstance(t05_wm, Mapping) and t05_wm.get("tier05_best_candidate"):
            abstain_summary = (
                "Tier 0.5 sidecar abstained below selective threshold under local preset "
                f"(uncalibrated top candidate {t05_wm['tier05_best_candidate']}, "
                f"p={t05_wm.get('tier05_top_confidence')}, margin={t05_wm.get('tier05_margin')}, "
                f"tau={t05_wm.get('tier05_crc_min_confidence')}, "
                f"min_margin={t05_wm.get('tier05_crc_min_margin')}); no cloud model called."
            )
        return (
            _evidence(
                task="ask",
                status="partial",
                request=request,
                inputs=inputs,
                contexts=ctx_files,
                transports=(),
                measurements=(t05_meas,),
                claims=(),
                answer=None,
                summary=abstain_summary,
                producer=None,
                limitations=lims,
            ),
            0,
        )

    profile = audio.acoustic_profile(inputs[0], focus)
    base_measurements: tuple[Measurement, ...] = (profile, t05_meas) if t05_meas is not None else (profile,)

    needs_full = (
        bool(_TIMESTAMP_HINT_RE.search(q_stem))
        or bool(_FORM_TIMELINE_RE.search(q_stem))
        or bool(_STRUCTURAL_CHOICE_RE.search(question))
    )
    use_long_roi = (
        focus is None
        and not options.dry_run
        and options.preset != "host"
        and inputs[0].format.duration_s > 90.0
        and not needs_full
    )
    roi_sp = audio.select_roi_spans(inputs[0], max_spans=3, window_s=15.0) if use_long_roi else ()
    transports: tuple[evidence.Transport, ...] = (
        (audio.wire_transport(inputs[0], options.cache_dir, roi_sp[0]),)
        if roi_sp
        else _transports(inputs, options, focuses)
    )

    q_lower = question.lower()
    want_bands = any(w in q_lower for w in _BAND_HINT_WORDS) and "how many" not in q_lower
    direct_t1, choice_wm, pre_replies = _try_tier1_choice(
        "ask",
        request,
        inputs,
        transports,
        ctx_files,
        base_measurements,
        question,
        profile,
        options,
        focus,
        t05_meas is not None,
    )
    if direct_t1 is not None:
        return direct_t1

    wm: dict[str, object] | None = choice_wm
    if wm is None and not pre_replies:
        wm, pre_replies = _tier1_pre_working_memory(inputs[0], transports[0], profile, options, focus=focus)
    prompt_m = _compact_profile(profile, 0.0 if roi_sp else transports[0].offset_s)
    prompt_bundle: dict[str, object] = {}
    if prompt_m:
        prompt_bundle["acoustic_profile"] = prompt_m
    if wm:
        prompt_bundle["decision_working_memory"] = wm
    if roi_sp:
        tier2_trs = [
            transports[0] if idx_s == 0 else audio.wire_transport(inputs[0], options.cache_dir, sp)
            for idx_s, sp in enumerate(roi_sp)
        ]
        tier2_views, tier2_clips = _roi_clip_bundle(inputs[0], tier2_trs)
    else:
        tier2_views = [_clip_view(inp, tr) for inp, tr in zip(inputs, transports, strict=True)]
        tier2_trs = list(transports)
        tier2_clips = {inp.label: _clip_info(inp, tr) for inp, tr in zip(inputs, transports, strict=True)}
    if (
        want_bands
        and not options.dry_run
        and options.preset != "host"
        and inputs[0].format.duration_s <= 45.0
    ):
        span = focus if focus is not None else (0.0, min(inputs[0].format.duration_s, 15.0))
        _append_register_bands(
            inputs[0],
            span,
            options,
            tier2_views,
            tier2_trs,
            tier2_clips,
            note_suffix="working memory of clip A",
        )
    ask_measurements = list(base_measurements)
    ask_v_views: list[prompts.VisualProbeView] = []
    ask_v_imgs: list[Path] = []
    ask_base_lims = _base_tier_lims(t05_meas, pre_replies)
    ask_dur = _clamped_span_duration(inputs[0].format.duration_s, focus)
    if _should_attach_visual("ask", options, duration_s=ask_dur, question=question, wm=wm, profile=profile):
        spec_note = "lossless dual-resolution log-frequency spectrogram"
        if focus is not None:
            ask_v_spans: list[tuple[str, tuple[float, float] | None, str]] = [
                ("SPEC_A", _visual_span(inputs[0].format.duration_s, focus, max_s=45.0), spec_note)
            ]
        elif roi_sp:
            ask_v_spans = _roi_spec_spans(roi_sp)
        else:
            ask_v_spans = [("SPEC_A", (0.0, 30.0) if inputs[0].format.duration_s > 45.0 else None, spec_note)]
        _attach_spec_spans(
            inputs[0], ask_v_spans, options, ask_v_views, ask_v_imgs, ask_measurements, ask_base_lims
        )
    built, built_no_visual = _build_prompt_pair(
        "ask",
        tier2_views,
        question=question,
        contexts=ctx_views,
        measurements=prompt_bundle or None,
        visual_probes=ask_v_views,
    )
    ev, code = _run_single(
        task="ask",
        inputs=inputs,
        contexts=ctx_files,
        brief=None,
        request=request,
        transports=tier2_trs,
        measurements=ask_measurements,
        clips=tier2_clips,
        built=built,
        built_no_visual=built_no_visual,
        options=options,
        post=None,
        base_limitations=tuple(ask_base_lims),
        pre_decision_replies=pre_replies,
        ctx_views=ctx_views,
        profile=profile,
        choice_wm=choice_wm,
        images=ask_v_imgs,
    )
    if code == 0 and ev.status == "complete" and parsed_q is None:
        ev = _append_band_modulation(ev, inputs[0], transports[0], focus)
    return ev, code


def _hybrid_local_escalation_reason(
    *,
    task: str,
    reply: gemini.Reply,
    claims: Sequence[evidence.Claim],
    problems: Sequence[str],
    question: str | None,
    choice_wm: Mapping[str, object] | None,
) -> str | None:
    if not reply.schema_constrained and problems:
        return "unconstrained_schema_drift"
    if task in ("ask", "investigate"):
        raw_ans = reply.payload.get("answer")
        if not isinstance(raw_ans, str) or not raw_ans.strip():
            return "missing_answer"
        if question:
            parsed = _parse_lettered_options(question)
            if parsed is not None:
                _, opt_map = parsed
                m = _LETTER_ANS_RE.match(raw_ans)
                if m is None or m.group(1) not in opt_map:
                    return "invalid_choice_option"
                picked = m.group(1)
                if isinstance(choice_wm, Mapping):
                    raw_probs = choice_wm.get("choice_probabilities")
                    if isinstance(raw_probs, Mapping) and raw_probs:
                        best_k = max(
                            (str(k) for k in raw_probs),
                            key=lambda k: float(raw_probs[k])
                            if isinstance(raw_probs[k], (int, float))
                            else -1.0,
                        )
                        best_p = (
                            float(raw_probs[best_k]) if isinstance(raw_probs[best_k], (int, float)) else 0.0
                        )
                        if best_p >= 0.50 and best_k != picked:
                            return f"decision_disagreement({picked}!={best_k}@{best_p:.2f})"
    if any(c.status == "contradicted" for c in claims):
        return "deterministic_contradiction"
    model_claims = [c for c in claims if c.origin == "model"]
    if model_claims and all(c.status == "ungrounded" for c in model_claims):
        return "all_claims_ungrounded"
    atomic_results = [
        chk.result
        for c in model_claims
        for chk in c.checks
        if chk.name == evidence.ATOMIC_CHECK and chk.result in ("pass", "fail")
    ]
    if atomic_results:
        pass_rate = sum(1 for r in atomic_results if r == "pass") / len(atomic_results)
        if pass_rate < _HYBRID_ATOMIC_MIN_PASS_RATE:
            return f"low_atomic_support({pass_rate:.2f})"
    return None


def _extract_model_claims(
    payload: Mapping[str, object],
    clips: Mapping[str, ClipInfo],
    *,
    visual_used: bool,
    id_prefix: str = "c",
    post: Callable[[tuple[evidence.Claim, ...]], tuple[evidence.Claim, ...]] | None = None,
    mushra_expected: tuple[str, str] | None = None,
    mushra_diff_id: str | None = None,
) -> tuple[tuple[evidence.Claim, ...], tuple[str, ...], list[str], list[str], bool]:
    claims, problems = evidence.claims_from_model(payload, clips, id_prefix=id_prefix)
    claims, vis_lims = _apply_hearing_provenance(
        claims, payload, visual_used=visual_used, id_prefix=id_prefix
    )
    if post is not None:
        claims = post(claims)
    m_lims: list[str] = []
    mushra_ok = True
    if mushra_expected is not None and mushra_diff_id is not None:
        claims, m_lims, mushra_ok = _screen_mushra(claims, payload, mushra_expected, mushra_diff_id)
    return claims, tuple(problems), vis_lims, m_lims, mushra_ok


def _filter_order_pair(
    c1: Sequence[evidence.Claim],
    c2: Sequence[evidence.Claim],
    lims: list[str],
) -> tuple[
    tuple[evidence.Claim, ...],
    tuple[evidence.Claim, ...],
    tuple[evidence.Claim, ...],
    tuple[evidence.Claim, ...],
    bool,
]:
    c1_ord, c2_ord = evidence.apply_order_check(c1, c2)
    kept1, drop1 = evidence.filter_order_consistent(c1_ord)
    kept2, drop2 = evidence.filter_order_consistent(c2_ord)
    dropped = len(drop1) + len(drop2)
    if dropped:
        lims.append(f"{LIM_ORDER_INTERCEPTED}: {dropped}")
    return kept1, drop1, kept2, drop2, bool(dropped)


def _post_screen_claims(
    claims: tuple[evidence.Claim, ...],
    atomic_trs: Sequence[evidence.Transport],
    options: Options,
    inputs: Sequence[Input],
    d_replies: list[gemini.DecisionReply],
    all_trs: list[evidence.Transport],
    lims: list[str],
    *,
    ctx_views: Sequence[prompts.ContextView] = (),
    profile: Measurement | None = None,
    swapped: Sequence[evidence.Transport] | None = None,
    run_atomic: bool = True,
    mushra_ref: Input | None = None,
    mushra_diff_id: str | None = None,
) -> tuple[tuple[evidence.Claim, ...], bool]:
    if run_atomic and claims and not options.dry_run:
        claims, post_reps, post_lims = _tier1_post_atomic_check(
            claims, atomic_trs, ctx_views, profile, options, swapped_transports=swapped, inputs=inputs
        )
        d_replies.extend(post_reps)
        lims.extend(post_lims)
    stat_ok = True
    if mushra_ref is not None and mushra_diff_id is not None and not options.dry_run:
        claims, stat_ok = _apply_stat_mushra(
            mushra_ref, claims, options, mushra_diff_id, d_replies, all_trs, lims
        )
    return claims, stat_ok


def _run_single(
    *,
    task: str,
    inputs: Sequence[Input],
    contexts: Sequence[ContextFile],
    brief: Brief | None,
    request: Request,
    transports: Sequence[evidence.Transport],
    measurements: Sequence[Measurement],
    clips: Mapping[str, ClipInfo],
    built: prompts.ListeningPrompt,
    options: Options,
    post: Callable[[tuple[evidence.Claim, ...]], tuple[evidence.Claim, ...]] | None,
    follow_up: Callable[[tuple[evidence.Claim, ...]], _ProbeBatch] | None = None,
    base_limitations: Sequence[str] = (),
    pre_decision_replies: Sequence[gemini.DecisionReply] = (),
    ctx_views: Sequence[prompts.ContextView] = (),
    profile: Measurement | None = None,
    swapped_transports: Sequence[evidence.Transport] | None = None,
    atomic_transports: Sequence[evidence.Transport] | None = None,
    choice_wm: Mapping[str, object] | None = None,
    images: Sequence[Path] = (),
    built_no_visual: prompts.ListeningPrompt | None = None,
    mushra_expected: tuple[str, str] | None = None,
    mushra_diff_id: str | None = None,
    mushra_ref_input: Input | None = None,
    extra_det_claims: Sequence[evidence.Claim] = (),
) -> tuple[Evidence, int]:
    extra_limitations: list[str] = list(base_limitations)
    all_decision_replies: list[gemini.DecisionReply] = list(pre_decision_replies)
    hybrid_cascaded = False
    hybrid_local_reply: gemini.Reply | None = None
    hybrid_prechecked = False
    active_built = built
    active_images = tuple(images)
    image_paths = {str(p) for p in images}
    main_visual = [m for m in measurements if _visual_path(m) in image_paths]
    main_visual_used = bool(images)
    used_visual: list[Measurement] = []
    claims: tuple[evidence.Claim, ...] = ()
    problems: tuple[str, ...] = ()

    def _fail(exc: gemini.ProviderError) -> tuple[Evidence, int]:
        return (
            _failed_evidence(
                task=task,
                inputs=inputs,
                contexts=contexts,
                brief=brief,
                request=request,
                transports=transports,
                measurements=measurements,
                error=exc,
                limitations=_limitations(transports, contexts, inputs, False, extra_limitations),
            ),
            3,
        )

    if mushra_expected is None and _use_hybrid_cascade(options) and not options.dry_run:
        escalate_reason: str | None = None
        try:
            local_reply, local_built, local_visual_used = _call_openai_with_visual_fallback(
                options, built, built_no_visual, transports, images=images
            )
            hybrid_local_reply = local_reply
            l_claims, l_problems, l_vis_lims, _, _ = _extract_model_claims(
                local_reply.payload, clips, visual_used=local_visual_used, post=post
            )
            l_post_lims: list[str] = []
            l_claims, _ = _post_screen_claims(
                l_claims,
                transports,
                options,
                inputs,
                all_decision_replies,
                [],
                l_post_lims,
                ctx_views=ctx_views,
                profile=profile,
                swapped=swapped_transports,
            )
            escalate_reason = _hybrid_local_escalation_reason(
                task=task,
                reply=local_reply,
                claims=l_claims,
                problems=l_problems,
                question=request.question,
                choice_wm=choice_wm,
            )
            if escalate_reason is None:
                reply: gemini.Reply | None = local_reply
                active_built = local_built
                if images and not local_visual_used:
                    active_images = ()
                    main_visual_used = False
                claims, problems = l_claims, l_problems
                extra_limitations.extend((*l_vis_lims, *l_post_lims, LIM_HYBRID_LOCAL))
                hybrid_prechecked = True
            else:
                hybrid_cascaded = True
                extra_limitations.append(f"{LIM_HYBRID_ESCALATED}: {escalate_reason}")
        except gemini.ProviderError as exc:
            hybrid_cascaded = True
            extra_limitations.append(f"{LIM_HYBRID_ESCALATED}: {exc.code}")

        if hybrid_cascaded:
            try:
                reply = _call_cloud(options, built, transports, images=images)
            except gemini.ProviderError as exc:
                return _fail(exc)
    else:
        try:
            reply, active_built, visual_used = _listen_or_dry_with_visual(
                options, built, built_no_visual, transports, images=images
            )
            if reply is not None and images and not visual_used:
                active_images = ()
                main_visual_used = False
        except gemini.ProviderError as exc:
            return _fail(exc)

    summary, answer, producer = "", None, None
    error_body: ErrorBody | None = None
    exit_code = 0
    if main_visual_used:
        used_visual.extend(main_visual)
    if reply is None:
        extra_limitations.append(_deferred_limitation(options))
        status = "partial"
        if options.preset == "host" and extra_det_claims:
            claims = tuple(extra_det_claims)
    else:
        if not reply.schema_constrained:
            extra_limitations.append(LIM_SCHEMA_UNCONSTRAINED)
        main_mushra_ok = True
        if not hybrid_prechecked:
            claims, problems, vis_lims, m_lims, main_mushra_ok = _extract_model_claims(
                reply.payload,
                clips,
                visual_used=bool(active_images),
                post=post,
                mushra_expected=mushra_expected,
                mushra_diff_id=mushra_diff_id,
            )
            extra_limitations.extend((*vis_lims, *_problems_limitations(problems), *m_lims))
        else:
            extra_limitations.extend(_problems_limitations(problems))
        replies = (
            [hybrid_local_reply, reply] if (hybrid_cascaded and hybrid_local_reply is not None) else [reply]
        )
        extra_prompts: list[prompts.ListeningPrompt] = []
        f_batch: _ProbeBatch | None = None
        if follow_up is not None:
            f_batch = follow_up(claims)
            claims = (*claims, *f_batch.claims)
            used_visual.extend(f_batch.measurements)
        all_trs = list(transports)
        base_atomic = (
            atomic_transports
            if atomic_transports is not None
            else (*transports, *(f_batch.transports if f_batch is not None else ()))
        )
        claims, stat_mushra_ok = _post_screen_claims(
            claims,
            base_atomic,
            options,
            inputs,
            all_decision_replies,
            all_trs,
            extra_limitations,
            ctx_views=ctx_views,
            profile=profile,
            swapped=swapped_transports,
            run_atomic=not hybrid_prechecked,
            mushra_ref=mushra_ref_input,
            mushra_diff_id=mushra_diff_id,
        )
        if not stat_mushra_ok:
            main_mushra_ok = False
        if f_batch is not None:
            all_trs.extend(f_batch.transports)
            replies.extend(f_batch.replies)
            extra_limitations.extend(f_batch.limitations)
            extra_prompts.extend(f_batch.prompts)
        transports = tuple(all_trs)
        raw_summary = reply.payload.get("summary")
        raw_answer = reply.payload.get("answer") if task in ("ask", "investigate") else None
        has_answer = isinstance(raw_answer, str) and bool(raw_answer.strip())
        has_claims_list = isinstance(reply.payload.get("claims"), list)
        empty_payload = (
            mushra_expected is None
            and (not has_claims_list)
            and (not (isinstance(raw_summary, str) and raw_summary.strip()))
            and (not has_answer)
        )
        if extra_det_claims and not empty_payload:
            claims = (*claims, *extra_det_claims)
        if mushra_expected is not None:
            main_raw = raw_summary if (isinstance(raw_summary, str) and main_mushra_ok) else ""
            if main_raw:
                summary = main_raw
            elif stat_mushra_ok and f_batch is not None and f_batch.trusted_summaries:
                summary = f_batch.trusted_summaries[0]
            else:
                summary = _fallback_summary(
                    claims,
                    had_mushra_fail=(
                        (not main_mushra_ok)
                        or (not stat_mushra_ok)
                        or (f_batch is not None and f_batch.had_mushra_fail)
                    ),
                    had_order_intercept=f_batch is not None and f_batch.had_order_intercept,
                )
        else:
            summary = raw_summary if isinstance(raw_summary, str) else ""
        if has_answer:
            answer = str(raw_answer)
        elif task in ("ask", "investigate"):
            extra_limitations.append("MODEL_OUTPUT_ADJUSTED: missing answer field")
        producer = _build_batch_producer(
            options, replies, [active_built, *extra_prompts], all_decision_replies
        )
        if empty_payload:
            status = "failed"
            error_body = ErrorBody(
                code="PROVIDER_BAD_PAYLOAD",
                message="model reply omitted required task fields",
            )
            exit_code = 3
        elif task == "ask" and not has_answer:
            if not summary.strip() and not claims:
                status = "failed"
                error_body = ErrorBody(
                    code="PROVIDER_BAD_PAYLOAD",
                    message="model reply missing required 'answer' field for ask",
                )
                exit_code = 3
            else:
                status = "partial"
        elif task == "investigate" and not has_answer:
            status = "partial"
        else:
            status = "complete"
    active_measurements, extra_limitations = _settle_visual(measurements, extra_limitations, used_visual)
    limitations = _limitations(transports, contexts, inputs, reply is not None, extra_limitations)
    return (
        _evidence(
            task=task,
            status=status,
            request=request,
            inputs=inputs,
            contexts=contexts,
            brief=brief,
            transports=transports,
            measurements=active_measurements,
            claims=claims,
            answer=answer,
            summary=summary,
            producer=producer,
            limitations=limitations,
            error=error_body,
        ),
        exit_code,
    )


def _difference_regions(
    measurement: Measurement | None,
) -> tuple[
    Mapping[str, Sequence[tuple[float, float]]],
    bool,
    Mapping[str, Sequence[tuple[float, float]]] | None,
    bool,
]:
    if measurement is None or not measurement.result.get("available"):
        return {}, False, None, False
    lag = float(measurement.result.get("lag_s", 0.0))
    a_regions: list[tuple[float, float]] = []
    b_regions: list[tuple[float, float]] = []
    for r in measurement.result.get("regions", []):
        if not isinstance(r, Mapping) or "start" not in r or "end" not in r:
            continue
        s, e = float(r["start"]), float(r["end"])
        only_in = r.get("only_in")
        time_base = r.get("time_base")
        if only_in == "A":
            a_regions.append((s, e))
        elif only_in == "B":
            b_regions.append((s, e) if time_base == "B" else (s + lag, e + lag))
        else:
            a_regions.append((s, e))
            b_regions.append((s + lag, e + lag))
    spectral: Mapping[str, Sequence[tuple[float, float]]] | None = None
    spectral_global = False
    spec = measurement.result.get("spectral")
    erb = measurement.result.get("erb")
    stereo = measurement.result.get("stereo")
    if isinstance(spec, dict) and spec.get("available"):
        a_spec = [(float(r["start"]), float(r["end"])) for r in spec.get("regions", [])]
        spectral_global = bool(spec.get("global_change"))
        extra_local: list[tuple[float, float]] = []
        if isinstance(erb, dict) and erb.get("available") and not erb.get("global_change"):
            extra_local.extend((float(r["start"]), float(r["end"])) for r in erb.get("regions", []))
        if isinstance(stereo, dict) and stereo.get("available") and not stereo.get("global_change"):
            extra_local.extend((float(r["start"]), float(r["end"])) for r in stereo.get("regions", []))
        if not spectral_global and extra_local:
            a_spec = [*a_spec, *extra_local]
        spectral = {"A": a_spec, "B": [(s + lag, e + lag) for s, e in a_spec]}
    return (
        {"A": a_regions, "B": b_regions},
        bool(measurement.result.get("global_change")),
        spectral,
        spectral_global,
    )


def _apply_signal_difference(
    claims: Sequence[evidence.Claim],
    diff_m: Measurement | None,
    diff_id: str,
) -> tuple[evidence.Claim, ...]:
    if diff_m is None or not diff_m.result.get("available"):
        reason = str(diff_m.result.get("reason") or "") if diff_m is not None else ""
        return evidence.apply_difference_check(
            claims,
            regions={},
            global_change=False,
            measurement_id=diff_id,
            available=False,
            unavailable_reason=reason or None,
        )
    regions, global_change, spectral_regions, spectral_global = _difference_regions(diff_m)
    return evidence.apply_difference_check(
        claims,
        regions=regions,
        global_change=global_change,
        measurement_id=diff_id,
        spectral_regions=spectral_regions,
        spectral_global=spectral_global,
    )


def _collect_uncovered_regions(
    diff: Measurement,
    checked: Sequence[evidence.Claim],
) -> list[dict[str, Any]]:
    if not diff.result.get("available"):
        return []
    raw_regions: list[dict[str, Any]] = []
    sources: list[tuple[str, Mapping[str, Any], bool]] = [("waveform", diff.result, True)]
    for key in ("spectral", "erb", "stereo"):
        sub = diff.result.get(key)
        if isinstance(sub, Mapping) and sub.get("available"):
            sources.append((key, sub, False))
    for src_name, src_map, skip_only in sources:
        if src_map.get("global_change"):
            continue
        for r in src_map.get("regions", ()):
            if isinstance(r, Mapping) and (not skip_only or "only_in" not in r):
                raw_regions.append(
                    {
                        "start": float(r["start"]),
                        "end": float(r["end"]),
                        "peak_db": float(r.get("peak_db", 0.0)),
                        "source": src_name,
                    }
                )
    if not raw_regions:
        return []
    # Merge overlapping candidate spans from different detectors while keeping peak score
    raw_regions.sort(key=lambda r: (r["start"], r["end"]))
    merged: list[dict[str, Any]] = [raw_regions[0]]
    for reg in raw_regions[1:]:
        prev = merged[-1]
        if reg["start"] <= prev["end"] + 0.25:
            merged[-1] = {
                "start": prev["start"],
                "end": max(prev["end"], reg["end"]),
                "peak_db": max(prev["peak_db"], reg["peak_db"]),
                "source": prev["source"],
            }
        else:
            merged.append(reg)

    tolerance = evidence.DIFFERENCE_TOLERANCE_S
    uncovered = [
        region
        for region in merged
        if not any(
            c.origin == "model"
            and c.relation == "differs"
            and c.status == "consistent"
            and any(
                max(
                    0.0,
                    min(loc.end, region["end"] + tolerance) - max(loc.start, region["start"] - tolerance),
                )
                > 0
                for loc in c.loci
                if loc.input == "A"
            )
            for c in checked
        )
    ]
    uncovered.sort(key=lambda r: (-float(r["peak_db"]), float(r["start"])))
    return uncovered


def _mushra_candidates(
    ref_input: Input,
    span: tuple[float, float],
    options: Options,
    *,
    ref_transport: evidence.Transport | None = None,
) -> tuple[
    list[prompts.ClipView],
    list[evidence.Transport],
    dict[str, ClipInfo],
    tuple[str, ...],
    tuple[str, str],
]:
    lo = max(0.0, span[0])
    hi = min(ref_input.format.duration_s, span[1])
    if hi <= lo:
        lo, hi = 0.0, min(ref_input.format.duration_s, 10.0)
    use_wire = not options.dry_run and options.preset != "host"
    tr_ref = (
        ref_transport
        if ref_transport is not None
        else _clip_transport(ref_input, (lo, hi), options, wire=use_wire)
    )
    tr_anc = audio.diagnostic_mushra_anchor(ref_input, (lo, hi), options.cache_dir, wire=use_wire)
    digest = hashlib.sha256(f"{ref_input.sha256}:{lo:.2f}:{hi:.2f}".encode()).digest()
    ref_first = (digest[0] % 2) == 0
    labels = ("C1", "C2")
    if ref_first:
        cand_pairs = (("C1", tr_ref), ("C2", tr_anc))
        expected = ("C1", "C2")
    else:
        cand_pairs = (("C1", tr_anc), ("C2", tr_ref))
        expected = ("C2", "C1")
    views: list[prompts.ClipView] = []
    transports: list[evidence.Transport] = []
    infos: dict[str, ClipInfo] = {}
    for lbl, tr_c in cand_pairs:
        c_view, c_tr, c_info = _derived_clip(lbl, ref_input, tr_c, role="before")
        views.append(c_view)
        transports.append(c_tr)
        infos[lbl] = c_info
    return views, transports, infos, labels, expected


@dataclass(frozen=True)
class _ProbeRun:
    claims: tuple[evidence.Claim, ...]
    transports: tuple[evidence.Transport, ...]
    reply: gemini.Reply | None
    prompt: prompts.ListeningPrompt | None
    mushra_ok: bool
    limitations: tuple[str, ...]
    error: gemini.ProviderError | None
    measurements: tuple[Measurement, ...] = ()


@dataclass(frozen=True)
class _ProbeBatch:
    claims: tuple[evidence.Claim, ...]
    transports: tuple[evidence.Transport, ...]
    replies: tuple[gemini.Reply, ...]
    prompts: tuple[prompts.ListeningPrompt, ...]
    trusted_summaries: tuple[str, ...]
    limitations: tuple[str, ...]
    first_error: gemini.ProviderError | None
    had_mushra_fail: bool
    had_order_intercept: bool
    completed_units: int = 0
    measurements: tuple[Measurement, ...] = ()


def _select_cb_summary(
    summary1: str,
    summary2: str,
    *,
    mushra_ok1: bool,
    mushra_ok2: bool,
    kept1: Sequence[evidence.Claim],
    drop1: Sequence[evidence.Claim],
    kept2: Sequence[evidence.Claim],
    drop2: Sequence[evidence.Claim],
) -> str | None:
    if not (mushra_ok1 and mushra_ok2):
        return None
    if not drop1 and not drop2:
        return summary1 or summary2 or None
    if not drop1 and any(
        c.origin == "model" and c.relation == "differs" and c.status not in ("contradicted", "ungrounded")
        for c in kept1
    ):
        return summary1 or None
    if not drop2 and any(
        c.origin == "model" and c.relation == "differs" and c.status not in ("contradicted", "ungrounded")
        for c in kept2
    ):
        return summary2 or None
    return None


def _fallback_summary(
    claims: Sequence[evidence.Claim],
    *,
    had_mushra_fail: bool,
    had_order_intercept: bool,
) -> str:
    parts = [c.text for c in claims if c.status not in ("contradicted", "ungrounded")][:4]
    if parts:
        return " ".join(parts)
    if had_mushra_fail:
        return "Model output intercepted after MUSHRA calibration failure; no screened claims survived."
    if had_order_intercept:
        return (
            "Model output intercepted after order-consistency screening; no order-consistent claims survived."
        )
    return ""


def _screen_mushra(
    claims: Sequence[evidence.Claim],
    payload: Mapping[str, object],
    expected: tuple[str, str],
    measurement_id: str,
) -> tuple[tuple[evidence.Claim, ...], list[str], bool]:
    got_ref = payload.get("hidden_ref_label")
    got_anc = payload.get("hidden_anchor_label")
    ref_ok = got_ref == expected[0]
    anc_ok = got_anc == expected[1]
    passed = ref_ok and anc_ok
    detail = f"hidden ref {got_ref!r}=={expected[0]!r}, anchor {got_anc!r}=={expected[1]!r}"
    kept, dropped = evidence.apply_mushra_screen(
        claims,
        hidden_ref_ok=ref_ok,
        hidden_anchor_ok=anc_ok,
        detail=detail,
        measurement_id=measurement_id,
    )
    lims: list[str] = []
    if not passed:
        lims.append(f"{LIM_MUSHRA_FAILED}: intercepted {len(dropped)} claims ({detail})")
    return kept, lims, passed


def _build_diagnostic_probe(
    inputs: Sequence[Input],
    diff: Measurement,
    window_a: tuple[float, float],
    window_b: tuple[float, float],
    region: Mapping[str, Any],
    options: Options,
    *,
    include_transforms: bool,
    mushra: bool,
    swapped: bool = False,
) -> tuple[
    list[prompts.ClipView],
    list[evidence.Transport],
    dict[str, ClipInfo],
    tuple[str, ...],
    tuple[str, str] | None,
]:
    use_wire = not options.dry_run and options.preset != "host"
    tr_a = _clip_transport(inputs[0], window_a, options, wire=use_wire)
    tr_b = _clip_transport(inputs[1], window_b, options, wire=use_wire)
    order = ((1, tr_b), (0, tr_a)) if swapped else ((0, tr_a), (1, tr_b))
    views = [_clip_view(inputs[i], tr_i) for i, tr_i in order]
    transports = [tr_i for _, tr_i in order]
    clip_infos = {"A": _clip_info(inputs[0], tr_a), "B": _clip_info(inputs[1], tr_b)}

    def _add_sym_pair(
        prefix: str,
        make_tr: Callable[[Input, tuple[float, float]], evidence.Transport],
        note_fmt: str,
        time_scale: float = 1.0,
    ) -> None:
        try:
            items = tuple(
                _derived_clip(
                    f"{prefix}_{lbl}",
                    inp_i,
                    make_tr(inp_i, win_i),
                    note=note_fmt.format(lbl),
                    time_scale=time_scale,
                )
                for lbl, inp_i, win_i in (("A", inputs[0], window_a), ("B", inputs[1], window_b))
            )
            for view_i, tr_i, info_i in (items[1], items[0]) if swapped else items:
                views.append(view_i)
                transports.append(tr_i)
                clip_infos[info_i.label] = info_i
        except audio.AudioError:
            pass

    if include_transforms:
        lag = float(diff.result.get("lag_s", 0.0))
        try:
            tr_res, _gain_db = audio.diagnostic_residual(
                inputs[0], inputs[1], lag, window_a, options.cache_dir, wire=use_wire
            )
            r_view, r_tr, r_info = _derived_clip(
                "RES", inputs[1], tr_res, role="after", note="aligned difference residual between A and B"
            )
            views.append(r_view)
            transports.append(r_tr)
            clip_infos["RES"] = r_info
        except audio.AudioError:
            pass
        # Optional symmetric diagnostic pairs guided by deterministic region metrics
        diags = diff.result.get("diagnoses") or []
        match_diag = next(
            (
                d
                for d in diags
                if isinstance(d, Mapping)
                and float(d.get("end", 0.0)) >= float(region["start"])
                and float(d.get("start", 0.0)) <= float(region["end"])
            ),
            None,
        )
        if isinstance(match_diag, Mapping):
            kind = str(match_diag.get("change_kind") or "")
            raw_metrics = match_diag.get("metrics")
            metrics: Mapping[str, Any] = raw_metrics if isinstance(raw_metrics, Mapping) else {}
            if kind == "stereo" and max(inputs[0].format.channels, inputs[1].format.channels) >= 2:
                _add_sym_pair(
                    "SIDE",
                    lambda inp_i, win_i: audio.diagnostic_mid_side(
                        inp_i, win_i, "side", options.cache_dir, wire=use_wire
                    )[0],
                    "stereo Side (L-R)/2 of clip {}",
                )
            elif (
                kind in ("articulation", "attack", "timing")
                and max(window_a[1] - window_a[0], window_b[1] - window_b[0]) <= 8.0
            ):
                slow_rate = 0.5
                n_a = min(inputs[0].format.frames, round(window_a[1] * inputs[0].format.sample_rate)) - max(
                    0, round(window_a[0] * inputs[0].format.sample_rate)
                )
                n_b = min(inputs[1].format.frames, round(window_b[1] * inputs[1].format.sample_rate)) - max(
                    0, round(window_b[0] * inputs[1].format.sample_rate)
                )
                if n_a >= 4096 and n_b >= 4096:
                    _add_sym_pair(
                        "SLOW",
                        lambda inp_i, win_i: audio.diagnostic_time_stretch(
                            inp_i, win_i, slow_rate, options.cache_dir, wire=use_wire
                        ),
                        f"{slow_rate:g}x pitch-preserving slowed clip of {{}}; "
                        "give times relative to this slowed clip",
                        time_scale=slow_rate,
                    )
            elif kind in ("resonance", "timbre") and isinstance(metrics.get("peak_hz"), (int, float)):
                f_pk = float(metrics["peak_hz"])
                if f_pk > 100.0:
                    f_lo, f_hi = f_pk * 0.7, f_pk * 1.4
                    _add_sym_pair(
                        "BAND",
                        lambda inp_i, win_i: audio.diagnostic_band_isolate(
                            inp_i, win_i, f_lo, f_hi, options.cache_dir, wire=use_wire
                        )[0],
                        f"bandpass {f_lo:.0f}-{f_hi:.0f} Hz of clip {{}}",
                    )

    mushra_labels: tuple[str, ...] = ()
    mushra_expected: tuple[str, str] | None = None
    if mushra:
        m_views, m_trs, m_infos, mushra_labels, mushra_expected = _mushra_candidates(
            inputs[0], window_a, options, ref_transport=tr_a
        )
        views.extend(m_views)
        transports.extend(m_trs)
        clip_infos.update(m_infos)

    return views, transports, clip_infos, mushra_labels, mushra_expected


def compare(
    audio_a: str,
    audio_b: str,
    *,
    question: str | None,
    contexts: Sequence[str],
    counterbalance: bool,
    follow_up: int = 2,
    probe_mode: str = "auto",
    mushra: bool = False,
    stems: Sequence[tuple[str, str, str]] = (),
    options: Options,
) -> tuple[Evidence, int]:
    if follow_up < 0:
        raise UsageError("--follow-up must be >= 0")
    if probe_mode not in PROBE_MODES:
        raise UsageError(f"--probe-mode must be one of {PROBE_MODES}")
    inputs = _identify_inputs([(audio_a, "A", "before"), (audio_b, "B", "after")])
    ctx_files, ctx_views = _contexts(contexts)
    measurements: list[Measurement] = [audio.pcm_identity(inputs[0], inputs[1])]
    request = Request(
        question=question, focus=None, measures=(), counterbalance=counterbalance, follow_up=follow_up
    )
    if measurements[0].result["identical"]:
        return (
            _evidence(
                task="compare",
                status="complete",
                request=request,
                inputs=inputs,
                contexts=ctx_files,
                measurements=measurements,
                summary="Inputs are PCM-identical; no perceptible difference is possible.",
                limitations=_limitations((), ctx_files, inputs, False, ()),
            ),
            0,
        )
    diff = audio.signal_difference(inputs[0], inputs[1])
    measurements.append(diff)
    if stems:
        stem_inputs = [
            (
                name,
                audio.identify(pa, f"{name}:before", "before"),
                audio.identify(pb, f"{name}:after", "after"),
            )
            for name, pa, pb in stems
        ]
        measurements.append(audio.delta_debug_stems(inputs[0], inputs[1], stem_inputs))

    diff_available = bool(diff.result.get("available"))
    extra: list[str] = [] if diff_available else [LIM_DIFF_UNAVAILABLE]
    numbered_pre = _renumber(measurements)
    diff_id = numbered_pre[1].id

    # Empirical region-level A/B symmetry check for deterministic diagnoses under --counterbalance
    det_claims = _diagnosis_claims(
        diff,
        diff_id,
        id_prefix="m",
        duration_a=inputs[0].format.duration_s,
        duration_b=inputs[1].format.duration_s,
    )
    fusion_d_replies: list[gemini.DecisionReply] = []
    if diff_available and diff.result.get("audible_change") and det_claims:
        det_claims, fusion_d_replies = _tier1_fuse_compare_diagnoses(inputs, diff, det_claims, options)
    if counterbalance and diff_available and diff.result.get("audible_change"):
        diff_rev = audio.signal_difference(inputs[1], inputs[0])
        rev_claims = _diagnosis_claims(
            diff_rev,
            diff_id,
            label_a="B",
            label_b="A",
            id_prefix="mk",
            duration_a=inputs[1].format.duration_s,
            duration_b=inputs[0].format.duration_s,
        )
        det_claims, _ = evidence.apply_measurement_order_check(
            det_claims,
            rev_claims,
            first_diagnoses=_diagnosis_meta_map(diff, det_claims, id_prefix="m"),
            second_diagnoses=_diagnosis_meta_map(diff_rev, rev_claims, id_prefix="mk"),
            first_pair=(inputs[0].label, inputs[1].label),
            second_pair=(inputs[1].label, inputs[0].label),
        )
        kept_det = tuple(
            c
            for c in det_claims
            if not any(ch.name == evidence.ORDER_CHECK and ch.result == "fail" for ch in c.checks)
        )
        dropped_det = len(det_claims) - len(kept_det)
        if dropped_det:
            extra.append(f"{LIM_ORDER_INTERCEPTED}: {dropped_det}")
        det_claims = kept_det
    stem_claims: tuple[evidence.Claim, ...] = ()
    for nm in numbered_pre:
        if nm.kind == "stem-delta-debug":
            stem_claims = _stem_claims(nm, id_prefix="s")

    audible = bool(diff.result.get("audible_change")) if diff_available else False
    diagnoses = diff.result.get("diagnoses") or []
    any_voi = any(isinstance(d, Mapping) and bool(d.get("voi")) for d in diagnoses)
    if probe_mode == "never":
        need_model = False
    elif probe_mode == "always":
        need_model = True
    else:
        need_model = (not diff_available) or (question is not None) or (audible and any_voi)

    # Zero-VoI fast path (< 500 ms, USD 0): no perceptible change OR fully diagnosed by physics
    if not need_model:
        all_det = (*det_claims, *stem_claims)
        if not diff_available:
            reason = str(diff.result.get("reason") or "deterministic measurement unavailable")
            summary = (
                f"Signal-difference measurement unavailable ({reason}); model probes disabled "
                "(--probe-mode never), so acoustic difference was not evaluated."
            )
            det_status = "partial"
        elif not audible:
            summary = (
                "No perceptible acoustic difference detected above ERB/JND masking and "
                "phase-invariant spectral thresholds."
            )
            det_status = "complete"
        else:
            parts_s = [c.text for c in all_det[:4]]
            summary = " ".join(parts_s) if parts_s else "Measured acoustic difference diagnosed."
            det_status = "complete"
        det_producer = (
            _producer(
                options,
                (),
                "gemini-decision-1",
                "compare-fusion",
                {"type": "noul"},
                decision_replies=fusion_d_replies,
            )
            if fusion_d_replies
            else None
        )
        det_lims = [*extra, LIM_DETERMINISTIC]
        if fusion_d_replies:
            det_lims.append(LIM_DECISION_PRE)
        return (
            _evidence(
                task="compare",
                status=det_status,
                request=request,
                inputs=inputs,
                contexts=ctx_files,
                measurements=measurements,
                claims=all_det,
                summary=summary,
                producer=det_producer,
                limitations=_limitations((), ctx_files, inputs, bool(fusion_d_replies), det_lims),
            ),
            0,
        )

    def _follow_up_windows(
        region: Mapping[str, Any],
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[Input, tuple[float, float]] | None]:
        start, end = float(region["start"]), float(region["end"])
        lag = float(diff.result.get("lag_s", 0.0))
        dur_a = inputs[0].format.duration_s
        dur_b = inputs[1].format.duration_s
        owner = region.get("only_in")
        only_seg: tuple[Input, tuple[float, float]] | None = None
        if owner in (inputs[0].label, inputs[1].label):
            o_idx = 0 if owner == inputs[0].label else 1
            dur_o, dur_x = (dur_a, dur_b) if o_idx == 0 else (dur_b, dur_a)
            if region.get("time_base") == owner:
                seg = (max(0.0, start), min(dur_o, end))
            else:
                shift = lag if o_idx == 1 else 0.0
                seg = (max(0.0, start + shift), min(dur_o, end + shift))
            w_o = (max(0.0, seg[0] - 2.0), min(dur_o, seg[1] + 2.0))
            pos_tag = region.get("position")
            if pos_tag == "head":
                w_x = (0.0, min(dur_x, max(4.0, w_o[1] - w_o[0])))
            elif pos_tag == "tail":
                w_x = (max(0.0, dur_x - max(4.0, w_o[1] - w_o[0])), dur_x)
            else:
                x_shift = lag if o_idx == 0 else -lag
                w_x = (max(0.0, w_o[0] + x_shift), min(dur_x, w_o[1] + x_shift))
                if w_x[1] - w_x[0] < 0.05:
                    w_x = (max(0.0, dur_x - 4.0), dur_x) if seg[0] > 0.0 else (0.0, min(dur_x, 4.0))
            window_a, window_b = (w_o, w_x) if o_idx == 0 else (w_x, w_o)
            only_seg = (inputs[o_idx], seg)
        else:
            start_a = max(0.0, -lag, start - 2.0)
            end_a = min(dur_a, dur_b - lag, end + 2.0)
            if end_a > start_a:
                window_a = (start_a, end_a)
                window_b = (max(0.0, start_a + lag), min(dur_b, end_a + lag))
            else:
                window_a = (max(0.0, start - 2.0), min(dur_a, end + 2.0))
                b_lo = max(0.0, min(dur_b, window_a[0] + lag))
                b_hi = max(0.0, min(dur_b, window_a[1] + lag))
                window_b = (b_lo, b_hi) if b_hi > b_lo else (0.0, dur_b)
        return window_a, window_b, only_seg

    def _run_follow_up_region(
        n: int,
        region: Mapping[str, Any],
        *,
        swapped: bool = False,
        tag_guided: bool = True,
        id_prefix: str | None = None,
    ) -> _ProbeRun:
        start, end = float(region["start"]), float(region["end"])
        lag = float(diff.result.get("lag_s", 0.0))
        dur_a = inputs[0].format.duration_s
        window_a, window_b, only_seg = _follow_up_windows(region)
        include_diag = probe_mode == "auto" or mushra
        views_f, trs_f, clip_infos, m_labels, m_expected = _build_diagnostic_probe(
            inputs,
            diff,
            window_a,
            window_b,
            region,
            options,
            include_transforms=include_diag,
            mushra=mushra,
            swapped=swapped,
        )
        v_views_f: list[prompts.VisualProbeView] = []
        v_meas_f: list[Measurement] = []
        imgs_f: list[Path] = []
        v_lims_f: list[str] = []
        win_dur = max(0.0, window_a[1] - window_a[0])
        is_voi_f = include_diag and ((not tag_guided) or _region_has_voi(diff, region))
        if _should_attach_visual(
            "compare-focus", options, duration_s=win_dur, question=question, is_voi_probe=is_voi_f
        ):
            if only_seg is not None:
                seg_inp, seg_span = only_seg
                v_probe = _build_spec_probe(
                    seg_inp,
                    _visual_span(seg_inp.format.duration_s, seg_span, max_s=30.0),
                    options,
                    label=f"SPEC_{seg_inp.label}",
                    note=f"lossless spectrogram of the segment present only in clip {seg_inp.label}",
                )
            else:
                v_win = _visual_span(dur_a, window_a, max_s=30.0)
                v_probe = _build_spec_diff_probe(inputs[0], inputs[1], v_win, lag, options)
            if v_probe is not None:
                v_view, v_meas, v_path = v_probe
                v_views_f.append(v_view)
                v_meas_f.append(v_meas)
                imgs_f.append(v_path)
                v_lims_f.append(LIM_VISUAL_PROBE)
        if only_seg is not None:
            seg_origin = window_a[0] if only_seg[0] is inputs[0] else window_b[0]
            reg_lo = max(0.0, only_seg[1][0] - seg_origin)
            reg_hi = max(reg_lo, only_seg[1][1] - seg_origin)
        else:
            reg_lo = max(0.0, start - window_a[0])
            reg_hi = max(reg_lo, end - window_a[0])
        built_f, built_f_no_vis = _build_prompt_pair(
            "compare-focus",
            views_f,
            question=question,
            contexts=ctx_views if not tag_guided else (),
            region=(reg_lo, reg_hi),
            mushra_labels=m_labels,
            visual_probes=v_views_f,
        )
        try:
            reply, used_built_f, visual_used_f = _listen_or_dry_with_visual(
                options, built_f, built_f_no_vis, trs_f, images=imgs_f
            )
        except gemini.ProviderError as exc:
            return _ProbeRun((), (), None, None, False, (f"FOLLOW_UP_FAILED: {exc.code}",), exc)
        if reply is None:
            return _ProbeRun((), (), None, None, True, tuple(v_lims_f), None, tuple(v_meas_f))
        if imgs_f and not visual_used_f:
            v_meas_f = []
            v_lims_f = []
        pref = id_prefix if id_prefix is not None else (f"fk{n}_" if swapped else f"f{n}_")
        run_claims, run_problems, vis_lims_f, m_lims_f, mushra_ok = _extract_model_claims(
            reply.payload,
            clip_infos,
            visual_used=visual_used_f,
            id_prefix=pref,
            post=lambda cs: _apply_signal_difference(cs, diff, diff_id),
            mushra_expected=m_expected,
            mushra_diff_id=diff_id,
        )
        lims = [*v_lims_f, *vis_lims_f, *_problems_limitations(run_problems), *m_lims_f]
        if tag_guided:
            guided = evidence.Check(
                name="measurement-guided",
                result="pass",
                detail=f"re-heard after measured difference region {start:.2f}-{end:.2f} s was pointed out",
                measurement=diff_id,
            )
            run_claims = tuple(
                replace(
                    claim,
                    checks=(*claim.checks, guided),
                    status=evidence.derive_status(claim.loci, (*claim.checks, guided)),
                )
                for claim in run_claims
            )
        return _ProbeRun(
            run_claims, tuple(trs_f), reply, used_built_f, mushra_ok, tuple(lims), None, tuple(v_meas_f)
        )

    def _run_probe_regions(
        selected: Sequence[Mapping[str, Any]],
        *,
        tag_guided: bool,
        id_base: str,
    ) -> _ProbeBatch:
        out_claims: list[evidence.Claim] = []
        out_transports: list[evidence.Transport] = []
        out_replies: list[gemini.Reply] = []
        out_prompts: list[prompts.ListeningPrompt] = []
        out_measurements: list[Measurement] = []
        trusted_summaries: list[str] = []
        out_lims: list[str] = []
        first_errs: list[gemini.ProviderError] = []
        mushra_fails: list[bool] = []
        had_order_intercept = False
        completed_units = 0

        def _record_run(res: _ProbeRun) -> None:
            out_transports.extend(res.transports)
            _append_unique_measurements(out_measurements, res.measurements)
            for lim in res.limitations:
                if lim != LIM_VISUAL_PROBE or lim not in out_lims:
                    out_lims.append(lim)
            if res.reply is not None:
                out_replies.append(res.reply)
                if res.prompt is not None:
                    out_prompts.append(res.prompt)
                if not res.mushra_ok:
                    mushra_fails.append(True)
            if res.error is not None and not first_errs:
                first_errs.append(res.error)

        if not counterbalance:
            results_p = _run_parallel(
                lambda item: _run_follow_up_region(
                    item[0], item[1], tag_guided=tag_guided, id_prefix=f"{id_base}{item[0]}_"
                ),
                list(enumerate(selected)),
            )
            for res in results_p:
                out_claims.extend(res.claims)
                _record_run(res)
                if res.reply is not None:
                    completed_units += 1
                    if res.mushra_ok and (s_txt := str(res.reply.payload.get("summary") or "")):
                        trusted_summaries.append(s_txt)
        else:
            cb_jobs = [
                (n, reg, swapped, f"{id_base}{'k' if swapped else ''}{n}_")
                for n, reg in enumerate(selected)
                for swapped in (False, True)
            ]
            cb_res = _run_parallel(
                lambda j: _run_follow_up_region(
                    j[0], j[1], swapped=j[2], tag_guided=tag_guided, id_prefix=j[3]
                ),
                cb_jobs,
            )
            for i in range(0, len(cb_res), 2):
                r1, r2 = cb_res[i], cb_res[i + 1]
                _record_run(r1)
                _record_run(r2)
                if r1.reply is not None and r2.reply is not None:
                    completed_units += 1
                    kept1, drop1, kept2, drop2, intercepted_p = _filter_order_pair(
                        r1.claims, r2.claims, out_lims
                    )
                    had_order_intercept = had_order_intercept or intercepted_p
                    out_claims.extend((*kept1, *kept2))
                    pair_sum = _select_cb_summary(
                        str(r1.reply.payload.get("summary") or ""),
                        str(r2.reply.payload.get("summary") or ""),
                        mushra_ok1=r1.mushra_ok,
                        mushra_ok2=r2.mushra_ok,
                        kept1=kept1,
                        drop1=drop1,
                        kept2=kept2,
                        drop2=drop2,
                    )
                    if pair_sum:
                        trusted_summaries.append(pair_sum)

        return _ProbeBatch(
            claims=tuple(out_claims),
            transports=tuple(out_transports),
            replies=tuple(out_replies),
            prompts=tuple(out_prompts),
            trusted_summaries=tuple(trusted_summaries),
            limitations=tuple(out_lims),
            first_error=first_errs[0] if first_errs else None,
            had_mushra_fail=bool(mushra_fails),
            had_order_intercept=had_order_intercept,
            completed_units=completed_units,
            measurements=tuple(out_measurements),
        )

    def _fail_compare(
        exc: gemini.ProviderError,
        trs: Sequence[evidence.Transport],
        called: bool,
        lims: Sequence[str],
    ) -> tuple[Evidence, int]:
        return (
            _failed_evidence(
                task="compare",
                inputs=inputs,
                contexts=ctx_files,
                brief=None,
                request=request,
                transports=trs,
                measurements=measurements,
                error=exc,
                limitations=_limitations(trs, ctx_files, inputs, called, lims),
            ),
            3,
        )

    # Direct VoI > 0 diagnostic-transform probe fast path (parallel, symmetric when counterbalanced)
    voi_regions = [
        {"start": float(d["start"]), "end": float(d["end"]), "peak_db": float(d.get("erb_margin_db", 0.0))}
        for d in diagnoses
        if isinstance(d, Mapping) and bool(d.get("voi"))
    ]
    if (
        probe_mode == "auto"
        and audible
        and any_voi
        and voi_regions
        and question is None
        and follow_up > 0
        and _has_tier2_provider(options)
    ):
        only_regions: list[dict[str, Any]] = []
        for r in diff.result.get("regions") or ():
            if not (isinstance(r, Mapping) and r.get("only_in")):
                continue
            reg: dict[str, Any] = {
                "start": float(r["start"]),
                "end": float(r["end"]),
                "only_in": str(r["only_in"]),
            }
            if r.get("time_base"):
                reg["time_base"] = str(r["time_base"])
            if r.get("position"):
                reg["position"] = str(r["position"])
            w_a, _w_b, only_seg = _follow_up_windows(reg)
            o_span = only_seg[1] if only_seg is not None else w_a
            if _should_attach_visual(
                "compare-focus",
                options,
                duration_s=max(0.0, o_span[1] - o_span[0]),
                question=question,
                is_voi_probe=True,
            ):
                only_regions.append(reg)
        batch = _run_probe_regions(
            [*voi_regions[:follow_up], *only_regions[:2]], tag_guided=False, id_base="p"
        )
        _append_unique_measurements(measurements, batch.measurements)
        probe_lims = [*extra, *batch.limitations]
        if batch.completed_units == 0 and batch.first_error is not None:
            return _fail_compare(batch.first_error, batch.transports, bool(batch.replies), probe_lims)
        all_p_claims = (*batch.claims, *det_claims, *stem_claims)
        p_d_replies: list[gemini.DecisionReply] = list(fusion_d_replies)
        p_transports = list(batch.transports)
        p_swapped = (
            (batch.transports[1], batch.transports[0], *batch.transports[2:4])
            if len(batch.transports) >= 2 and batch.transports[0].input != batch.transports[1].input
            else None
        )
        all_p_claims, _ = _post_screen_claims(
            all_p_claims,
            batch.transports,
            options,
            inputs,
            p_d_replies,
            p_transports,
            probe_lims,
            ctx_views=ctx_views,
            swapped=p_swapped,
            run_atomic=bool(batch.claims),
            mushra_ref=inputs[0] if mushra else None,
            mushra_diff_id=diff_id if mushra else None,
        )
        if batch.completed_units > 0:
            probe_lims.append(LIM_FOLLOW_UP)
        mushra_failed_p = any(lim.startswith(LIM_MUSHRA_FAILED) for lim in probe_lims)
        p_summary = (
            batch.trusted_summaries[0]
            if batch.trusted_summaries and not mushra_failed_p
            else _fallback_summary(
                all_p_claims,
                had_mushra_fail=batch.had_mushra_fail or mushra_failed_p,
                had_order_intercept=batch.had_order_intercept,
            )
        )
        producer_p = (
            _build_batch_producer(options, batch.replies, batch.prompts, p_d_replies)
            if batch.replies and batch.prompts
            else None
        )
        return (
            _evidence(
                task="compare",
                status="complete",
                request=request,
                inputs=inputs,
                contexts=ctx_files,
                transports=p_transports,
                measurements=measurements,
                claims=all_p_claims,
                summary=p_summary,
                producer=producer_p,
                limitations=_limitations(p_transports, ctx_files, inputs, bool(batch.replies), probe_lims),
            ),
            0,
        )

    transports = _transports(inputs, options, {})
    clips = {inp.label: _clip_info(inp, tr) for inp, tr in zip(inputs, transports, strict=True)}
    main_mushra_views: list[prompts.ClipView] = []
    main_mushra_trs: list[evidence.Transport] = []
    main_mushra_labels: tuple[str, ...] = ()
    main_mushra_expected: tuple[str, str] | None = None
    if mushra:
        first_reg = (diff.result.get("regions") or (None,))[0]
        if isinstance(first_reg, Mapping):
            m_span = (
                max(0.0, float(first_reg["start"]) - 1.0),
                min(inputs[0].format.duration_s, float(first_reg["start"]) + 9.0),
            )
        else:
            m_span = (0.0, min(inputs[0].format.duration_s, 10.0))
        (
            main_mushra_views,
            main_mushra_trs,
            main_mushra_infos,
            main_mushra_labels,
            main_mushra_expected,
        ) = _mushra_candidates(inputs[0], m_span, options)
        clips.update(main_mushra_infos)

    main_transports = (*transports, *main_mushra_trs)
    main_v_views: list[prompts.VisualProbeView] = []
    main_v_imgs: list[Path] = []
    cmp_dur = min(inputs[0].format.duration_s, inputs[1].format.duration_s)
    raw_hint = diff.result.get("visual_span_hint") if diff_available else None
    hint_span = _coerce_span_pair(raw_hint.get("span")) if isinstance(raw_hint, Mapping) else None
    if hint_span is not None and hint_span[1] > hint_span[0]:
        cmp_probe_dur = min(30.0, max(0.0, hint_span[1] - hint_span[0]))
    elif voi_regions:
        voi_span_probe = _region_visual_span(inputs[0].format.duration_s, voi_regions[0], max_s=30.0)
        cmp_probe_dur = (
            max(0.0, voi_span_probe[1] - voi_span_probe[0]) if voi_span_probe is not None else cmp_dur
        )
    else:
        cmp_probe_dur = cmp_dur
    cmp_is_voi = audible and any_voi and probe_mode == "auto"
    if _should_attach_visual(
        "compare", options, duration_s=cmp_probe_dur, question=question, is_voi_probe=cmp_is_voi
    ):
        pair_probes = _build_pair_visual_probes(
            inputs[0], inputs[1], diff_m=diff, options=options, voi_regions=voi_regions
        )
        _attach_visual_probes(pair_probes, main_v_views, main_v_imgs, measurements, extra, unique=True)
    built, built_no_visual = _build_prompt_pair(
        "compare",
        [_clip_view(inputs[0], transports[0]), _clip_view(inputs[1], transports[1]), *main_mushra_views],
        question=question,
        contexts=ctx_views,
        mushra_labels=main_mushra_labels,
        visual_probes=main_v_views,
    )

    def post(claims: tuple[evidence.Claim, ...]) -> tuple[evidence.Claim, ...]:
        return _apply_signal_difference(claims, diff, diff_id)

    def _follow_up_batch(checked: tuple[evidence.Claim, ...]) -> _ProbeBatch:
        """Re-hear uncovered measured regions concurrently (counterbalanced when requested)."""
        if options.dry_run or options.preset == "host" or follow_up <= 0 or not diff.result.get("available"):
            return _ProbeBatch((), (), (), (), (), (), None, False, False)
        uncovered = _collect_uncovered_regions(diff, checked)[:follow_up]
        if not uncovered:
            return _ProbeBatch((), (), (), (), (), (), None, False, False)
        batch_f = _run_probe_regions(uncovered, tag_guided=True, id_base="f")
        if batch_f.completed_units > 0:
            batch_f = replace(batch_f, limitations=(*batch_f.limitations, LIM_FOLLOW_UP))
        return batch_f

    if not counterbalance:
        append_det = (*det_claims, *stem_claims) if probe_mode != "always" else ()
        return _run_single(
            task="compare",
            inputs=inputs,
            contexts=ctx_files,
            brief=None,
            request=request,
            transports=main_transports,
            measurements=measurements,
            clips=clips,
            built=built,
            built_no_visual=built_no_visual,
            options=options,
            post=post,
            follow_up=_follow_up_batch,
            base_limitations=extra,
            pre_decision_replies=fusion_d_replies,
            ctx_views=ctx_views,
            swapped_transports=(transports[1], transports[0]),
            atomic_transports=transports if main_mushra_expected is not None else None,
            images=main_v_imgs,
            mushra_expected=main_mushra_expected,
            mushra_diff_id=diff_id if main_mushra_expected is not None else None,
            mushra_ref_input=inputs[0] if main_mushra_expected is not None else None,
            extra_det_claims=append_det,
        )

    def _compare_run(order_spec: tuple[tuple[int, int], str]) -> tuple[_ProbeRun, tuple[str, ...], bool]:
        """One listening call: clips and audio in the same presentation order."""
        order_indices, prefix = order_spec
        views = [*(_clip_view(inputs[i], transports[i]) for i in order_indices), *main_mushra_views]
        run_transport = [*(transports[i] for i in order_indices), *main_mushra_trs]
        built_run, built_run_no_vis = _build_prompt_pair(
            "compare",
            views,
            question=question,
            contexts=ctx_views,
            mushra_labels=main_mushra_labels,
            visual_probes=main_v_views,
        )
        reply, used_built_run, visual_used_run = _listen_or_dry_with_visual(
            options, built_run, built_run_no_vis, run_transport, images=main_v_imgs
        )
        if reply is None:
            return _ProbeRun((), (), None, used_built_run, True, (), None), (), visual_used_run
        run_claims, run_problems, vis_lims_run, m_lims_s, mushra_ok = _extract_model_claims(
            reply.payload,
            clips,
            visual_used=visual_used_run,
            id_prefix=prefix,
            post=post,
            mushra_expected=main_mushra_expected,
            mushra_diff_id=diff_id,
        )
        return (
            _ProbeRun(run_claims, (), reply, used_built_run, mushra_ok, (*vis_lims_run, *m_lims_s), None),
            run_problems,
            visual_used_run,
        )

    extra_limitations = list(extra)
    replies: list[gemini.Reply] = []
    all_claims: list[tuple[evidence.Claim, ...]] = []
    problems: list[str] = []
    summaries: list[str] = []
    run_mushra_oks: list[bool] = []
    main_prompts: list[prompts.ListeningPrompt] = []
    cb_orders = [((0, 1), "c"), ((1, 0), "k")]
    try:
        run_outputs = (
            [_compare_run(o) for o in cb_orders]
            if not _has_tier2_provider(options)
            else _run_parallel(_compare_run, cb_orders, max_workers=2)
        )
    except gemini.ProviderError as exc:
        return _fail_compare(exc, main_transports, False, extra_limitations)
    any_cb_visual_used = False
    for run_res, run_problems, vis_used in run_outputs:
        if run_res.reply is None:
            continue
        any_cb_visual_used = any_cb_visual_used or vis_used
        replies.append(run_res.reply)
        all_claims.append(run_res.claims)
        problems.extend(run_problems)
        summaries.append(str(run_res.reply.payload.get("summary") or ""))
        run_mushra_oks.append(run_res.mushra_ok)
        if run_res.prompt is not None:
            main_prompts.append(run_res.prompt)
        extra_limitations.extend(run_res.limitations)
    cb_used: list[Measurement] = (
        [m for m in measurements if _visual_path(m) in {str(p) for p in main_v_imgs}]
        if any_cb_visual_used or not replies
        else []
    )
    first_raw, second_raw = [*all_claims, (), ()][:2]
    first_kept, first_drop, second_kept, second_drop, had_cb_intercept = _filter_order_pair(
        first_raw, second_raw, extra_limitations
    )
    claims = (*first_kept, *second_kept)
    all_cb_transports: list[evidence.Transport] = list(main_transports)
    if not replies:
        extra_limitations.append(_deferred_limitation(options))
        status, summary, producer = "partial", "", None
        if options.preset == "host" and (det_claims or stem_claims) and probe_mode != "always":
            claims = (*det_claims, *stem_claims)
    else:
        f_batch = _follow_up_batch(claims)
        cb_used.extend(f_batch.measurements)
        claims = (*claims, *f_batch.claims)
        if probe_mode != "always" and (det_claims or stem_claims):
            claims = (*claims, *det_claims, *stem_claims)
        all_cb_transports.extend(f_batch.transports)
        replies.extend(f_batch.replies)
        extra_limitations.extend(f_batch.limitations)
        status = "complete"
        main_summary = _select_cb_summary(
            summaries[0] if len(summaries) > 0 else "",
            summaries[1] if len(summaries) > 1 else "",
            mushra_ok1=run_mushra_oks[0] if len(run_mushra_oks) > 0 else False,
            mushra_ok2=run_mushra_oks[1] if len(run_mushra_oks) > 1 else False,
            kept1=first_kept,
            drop1=first_drop,
            kept2=second_kept,
            drop2=second_drop,
        )
        if main_summary is not None:
            summary = main_summary
        elif f_batch.trusted_summaries:
            summary = f_batch.trusted_summaries[0]
        else:
            summary = _fallback_summary(
                claims,
                had_mushra_fail=(not all(run_mushra_oks)) or f_batch.had_mushra_fail,
                had_order_intercept=had_cb_intercept or f_batch.had_order_intercept,
            )
        cb_d_replies: list[gemini.DecisionReply] = list(fusion_d_replies)
        claims, sm_pass = _post_screen_claims(
            claims,
            transports,
            options,
            inputs,
            cb_d_replies,
            all_cb_transports,
            extra_limitations,
            ctx_views=ctx_views,
            swapped=(transports[1], transports[0]),
            mushra_ref=inputs[0] if mushra else None,
            mushra_diff_id=diff_id if mushra else None,
        )
        if not sm_pass:
            summary = _fallback_summary(claims, had_mushra_fail=True, had_order_intercept=had_cb_intercept)
        producer = _build_batch_producer(options, replies, [*main_prompts, *f_batch.prompts], cb_d_replies)
    extra_limitations.extend(_problems_limitations(problems))
    cb_measurements, extra_limitations = _settle_visual(measurements, extra_limitations, cb_used)
    limitations = _limitations(all_cb_transports, ctx_files, inputs, bool(replies), extra_limitations)
    return (
        _evidence(
            task="compare",
            status=status,
            request=request,
            inputs=inputs,
            contexts=ctx_files,
            transports=all_cb_transports,
            measurements=cb_measurements,
            claims=claims,
            summary=summary,
            producer=producer,
            limitations=limitations,
        ),
        0,
    )


def investigate(
    audio_path: str,
    *,
    focus: tuple[float, float],
    measures: Sequence[str],
    question: str | None,
    contexts: Sequence[str],
    options: Options,
) -> tuple[Evidence, int]:
    kinds = tuple(measures) if measures else MEASURE_KINDS
    for kind in kinds:
        if kind not in MEASURE_KINDS:
            raise UsageError(f"unknown measure: {kind} (choices: {', '.join(MEASURE_KINDS)})")
    inputs = _identify_inputs([(audio_path, "A", "subject")])
    ctx_files, ctx_views = _contexts(contexts)
    measurements, t05 = _with_tier05(
        lambda: audio.describe(inputs[0], focus, kinds),
        inputs[0],
        options,
        task="investigate",
        focus=focus,
        question=question,
    )
    t05_meas = t05[0]
    if t05_meas is not None:
        measurements = [*measurements, t05_meas]
    prompt_measurements: dict[str, object] = {
        m.kind: _clip_relative(m.result, focus[0]) for m in measurements if m.kind != "tier05-events"
    }
    request = Request(question=question, focus=Focus(*focus), measures=kinds, counterbalance=False)

    if question is not None:
        direct_t05, _ = _try_tier05_choice(
            "investigate", request, inputs, ctx_files, measurements, question, t05, options, focus
        )
        if direct_t05 is not None:
            return direct_t05

    transports = _transports(inputs, options, {"A": focus})
    clips = {inp.label: _clip_info(inp, tr) for inp, tr in zip(inputs, transports, strict=True)}

    choice_wm_inv: dict[str, object] | None = None
    pre_replies: list[gemini.DecisionReply] = []
    if question is not None:
        direct_t1, choice_wm_inv, pre_replies = _try_tier1_choice(
            "investigate",
            request,
            inputs,
            transports,
            ctx_files,
            measurements,
            question,
            None,
            options,
            focus,
            t05_meas is not None,
            include_bands=True,
            include_slow=True,
        )
        if direct_t1 is not None:
            return direct_t1
        if choice_wm_inv:
            prompt_measurements["decision_working_memory"] = choice_wm_inv

    views_inv = [_clip_view(inp, tr) for inp, tr in zip(inputs, transports, strict=True)]
    trs_inv = list(transports)
    clips_inv = dict(clips)
    if (
        (pre_replies or question is not None)
        and not options.dry_run
        and options.preset != "host"
        and (focus[1] - focus[0]) <= 20.0
    ):
        _append_register_bands(
            inputs[0],
            focus,
            options,
            views_inv,
            trs_inv,
            clips_inv,
            note_suffix="working memory of focus clip A",
        )
        if (focus[1] - focus[0]) <= 15.0:
            try:
                tr_slow = audio.diagnostic_time_stretch(
                    inputs[0], _centered_slow_span(focus), 0.5, options.cache_dir, wire=True
                )
                s_view, s_tr, s_info = _derived_clip(
                    "SLOW",
                    inputs[0],
                    tr_slow,
                    role="subject",
                    note=(
                        "0.5x pitch-preserving slowed playback of focus clip A; "
                        "give times relative to this clip"
                    ),
                    time_scale=0.5,
                )
                views_inv.append(s_view)
                trs_inv.append(s_tr)
                clips_inv["SLOW"] = s_info
            except audio.AudioError:
                pass

    inv_v_views: list[prompts.VisualProbeView] = []
    inv_v_imgs: list[Path] = []
    inv_base_lims = _base_tier_lims(t05_meas, pre_replies)
    span_dur = _clamped_span_duration(inputs[0].format.duration_s, focus)
    if _should_attach_visual(
        "investigate",
        options,
        duration_s=span_dur,
        question=question,
        wm=choice_wm_inv,
        explicit_measures=bool(measures),
    ):
        _attach_spec_spans(
            inputs[0],
            [
                (
                    "SPEC_A",
                    _visual_span(inputs[0].format.duration_s, focus, max_s=30.0),
                    "lossless dual-resolution log-frequency spectrogram of focus clip",
                )
            ],
            options,
            inv_v_views,
            inv_v_imgs,
            measurements,
            inv_base_lims,
        )

    built, built_no_visual = _build_prompt_pair(
        "investigate",
        views_inv,
        question=question,
        contexts=ctx_views,
        measurements=prompt_measurements,
        visual_probes=inv_v_views,
    )
    ev, code = _run_single(
        task="investigate",
        inputs=inputs,
        contexts=ctx_files,
        brief=None,
        request=request,
        transports=trs_inv,
        measurements=measurements,
        clips=clips_inv,
        built=built,
        built_no_visual=built_no_visual,
        options=options,
        post=None,
        base_limitations=tuple(inv_base_lims),
        pre_decision_replies=pre_replies,
        ctx_views=ctx_views,
        choice_wm=choice_wm_inv,
        images=inv_v_imgs,
    )
    if code == 0 and ev.status in ("complete", "partial"):
        spec_m = next(
            (m for m in ev.measurements if m.kind == "spectrum" and "band_modulation_db" in m.result),
            None,
        )
        if spec_m is not None:
            spec_with_avail = replace(spec_m, result={"available": True, **spec_m.result})
            mod_claim = _band_modulation_claim(
                spec_with_avail,
                inputs[0].label,
                inputs[0].format.duration_s,
                start_s=focus[0],
                end_s=focus[1],
                scale="phrase",
            )
            if mod_claim is not None:
                ev = replace(ev, claims=(*ev.claims, mod_claim))
    return ev, code


def _clip_relative(value: object, offset_s: float) -> object:
    if isinstance(value, dict):
        return {
            k: (
                round(v - offset_s, 3)
                if k == "t" and isinstance(v, (int, float))
                else _clip_relative(v, offset_s)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_clip_relative(v, offset_s) for v in value]
    return value


def _parse_brief_num(raw: object, field_desc: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise UsageError(f"{field_desc} must be a finite number")
    val = float(raw)
    if not math.isfinite(val):
        raise UsageError(f"{field_desc} must be a finite number")
    return val


def _brief_target_meta(brief: Brief) -> dict[str, tuple[str, tuple[tuple[float, float, str | None], ...]]]:
    meta: dict[str, tuple[str, tuple[tuple[float, float, str | None], ...]]] = {
        g.id: (g.text, ()) for g in brief.goals
    }
    for pr in brief.protect:
        meta[pr.id] = (pr.text, tuple((loc.start, loc.end, loc.voice) for loc in pr.loci))
    return meta


def _opt_list(obj: Mapping[str, Any], key: str, desc: str) -> list[Any]:
    raw = obj.get(key)
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise UsageError(f"{desc} must be a list")
    return raw


def _parse_brief(brief_path: str) -> tuple[Brief, prompts.BriefView]:
    p = Path(brief_path)
    data = p.read_bytes()
    try:
        raw = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise UsageError(f"brief is not valid JSON: {p}") from exc
    if not isinstance(raw, dict):
        raise UsageError(f"brief must be a JSON object: {p}")
    goals: list[Goal] = []
    for i, item in enumerate(_opt_list(raw, "goals", "brief goals")):
        if isinstance(item, str):
            goals.append(Goal(id=f"g{i + 1}", text=item))
        elif isinstance(item, dict):
            gid = str(item.get("id") or f"g{i + 1}").strip()
            if not gid:
                raise UsageError(f"brief goals[{i}] id must be non-empty")
            goals.append(Goal(id=gid, text=str(item.get("text") or "")))
        else:
            raise UsageError(f"brief goals[{i}] must be a string or object")
    protect: list[Protection] = []
    for i, item in enumerate(_opt_list(raw, "protect", "brief protect")):
        if not isinstance(item, dict):
            raise UsageError(f"brief protect[{i}] must be an object")
        parsed_loci: list[BriefLocus] = []
        for li, loc in enumerate(_opt_list(item, "loci", f"brief protect[{i}].loci")):
            desc = f"brief protect[{i}].loci[{li}]"
            if not isinstance(loc, dict):
                raise UsageError(f"{desc} must be an object")
            if "start" not in loc or "end" not in loc:
                raise UsageError(f"{desc} requires both 'start' and 'end'")
            lo = _parse_brief_num(loc["start"], f"{desc}.start")
            hi = _parse_brief_num(loc["end"], f"{desc}.end")
            if lo < 0 or hi < lo:
                raise UsageError(f"{desc} must satisfy 0 <= start <= end")
            raw_voice = loc.get("voice")
            if raw_voice is not None and not isinstance(raw_voice, str):
                raise UsageError(f"{desc}.voice must be a string")
            parsed_loci.append(BriefLocus(start=lo, end=hi, voice=raw_voice))
        pid = str(item.get("id") or f"p{i + 1}").strip()
        if not pid:
            raise UsageError(f"brief protect[{i}] id must be non-empty")
        protect.append(Protection(id=pid, text=str(item.get("text") or ""), loci=tuple(parsed_loci)))
    if not goals and not protect:
        raise UsageError("brief needs at least one goal or protected relationship")
    brief = Brief(
        path=str(p),
        sha256=hashlib.sha256(data).hexdigest(),
        goals=tuple(goals),
        protect=tuple(protect),
    )
    view = prompts.BriefView(
        goals=[(g.id, g.text) for g in goals],
        protect=[
            prompts.ProtectionView(
                id=pr.id,
                text=pr.text,
                loci=tuple((loc.start, loc.end, loc.voice) for loc in pr.loci),
            )
            for pr in protect
        ],
    )
    return brief, view


def _assessments_from_model(
    payload: Mapping[str, object],
    brief: Brief,
    assessable: Sequence[evidence.Claim],
) -> tuple[tuple[Assessment, ...], tuple[str, ...], bool]:
    problems: list[str] = []
    verdict_adjusted = False
    target_meta = _brief_target_meta(brief)
    targets = list(target_meta)
    done: dict[str, Assessment] = {}
    raw_items = payload.get("assessments")
    if not isinstance(raw_items, list):
        problems.append("assessments missing or not a list")
        raw_items = []
    for ai, item in enumerate(raw_items):
        if not isinstance(item, dict):
            problems.append(f"assessment {ai} is not an object")
            continue
        target = item.get("target")
        if target not in targets:
            problems.append(f"assessment {ai} names unknown target {target!r}")
            continue
        verdict = item.get("verdict")
        if verdict not in evidence.VERDICTS:
            problems.append(f"assessment {ai}: unknown verdict {verdict!r} mapped to 'unclear'")
            verdict = "unclear"
        cited_claims: list[evidence.Claim] = []
        raw_indices = item.get("claims")
        if not isinstance(raw_indices, list):
            problems.append(f"assessment {ai}: claims is not a list")
            raw_indices = []
        for raw_index in raw_indices:
            if (
                isinstance(raw_index, bool)
                or not isinstance(raw_index, int)
                or not 0 <= raw_index < len(assessable)
            ):
                problems.append(f"assessment {ai}: invalid claim index {raw_index!r}")
                continue
            cited_claims.append(assessable[raw_index])
        note = str(item.get("note") or "")
        verdict_s = str(verdict)
        ttext, ploci = target_meta[str(target)]
        final_verdict, final_ids, adjust_reason = _gate_review_assessment(
            str(target),
            ttext,
            ploci,
            verdict_s,
            cited_claims,
            assessable,
            use_all_for_citations=False,
        )
        if adjust_reason is not None:
            verdict_adjusted = True
            problems.append(
                f"assessment {ai}: verdict {verdict_s!r} adjusted to {final_verdict!r} ({adjust_reason})"
            )
            note = f"{note} [adjusted to {final_verdict}: {adjust_reason}]".strip()
        done[str(target)] = Assessment(
            target=str(target),
            verdict=final_verdict,
            claims=final_ids,
            note=note,
        )
    for target in targets:
        if target not in done:
            ttext, ploci = target_meta[target]
            final_verdict, final_ids, adjust_reason = _gate_review_assessment(
                target,
                ttext,
                ploci,
                "unclear",
                (),
                assessable,
                use_all_for_citations=False,
            )
            if adjust_reason is not None:
                verdict_adjusted = True
                problems.append(f"assessment for {target}: set to {final_verdict!r} ({adjust_reason})")
                note = f"no assessment returned [adjusted to {final_verdict}: {adjust_reason}]"
            else:
                note = "no assessment returned"
            done[target] = Assessment(target=target, verdict=final_verdict, claims=final_ids, note=note)
    return tuple(done[t] for t in targets), tuple(problems), verdict_adjusted


def _format_claim_for_assessment(claim: evidence.Claim) -> str:
    loci_str = (
        ", ".join(
            f"{loc.input}:{loc.start:.2f}-{loc.end:.2f} s" + (f" ({loc.voice})" if loc.voice else "")
            for loc in claim.loci
        )
        if claim.loci
        else "no locus"
    )
    rel_str = claim.relation or "none"
    return (
        f"origin={claim.origin}, aspect={claim.aspect}, scale={claim.scale}, "
        f"relation={rel_str}, basis={claim.basis}, loci=[{loci_str}], "
        f"confidence={claim.confidence}: {claim.text}"
    )


def review(
    audio_path: str,
    *,
    brief_path: str,
    before: str | None,
    contexts: Sequence[str],
    options: Options,
) -> tuple[Evidence, int]:
    """Goal-blind two-pass review: neutral listening + measurements, then brief assessment."""
    brief, brief_view = _parse_brief(brief_path)
    if before is not None:
        specs = [(before, "A", "before"), (audio_path, "B", "subject")]
    else:
        specs = [(audio_path, "A", "subject")]
    inputs = _identify_inputs(specs)
    subject_input = inputs[1] if before is not None else inputs[0]
    ctx_files, ctx_views = _contexts(contexts)
    measurements: list[Measurement] = []
    identical = False
    diff_m: Measurement | None = None
    extra: list[str] = [LIM_GOAL_BLIND]
    if before is not None:
        identity = audio.pcm_identity(inputs[0], inputs[1])
        measurements.append(identity)
        identical = bool(identity.result["identical"])
        if identical:
            extra.append(LIM_DIFF_UNAVAILABLE)
        else:
            diff_m = audio.signal_difference(inputs[0], inputs[1])
            measurements.append(diff_m)
            if not diff_m.result.get("available"):
                extra.append(LIM_DIFF_UNAVAILABLE)
    profile_m = audio.acoustic_profile(subject_input, None)
    measurements.append(profile_m)
    stl_m: Measurement | None = None
    if brief.protect:
        stl_m = audio.monitor_protect_stl(
            brief.protect,
            subject=subject_input,
            before=inputs[0] if before is not None else None,
            diff_measurement=diff_m,
        )
        measurements.append(stl_m)
        stl_by_id = {
            str(item["id"]): item
            for item in (stl_m.result.get("protections") or ())
            if isinstance(item, Mapping)
        }
        brief_view = prompts.BriefView(
            goals=brief_view.goals,
            protect=[
                prompts.ProtectionView(
                    id=pr.id,
                    text=pr.text,
                    loci=tuple((loc.start, loc.end, loc.voice) for loc in pr.loci),
                    stl_summary=(
                        (
                            f"mode={stl_by_id[pr.id]['mode']}, satisfied={stl_by_id[pr.id]['satisfied']}, "
                            f"robustness={stl_by_id[pr.id]['robustness_db']} dB"
                            if stl_by_id[pr.id]["robustness_db"] is not None
                            else f"mode={stl_by_id[pr.id]['mode']}, "
                            f"satisfied={stl_by_id[pr.id]['satisfied']}, robustness=n/a"
                        )
                        if pr.id in stl_by_id and stl_by_id[pr.id].get("loci_monitored")
                        else None
                    ),
                )
                for pr in brief.protect
            ],
        )

    transports = _transports(inputs, options, {})
    clips = {inp.label: _clip_info(inp, tr) for inp, tr in zip(inputs, transports, strict=True)}
    prompt_m = _compact_profile(profile_m, 0.0) if before is None else None
    rev_v_views: list[prompts.VisualProbeView] = []
    rev_v_imgs: list[Path] = []
    rev_dur = subject_input.format.duration_s
    if _should_attach_visual("review", options, duration_s=rev_dur, profile=profile_m):
        if before is not None and not identical:
            rev_probes = _build_pair_visual_probes(inputs[0], inputs[1], diff_m=diff_m, options=options)
        else:
            rev_span = _visual_span(rev_dur, None, max_s=30.0)
            single_probe = _build_spec_probe(
                subject_input, rev_span, options, label=f"SPEC_{subject_input.label}"
            )
            rev_probes = [single_probe] if single_probe is not None else []
        _attach_visual_probes(rev_probes, rev_v_views, rev_v_imgs, measurements, extra)
    built, built_no_visual = _build_prompt_pair(
        "compare" if before is not None else "hear",
        [_clip_view(inp, tr) for inp, tr in zip(inputs, transports, strict=True)],
        contexts=ctx_views,
        measurements={"acoustic_profile": prompt_m} if prompt_m else None,
        visual_probes=rev_v_views,
    )
    request = Request(question=None, focus=None, measures=(), counterbalance=False, follow_up=0)

    def failed(exc: gemini.ProviderError) -> tuple[Evidence, int]:
        return (
            _failed_evidence(
                task="review",
                inputs=inputs,
                contexts=ctx_files,
                brief=brief,
                request=request,
                transports=transports,
                measurements=_renumber(measurements),
                error=exc,
                limitations=_limitations(transports, ctx_files, inputs, False, extra),
            ),
            3,
        )

    try:
        reply, used_built, visual_used = _listen_or_dry_with_visual(
            options, built, built_no_visual, transports, images=rev_v_imgs
        )
    except gemini.ProviderError as exc:
        return failed(exc)
    claims: tuple[evidence.Claim, ...] = ()
    assessments: tuple[Assessment, ...] = ()
    summary = ""
    producer = None
    if reply is None:
        extra.append(_deferred_limitation(options))
        status = "partial"
    else:
        if rev_v_imgs and not visual_used:
            measurements, extra = _settle_visual(measurements, extra, ())
        claims, problems = evidence.claims_from_model(reply.payload, clips)
        claims, vis_lims_r = _apply_hearing_provenance(claims, reply.payload, visual_used=visual_used)
        extra.extend(vis_lims_r)
        numbered = _renumber(measurements)
        by_kind = {m.kind: m for m in numbered}
        if before is not None and "pcm-identity" in by_kind:
            claims = evidence.apply_identity_check(
                claims, identical=identical, measurement_id=by_kind["pcm-identity"].id
            )
            if "signal-difference" in by_kind:
                claims = _apply_signal_difference(
                    claims, by_kind["signal-difference"], by_kind["signal-difference"].id
                )
        # Append goal-blind deterministic measurement claims after model claims
        extra_det: list[evidence.Claim] = []
        if before is not None and not identical and "signal-difference" in by_kind:
            extra_det.extend(
                _diagnosis_claims(
                    by_kind["signal-difference"],
                    by_kind["signal-difference"].id,
                    id_prefix="d",
                    duration_a=inputs[0].format.duration_s,
                    duration_b=inputs[1].format.duration_s,
                )
            )
        if "acoustic-profile" in by_kind:
            extra_det.extend(
                _profile_claims(
                    by_kind["acoustic-profile"],
                    subject_input.label,
                    subject_input.format.duration_s,
                    id_prefix="m",
                )
            )
        if "stl-protect" in by_kind:
            extra_det.extend(_stl_claims(by_kind["stl-protect"], subject_input.label, id_prefix="stl_"))
        rev_d_replies: list[gemini.DecisionReply] = []
        claims, _ = _post_screen_claims(
            claims,
            transports,
            options,
            inputs,
            rev_d_replies,
            [],
            extra,
            ctx_views=ctx_views,
            profile=profile_m,
        )
        claims = (*claims, *extra_det)

        assessable = [c for c in claims if c.status != "contradicted"]
        tier1_p2 = _tier1_review_pass2(brief, brief_view, assessable, options)
        if tier1_p2 is not None:
            assessments, summary, p2_d_replies = tier1_p2
            rev_d_replies.extend(p2_d_replies)
            extra.extend((*_problems_limitations(problems), LIM_CONFORMAL_SELECTIVE))
            producer = _build_batch_producer(options, [reply], [used_built], rev_d_replies)
        else:
            lines = [(i, _format_claim_for_assessment(c)) for i, c in enumerate(assessable)]
            built2 = prompts.build_assessment(brief_view, lines)
            try:
                reply2 = _listen_or_dry(options, built2, ())
            except gemini.ProviderError as exc:
                return failed(exc)
            assert reply2 is not None
            assessments, assess_problems, adjusted = _assessments_from_model(
                reply2.payload, brief, assessable
            )
            problems = (*problems, *assess_problems)
            extra.extend(_problems_limitations(problems))
            summary = (
                _review_adjusted_summary(assessments)
                if adjusted
                else str(reply2.payload.get("summary") or "")
            )
            producer = _build_batch_producer(options, [reply, reply2], [used_built, built2], rev_d_replies)
        status = "complete"
    limitations = _limitations(transports, ctx_files, inputs, reply is not None, extra)
    return (
        _evidence(
            task="review",
            status=status,
            request=request,
            inputs=inputs,
            contexts=ctx_files,
            brief=brief,
            transports=transports,
            measurements=measurements,
            claims=claims,
            assessments=assessments,
            summary=summary,
            producer=producer,
            limitations=limitations,
        ),
        0,
    )


def identify(paths: Sequence[str]) -> tuple[Evidence, int]:
    inputs = _identify_inputs([(p, chr(ord("A") + i), "subject") for i, p in enumerate(paths)])
    return (
        _evidence(
            task="identify",
            status="complete",
            request=Request(question=None, focus=None, measures=(), counterbalance=False),
            inputs=inputs,
            summary=f"Identified {len(inputs)} input{'s' if len(inputs) != 1 else ''}.",
        ),
        0,
    )


def doctor(
    executable: str,
    *,
    endpoint: str | None = None,
    api_key_env: str | None = None,
    preset: str = "cloud",
    sidecar: str | None = None,
) -> dict[str, Any]:
    if preset == "host":
        out: dict[str, Any] = {
            "preset": "host",
            "presets": list(PRESETS),
            "ready": True,
            "visual_probe": "pure-numpy-stdlib-png",
            "external_api_required": False,
        }
    else:
        info: dict[str, Any] = {"executable": executable, "version": None, "supported": False}
        try:
            ver = gemini.version(executable)
            info["version"] = ver
            info["supported"] = ver.split(".")[:2] == gemini.SUPPORTED_SERIES.split(".")
        except gemini.ProviderError:
            pass
        out = {
            "gemini_api": info,
            "credential": gemini.credential_status(executable),
            "default_model": Options().model,
            "preset": preset,
            "presets": list(PRESETS),
        }
        if endpoint is not None:
            ok, models, detail = gemini.probe_openai(
                endpoint, api_key=gemini.resolve_openai_api_key(api_key_env)
            )
            out["openai_endpoint"] = {
                "url": endpoint,
                "reachable": ok,
                "models": list(models),
                "detail": detail,
            }
    if sidecar is not None:
        s_ok, s_info, s_detail = gemini.probe_sidecar(sidecar)
        out["tier05_sidecar"] = {"url": sidecar, "reachable": s_ok, "info": s_info, "detail": s_detail}
    return out


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def check(evidence_path: str, audio_paths: Sequence[str]) -> tuple[dict[str, Any], int]:
    """Re-hash inputs of an existing evidence document."""
    raw = Path(evidence_path).read_bytes()
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise evidence.ContractError(f"evidence is not valid JSON: {evidence_path} ({exc})") from exc
    ev = evidence.from_json(data)
    rows = []
    status = "verified"
    for index, inp in enumerate(ev.inputs):
        path = audio_paths[index] if index < len(audio_paths) else inp.path
        p = Path(path)
        if not p.is_file():
            rows.append({"label": inp.label, "path": str(p), "expected": inp.sha256, "actual": None})
            if status == "verified":
                status = "missing"
            continue
        digest = _sha256_path(p)
        rows.append({"label": inp.label, "path": str(p), "expected": inp.sha256, "actual": digest})
        if digest != inp.sha256 and status != "missing":
            status = "mismatch"
    return (
        {"schema": "agent-listening/check", "version": 1, "status": status, "inputs": rows},
        0 if status == "verified" else 1,
    )


def _recheck_review_assessments(
    assessments: Sequence[Assessment],
    brief: Brief,
    claims: Sequence[evidence.Claim],
) -> tuple[tuple[Assessment, ...], bool]:
    assessable = [c for c in claims if c.status != "contradicted"]
    by_id = {c.id: c for c in assessable}
    target_meta = _brief_target_meta(brief)
    changed = False
    out: list[Assessment] = []
    for item in assessments:
        meta = target_meta.get(item.target)
        if meta is None:
            out.append(item)
            continue
        ttext, ploci = meta
        cited_claims = [by_id[cid] for cid in item.claims if cid in by_id]
        final_verdict, final_ids, adjust_reason = _gate_review_assessment(
            item.target,
            ttext,
            ploci,
            item.verdict,
            cited_claims,
            assessable,
            use_all_for_citations=False,
        )
        if adjust_reason is not None or final_verdict != item.verdict:
            changed = True
            note = (
                f"{item.note} [adjusted to {final_verdict}: {adjust_reason}]".strip()
                if adjust_reason
                else item.note
            )
            out.append(Assessment(target=item.target, verdict=final_verdict, claims=final_ids, note=note))
        elif final_ids != item.claims:
            out.append(
                Assessment(target=item.target, verdict=final_verdict, claims=final_ids, note=item.note)
            )
        else:
            out.append(item)
    return tuple(out), changed


def recheck_claims(
    evidence_dict: Mapping[str, Any], audio_paths: Sequence[str] | None = None
) -> dict[str, Any]:
    """Re-run deterministic checks on a compare or review document."""
    raw = dict(evidence_dict)
    request = raw.get("request")
    if isinstance(request, Mapping):
        raw["request"] = {"follow_up": 0, **request}
    producer = raw.get("producer")
    if isinstance(producer, Mapping):
        raw["producer"] = {"attempts": 1, **producer}
    ev = evidence.from_json(raw)
    comparable = (ev.task in ("compare", "review") and len(ev.inputs) == 2) and any(
        inp.role == "before" for inp in ev.inputs
    )
    single_review = ev.task == "review" and len(ev.inputs) == 1 and ev.brief is not None
    if not (comparable or single_review):
        raise UsageError("recheck_claims requires compare or review evidence")
    paths = list(audio_paths) if audio_paths is not None else [inp.path for inp in ev.inputs]
    if len(paths) != len(ev.inputs):
        raise UsageError("audio_paths must match the recorded inputs")
    fresh = _identify_inputs(
        [(path, inp.label, inp.role) for path, inp in zip(paths, ev.inputs, strict=True)]
    )
    for inp, new in zip(ev.inputs, fresh, strict=True):
        if new.sha256 != inp.sha256:
            raise audio.IdentityError(f"input {inp.label} sha256 changed since the evidence was recorded")
    measurements = list(ev.measurements)

    def place(fresh_m: Measurement) -> str:
        idx = next((i for i, m in enumerate(measurements) if m.kind == fresh_m.kind), None)
        if idx is not None:
            measurements[idx] = replace(fresh_m, id=measurements[idx].id)
            return measurements[idx].id
        n = 1 + max((int(m.id[1:]) for m in measurements if m.id[1:].isdigit()), default=0)
        measurements.append(replace(fresh_m, id=f"m{n}"))
        return f"m{n}"

    claims = ev.claims
    fresh_diff: Measurement | None = None
    if comparable:
        fresh_identity = audio.pcm_identity(fresh[0], fresh[1])
        identical = bool(fresh_identity.result["identical"])
        fresh_diff = None if identical else audio.signal_difference(fresh[0], fresh[1])
        identity_id = place(fresh_identity)
        diff_id = place(fresh_diff) if fresh_diff is not None else None

        def strip(claim: evidence.Claim) -> evidence.Claim:
            checks = tuple(c for c in claim.checks if c.name not in evidence.DETERMINISTIC_CHECKS)
            return replace(claim, checks=checks, status=evidence.derive_status(claim.loci, checks))

        recheck_ids = {
            c.id
            for c in claims
            if c.origin == "model" or any(k.name in evidence.DETERMINISTIC_CHECKS for k in c.checks)
        }
        targets = tuple(strip(c) for c in claims if c.id in recheck_ids)
        checked = evidence.apply_identity_check(targets, identical=identical, measurement_id=identity_id)
        if diff_id is not None:
            checked = _apply_signal_difference(checked, fresh_diff, diff_id)
        by_id = {c.id: c for c in checked}
        claims = tuple(by_id.get(c.id, c) for c in claims)

    assessments = ev.assessments
    summary = ev.summary
    if ev.task == "review" and ev.brief is not None:
        fresh_stl_extra: list[evidence.Claim] = []
        if ev.brief.protect:
            subject_inp = fresh[1] if comparable else fresh[0]
            before_inp = fresh[0] if comparable else None
            fresh_stl = audio.monitor_protect_stl(
                ev.brief.protect,
                subject=subject_inp,
                before=before_inp,
                diff_measurement=fresh_diff,
            )
            has_existing_stl_m = any(m.kind == "stl-protect" for m in measurements)
            if has_existing_stl_m or assessments:
                stl_id = place(fresh_stl)
                stl_m_placed = next(m for m in measurements if m.id == stl_id)
                fresh_stl_claims = _stl_claims(stl_m_placed, subject_inp.label, id_prefix="stl_")
                fresh_by_target = {
                    info[0]: c
                    for c in fresh_stl_claims
                    if (info := _stl_claim_target_and_result(c)) is not None
                }
                updated_claims: list[evidence.Claim] = []
                seen_targets: set[str] = set()
                for c in claims:
                    info = _stl_claim_target_and_result(c)
                    if info is not None and info[0] in fresh_by_target:
                        updated_claims.append(replace(fresh_by_target[info[0]], id=c.id))
                        seen_targets.add(info[0])
                    else:
                        updated_claims.append(c)
                claims = tuple(updated_claims)
                existing_ids = {c.id for c in claims}
                for pid, fresh_c in fresh_by_target.items():
                    if pid not in seen_targets:
                        cid = fresh_c.id
                        n_idx = 0
                        while cid in existing_ids:
                            cid = f"stl_{n_idx}"
                            n_idx += 1
                        existing_ids.add(cid)
                        fresh_stl_extra.append(replace(fresh_c, id=cid))
        if assessments:
            eval_claims = (*claims, *fresh_stl_extra)
            assessments, assess_changed = _recheck_review_assessments(assessments, ev.brief, eval_claims)
            cited_all = {cid for a in assessments for cid in a.claims}
            added_stl = tuple(c for c in fresh_stl_extra if c.id in cited_all)
            if added_stl:
                claims = (*claims, *added_stl)
            if assess_changed:
                summary = _review_adjusted_summary(assessments)

    return evidence.to_json(
        replace(ev, measurements=tuple(measurements), claims=claims, assessments=assessments, summary=summary)
    )
