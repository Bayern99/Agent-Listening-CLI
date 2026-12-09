"""Task orchestration: the five listening tasks plus identify and check."""

from __future__ import annotations

import hashlib
import json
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
PROBE_MODES = ("auto", "always", "never")
PRESETS = ("cloud", "local", "hybrid", "max")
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


class UsageError(Exception):
    """Bad caller input; maps to exit code 2."""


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

    def __post_init__(self) -> None:
        if self.thinking not in evidence.THINKING_LEVELS:
            raise UsageError(f"thinking must be one of {evidence.THINKING_LEVELS}")
        if self.preset not in PRESETS:
            raise UsageError(f"preset must be one of {PRESETS}")
        if self.openai_audio_mode not in OPENAI_AUDIO_MODES:
            raise UsageError(f"openai_audio_mode must be one of {OPENAI_AUDIO_MODES}")
        if self.preset == "local" and not (self.endpoint or "").strip() and not (self.sidecar or "").strip():
            raise UsageError("preset 'local' requires --endpoint or --sidecar")
        expanded = Path(os.path.expandvars(str(self.cache_dir))).expanduser()
        object.__setattr__(self, "cache_dir", expanded)


def _decisions_enabled(options: Options) -> bool:
    """Tier 1 Decisions API gate: strictly disabled on dry-run and $0 local preset."""
    if options.dry_run or options.preset == "local":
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


def _limitations(
    transports: Sequence[evidence.Transport],
    contexts: Sequence[ContextFile],
    inputs: Sequence[Input],
    called_model: bool,
    extra: Sequence[str],
) -> tuple[str, ...]:
    out: list[str] = []
    if any(t.channels > 1 for t in transports) or (
        bool(transports) and any(i.format.channels > 1 for i in inputs)
    ):
        out.append(LIM_MONO)
    if any(Path(t.path).suffix.lower() in (".mp3", ".ogg", ".opus") for t in transports):
        out.append(LIM_WIRE_TRANSPORT)
    for inp in inputs:
        if not inp.format.subtype.startswith("PCM"):
            out.append(f"TRANSPORT_QUANTIZED_TO_PCM24: {inp.label}")
    if called_model:
        out += [LIM_RESOLUTION, LIM_TIME]
    if contexts:
        out.append(LIM_CONTEXT)
    out.extend(extra)
    return tuple(out)


def _producer(
    opts: Options,
    replies: Sequence[gemini.Reply],
    system: str,
    prompt: str,
    schema: Mapping[str, object],
    extra_instructions: Sequence[tuple[str, str, Mapping[str, object]]] = (),
    decision_replies: Sequence[gemini.DecisionReply] = (),
) -> Producer:
    instructions = system + "\n" + prompt + "\n" + json.dumps(schema, sort_keys=True, ensure_ascii=False)
    for extra_system, extra_prompt, extra_schema in extra_instructions:
        instructions += (
            "\n"
            + extra_system
            + "\n"
            + extra_prompt
            + "\n"
            + json.dumps(extra_schema, sort_keys=True, ensure_ascii=False)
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
    """The single Evidence construction point; measurements renumbered here."""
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
        measurements=_renumber(measurements),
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
) -> gemini.Reply:
    cloud_model = opts.cloud_model if opts.endpoint else (opts.model or opts.cloud_model)
    return gemini.listen(
        executable=opts.executable,
        model=cloud_model,
        thinking=opts.thinking,
        system=built.system,
        prompt=built.prompt,
        audio=[Path(t.path) for t in transports],
        schema=built.schema,
    )


def _call_openai(
    opts: Options,
    built: prompts.ListeningPrompt,
    transports: Sequence[evidence.Transport],
) -> gemini.Reply:
    assert opts.endpoint is not None
    return gemini.listen_openai(
        base_url=opts.endpoint,
        model=opts.model or None,
        thinking=opts.thinking,
        system=built.system,
        prompt=built.prompt,
        audio=[Path(t.path) for t in transports],
        schema=built.schema,
        api_key=gemini.resolve_openai_api_key(opts.api_key_env),
        audio_mode=opts.openai_audio_mode,
    )


def _listen_or_dry(
    opts: Options,
    built: prompts.ListeningPrompt,
    transports: Sequence[evidence.Transport],
) -> gemini.Reply | None:
    if opts.dry_run:
        return None
    if opts.preset == "local" and not (opts.endpoint or "").strip():
        return None
    if _use_hybrid_cascade(opts):
        try:
            return _call_openai(opts, built, transports)
        except gemini.ProviderError:
            return _call_cloud(opts, built, transports)
    if _use_openai_primary(opts):
        return _call_openai(opts, built, transports)
    return _call_cloud(opts, built, transports)


def _profile_claims(
    profile: Measurement, input_label: str, duration_s: float, *, id_prefix: str = "m"
) -> tuple[evidence.Claim, ...]:
    """Derive goal-blind, culture-neutral deterministic measurement claims from acoustic_profile."""
    res = profile.result
    if not res.get("available"):
        return ()
    out: list[evidence.Claim] = []
    span_end = max(0.0, duration_s)
    whole = (evidence.Locus(input=input_label, start=0.0, end=span_end),)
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

    # 1. Register and stereo entry order
    c_ent = res.get("coarse_register_entries_s")
    st_info = res.get("stereo")
    if isinstance(c_ent, Mapping):
        lo_t, mid_t, hi_t = c_ent.get("low"), c_ent.get("mid"), c_ent.get("high")
        valid_ts = [float(t) for t in (lo_t, mid_t, hi_t) if isinstance(t, (int, float))]
        spread = (max(valid_ts) - min(valid_ts)) if len(valid_ts) >= 2 else 0.0
        st_note = ""
        if isinstance(st_info, Mapping) and st_info.get("available"):
            z_ent = st_info.get("zone_entries_s")
            if isinstance(z_ent, Mapping) and z_ent:
                st_note = f"; stereo zone entries: {dict(z_ent)}"
        if spread >= 1.0:
            order_desc = f"staggered sequential voice entries (spread {spread:.2f} s)"
        else:
            order_desc = f"simultaneous register entries (spread {spread:.2f} s; no staggered canon entries)"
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
        add("dynamics", "work", f"Measured loudness balance: {bal_desc}; register levels dBFS={reg_lvls}.")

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
            loci=(evidence.Locus(input=input_label, start=0.0, end=min(span_end, 3.0)),),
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
        add("timbre", "work", f"Measured narrowband spectral resonance: {res_desc}.")

    # 5. Cross-register tuning alignment, pitch contour, and beating
    tb = res.get("tuning_and_beating")
    if isinstance(tb, Mapping):
        cr = tb.get("cross_register_cents")
        oct_err = tb.get("opening_octave_err_cents")
        contour = tb.get("pitch_contour")
        rough = float(tb.get("roughness") or 0.0)
        beat = float(tb.get("beating_mod_p90") or 0.0)
        max_detune = 0.0
        detail_parts: list[str] = []
        if isinstance(cr, Mapping):
            lm = abs(float(cr.get("low_mid") or 0.0))
            lh = abs(float(cr.get("low_high") or 0.0))
            mh = abs(float(cr.get("mid_high") or 0.0))
            lm_c = float(cr.get("low_mid_corr") or 0.0)
            lh_c = float(cr.get("low_high_corr") or 0.0)
            mh_c = float(cr.get("mid_high_corr") or 0.0)
            pairs = [(lm, lm_c), (lh, lh_c), (mh, mh_c)]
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
                    detail_parts.append(f"opening {k_e} octave offset={v_e:+.1f}c")
        if isinstance(contour, Mapping) and contour.get("drift_semitones") is not None:
            detail_parts.append(
                f"upper-register start-to-end pitch drift={contour.get('drift_semitones')} semitones "
                f"({contour.get('start_hz')} Hz -> {contour.get('end_hz')} Hz)"
            )
        if max_detune >= 30.0:
            tune_verdict = (
                f"clear cross-register out-of-tune detuning detected (~{max_detune:.0f} cents offset)"
            )
        elif max_detune <= 15.0:
            tune_verdict = "voices mutually aligned in tune across registers (offset within 15 cents)"
        else:
            tune_verdict = f"moderate cross-register pitch offset (~{max_detune:.0f} cents)"
        add(
            "tuning",
            "work",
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
                "work",
                f"Measured band envelope modulation depth (p90/p10): {', '.join(parts_b)}.",
            )

    return tuple(out)


def _stl_claims(
    stl_m: Measurement, subject_label: str, *, id_prefix: str = "stl_"
) -> tuple[evidence.Claim, ...]:
    """Convert quantitative STL protection monitoring results into deterministic measurement claims."""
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


def _diagnosis_claims(
    diff: Measurement,
    diff_id: str,
    *,
    label_a: str = "A",
    label_b: str = "B",
    id_prefix: str = "m",
) -> tuple[evidence.Claim, ...]:
    """Convert deterministic psychoacoustic region diagnoses into measurement differs-claims."""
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
        aspect = str(diag.get("aspect") or "other")
        if aspect not in evidence.ASPECTS:
            aspect = "other"
        conf = str(diag.get("confidence") or "medium")
        if conf not in evidence.CONFIDENCES:
            conf = "medium"
        dur = max(0.0, end - start)
        scale = "phrase" if dur >= 3.0 else "event"
        kind = str(diag.get("change_kind") or "acoustic")
        erb_m = float(diag.get("erb_margin_db") or 0.0)
        loci = (
            evidence.Locus(input=label_a, start=start, end=end),
            evidence.Locus(input=label_b, start=max(0.0, start + lag), end=max(0.0, end + lag)),
        )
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


def _stem_claims(stem_m: Measurement, *, id_prefix: str = "s") -> tuple[evidence.Claim, ...]:
    """Convert gray-box stem Delta Debugging diagnoses into voice-attributed measurement claims."""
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
            aspect = str(diag.get("aspect") or "other")
            if aspect not in evidence.ASPECTS:
                aspect = "other"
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
    """Parse 'stem ... A. optA B. optB ...' into (stem, {letter: text})."""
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


def _answer_prob(ans: Mapping[str, object] | None, default: float = 0.5) -> float:
    if not isinstance(ans, Mapping):
        return default
    val = ans.get("noul")
    if isinstance(val, (int, float)):
        return float(val)
    return default


def _band_modulation_claim(
    profile: Measurement,
    input_label: str,
    duration_s: float,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    scale: str = "work",
) -> evidence.Claim | None:
    """Derive a neutral deterministic band-envelope modulation claim from lossless PCM."""
    res = profile.result
    if not res.get("available"):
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
    lo = max(0.0, start_s)
    hi = max(lo, min(duration_s, duration_s if end_s is None else end_s))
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
        scale=scale,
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
    """Tier 1-Pre active perception: fast RoI diagnostic working memory (0 output tokens)."""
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
    """Query optional decoupled Tier 0.5 HTTP sidecar on lossless PCM audio."""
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


def _tier05_conformal_choice(
    inp: Input,
    question: str,
    t05_meas: Measurement,
    t05_raw: Mapping[str, object],
    options: Options,
    *,
    focus: tuple[float, float] | None = None,
) -> tuple[str | None, tuple[evidence.Claim, ...], dict[str, object] | None]:
    """Evaluate calibrated Tier 0.5 CRC selective prediction on lettered choices."""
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
    force_local = options.preset == "local" and not (options.endpoint or "").strip()
    if not accepted and force_local:
        best_k = max(sorted(probs), key=lambda k: probs[k])
        selected = best_k
        accepted = True
    wm: dict[str, object] = {
        "tier05_task_family": str(dec.get("task_family") or "unknown"),
        "tier05_choice_probabilities": {k: round(v, 3) for k, v in sorted(probs.items())},
        "tier05_conformal_accepted": accepted,
        "tier05_top_confidence": top_p,
        "tier05_margin": margin,
        "tier05_crc_min_confidence": min_conf,
        "tier05_crc_min_margin": min_margin,
    }
    if not accepted or selected not in opt_map:
        return None, (), wm
    ans_text = f"{selected}. {opt_map[selected]}"
    aspect = str(dec.get("aspect") or "other")
    if aspect not in evidence.ASPECTS:
        aspect = "other"
    detail = str(dec.get("detail") or f"Tier 0.5 calibrated physical measurement selects {ans_text}.")
    lo = focus[0] if focus is not None else 0.0
    hi = focus[1] if focus is not None else inp.format.duration_s
    loc = evidence.Locus(input=inp.label, start=round(lo, 3), end=round(max(lo, hi), 3))
    chk_loc = evidence.Check(
        name=evidence.LOCUS_CHECK,
        result="pass",
        detail="within lossless input bounds",
        measurement=t05_meas.id,
    )
    chk_crc = evidence.Check(
        name=evidence.CONFORMAL_CHECK,
        result="pass",
        detail=f"tier05 CRC choice={selected} (p={top_p:.3f}, margin={margin:.3f}, tau={min_conf:.3f})",
        measurement=t05_meas.id,
    )
    claim = evidence.make_claim(
        id="t05_c0",
        origin="measurement",
        text=f"{detail} Selected {ans_text} (p={top_p:.2f}, margin={margin:.2f}).",
        aspect=aspect,
        scale="phrase" if focus is not None else "work",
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
) -> tuple[tuple[evidence.Claim, ...], str]:
    """Convert culture-neutral Tier 0.5 multi-scale events into measurement claims for hear."""
    raw_claims = t05_raw.get("hear_claims")
    out: list[evidence.Claim] = []
    dur = inp.format.duration_s
    if isinstance(raw_claims, list):
        for idx, item in enumerate(raw_claims[:10]):
            if not isinstance(item, Mapping):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            aspect = str(item.get("aspect") or "other")
            if aspect not in evidence.ASPECTS:
                aspect = "other"
            scale = str(item.get("scale") or "work")
            if scale not in evidence.SCALES:
                scale = "work"
            rel_raw = item.get("relation")
            rel = str(rel_raw) if isinstance(rel_raw, str) and rel_raw in evidence.RELATIONS else None
            raw_loci = item.get("loci")
            loci_list: list[evidence.Locus] = []
            if isinstance(raw_loci, list):
                for loc_item in raw_loci:
                    if isinstance(loc_item, Mapping):
                        s0 = max(0.0, min(dur, float(loc_item.get("start") or 0.0)))
                        s1 = max(s0, min(dur, float(loc_item.get("end") or dur)))
                        loci_list.append(
                            evidence.Locus(input=inp.label, start=round(s0, 3), end=round(s1, 3))
                        )
            if not loci_list:
                loci_list.append(evidence.Locus(input=inp.label, start=0.0, end=round(dur, 3)))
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
    summary = str(t05_raw.get("hear_summary") or "").strip()
    if not summary and out:
        summary = " ".join(c.text for c in out[:3])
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
    """Tier 1-Pre conformal selective prediction for closed-choice ask/investigate."""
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
            span_len = span[1] - span[0]
            if span_len <= 10.0:
                slow_span = span
            else:
                mid = 0.5 * (span[0] + span[1])
                slow_span = (max(span[0], mid - 5.0), min(span[1], mid + 5.0))
            tr_slow = audio.diagnostic_time_stretch(inp, slow_span, 0.5, options.cache_dir, wire=True)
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
    """Extract compact localized claim-locus spans for `inp`, or () if none exist."""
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
    """Select compact claim-locus spans (falling back to RoI spans) for bounded atomic verification."""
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
    """Keep Tier 1-Post audio bounded (<=35-40s total) via aligned claim-locus/RoI excerpts."""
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
    """Tier 1-Post orthogonal atomic claim check, A<->B symmetry, and dual-channel context attribution."""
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

    def _run_job(item: tuple[str, list[Mapping[str, object]]]) -> tuple[str, gemini.DecisionReply | None]:
        tag, blks = item
        return tag, gemini.decide_optional(
            executable=options.executable, input_blocks=blks, questions=questions, timeout_s=25.0
        )

    if len(jobs) == 1:
        raw_res = [_run_job(jobs[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            raw_res = list(pool.map(_run_job, jobs))

    by_tag: dict[str, gemini.DecisionReply] = {tag: rep for tag, rep in raw_res if rep is not None}
    if "audio" not in by_tag:
        return tuple(claims), list(by_tag.values()), []

    scores: dict[str, dict[str, float]] = {}
    for idx, c in enumerate(model_claims):
        qk = f"q_{idx}"
        entry: dict[str, float] = {"p_audio": _answer_prob(by_tag["audio"].answers.get(qk), 0.5)}
        if "swap" in by_tag and c.relation == "differs":
            entry["p_swap"] = _answer_prob(by_tag["swap"].answers.get(qk), entry["p_audio"])
        if "text_only" in by_tag:
            entry["p_text_only"] = _answer_prob(by_tag["text_only"].answers.get(qk), 0.0)
        scores[c.id] = entry

    updated, notes = evidence.apply_atomic_checks(
        claims,
        scores,
        support_threshold=_ATOMIC_SUPPORT_PROB,
        symmetry_tol=_ATOMIC_SYMMETRY_TOL,
        context_margin=_ATOMIC_CONTEXT_MARGIN,
    )
    lims = [LIM_DECISION_POST, *(f"MODEL_OUTPUT_ADJUSTED: {n}" for n in notes)]
    return updated, list(by_tag.values()), lims


def _tier1_multi_anchor_mushra(
    ref_input: Input,
    options: Options,
) -> tuple[bool, float, str, list[gemini.DecisionReply], list[evidence.Transport]] | None:
    """Zero-position-bias multi-anchor statistical MUSHRA (2 spans x 5 anchors, P_random=0.0025)."""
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


def _tier1_review_pass2(
    brief: Brief,
    brief_view: prompts.BriefView,
    assessable: Sequence[evidence.Claim],
    options: Options,
) -> tuple[tuple[Assessment, ...], str, list[gemini.DecisionReply]] | None:
    """Tier 1 conformal Pass 2 assessment: single-pass 0-output-token goal/protection verdicts."""
    if not _decisions_enabled(options):
        return None
    listed = (
        "\n".join(f"[{idx}] ({c.id}) {_format_claim_for_assessment(c)}" for idx, c in enumerate(assessable))
        or "(no claims)"
    )
    targets: list[tuple[str, str]] = [(g.id, g.text) for g in brief.goals]
    for item in brief_view.protect:
        if isinstance(item, tuple):
            targets.append(item)
        else:
            extra = f" [STL monitor: {item.stl_summary}]" if item.stl_summary else ""
            targets.append((item.id, f"{item.text}{extra}"))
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
                f"Assess target {tid}: {ttext}\n"
                "Treat deterministic measurement claims (origin=measurement, STL robustness) "
                "as primary evidence over vague impressions. Choose the single best verdict."
            ),
            "criteria": criteria,
        }
        for idx, (tid, ttext) in enumerate(targets)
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

    det_ids = tuple(c.id for c in assessable if c.origin == "measurement")
    all_ids = det_ids if det_ids else tuple(c.id for c in assessable[:4])
    assessments: list[Assessment] = []
    notes_sum: list[str] = []
    for idx, (tid, _ttext) in enumerate(targets):
        ans = d_reply.answers.get(f"v_{idx}")
        raw_probs = ans.get("probabilities") if isinstance(ans, Mapping) else None
        if not isinstance(raw_probs, Mapping):
            return None
        probs = {str(k): float(v) for k, v in raw_probs.items() if isinstance(v, (int, float))}
        top_v = max(probs.items(), key=lambda kv: kv[1])[0] if probs else "unclear"
        if top_v in ("not-met", "partly"):
            verdict, conf, margin, ok = evidence.conformal_select(
                probs,
                min_confidence=_CONFORMAL_REVIEW_FLAG_CONF,
                min_margin=_CONFORMAL_REVIEW_FLAG_MARGIN,
                default="unclear",
            )
            note = (
                f"Calibrated conformal assessment: {verdict} (p={conf:.2f}, margin={margin:.2f}; "
                f"raw_top={top_v}, gate={'accepted' if ok else 'abstained'})."
            )
        else:
            verdict = top_v if top_v in evidence.VERDICTS else "unclear"
            conf = probs.get(verdict, 0.0)
            note = (
                f"Calibrated assessment: {verdict} (p={conf:.2f}) grounded in goal-blind "
                "measurements and claims."
            )
        assessments.append(Assessment(target=tid, verdict=verdict, claims=all_ids, note=note))
        notes_sum.append(f"{tid}={verdict} ({conf:.2f})")
    summary = f"Conformal goal-blind review assessments: {', '.join(notes_sum)}."
    return tuple(assessments), summary, [d_reply]


def _tier1_fuse_compare_diagnoses(
    inputs: Sequence[Input],
    diff: Measurement,
    det_claims: Sequence[evidence.Claim],
    options: Options,
) -> tuple[tuple[evidence.Claim, ...], list[gemini.DecisionReply]]:
    """Compound Tier 0 DSP + Tier 1 Decision-1 log-odds fusion for borderline compare regions."""
    if not _decisions_enabled(options):
        return tuple(det_claims), []
    diags = diff.result.get("diagnoses")
    if not isinstance(diags, list) or not diags or not det_claims:
        return tuple(det_claims), []
    lag = float(diff.result.get("lag_s", 0.0))
    updated = list(det_claims)
    d_replies: list[gemini.DecisionReply] = []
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
        qs: dict[str, Mapping[str, object]] = {
            "is_balance": {
                "type": "noul",
                "instructions": (
                    "Between Clip A and Clip B, is the primary change a sustained loudness or mix-balance "
                    "level shift of a voice (rather than only a sharper/softer note attack envelope)?"
                ),
            }
        }
        # Symmetric A->B and B->A evaluation to eliminate order bias
        blks_ab = [
            {"type": "text", "text": "Clip A:"},
            {"type": "audio_path", "path": tr_a.path},
            {"type": "text", "text": "\nClip B:"},
            {"type": "audio_path", "path": tr_b.path},
        ]
        blks_ba = [
            {"type": "text", "text": "Clip A:"},
            {"type": "audio_path", "path": tr_b.path},
            {"type": "text", "text": "\nClip B:"},
            {"type": "audio_path", "path": tr_a.path},
        ]
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_ab = pool.submit(
                gemini.decide_optional, executable=options.executable, input_blocks=blks_ab, questions=qs
            )
            f_ba = pool.submit(
                gemini.decide_optional, executable=options.executable, input_blocks=blks_ba, questions=qs
            )
            r_ab, r_ba = f_ab.result(), f_ba.result()
        probs_bal = []
        for rep in (r_ab, r_ba):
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
    if (options.sidecar or "").strip() and not options.dry_run:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_prof = pool.submit(audio.acoustic_profile, inputs[0], focus)
            f_t05 = pool.submit(_tier05_extract, inputs[0], options, task="hear", focus=focus)
            profile = f_prof.result()
            t05_meas, t05_raw, t05_lat = f_t05.result()
    else:
        profile = audio.acoustic_profile(inputs[0], focus)
        t05_meas, t05_raw, t05_lat = _tier05_extract(inputs[0], options, task="hear", focus=focus)
    base_measurements: tuple[Measurement, ...] = (profile, t05_meas) if t05_meas is not None else (profile,)
    request = Request(
        question=None, focus=Focus(*focus) if focus else None, measures=(), counterbalance=False
    )

    if (
        t05_meas is not None
        and t05_raw is not None
        and options.preset == "local"
        and not (options.endpoint or "").strip()
    ):
        t05_claims, t05_summary = _tier05_hear_claims(inputs[0], t05_meas, t05_raw)
        prof_claims = _profile_claims(profile, inputs[0].label, inputs[0].format.duration_s, id_prefix="p")
        span_start = focus[0] if focus is not None else 0.0
        span_end = focus[1] if focus is not None else inputs[0].format.duration_s
        mod_claim = _band_modulation_claim(
            profile,
            inputs[0].label,
            inputs[0].format.duration_s,
            start_s=span_start,
            end_s=span_end,
            scale="phrase" if focus is not None else "work",
        )
        all_claims = (*t05_claims, *prof_claims, *((mod_claim,) if mod_claim is not None else ()))
        summary = t05_summary or (all_claims[0].text if all_claims else "Measured audio profile.")
        producer = _tier05_producer(options, method=t05_meas.method, question="hear", latency_s=t05_lat)
        lims = _limitations((), ctx_files, inputs, False, (LIM_TIER05,))
        return (
            _evidence(
                task="hear",
                status="complete",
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
        and options.preset != "max"
        and inputs[0].format.duration_s > 90.0
    )
    roi_sp = audio.select_roi_spans(inputs[0], max_spans=3, window_s=15.0) if use_long_roi else ()
    if roi_sp:
        transports: tuple[evidence.Transport, ...] = tuple(
            audio.wire_transport(inputs[0], options.cache_dir, sp) for sp in roi_sp
        )
    else:
        transports = _transports(inputs, options, focuses)

    if roi_sp:
        tier2_views: list[prompts.ClipView] = []
        clips: dict[str, ClipInfo] = {}
        for idx_s, tr in enumerate(transports):
            lbl_s = inputs[0].label if idx_s == 0 else f"ROI_{idx_s + 1}"
            tier2_views.append(
                prompts.ClipView(
                    lbl_s,
                    inputs[0].role,
                    tr.duration_s,
                    tr.offset_s,
                    inputs[0].format.duration_s,
                    tr.channels,
                    note=None if idx_s == 0 else f"active excerpt {idx_s + 1} of clip A",
                )
            )
            clips[lbl_s] = ClipInfo(
                lbl_s, inputs[0].label, tr.offset_s, tr.duration_s, inputs[0].format.duration_s
            )
    else:
        tier2_views = [_clip_view(inp, tr) for inp, tr in zip(inputs, transports, strict=True)]
        clips = {inp.label: _clip_info(inp, tr) for inp, tr in zip(inputs, transports, strict=True)}

    prompt_m = _compact_profile(profile, 0.0 if roi_sp else transports[0].offset_s)
    wm, pre_replies = _tier1_pre_working_memory(inputs[0], transports[0], profile, options, focus=focus)
    prompt_bundle: dict[str, object] = {}
    if prompt_m:
        prompt_bundle["acoustic_profile"] = prompt_m
    if wm:
        prompt_bundle["decision_working_memory"] = wm
    built = prompts.build(
        "hear",
        tier2_views,
        contexts=ctx_views,
        measurements=prompt_bundle or None,
    )
    base_lims: list[str] = []
    if t05_meas is not None:
        base_lims.append(LIM_TIER05)
    if pre_replies:
        base_lims.append(LIM_DECISION_PRE)
    ev, code = _run_single(
        task="hear",
        inputs=inputs,
        contexts=ctx_files,
        brief=None,
        request=request,
        transports=transports,
        measurements=base_measurements,
        clips=clips,
        built=built,
        options=options,
        post=None,
        base_limitations=tuple(base_lims),
        pre_decision_replies=pre_replies,
        ctx_views=ctx_views,
        profile=profile,
    )
    if code == 0 and ev.status == "complete":
        prof_num = next((m for m in ev.measurements if m.kind == "acoustic-profile"), None)
        if prof_num is not None:
            mod_claim = _band_modulation_claim(
                prof_num,
                inputs[0].label,
                inputs[0].format.duration_s,
                start_s=transports[0].offset_s,
                end_s=transports[0].offset_s + transports[0].duration_s,
                scale="phrase" if focus is not None else "work",
            )
            if mod_claim is not None:
                ev = replace(ev, claims=(*ev.claims, mod_claim))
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
    t05_meas, t05_raw, t05_lat = _tier05_extract(
        inputs[0], options, task="ask", focus=focus, question=question
    )

    if t05_meas is not None and t05_raw is not None:
        t05_ans, t05_claims, _ = _tier05_conformal_choice(
            inputs[0], question, t05_meas, t05_raw, options, focus=focus
        )
        if t05_ans is not None:
            producer = _tier05_producer(options, method=t05_meas.method, question=question, latency_s=t05_lat)
            lims = _limitations((), ctx_files, inputs, False, (LIM_TIER05, LIM_CONFORMAL_SELECTIVE))
            return (
                _evidence(
                    task="ask",
                    status="complete",
                    request=request,
                    inputs=inputs,
                    contexts=ctx_files,
                    transports=(),
                    measurements=(t05_meas,),
                    claims=t05_claims,
                    answer=t05_ans,
                    summary=t05_claims[0].text if t05_claims else t05_ans,
                    producer=producer,
                    limitations=lims,
                ),
                0,
            )

    if (
        t05_meas is not None
        and options.preset == "local"
        and not (options.endpoint or "").strip()
        and not options.dry_run
    ):
        lims = _limitations((), ctx_files, inputs, False, (LIM_TIER05,))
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
                summary="Tier 0.5 sidecar abstained under local preset; no cloud model called.",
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
        focus is None and not options.dry_run and inputs[0].format.duration_s > 90.0 and not needs_full
    )
    roi_sp = audio.select_roi_spans(inputs[0], max_spans=3, window_s=15.0) if use_long_roi else ()
    transports: tuple[evidence.Transport, ...]
    if roi_sp:
        transports = (audio.wire_transport(inputs[0], options.cache_dir, roi_sp[0]),)
    else:
        transports = _transports(inputs, options, focuses)

    q_lower = question.lower()
    want_bands = any(w in q_lower for w in _BAND_HINT_WORDS) and "how many" not in q_lower
    direct_ans, direct_claims, choice_wm, pre_replies, used_trs = _tier1_pre_choice(
        inputs[0],
        transports[0],
        question,
        profile,
        options,
        focus=focus,
        include_bands=False,
    )
    if direct_ans is not None:
        all_trs = tuple(used_trs) if used_trs else transports
        producer = _producer(
            options,
            (),
            "gemini-decision-1",
            question,
            {"type": "choice"},
            decision_replies=pre_replies,
        )
        extra_d_lims: tuple[str, ...] = (
            (LIM_TIER05, LIM_DECISION_PRE, LIM_CONFORMAL_SELECTIVE)
            if t05_meas is not None
            else (LIM_DECISION_PRE, LIM_CONFORMAL_SELECTIVE)
        )
        lims = _limitations(all_trs, ctx_files, inputs, True, extra_d_lims)
        return (
            _evidence(
                task="ask",
                status="complete",
                request=request,
                inputs=inputs,
                contexts=ctx_files,
                transports=all_trs,
                measurements=base_measurements,
                claims=direct_claims,
                answer=direct_ans,
                summary=direct_claims[0].text if direct_claims else direct_ans,
                producer=producer,
                limitations=lims,
            ),
            0,
        )

    wm: dict[str, object] | None = choice_wm
    if wm is None and not pre_replies:
        wm, pre_replies = _tier1_pre_working_memory(inputs[0], transports[0], profile, options, focus=focus)
    prompt_m = _compact_profile(profile, 0.0 if roi_sp else transports[0].offset_s)
    prompt_bundle: dict[str, object] = {}
    if prompt_m:
        prompt_bundle["acoustic_profile"] = prompt_m
    if wm:
        prompt_bundle["decision_working_memory"] = wm
    tier2_views = [_clip_view(inp, tr) for inp, tr in zip(inputs, transports, strict=True)]
    tier2_trs = list(transports)
    tier2_clips = {inp.label: _clip_info(inp, tr) for inp, tr in zip(inputs, transports, strict=True)}
    if roi_sp:
        tier2_views = []
        tier2_trs = []
        tier2_clips = {}
        for idx_s, sp in enumerate(roi_sp):
            rtr = transports[0] if idx_s == 0 else audio.wire_transport(inputs[0], options.cache_dir, sp)
            lbl_s = inputs[0].label if idx_s == 0 else f"ROI_{idx_s + 1}"
            tier2_views.append(
                prompts.ClipView(
                    lbl_s,
                    inputs[0].role,
                    rtr.duration_s,
                    rtr.offset_s,
                    inputs[0].format.duration_s,
                    rtr.channels,
                    note=None if idx_s == 0 else f"active excerpt {idx_s + 1} of clip A",
                )
            )
            tier2_trs.append(rtr)
            tier2_clips[lbl_s] = ClipInfo(
                lbl_s, inputs[0].label, rtr.offset_s, rtr.duration_s, inputs[0].format.duration_s
            )
    if want_bands and not options.dry_run and inputs[0].format.duration_s <= 45.0:
        span = focus if focus is not None else (0.0, min(inputs[0].format.duration_s, 15.0))
        try:
            bands = audio.diagnostic_register_bands(inputs[0], span, options.cache_dir, wire=True)
            for lbl, btr in bands.items():
                tier2_views.append(
                    prompts.ClipView(
                        lbl,
                        "subject",
                        btr.duration_s,
                        btr.offset_s,
                        inputs[0].format.duration_s,
                        btr.channels,
                        note=f"bandpass-isolated {lbl} working memory of clip A",
                    )
                )
                tier2_trs.append(btr)
                tier2_clips[lbl] = ClipInfo(
                    lbl, inputs[0].label, btr.offset_s, btr.duration_s, inputs[0].format.duration_s
                )
        except audio.AudioError:
            pass
    built = prompts.build(
        "ask",
        tier2_views,
        question=question,
        contexts=ctx_views,
        measurements=prompt_bundle or None,
    )
    ask_base_lims: list[str] = []
    if t05_meas is not None:
        ask_base_lims.append(LIM_TIER05)
    if pre_replies:
        ask_base_lims.append(LIM_DECISION_PRE)
    ev, code = _run_single(
        task="ask",
        inputs=inputs,
        contexts=ctx_files,
        brief=None,
        request=request,
        transports=tier2_trs,
        measurements=base_measurements,
        clips=tier2_clips,
        built=built,
        options=options,
        post=None,
        base_limitations=tuple(ask_base_lims),
        pre_decision_replies=pre_replies,
        ctx_views=ctx_views,
        profile=profile,
        choice_wm=choice_wm,
    )
    if code == 0 and ev.status == "complete" and parsed_q is None:
        prof_num = next((m for m in ev.measurements if m.kind == "acoustic-profile"), None)
        if prof_num is not None:
            mod_claim = _band_modulation_claim(
                prof_num,
                inputs[0].label,
                inputs[0].format.duration_s,
                start_s=transports[0].offset_s,
                end_s=transports[0].offset_s + transports[0].duration_s,
                scale="phrase" if focus is not None else "work",
            )
            if mod_claim is not None:
                ev = replace(ev, claims=(*ev.claims, mod_claim))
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
    """Verifier-guided deferral gate from local Tier 1.5 draft to cloud Tier 2."""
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
    follow_up: Callable[
        [tuple[evidence.Claim, ...]],
        tuple[
            tuple[evidence.Claim, ...],
            tuple[evidence.Transport, ...],
            list[gemini.Reply],
            list[str],
            list[prompts.ListeningPrompt],
        ],
    ]
    | None = None,
    base_limitations: Sequence[str] = (),
    pre_decision_replies: Sequence[gemini.DecisionReply] = (),
    ctx_views: Sequence[prompts.ContextView] = (),
    profile: Measurement | None = None,
    swapped_transports: Sequence[evidence.Transport] | None = None,
    choice_wm: Mapping[str, object] | None = None,
) -> tuple[Evidence, int]:
    extra_limitations: list[str] = list(base_limitations)
    all_decision_replies: list[gemini.DecisionReply] = list(pre_decision_replies)
    hybrid_cascaded = False
    hybrid_local_reply: gemini.Reply | None = None
    hybrid_prechecked = False
    claims: tuple[evidence.Claim, ...] = ()
    problems: tuple[str, ...] = ()

    if _use_hybrid_cascade(options) and not options.dry_run:
        escalate_reason: str | None = None
        try:
            local_reply = _call_openai(options, built, transports)
            hybrid_local_reply = local_reply
            l_claims, l_problems = evidence.claims_from_model(local_reply.payload, clips)
            if post is not None:
                l_claims = post(l_claims)
            l_post_lims: list[str] = []
            if l_claims:
                l_claims, l_d_replies, l_post_lims = _tier1_post_atomic_check(
                    l_claims,
                    transports,
                    ctx_views,
                    profile,
                    options,
                    swapped_transports=swapped_transports,
                    inputs=inputs,
                )
                all_decision_replies.extend(l_d_replies)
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
                claims = l_claims
                problems = l_problems
                extra_limitations.extend(l_post_lims)
                extra_limitations.append(LIM_HYBRID_LOCAL)
                hybrid_prechecked = True
            else:
                hybrid_cascaded = True
                extra_limitations.append(f"{LIM_HYBRID_ESCALATED}: {escalate_reason}")
        except gemini.ProviderError as exc:
            hybrid_cascaded = True
            extra_limitations.append(f"{LIM_HYBRID_ESCALATED}: {exc.code}")

        if hybrid_cascaded:
            try:
                reply = _call_cloud(options, built, transports)
            except gemini.ProviderError as exc:
                return (
                    _failed_evidence(
                        task=task,
                        inputs=inputs,
                        contexts=contexts,
                        brief=brief,
                        request=request,
                        transports=transports,
                        measurements=_renumber(measurements),
                        error=exc,
                        limitations=_limitations(transports, contexts, inputs, False, extra_limitations),
                    ),
                    3,
                )
    else:
        try:
            reply = _listen_or_dry(options, built, transports)
        except gemini.ProviderError as exc:
            return (
                _failed_evidence(
                    task=task,
                    inputs=inputs,
                    contexts=contexts,
                    brief=brief,
                    request=request,
                    transports=transports,
                    measurements=_renumber(measurements),
                    error=exc,
                    limitations=_limitations(transports, contexts, inputs, False, extra_limitations),
                ),
                3,
            )

    summary = ""
    answer = None
    producer = None
    if reply is None:
        extra_limitations.append(LIM_DRY_RUN)
        status = "partial"
    else:
        if not reply.schema_constrained:
            extra_limitations.append(LIM_SCHEMA_UNCONSTRAINED)
        if not hybrid_prechecked:
            claims, problems = evidence.claims_from_model(reply.payload, clips)
            if post is not None:
                claims = post(claims)
        extra_limitations.extend(_problems_limitations(problems))
        replies = (
            [hybrid_local_reply, reply] if (hybrid_cascaded and hybrid_local_reply is not None) else [reply]
        )
        extra_prompts: list[prompts.ListeningPrompt] = []
        if follow_up is not None:
            f_claims, f_transports, f_replies, f_limits, f_prompts = follow_up(claims)
            claims = (*claims, *f_claims)
            transports = (*transports, *f_transports)
            replies += f_replies
            extra_limitations.extend(f_limits)
            extra_prompts.extend(f_prompts)
        if claims and not options.dry_run and not hybrid_prechecked:
            claims, post_d_replies, post_lims = _tier1_post_atomic_check(
                claims,
                transports,
                ctx_views,
                profile,
                options,
                swapped_transports=swapped_transports,
                inputs=inputs,
            )
            all_decision_replies.extend(post_d_replies)
            extra_limitations.extend(post_lims)
        summary = str(reply.payload.get("summary") or "")
        raw_answer = reply.payload.get("answer")
        if isinstance(raw_answer, str):
            answer = raw_answer
        elif task in ("ask", "investigate"):
            extra_limitations.append("MODEL_OUTPUT_ADJUSTED: missing answer field")
        producer = _producer(
            options,
            replies,
            built.system,
            built.prompt,
            built.schema,
            extra_instructions=[(p.system, p.prompt, p.schema) for p in extra_prompts],
            decision_replies=all_decision_replies,
        )
        status = "complete"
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
            measurements=measurements,
            claims=claims,
            answer=answer,
            summary=summary,
            producer=producer,
            limitations=limitations,
        ),
        0,
    )


def _difference_regions(
    measurement: Measurement | None,
) -> tuple[
    Mapping[str, Sequence[tuple[float, float]]],
    bool,
    Mapping[str, Sequence[tuple[float, float]]] | None,
    bool,
]:
    """Waveform and phase-invariant (spectral + localized ERB/stereo) regions per input label."""
    if measurement is None or not measurement.result.get("available"):
        return {}, False, None, False
    lag = float(measurement.result.get("lag_s", 0.0))
    a_regions = [(float(r["start"]), float(r["end"])) for r in measurement.result.get("regions", [])]
    b_regions = [(s + lag, e + lag) for s, e in a_regions]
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


def _collect_uncovered_regions(
    diff: Measurement,
    checked: Sequence[evidence.Claim],
) -> list[dict[str, Any]]:
    """Collect localized measured regions (waveform, spectral, ERB, stereo) uncovered by model claims."""
    if not diff.result.get("available"):
        return []
    wf_global = bool(diff.result.get("global_change"))
    raw_spec = diff.result.get("spectral")
    spec: Mapping[str, Any] = raw_spec if isinstance(raw_spec, Mapping) else {}
    raw_erb = diff.result.get("erb")
    erb: Mapping[str, Any] = raw_erb if isinstance(raw_erb, Mapping) else {}
    raw_stereo = diff.result.get("stereo")
    stereo: Mapping[str, Any] = raw_stereo if isinstance(raw_stereo, Mapping) else {}
    spec_global = bool(spec.get("global_change"))
    erb_global = bool(erb.get("global_change"))
    st_global = bool(stereo.get("global_change"))

    raw_regions: list[dict[str, Any]] = []
    if not wf_global:
        for r in diff.result.get("regions", ()):
            if isinstance(r, Mapping) and "only_in" not in r:
                raw_regions.append(
                    {
                        "start": float(r["start"]),
                        "end": float(r["end"]),
                        "peak_db": float(r.get("peak_db", 0.0)),
                        "source": "waveform",
                    }
                )
    if spec.get("available") and not spec_global:
        for r in spec.get("regions", ()):
            if isinstance(r, Mapping):
                raw_regions.append(
                    {
                        "start": float(r["start"]),
                        "end": float(r["end"]),
                        "peak_db": float(r.get("peak_db", 0.0)),
                        "source": "spectral",
                    }
                )
    if erb.get("available") and not erb_global:
        for r in erb.get("regions", ()):
            if isinstance(r, Mapping):
                raw_regions.append(
                    {
                        "start": float(r["start"]),
                        "end": float(r["end"]),
                        "peak_db": float(r.get("peak_db", 0.0)),
                        "source": "erb",
                    }
                )
    if stereo.get("available") and not st_global:
        for r in stereo.get("regions", ()):
            if isinstance(r, Mapping):
                raw_regions.append(
                    {
                        "start": float(r["start"]),
                        "end": float(r["end"]),
                        "peak_db": float(r.get("peak_db", 0.0)),
                        "source": "stereo",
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
    """Build blind MUSHRA hidden-reference and 3.5 kHz anchor clips for an input span."""
    lo = max(0.0, span[0])
    hi = min(ref_input.format.duration_s, span[1])
    if hi <= lo:
        lo, hi = 0.0, min(ref_input.format.duration_s, 10.0)
    use_wire = not options.dry_run
    tr_ref = (
        ref_transport
        if ref_transport is not None
        else (
            audio.wire_transport(ref_input, options.cache_dir, (lo, hi))
            if use_wire
            else audio.transport(ref_input, options.cache_dir, (lo, hi))
        )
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
        views.append(
            prompts.ClipView(
                lbl, "before", tr_c.duration_s, tr_c.offset_s, ref_input.format.duration_s, tr_c.channels
            )
        )
        transports.append(tr_c)
        infos[lbl] = ClipInfo(
            lbl, ref_input.label, tr_c.offset_s, tr_c.duration_s, ref_input.format.duration_s
        )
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
    """Return a screened summary for a counterbalanced pair, or None if rejected."""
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
    """Build matched excerpts plus symmetric diagnostic audio transforms and MUSHRA blind anchors."""
    use_wire = not options.dry_run
    tr_a = (
        audio.wire_transport(inputs[0], options.cache_dir, window_a)
        if use_wire
        else audio.transport(inputs[0], options.cache_dir, window_a)
    )
    tr_b = (
        audio.wire_transport(inputs[1], options.cache_dir, window_b)
        if use_wire
        else audio.transport(inputs[1], options.cache_dir, window_b)
    )
    if swapped:
        views = [_clip_view(inputs[1], tr_b), _clip_view(inputs[0], tr_a)]
        transports = [tr_b, tr_a]
    else:
        views = [_clip_view(inputs[0], tr_a), _clip_view(inputs[1], tr_b)]
        transports = [tr_a, tr_b]
    clip_infos = {"A": _clip_info(inputs[0], tr_a), "B": _clip_info(inputs[1], tr_b)}

    def _append_pair(
        item_a: tuple[prompts.ClipView, evidence.Transport, ClipInfo],
        item_b: tuple[prompts.ClipView, evidence.Transport, ClipInfo],
    ) -> None:
        for view_i, tr_i, info_i in (item_b, item_a) if swapped else (item_a, item_b):
            views.append(view_i)
            transports.append(tr_i)
            clip_infos[info_i.label] = info_i

    if include_transforms:
        lag = float(diff.result.get("lag_s", 0.0))
        try:
            tr_res, _gain_db = audio.diagnostic_residual(
                inputs[0], inputs[1], lag, window_a, options.cache_dir, wire=use_wire
            )
            views.append(
                prompts.ClipView(
                    label="RES",
                    role="after",
                    duration_s=tr_res.duration_s,
                    offset_s=tr_res.offset_s,
                    source_duration_s=inputs[1].format.duration_s,
                    channels=tr_res.channels,
                    note="aligned difference residual between A and B",
                )
            )
            transports.append(tr_res)
            clip_infos["RES"] = ClipInfo(
                "RES", "B", tr_res.offset_s, tr_res.duration_s, inputs[1].format.duration_s
            )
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
                try:
                    tr_sa, _ = audio.diagnostic_mid_side(
                        inputs[0], window_a, "side", options.cache_dir, wire=use_wire
                    )
                    tr_sb, _ = audio.diagnostic_mid_side(
                        inputs[1], window_b, "side", options.cache_dir, wire=use_wire
                    )
                    _append_pair(
                        (
                            prompts.ClipView(
                                "SIDE_A",
                                inputs[0].role,
                                tr_sa.duration_s,
                                tr_sa.offset_s,
                                inputs[0].format.duration_s,
                                tr_sa.channels,
                                note="stereo Side (L-R)/2 of clip A",
                            ),
                            tr_sa,
                            ClipInfo(
                                "SIDE_A", "A", tr_sa.offset_s, tr_sa.duration_s, inputs[0].format.duration_s
                            ),
                        ),
                        (
                            prompts.ClipView(
                                "SIDE_B",
                                inputs[1].role,
                                tr_sb.duration_s,
                                tr_sb.offset_s,
                                inputs[1].format.duration_s,
                                tr_sb.channels,
                                note="stereo Side (L-R)/2 of clip B",
                            ),
                            tr_sb,
                            ClipInfo(
                                "SIDE_B", "B", tr_sb.offset_s, tr_sb.duration_s, inputs[1].format.duration_s
                            ),
                        ),
                    )
                except audio.AudioError:
                    pass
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
                    try:
                        tr_slow_a = audio.diagnostic_time_stretch(
                            inputs[0], window_a, slow_rate, options.cache_dir, wire=use_wire
                        )
                        tr_slow_b = audio.diagnostic_time_stretch(
                            inputs[1], window_b, slow_rate, options.cache_dir, wire=use_wire
                        )
                        _append_pair(
                            (
                                prompts.ClipView(
                                    "SLOW_A",
                                    inputs[0].role,
                                    tr_slow_a.duration_s,
                                    tr_slow_a.offset_s,
                                    inputs[0].format.duration_s,
                                    tr_slow_a.channels,
                                    note=(
                                        f"{slow_rate:g}x pitch-preserving slowed clip of A; "
                                        "give times relative to this slowed clip"
                                    ),
                                ),
                                tr_slow_a,
                                ClipInfo(
                                    "SLOW_A",
                                    "A",
                                    tr_slow_a.offset_s,
                                    tr_slow_a.duration_s,
                                    inputs[0].format.duration_s,
                                    time_scale=slow_rate,
                                ),
                            ),
                            (
                                prompts.ClipView(
                                    "SLOW_B",
                                    inputs[1].role,
                                    tr_slow_b.duration_s,
                                    tr_slow_b.offset_s,
                                    inputs[1].format.duration_s,
                                    tr_slow_b.channels,
                                    note=(
                                        f"{slow_rate:g}x pitch-preserving slowed clip of B; "
                                        "give times relative to this slowed clip"
                                    ),
                                ),
                                tr_slow_b,
                                ClipInfo(
                                    "SLOW_B",
                                    "B",
                                    tr_slow_b.offset_s,
                                    tr_slow_b.duration_s,
                                    inputs[1].format.duration_s,
                                    time_scale=slow_rate,
                                ),
                            ),
                        )
                    except audio.AudioError:
                        pass
            elif kind in ("resonance", "timbre") and isinstance(metrics.get("peak_hz"), (int, float)):
                f_pk = float(metrics["peak_hz"])
                if f_pk > 100.0:
                    f_lo, f_hi = f_pk * 0.7, f_pk * 1.4
                    try:
                        tr_ba, _ = audio.diagnostic_band_isolate(
                            inputs[0], window_a, f_lo, f_hi, options.cache_dir, wire=use_wire
                        )
                        tr_bb, _ = audio.diagnostic_band_isolate(
                            inputs[1], window_b, f_lo, f_hi, options.cache_dir, wire=use_wire
                        )
                        _append_pair(
                            (
                                prompts.ClipView(
                                    "BAND_A",
                                    inputs[0].role,
                                    tr_ba.duration_s,
                                    tr_ba.offset_s,
                                    inputs[0].format.duration_s,
                                    tr_ba.channels,
                                    note=f"bandpass {f_lo:.0f}-{f_hi:.0f} Hz of clip A",
                                ),
                                tr_ba,
                                ClipInfo(
                                    "BAND_A",
                                    "A",
                                    tr_ba.offset_s,
                                    tr_ba.duration_s,
                                    inputs[0].format.duration_s,
                                ),
                            ),
                            (
                                prompts.ClipView(
                                    "BAND_B",
                                    inputs[1].role,
                                    tr_bb.duration_s,
                                    tr_bb.offset_s,
                                    inputs[1].format.duration_s,
                                    tr_bb.channels,
                                    note=f"bandpass {f_lo:.0f}-{f_hi:.0f} Hz of clip B",
                                ),
                                tr_bb,
                                ClipInfo(
                                    "BAND_B",
                                    "B",
                                    tr_bb.offset_s,
                                    tr_bb.duration_s,
                                    inputs[1].format.duration_s,
                                ),
                            ),
                        )
                    except audio.AudioError:
                        pass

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

    regions, global_change, spectral_regions, spectral_global = _difference_regions(diff)
    extra: list[str] = [] if diff.result.get("available") else [LIM_DIFF_UNAVAILABLE]
    numbered_pre = _renumber(measurements)
    diff_id = numbered_pre[1].id

    # Empirical region-level A/B symmetry check for deterministic diagnoses under --counterbalance
    det_claims = _diagnosis_claims(diff, diff_id, id_prefix="m")
    fusion_d_replies: list[gemini.DecisionReply] = []
    if diff.result.get("available") and diff.result.get("audible_change") and det_claims:
        det_claims, fusion_d_replies = _tier1_fuse_compare_diagnoses(inputs, diff, det_claims, options)
    if counterbalance and diff.result.get("available") and diff.result.get("audible_change"):
        diff_rev = audio.signal_difference(inputs[1], inputs[0])
        rev_claims = _diagnosis_claims(diff_rev, diff_id, label_a="B", label_b="A", id_prefix="mk")
        det_claims, _ = evidence.apply_order_check(det_claims, rev_claims)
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

    audible = bool(diff.result.get("audible_change"))
    diagnoses = diff.result.get("diagnoses") or []
    any_voi = any(isinstance(d, Mapping) and bool(d.get("voi")) for d in diagnoses)
    if probe_mode == "never":
        need_model = False
    elif probe_mode == "always":
        need_model = True
    else:
        need_model = (not diff.result.get("available")) or (question is not None) or (audible and any_voi)

    # Zero-VoI fast path (< 500 ms, USD 0): no perceptible change OR fully diagnosed by physics
    if not need_model:
        all_det = (*det_claims, *stem_claims)
        if not audible:
            summary = (
                "No perceptible acoustic difference detected above ERB/JND masking and "
                "phase-invariant spectral thresholds."
            )
        else:
            parts_s = [c.text for c in all_det[:4]]
            summary = " ".join(parts_s) if parts_s else "Measured acoustic difference diagnosed."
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
                status="complete",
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
        dur_b = inputs[1].format.duration_s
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
        reg_lo = max(0.0, start - window_a[0])
        reg_hi = max(reg_lo, end - window_a[0])
        built_f = prompts.build(
            "compare-focus",
            views_f,
            question=question,
            contexts=ctx_views if not tag_guided else (),
            region=(reg_lo, reg_hi),
            mushra_labels=m_labels,
        )
        try:
            reply = _listen_or_dry(options, built_f, trs_f)
        except gemini.ProviderError as exc:
            return _ProbeRun((), (), None, None, False, (f"FOLLOW_UP_FAILED: {exc.code}",), exc)
        if reply is None:
            return _ProbeRun((), (), None, None, True, (), None)
        pref = id_prefix if id_prefix is not None else (f"fk{n}_" if swapped else f"f{n}_")
        run_claims, run_problems = evidence.claims_from_model(reply.payload, clip_infos, id_prefix=pref)
        run_claims = evidence.apply_difference_check(
            run_claims,
            regions=regions,
            global_change=global_change,
            measurement_id=diff_id,
            spectral_regions=spectral_regions,
            spectral_global=spectral_global,
        )
        lims = list(_problems_limitations(run_problems))
        mushra_ok = True
        if m_expected is not None:
            run_claims, m_lims, mushra_ok = _screen_mushra(run_claims, reply.payload, m_expected, diff_id)
            lims.extend(m_lims)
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
        return _ProbeRun(run_claims, tuple(trs_f), reply, built_f, mushra_ok, tuple(lims), None)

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
        trusted_summaries: list[str] = []
        out_lims: list[str] = []
        first_err: gemini.ProviderError | None = None
        had_mushra_fail = False
        had_order_intercept = False
        completed_units = 0

        if not counterbalance:
            if len(selected) == 1:
                results_p = [
                    _run_follow_up_region(0, selected[0], tag_guided=tag_guided, id_prefix=f"{id_base}0_")
                ]
            else:
                with ThreadPoolExecutor(max_workers=min(4, len(selected))) as pool:
                    futs = [
                        pool.submit(
                            _run_follow_up_region,
                            n,
                            reg,
                            tag_guided=tag_guided,
                            id_prefix=f"{id_base}{n}_",
                        )
                        for n, reg in enumerate(selected)
                    ]
                    results_p = [fut.result() for fut in futs]
            for res in results_p:
                out_claims.extend(res.claims)
                out_transports.extend(res.transports)
                out_lims.extend(res.limitations)
                if res.reply is not None:
                    completed_units += 1
                    out_replies.append(res.reply)
                    if res.prompt is not None:
                        out_prompts.append(res.prompt)
                    if res.mushra_ok:
                        s_txt = str(res.reply.payload.get("summary") or "")
                        if s_txt:
                            trusted_summaries.append(s_txt)
                    else:
                        had_mushra_fail = True
                if res.error is not None and first_err is None:
                    first_err = res.error
        else:
            with ThreadPoolExecutor(max_workers=min(4, 2 * len(selected))) as pool:
                pair_futs = [
                    (
                        pool.submit(
                            _run_follow_up_region,
                            n,
                            reg,
                            swapped=False,
                            tag_guided=tag_guided,
                            id_prefix=f"{id_base}{n}_",
                        ),
                        pool.submit(
                            _run_follow_up_region,
                            n,
                            reg,
                            swapped=True,
                            tag_guided=tag_guided,
                            id_prefix=f"{id_base}k{n}_",
                        ),
                    )
                    for n, reg in enumerate(selected)
                ]
                pair_res = [(f1.result(), f2.result()) for f1, f2 in pair_futs]
            for r1, r2 in pair_res:
                out_transports.extend(r1.transports)
                out_transports.extend(r2.transports)
                out_lims.extend(r1.limitations)
                out_lims.extend(r2.limitations)
                for r_cand in (r1, r2):
                    if r_cand.reply is not None:
                        out_replies.append(r_cand.reply)
                        if r_cand.prompt is not None:
                            out_prompts.append(r_cand.prompt)
                        if not r_cand.mushra_ok:
                            had_mushra_fail = True
                    if r_cand.error is not None and first_err is None:
                        first_err = r_cand.error
                if r1.reply is not None and r2.reply is not None:
                    completed_units += 1
                    c1_ord, c2_ord = evidence.apply_order_check(r1.claims, r2.claims)
                    kept1, drop1 = evidence.filter_order_consistent(c1_ord)
                    kept2, drop2 = evidence.filter_order_consistent(c2_ord)
                    drop_p = (*drop1, *drop2)
                    if drop_p:
                        had_order_intercept = True
                        out_lims.append(f"{LIM_ORDER_INTERCEPTED}: {len(drop_p)}")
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
            first_error=first_err,
            had_mushra_fail=had_mushra_fail,
            had_order_intercept=had_order_intercept,
            completed_units=completed_units,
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
        and not options.dry_run
    ):
        batch = _run_probe_regions(voi_regions[:follow_up], tag_guided=False, id_base="p")
        probe_lims = [*extra, *batch.limitations]
        if batch.completed_units == 0 and batch.first_error is not None:
            return (
                _failed_evidence(
                    task="compare",
                    inputs=inputs,
                    contexts=ctx_files,
                    brief=None,
                    request=request,
                    transports=batch.transports,
                    measurements=measurements,
                    error=batch.first_error,
                    limitations=_limitations(
                        batch.transports, ctx_files, inputs, bool(batch.replies), probe_lims
                    ),
                ),
                3,
            )
        all_p_claims = (*batch.claims, *det_claims, *stem_claims)
        p_d_replies: list[gemini.DecisionReply] = list(fusion_d_replies)
        p_transports = list(batch.transports)
        if batch.claims and not options.dry_run:
            p_swapped = (
                (batch.transports[1], batch.transports[0], *batch.transports[2:4])
                if len(batch.transports) >= 2 and batch.transports[0].input != batch.transports[1].input
                else None
            )
            ver_claims, post_p_reps, post_p_lims = _tier1_post_atomic_check(
                batch.claims,
                batch.transports,
                ctx_views,
                None,
                options,
                swapped_transports=p_swapped,
                inputs=inputs,
            )
            all_p_claims = (*ver_claims, *det_claims, *stem_claims)
            p_d_replies.extend(post_p_reps)
            probe_lims.extend(post_p_lims)
        if mushra and not options.dry_run:
            stat_m = _tier1_multi_anchor_mushra(inputs[0], options)
            if stat_m is not None:
                m_pass, _p_null, m_detail, m_d_reps, m_trs = stat_m
                p_d_replies.extend(m_d_reps)
                p_transports.extend(m_trs)
                all_p_claims, m_drop = evidence.apply_mushra_screen(
                    all_p_claims,
                    hidden_ref_ok=m_pass,
                    hidden_anchor_ok=m_pass,
                    detail=m_detail,
                    measurement_id=diff_id,
                )
                if not m_pass:
                    probe_lims.append(f"{LIM_MUSHRA_FAILED}: intercepted {len(m_drop)} claims ({m_detail})")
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
            _producer(
                options,
                batch.replies,
                batch.prompts[0].system,
                batch.prompts[0].prompt,
                batch.prompts[0].schema,
                extra_instructions=[(p.system, p.prompt, p.schema) for p in batch.prompts[1:]],
                decision_replies=p_d_replies,
            )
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
    built = prompts.build(
        "compare",
        [_clip_view(inputs[0], transports[0]), _clip_view(inputs[1], transports[1]), *main_mushra_views],
        question=question,
        contexts=ctx_views,
        mushra_labels=main_mushra_labels,
    )

    def post(claims: tuple[evidence.Claim, ...]) -> tuple[evidence.Claim, ...]:
        return evidence.apply_difference_check(
            claims,
            regions=regions,
            global_change=global_change,
            measurement_id=diff_id,
            spectral_regions=spectral_regions,
            spectral_global=spectral_global,
        )

    def _follow_up_batch(checked: tuple[evidence.Claim, ...]) -> _ProbeBatch:
        """Re-hear uncovered measured regions concurrently (counterbalanced when requested)."""
        if options.dry_run or follow_up <= 0 or not diff.result.get("available"):
            return _ProbeBatch((), (), (), (), (), (), None, False, False)
        uncovered = _collect_uncovered_regions(diff, checked)[:follow_up]
        if not uncovered:
            return _ProbeBatch((), (), (), (), (), (), None, False, False)
        batch_f = _run_probe_regions(uncovered, tag_guided=True, id_base="f")
        if batch_f.completed_units > 0:
            batch_f = replace(batch_f, limitations=(*batch_f.limitations, LIM_FOLLOW_UP))
        return batch_f

    def follow_ups(
        checked: tuple[evidence.Claim, ...],
    ) -> tuple[
        tuple[evidence.Claim, ...],
        tuple[evidence.Transport, ...],
        list[gemini.Reply],
        list[str],
        list[prompts.ListeningPrompt],
    ]:
        batch_f = _follow_up_batch(checked)
        return (
            batch_f.claims,
            batch_f.transports,
            list(batch_f.replies),
            list(batch_f.limitations),
            list(batch_f.prompts),
        )

    if not counterbalance:
        if main_mushra_expected is None:
            ev, code = _run_single(
                task="compare",
                inputs=inputs,
                contexts=ctx_files,
                brief=None,
                request=request,
                transports=main_transports,
                measurements=measurements,
                clips=clips,
                built=built,
                options=options,
                post=post,
                follow_up=follow_ups,
                base_limitations=extra,
                pre_decision_replies=fusion_d_replies,
                ctx_views=ctx_views,
                swapped_transports=(transports[1], transports[0]),
            )
            if (
                code == 0
                and ev.status == "complete"
                and (det_claims or stem_claims)
                and probe_mode != "always"
            ):
                ev = replace(ev, claims=(*ev.claims, *det_claims, *stem_claims))
            return ev, code

        extra_m: list[str] = list(extra)
        try:
            reply_m = _listen_or_dry(options, built, main_transports)
        except gemini.ProviderError as exc:
            return (
                _failed_evidence(
                    task="compare",
                    inputs=inputs,
                    contexts=ctx_files,
                    brief=None,
                    request=request,
                    transports=main_transports,
                    measurements=measurements,
                    error=exc,
                    limitations=_limitations(main_transports, ctx_files, inputs, False, extra_m),
                ),
                3,
            )
        m_claims: tuple[evidence.Claim, ...] = ()
        m_summary = ""
        m_producer = None
        all_trs = list(main_transports)
        if reply_m is None:
            extra_m.append(LIM_DRY_RUN)
            m_status = "partial"
        else:
            m_claims, m_probs = evidence.claims_from_model(reply_m.payload, clips)
            m_claims = post(m_claims)
            extra_m.extend(_problems_limitations(m_probs))
            m_claims, m_lims, main_mushra_ok = _screen_mushra(
                m_claims, reply_m.payload, main_mushra_expected, diff_id
            )
            extra_m.extend(m_lims)
            m_d_replies: list[gemini.DecisionReply] = list(fusion_d_replies)
            m_replies = [reply_m]
            f_batch = _follow_up_batch(m_claims)
            m_claims = (*m_claims, *f_batch.claims)
            if m_claims:
                m_claims, post_m_reps, post_m_lims = _tier1_post_atomic_check(
                    m_claims,
                    transports,
                    ctx_views,
                    None,
                    options,
                    swapped_transports=(transports[1], transports[0]),
                    inputs=inputs,
                )
                m_d_replies.extend(post_m_reps)
                extra_m.extend(post_m_lims)
            stat_mushra_ok = True
            stat_m = _tier1_multi_anchor_mushra(inputs[0], options)
            if stat_m is not None:
                sm_pass, _p_null, sm_detail, sm_reps, sm_trs = stat_m
                m_d_replies.extend(sm_reps)
                all_trs.extend(sm_trs)
                m_claims, sm_drop = evidence.apply_mushra_screen(
                    m_claims,
                    hidden_ref_ok=sm_pass,
                    hidden_anchor_ok=sm_pass,
                    detail=sm_detail,
                    measurement_id=diff_id,
                )
                if not sm_pass:
                    stat_mushra_ok = False
                    main_mushra_ok = False
                    extra_m.append(f"{LIM_MUSHRA_FAILED}: intercepted {len(sm_drop)} claims ({sm_detail})")
            if probe_mode != "always" and (det_claims or stem_claims):
                m_claims = (*m_claims, *det_claims, *stem_claims)
            all_trs.extend(f_batch.transports)
            m_replies.extend(f_batch.replies)
            extra_m.extend(f_batch.limitations)
            main_raw_summary = str(reply_m.payload.get("summary") or "") if main_mushra_ok else ""
            if main_raw_summary:
                m_summary = main_raw_summary
            elif stat_mushra_ok and f_batch.trusted_summaries:
                m_summary = f_batch.trusted_summaries[0]
            else:
                m_summary = _fallback_summary(
                    m_claims,
                    had_mushra_fail=(not main_mushra_ok) or (not stat_mushra_ok) or f_batch.had_mushra_fail,
                    had_order_intercept=f_batch.had_order_intercept,
                )
            m_producer = _producer(
                options,
                m_replies,
                built.system,
                built.prompt,
                built.schema,
                extra_instructions=[(p.system, p.prompt, p.schema) for p in f_batch.prompts],
                decision_replies=m_d_replies,
            )
            m_status = "complete"
        return (
            _evidence(
                task="compare",
                status=m_status,
                request=request,
                inputs=inputs,
                contexts=ctx_files,
                transports=all_trs,
                measurements=measurements,
                claims=m_claims,
                summary=m_summary,
                producer=m_producer,
                limitations=_limitations(all_trs, ctx_files, inputs, reply_m is not None, extra_m),
            ),
            0,
        )

    def _compare_run(
        order_indices: tuple[int, int], prefix: str
    ) -> tuple[
        gemini.Reply | None,
        tuple[evidence.Claim, ...],
        tuple[str, ...],
        str,
        list[str],
        bool,
        prompts.ListeningPrompt,
    ]:
        """One listening call: clips and audio in the same presentation order."""
        views = [*(_clip_view(inputs[i], transports[i]) for i in order_indices), *main_mushra_views]
        run_transport = [*(transports[i] for i in order_indices), *main_mushra_trs]
        built_run = prompts.build(
            "compare", views, question=question, contexts=ctx_views, mushra_labels=main_mushra_labels
        )
        reply = _listen_or_dry(options, built_run, run_transport)
        if reply is None:
            return None, (), (), "", [], True, built_run
        run_claims, run_problems = evidence.claims_from_model(reply.payload, clips, id_prefix=prefix)
        run_claims = evidence.apply_difference_check(
            run_claims,
            regions=regions,
            global_change=global_change,
            measurement_id=diff_id,
            spectral_regions=spectral_regions,
            spectral_global=spectral_global,
        )
        m_lims: list[str] = []
        mushra_ok = True
        if main_mushra_expected is not None:
            run_claims, m_lims, mushra_ok = _screen_mushra(
                run_claims, reply.payload, main_mushra_expected, diff_id
            )
        return (
            reply,
            run_claims,
            tuple(run_problems),
            str(reply.payload.get("summary") or ""),
            m_lims,
            mushra_ok,
            built_run,
        )

    extra_limitations = list(extra)
    replies: list[gemini.Reply] = []
    all_claims: list[tuple[evidence.Claim, ...]] = []
    problems: list[str] = []
    summaries: list[str] = []
    run_mushra_oks: list[bool] = []
    main_prompts: list[prompts.ListeningPrompt] = []
    try:
        if options.dry_run:
            run_outputs = [_compare_run((0, 1), "c"), _compare_run((1, 0), "k")]
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut0 = pool.submit(_compare_run, (0, 1), "c")
                fut1 = pool.submit(_compare_run, (1, 0), "k")
                run_outputs = [fut0.result(), fut1.result()]
    except gemini.ProviderError as exc:
        return (
            _failed_evidence(
                task="compare",
                inputs=inputs,
                contexts=ctx_files,
                brief=None,
                request=request,
                transports=main_transports,
                measurements=measurements,
                error=exc,
                limitations=_limitations(main_transports, ctx_files, inputs, False, extra_limitations),
            ),
            3,
        )
    for reply, run_claims, run_problems, run_summary, m_lims, m_ok, built_run in run_outputs:
        if reply is None:
            continue
        replies.append(reply)
        all_claims.append(run_claims)
        problems.extend(run_problems)
        summaries.append(run_summary)
        run_mushra_oks.append(m_ok)
        main_prompts.append(built_run)
        extra_limitations.extend(m_lims)
    first, second = [*all_claims, (), ()][:2]
    first, second = evidence.apply_order_check(first, second)
    first_kept, first_drop = evidence.filter_order_consistent(first)
    second_kept, second_drop = evidence.filter_order_consistent(second)
    claims = (*first_kept, *second_kept)
    intercepted = (*first_drop, *second_drop)
    if intercepted:
        extra_limitations.append(f"{LIM_ORDER_INTERCEPTED}: {len(intercepted)}")
    all_cb_transports: list[evidence.Transport] = list(main_transports)
    if not replies:
        extra_limitations.append(LIM_DRY_RUN)
        status = "partial"
        summary = ""
        producer = None
    else:
        f_batch = _follow_up_batch(claims)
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
                had_order_intercept=bool(intercepted) or f_batch.had_order_intercept,
            )
        all_cb_prompts = [*main_prompts, *f_batch.prompts]
        cb_d_replies: list[gemini.DecisionReply] = list(fusion_d_replies)
        if claims and not options.dry_run:
            claims, post_cb_replies, post_cb_lims = _tier1_post_atomic_check(
                claims,
                transports,
                ctx_views,
                None,
                options,
                swapped_transports=(transports[1], transports[0]),
                inputs=inputs,
            )
            cb_d_replies.extend(post_cb_replies)
            extra_limitations.extend(post_cb_lims)
        if mushra and not options.dry_run:
            stat_m = _tier1_multi_anchor_mushra(inputs[0], options)
            if stat_m is not None:
                m_pass, _p_null, m_detail, m_d_reps, m_trs = stat_m
                cb_d_replies.extend(m_d_reps)
                all_cb_transports.extend(m_trs)
                claims, m_dropped = evidence.apply_mushra_screen(
                    claims,
                    hidden_ref_ok=m_pass,
                    hidden_anchor_ok=m_pass,
                    detail=m_detail,
                    measurement_id=diff_id,
                )
                if not m_pass:
                    extra_limitations.append(
                        f"{LIM_MUSHRA_FAILED}: intercepted {len(m_dropped)} claims ({m_detail})"
                    )
                    summary = _fallback_summary(
                        claims, had_mushra_fail=True, had_order_intercept=bool(intercepted)
                    )
        producer = _producer(
            options,
            replies,
            all_cb_prompts[0].system,
            all_cb_prompts[0].prompt,
            all_cb_prompts[0].schema,
            extra_instructions=[(p.system, p.prompt, p.schema) for p in all_cb_prompts[1:]],
            decision_replies=cb_d_replies,
        )
    extra_limitations.extend(_problems_limitations(problems))
    limitations = _limitations(all_cb_transports, ctx_files, inputs, bool(replies), extra_limitations)
    return (
        _evidence(
            task="compare",
            status=status,
            request=request,
            inputs=inputs,
            contexts=ctx_files,
            transports=all_cb_transports,
            measurements=measurements,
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
    if (options.sidecar or "").strip() and not options.dry_run:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_desc = pool.submit(audio.describe, inputs[0], focus, kinds)
            f_t05 = pool.submit(
                _tier05_extract, inputs[0], options, task="investigate", focus=focus, question=question
            )
            measurements = f_desc.result()
            t05_meas, t05_raw, t05_lat = f_t05.result()
    else:
        measurements = audio.describe(inputs[0], focus, kinds)
        t05_meas, t05_raw, t05_lat = _tier05_extract(
            inputs[0], options, task="investigate", focus=focus, question=question
        )
    if t05_meas is not None:
        measurements = [*measurements, t05_meas]
    prompt_measurements: dict[str, object] = {
        m.kind: _clip_relative(m.result, focus[0]) for m in measurements if m.kind != "tier05-events"
    }
    request = Request(question=question, focus=Focus(*focus), measures=kinds, counterbalance=False)

    if question is not None and t05_meas is not None and t05_raw is not None:
        t05_ans, t05_claims, _ = _tier05_conformal_choice(
            inputs[0], question, t05_meas, t05_raw, options, focus=focus
        )
        if t05_ans is not None:
            producer = _tier05_producer(options, method=t05_meas.method, question=question, latency_s=t05_lat)
            lims = _limitations((), ctx_files, inputs, False, (LIM_TIER05, LIM_CONFORMAL_SELECTIVE))
            return (
                _evidence(
                    task="investigate",
                    status="complete",
                    request=request,
                    inputs=inputs,
                    contexts=ctx_files,
                    transports=(),
                    measurements=measurements,
                    claims=t05_claims,
                    answer=t05_ans,
                    summary=t05_claims[0].text if t05_claims else t05_ans,
                    producer=producer,
                    limitations=lims,
                ),
                0,
            )

    transports = _transports(inputs, options, {"A": focus})
    clips = {inp.label: _clip_info(inp, tr) for inp, tr in zip(inputs, transports, strict=True)}

    choice_wm_inv: dict[str, object] | None = None
    pre_replies: list[gemini.DecisionReply] = []
    used_trs: list[evidence.Transport] = []
    if question is not None:
        direct_ans, direct_claims, choice_wm_inv, pre_replies, used_trs = _tier1_pre_choice(
            inputs[0],
            transports[0],
            question,
            None,
            options,
            focus=focus,
            include_bands=True,
            include_slow=True,
        )
        if direct_ans is not None:
            all_trs = tuple(used_trs) if used_trs else transports
            producer = _producer(
                options,
                (),
                "gemini-decision-1",
                question,
                {"type": "choice"},
                decision_replies=pre_replies,
            )
            extra_inv_lims: tuple[str, ...] = (
                (LIM_TIER05, LIM_DECISION_PRE, LIM_CONFORMAL_SELECTIVE)
                if t05_meas is not None
                else (LIM_DECISION_PRE, LIM_CONFORMAL_SELECTIVE)
            )
            lims = _limitations(all_trs, ctx_files, inputs, True, extra_inv_lims)
            return (
                _evidence(
                    task="investigate",
                    status="complete",
                    request=request,
                    inputs=inputs,
                    contexts=ctx_files,
                    transports=all_trs,
                    measurements=measurements,
                    claims=direct_claims,
                    answer=direct_ans,
                    summary=direct_claims[0].text if direct_claims else direct_ans,
                    producer=producer,
                    limitations=lims,
                ),
                0,
            )
        if choice_wm_inv:
            prompt_measurements["decision_working_memory"] = choice_wm_inv

    views_inv = [_clip_view(inp, tr) for inp, tr in zip(inputs, transports, strict=True)]
    trs_inv = list(transports)
    clips_inv = dict(clips)
    if (pre_replies or question is not None) and not options.dry_run and (focus[1] - focus[0]) <= 20.0:
        try:
            bands = audio.diagnostic_register_bands(inputs[0], focus, options.cache_dir, wire=True)
            for lbl, btr in bands.items():
                views_inv.append(
                    prompts.ClipView(
                        lbl,
                        "subject",
                        btr.duration_s,
                        btr.offset_s,
                        inputs[0].format.duration_s,
                        btr.channels,
                        note=f"bandpass-isolated {lbl} working memory of focus clip A",
                    )
                )
                trs_inv.append(btr)
                clips_inv[lbl] = ClipInfo(
                    lbl, inputs[0].label, btr.offset_s, btr.duration_s, inputs[0].format.duration_s
                )
        except audio.AudioError:
            pass
        if (focus[1] - focus[0]) <= 15.0:
            try:
                f_len = focus[1] - focus[0]
                if f_len <= 10.0:
                    slow_span = focus
                else:
                    mid_f = 0.5 * (focus[0] + focus[1])
                    slow_span = (max(focus[0], mid_f - 5.0), min(focus[1], mid_f + 5.0))
                tr_slow = audio.diagnostic_time_stretch(
                    inputs[0], slow_span, 0.5, options.cache_dir, wire=True
                )
                views_inv.append(
                    prompts.ClipView(
                        "SLOW",
                        "subject",
                        tr_slow.duration_s,
                        tr_slow.offset_s,
                        inputs[0].format.duration_s,
                        tr_slow.channels,
                        note=(
                            "0.5x pitch-preserving slowed playback of focus clip A; "
                            "give times relative to this clip"
                        ),
                    )
                )
                trs_inv.append(tr_slow)
                clips_inv["SLOW"] = ClipInfo(
                    "SLOW",
                    inputs[0].label,
                    tr_slow.offset_s,
                    tr_slow.duration_s,
                    inputs[0].format.duration_s,
                    time_scale=0.5,
                )
            except audio.AudioError:
                pass

    built = prompts.build(
        "investigate",
        views_inv,
        question=question,
        contexts=ctx_views,
        measurements=prompt_measurements,
    )
    inv_base_lims: list[str] = []
    if t05_meas is not None:
        inv_base_lims.append(LIM_TIER05)
    if pre_replies:
        inv_base_lims.append(LIM_DECISION_PRE)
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
        options=options,
        post=None,
        base_limitations=tuple(inv_base_lims),
        pre_decision_replies=pre_replies,
        ctx_views=ctx_views,
        choice_wm=choice_wm_inv,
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


def _parse_brief(brief_path: str) -> tuple[Brief, prompts.BriefView]:
    p = Path(brief_path)
    data = p.read_bytes()
    try:
        raw = json.loads(data)
    except json.JSONDecodeError as exc:
        raise UsageError(f"brief is not valid JSON: {p}") from exc
    if not isinstance(raw, dict):
        raise UsageError(f"brief must be a JSON object: {p}")
    goals: list[Goal] = []
    for i, item in enumerate(raw.get("goals") or []):
        if isinstance(item, str):
            goals.append(Goal(id=f"g{i + 1}", text=item))
        elif isinstance(item, dict):
            goals.append(Goal(id=str(item.get("id") or f"g{i + 1}"), text=str(item.get("text") or "")))
        else:
            raise UsageError(f"brief goals[{i}] must be a string or object")
    protect: list[Protection] = []
    for i, item in enumerate(raw.get("protect") or []):
        if not isinstance(item, dict):
            raise UsageError(f"brief protect[{i}] must be an object")
        loci = tuple(
            BriefLocus(start=float(loc["start"]), end=float(loc["end"]), voice=loc.get("voice"))
            for loc in item.get("loci") or []
        )
        protect.append(
            Protection(id=str(item.get("id") or f"p{i + 1}"), text=str(item.get("text") or ""), loci=loci)
        )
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
) -> tuple[tuple[Assessment, ...], tuple[str, ...]]:
    """Map pass-2 assessment items to claim ids; indices address `assessable`."""
    problems: list[str] = []
    targets = [g.id for g in brief.goals] + [p.id for p in brief.protect]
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
        cited: list[str] = []
        raw_indices = item.get("claims")
        if not isinstance(raw_indices, list):
            problems.append(f"assessment {ai}: claims is not a list")
            raw_indices = []
        for raw_index in raw_indices:
            if not isinstance(raw_index, int) or not 0 <= raw_index < len(assessable):
                problems.append(f"assessment {ai}: invalid claim index {raw_index!r}")
                continue
            cited.append(assessable[raw_index].id)
        done[str(target)] = Assessment(
            target=str(target),
            verdict=str(verdict),
            claims=tuple(cited),
            note=str(item.get("note") or ""),
        )
    for target in targets:
        if target not in done:
            done[target] = Assessment(
                target=target, verdict="unclear", claims=(), note="no assessment returned"
            )
    return tuple(done[t] for t in targets), tuple(problems)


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
    """Goal-blind two-pass review: neutral listening + measurements first, text-only assessment second.

    Pass 1 hears without the brief (hear, or compare when --before is given;
    labels then follow compare convention: A = before, B = subject). Pass 2
    reads the non-contradicted model claims and deterministic measurement claims
    (preserving origin, relation, basis, all loci, Protection.loci and STL
    quantitative robustness) and assesses the brief."""
    brief, brief_view = _parse_brief(brief_path)
    if before is not None:
        specs = [(before, "A", "before"), (audio_path, "B", "subject")]
    else:
        specs = [(audio_path, "A", "subject")]
    inputs = _identify_inputs(specs)
    subject_input = inputs[1] if before is not None else inputs[0]
    ctx_files, ctx_views = _contexts(contexts)
    measurements: list[Measurement] = []
    regions: Mapping[str, Sequence[tuple[float, float]]] = {}
    global_change = False
    spectral_regions: Mapping[str, Sequence[tuple[float, float]]] | None = None
    spectral_global = False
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
            regions, global_change, spectral_regions, spectral_global = _difference_regions(diff_m)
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
    built = prompts.build(
        "compare" if before is not None else "hear",
        [_clip_view(inp, tr) for inp, tr in zip(inputs, transports, strict=True)],
        contexts=ctx_views,
        measurements={"acoustic_profile": prompt_m} if prompt_m else None,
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
        reply = _listen_or_dry(options, built, transports)
    except gemini.ProviderError as exc:
        return failed(exc)
    claims: tuple[evidence.Claim, ...] = ()
    assessments: tuple[Assessment, ...] = ()
    summary = ""
    producer = None
    if reply is None:
        extra.append(LIM_DRY_RUN)
        status = "partial"
    else:
        claims, problems = evidence.claims_from_model(reply.payload, clips)
        numbered = _renumber(measurements)
        by_kind = {m.kind: m for m in numbered}
        if before is not None and "pcm-identity" in by_kind:
            claims = evidence.apply_identity_check(
                claims, identical=identical, measurement_id=by_kind["pcm-identity"].id
            )
            if "signal-difference" in by_kind:
                claims = evidence.apply_difference_check(
                    claims,
                    regions=regions,
                    global_change=global_change,
                    measurement_id=by_kind["signal-difference"].id,
                    spectral_regions=spectral_regions,
                    spectral_global=spectral_global,
                )
        # Append goal-blind deterministic measurement claims after model claims
        extra_det: list[evidence.Claim] = []
        if before is not None and not identical and "signal-difference" in by_kind:
            extra_det.extend(
                _diagnosis_claims(
                    by_kind["signal-difference"], by_kind["signal-difference"].id, id_prefix="d"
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
        if claims and not options.dry_run:
            claims, post_r_replies, post_r_lims = _tier1_post_atomic_check(
                claims, transports, ctx_views, profile_m, options, inputs=inputs
            )
            rev_d_replies.extend(post_r_replies)
            extra.extend(post_r_lims)
        claims = (*claims, *extra_det)

        assessable = [c for c in claims if c.status != "contradicted"]
        tier1_p2 = _tier1_review_pass2(brief, brief_view, assessable, options)
        if tier1_p2 is not None:
            assessments, summary, p2_d_replies = tier1_p2
            rev_d_replies.extend(p2_d_replies)
            extra.extend(_problems_limitations(problems))
            extra.append(LIM_CONFORMAL_SELECTIVE)
            producer = _producer(
                options,
                [reply],
                built.system,
                built.prompt,
                built.schema,
                decision_replies=rev_d_replies,
            )
        else:
            lines = [(i, _format_claim_for_assessment(c)) for i, c in enumerate(assessable)]
            built2 = prompts.build_assessment(brief_view, lines)
            try:
                reply2 = _listen_or_dry(options, built2, ())
            except gemini.ProviderError as exc:
                return failed(exc)
            assert reply2 is not None
            assessments, assess_problems = _assessments_from_model(reply2.payload, brief, assessable)
            problems = (*problems, *assess_problems)
            extra.extend(_problems_limitations(problems))
            summary = str(reply2.payload.get("summary") or "")
            producer = _producer(
                options,
                [reply, reply2],
                built.system,
                built.prompt,
                built.schema,
                extra_instructions=[(built2.system, built2.prompt, built2.schema)],
                decision_replies=rev_d_replies,
            )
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
    info: dict[str, Any] = {"executable": executable, "version": None, "supported": False}
    try:
        ver = gemini.version(executable)
        info["version"] = ver
        info["supported"] = ver.split(".")[:2] == gemini.SUPPORTED_SERIES.split(".")
    except gemini.ProviderError:
        pass
    out: dict[str, Any] = {
        "gemini_api": info,
        "credential": gemini.credential_status(executable),
        "default_model": Options().model,
        "preset": preset,
        "presets": list(PRESETS),
    }
    if endpoint is not None:
        ok, models, detail = gemini.probe_openai(endpoint, api_key=gemini.resolve_openai_api_key(api_key_env))
        out["openai_endpoint"] = {
            "url": endpoint,
            "reachable": ok,
            "models": list(models),
            "detail": detail,
        }
    if sidecar is not None:
        s_ok, s_info, s_detail = gemini.probe_sidecar(sidecar)
        out["tier05_sidecar"] = {
            "url": sidecar,
            "reachable": s_ok,
            "info": s_info,
            "detail": s_detail,
        }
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
    data = json.loads(raw)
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


def recheck_claims(
    evidence_dict: Mapping[str, Any], audio_paths: Sequence[str] | None = None
) -> dict[str, Any]:
    """Re-run deterministic checks on a recorded compare or review-with-before document.

    Re-identifies the recorded inputs from their paths (or positional
    overrides), verifying sha256 equality, recomputes pcm-identity and
    signal-difference with current code, strips the old deterministic checks
    from each claim and re-derives statuses. Tolerates documents written
    before request.follow_up and producer.attempts existed.
    """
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
    if not comparable:
        raise UsageError("recheck_claims requires compare or review-with-before evidence")
    paths = list(audio_paths) if audio_paths is not None else [inp.path for inp in ev.inputs]
    if len(paths) != len(ev.inputs):
        raise UsageError("audio_paths must match the recorded inputs")
    fresh = _identify_inputs(
        [(path, inp.label, inp.role) for path, inp in zip(paths, ev.inputs, strict=True)]
    )
    for inp, new in zip(ev.inputs, fresh, strict=True):
        if new.sha256 != inp.sha256:
            raise audio.IdentityError(f"input {inp.label} sha256 changed since the evidence was recorded")
    measurements: list[Measurement] = [audio.pcm_identity(fresh[0], fresh[1])]
    identical = bool(measurements[0].result["identical"])
    if not identical:
        measurements.append(audio.signal_difference(fresh[0], fresh[1]))
    regions, global_change, spectral_regions, spectral_global = _difference_regions(
        measurements[1] if len(measurements) > 1 else None
    )
    numbered = _renumber(measurements)

    def strip(claim: evidence.Claim) -> evidence.Claim:
        checks = tuple(c for c in claim.checks if c.name not in evidence.DETERMINISTIC_CHECKS)
        return replace(claim, checks=checks, status=evidence.derive_status(claim.loci, checks))

    claims = evidence.apply_identity_check(
        tuple(strip(c) for c in ev.claims),
        identical=identical,
        measurement_id=numbered[0].id,
    )
    if len(numbered) > 1:
        claims = evidence.apply_difference_check(
            claims,
            regions=regions,
            global_change=global_change,
            measurement_id=numbered[1].id,
            spectral_regions=spectral_regions,
            spectral_global=spectral_global,
        )
    return evidence.to_json(replace(ev, measurements=numbered, claims=claims))
