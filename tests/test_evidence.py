from __future__ import annotations

import json
import math
from itertools import product

import pytest
from hypothesis import given
from hypothesis import strategies as st

from agent_listening import evidence
from agent_listening.evidence import (
    CHECK_RESULTS,
    Check,
    ClipInfo,
    ContractError,
    Locus,
)


def _clip(input_label: str = "A", offset: float = 0.0, duration: float = 10.0) -> ClipInfo:
    return ClipInfo(
        label=input_label, input=input_label, offset_s=offset, duration_s=duration, input_duration_s=60.0
    )


def test_derive_status_exhaustive():
    check_names = ["locus-in-range", "signal-difference", "pcm-identity", "order-consistency", "other"]
    deterministic = set(evidence.DETERMINISTIC_CHECKS)
    for n_loci, names, results in product(
        (0, 1), product(check_names, check_names), product(CHECK_RESULTS, repeat=2)
    ):
        loci = (Locus("A", 0.0, 1.0),) * n_loci
        checks = tuple(Check(name=n, result=r, detail="t") for n, r in zip(names, results, strict=True))
        status = evidence.derive_status(loci, checks)
        has_fail = any(n in deterministic and r == "fail" for n, r in zip(names, results, strict=True))
        has_bad_locus = n_loci == 0 or any(
            n == "locus-in-range" and r == "fail" for n, r in zip(names, results, strict=True)
        )
        has_pass = any(n in deterministic and r == "pass" for n, r in zip(names, results, strict=True))
        if has_fail:
            assert status == "contradicted", (n_loci, names, results)
        elif has_bad_locus:
            assert status == "ungrounded", (n_loci, names, results)
        elif has_pass:
            assert status == "consistent", (n_loci, names, results)
        else:
            assert status == "unchecked", (n_loci, names, results)


def test_order_consistency_is_informational_only():
    """Model self-agreement checks must not corroborate or contradict."""
    loci = (Locus("A", 0.0, 1.0),)
    for result in ("pass", "fail", "n/a"):
        checks = (Check(name="order-consistency", result=result, detail="t"),)
        assert evidence.derive_status(loci, checks) == "unchecked"


def test_make_claim_derives_and_enforces():
    claim = evidence.make_claim(
        id="c0",
        origin="model",
        text="t",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", 0.0, 1.0)],
        relation=None,
        basis="audio",
        confidence="low",
    )
    assert claim.status == "unchecked"
    with pytest.raises(ContractError):
        evidence.Claim(
            id="c1",
            origin="model",
            text="t",
            aspect="timbre",
            scale="event",
            loci=(Locus("A", 0.0, 1.0),),
            relation=None,
            basis="audio",
            confidence="low",
            checks=(),
            status="consistent",
        )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("12.5-20", (12.5, 20.0)),
        ("1:02-1:30.5", (62.0, 90.5)),
        ("0:00:05-0:00:09", (5.0, 9.0)),
        ("0-0.5", (0.0, 0.5)),
    ],
)
def test_parse_span(text, expected):
    assert evidence.parse_span(text) == pytest.approx(expected)


@pytest.mark.parametrize("bad", ["", "abc", "5-3", "1:99x-2", "-1-5", "1-"])
def test_parse_span_rejects(bad):
    with pytest.raises(ValueError):
        evidence.parse_span(bad)


def _payload(claims):
    return {"summary": "s", "claims": claims}


def _good_claim(**over):
    base = {
        "text": "a bell",
        "aspect": "timbre",
        "scale": "event",
        "loci": [{"clip": "A", "start": 1.0, "end": 2.0}],
        "relation": "none",
        "basis": "audio",
        "confidence": "medium",
    }
    base.update(over)
    return base


def test_claims_from_model_offset_mapping():
    clip = _clip(offset=10.0, duration=5.0)
    claims, problems = evidence.claims_from_model(
        _payload([_good_claim(loci=[{"clip": "A", "start": 1.0, "end": 2.0}])]),
        {"A": clip},
    )
    assert not problems
    assert len(claims) == 1
    loc = claims[0].loci[0]
    assert (loc.input, loc.start, loc.end) == ("A", 11.0, 12.0)
    assert claims[0].checks[0].result == "pass"


@given(
    st.floats(min_value=0, max_value=60),
    st.floats(min_value=0.1, max_value=30),
    st.floats(min_value=0, max_value=10),
)
def test_claims_from_model_offset_property(offset, duration, clip_start):
    clip = _clip(offset=offset, duration=duration)
    claims, _ = evidence.claims_from_model(
        _payload([_good_claim(loci=[{"clip": "A", "start": clip_start, "end": clip_start + 0.5}])]),
        {"A": clip},
    )
    assert len(claims) == 1
    assert claims[0].loci[0].start == pytest.approx(offset + clip_start)


def test_claims_enum_repair():
    claims, problems = evidence.claims_from_model(
        _payload(
            [_good_claim(aspect="loudness", scale="bar", basis="ears", confidence="sure", relation="vibes")]
        ),
        {"A": _clip()},
    )
    c = claims[0]
    assert c.aspect == "other" and c.scale == "event" and c.basis == "audio" and c.confidence == "low"
    assert c.relation is None
    assert len(problems) == 5


def test_claims_relation_none():
    claims, _ = evidence.claims_from_model(_payload([_good_claim(relation="none")]), {"A": _clip()})
    assert claims[0].relation is None
    claims2, problems2 = evidence.claims_from_model(_payload([_good_claim(relation="bogus")]), {"A": _clip()})
    assert claims2[0].relation is None and problems2


def test_claims_out_of_range_and_no_locus():
    claims, _ = evidence.claims_from_model(
        _payload([_good_claim(loci=[{"clip": "A", "start": 9.0, "end": 11.0}])]),
        {"A": _clip(duration=10.0)},
    )
    assert claims[0].checks[0].result == "fail"
    assert claims[0].status == "ungrounded"
    claims2, _ = evidence.claims_from_model(_payload([_good_claim(loci=[])]), {"A": _clip()})
    assert claims2[0].loci == ()
    assert claims2[0].status == "ungrounded"


def test_work_scale_implicit_locus():
    claims, _ = evidence.claims_from_model(
        _payload([_good_claim(scale="work", loci=[])]),
        {"A": _clip(duration=10.0)},
    )
    assert len(claims[0].loci) == 1
    assert claims[0].loci[0].end == 10.0
    assert claims[0].checks[0].detail == "implicit whole-clip locus"


def test_claims_unknown_clip_and_non_dict():
    claims, problems = evidence.claims_from_model(
        {"claims": [_good_claim(loci=[{"clip": "Z", "start": 0, "end": 1}]), "junk", _good_claim(text="")]},
        {"A": _clip()},
    )
    assert len(claims) == 1
    assert claims[0].status == "ungrounded"
    assert len(problems) == 3


def test_apply_identity_check():
    differs = evidence.make_claim(
        id="c0",
        origin="model",
        text="t",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", 0, 1)],
        relation="differs",
        basis="audio",
        confidence="low",
    )
    same = evidence.make_claim(
        id="c1",
        origin="model",
        text="t",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", 0, 1)],
        relation="unchanged",
        basis="audio",
        confidence="low",
    )
    out = evidence.apply_identity_check([differs, same], identical=True, measurement_id="m1")
    assert out[0].status == "contradicted"
    assert out[1].status == "consistent"
    out2 = evidence.apply_identity_check([differs, same], identical=False, measurement_id="m1")
    assert out2 == (differs, same)


def test_apply_difference_check():
    differs = evidence.make_claim(
        id="c0",
        origin="model",
        text="t",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", 5.0, 6.0)],
        relation="differs",
        basis="audio",
        confidence="low",
    )
    same = evidence.make_claim(
        id="c1",
        origin="model",
        text="t",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", 0.0, 2.0)],
        relation="unchanged",
        basis="audio",
        confidence="low",
    )
    regions = {"A": [(5.5, 6.5)], "B": [(5.5, 6.5)]}
    out = evidence.apply_difference_check(
        [differs, same], regions=regions, global_change=False, measurement_id="m2"
    )
    assert out[0].status == "consistent"
    assert out[1].status == "consistent"

    out2 = evidence.apply_difference_check(
        [differs], regions={"A": [(20.0, 21.0)]}, global_change=False, measurement_id="m2"
    )
    assert out2[0].status == "contradicted"

    out3 = evidence.apply_difference_check(
        [same], regions={"A": [(1.0, 2.5)]}, global_change=False, measurement_id="m2"
    )
    assert out3[0].status == "contradicted"

    out4 = evidence.apply_difference_check(
        [differs, same], regions=regions, global_change=True, measurement_id="m2"
    )
    assert all(c.checks[-1].result == "n/a" for c in out4)


def test_apply_order_check():
    c1 = evidence.make_claim(
        id="c0",
        origin="model",
        text="B is brighter than A",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", 5.0, 6.0)],
        relation="differs",
        basis="audio",
        confidence="low",
    )
    c2 = evidence.make_claim(
        id="k0",
        origin="model",
        text="A is duller than B",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", 5.5, 6.5)],
        relation="differs",
        basis="audio",
        confidence="low",
    )
    first, second = evidence.apply_order_check([c1], [c2])
    assert first[0].checks[-1].name == "order-consistency"
    assert first[0].checks[-1].result == "pass"
    assert second[0].checks[-1].result == "pass"
    first2, _ = evidence.apply_order_check([c1], [])
    assert first2[0].checks[-1].result == "fail"
    # Directionless texts cannot earn a verified directional pass.
    u1 = evidence.make_claim(
        id="u0",
        origin="model",
        text="t",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", 5.0, 6.0)],
        relation="differs",
        basis="audio",
        confidence="low",
    )
    u2 = evidence.make_claim(
        id="uk0",
        origin="model",
        text="t",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", 5.5, 6.5)],
        relation="differs",
        basis="audio",
        confidence="low",
    )
    uf, us = evidence.apply_order_check([u1], [u2])
    assert uf[0].checks[-1].result == "n/a"
    assert us[0].checks[-1].result == "n/a"


def test_evidence_roundtrip():
    clips = {"A": _clip()}
    claims, _ = evidence.claims_from_model(
        _payload([_good_claim(loci=[{"clip": "A", "start": 1, "end": 2, "voice": "low drone"}])]), clips
    )
    ev = evidence.Evidence(
        schema=evidence.SCHEMA,
        version=evidence.VERSION,
        task="hear",
        status="complete",
        tool=evidence.Tool("agent-listening", "2.0.0"),
        created_at="2026-11-15T00:00:00+00:00",
        inputs=(),
        context=(),
        brief=None,
        request=evidence.Request(
            question=None, focus=evidence.Focus(1.0, 2.0), measures=(), counterbalance=False
        ),
        transport=(),
        measurements=(),
        claims=claims,
        assessments=(),
        answer=None,
        summary="s",
        producer=None,
        limitations=(),
        error=None,
    )
    blob = evidence.to_json(ev)
    assert evidence.to_json(evidence.from_json(blob)) == blob


def test_from_json_rejects_bad():
    with pytest.raises(ContractError):
        evidence.from_json({"schema": "other", "version": 1})
    with pytest.raises(ContractError):
        evidence.from_json({"schema": evidence.SCHEMA, "version": 2})
    with pytest.raises(ContractError):
        evidence.from_json("nope")


# --- mutation-killing coverage: constants, validation boundaries, messages, codec ---

SHA = "a" * 64
FMT = evidence.AudioFormat("WAV", "PCM_16", 48000, 2, 96000, 2.0)


def test_constants_exact():
    assert evidence.SCHEMA == "agent-listening/evidence"
    assert evidence.VERSION == 1
    assert evidence.TASKS == ("hear", "ask", "compare", "investigate", "review", "identify")
    assert evidence.ROLES == ("subject", "before", "after")
    assert evidence.ASPECTS == (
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
    assert evidence.SCALES == ("event", "phrase", "section", "work")
    assert evidence.RELATIONS == (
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
    assert evidence.BASES == ("audio", "context", "audio+context")
    assert evidence.CONFIDENCES == ("low", "medium", "high")
    assert evidence.ORIGINS == ("model", "measurement", "human")
    assert evidence.STATUSES == ("unchecked", "consistent", "ungrounded", "contradicted")
    assert evidence.VERDICTS == ("met", "partly", "not-met", "unclear")
    assert evidence.CHECK_RESULTS == ("pass", "fail", "n/a")
    assert evidence.EVIDENCE_STATUSES == ("complete", "partial", "failed")
    assert evidence.THINKING_LEVELS == ("minimal", "low", "medium", "high")
    assert evidence.DIFFERENCE_TOLERANCE_S == 2.0
    assert evidence.LOCUS_TOLERANCE_S == 0.5
    assert evidence.IDENTITY_CHECK == "pcm-identity"
    assert evidence.DIFFERENCE_CHECK == "signal-difference"
    assert evidence.LOCUS_CHECK == "locus-in-range"
    assert evidence.ORDER_CHECK == "order-consistency"
    assert evidence.DETERMINISTIC_CHECKS == ("pcm-identity", "signal-difference")


@pytest.mark.parametrize(
    "cls",
    [
        evidence.AudioFormat,
        evidence.Input,
        evidence.ContextFile,
        evidence.BriefLocus,
        evidence.Goal,
        evidence.Protection,
        evidence.Brief,
        evidence.Focus,
        evidence.Request,
        evidence.Locus,
        evidence.Check,
        evidence.Claim,
        evidence.Transport,
        evidence.Measurement,
        evidence.Assessment,
        evidence.Producer,
        evidence.Tool,
        evidence.ErrorBody,
        evidence.Evidence,
        evidence.ClipInfo,
    ],
)
def test_dataclasses_frozen(cls):
    assert cls.__dataclass_params__.frozen


def _evidence_with(**over):
    base = {
        "schema": evidence.SCHEMA,
        "version": evidence.VERSION,
        "task": "hear",
        "status": "complete",
        "tool": evidence.Tool("agent-listening", "2.0.0"),
        "created_at": "2026-01-01T00:00:00+00:00",
        "inputs": (),
        "context": (),
        "brief": None,
        "request": evidence.Request(None, None, (), False),
        "transport": (),
        "measurements": (),
        "claims": (),
        "assessments": (),
        "answer": None,
        "summary": "s",
        "producer": None,
        "limitations": (),
        "error": None,
    }
    base.update(over)
    return evidence.Evidence(**base)


@pytest.mark.parametrize(
    "build",
    [
        lambda: evidence.AudioFormat("WAV", "PCM_16", 0, 2, 96000, 2.0),
        lambda: evidence.AudioFormat("WAV", "PCM_16", -1, 2, 96000, 2.0),
        lambda: evidence.AudioFormat("WAV", "PCM_16", 48000, 0, 96000, 2.0),
        lambda: evidence.AudioFormat("WAV", "PCM_16", 48000, -1, 96000, 2.0),
        lambda: evidence.AudioFormat("WAV", "PCM_16", 48000, 2, -1, 2.0),
        lambda: evidence.Input("", "subject", "/x", SHA, SHA, FMT),
        lambda: evidence.Input("A", "bogus", "/x", SHA, SHA, FMT),
        lambda: evidence.Input("A", "subject", "/x", "short", SHA, FMT),
        lambda: evidence.Input("A", "subject", "/x", SHA.upper(), SHA, FMT),
        lambda: evidence.Input("A", "subject", "/x", SHA, "z" * 64, FMT),
        lambda: evidence.ContextFile("S1", "notes", "/x", SHA, -1),
        lambda: evidence.ContextFile("", "notes", "/x", SHA, 0),
        lambda: evidence.ContextFile("S1", "notes", "/x", "bad", 0),
        lambda: evidence.BriefLocus(2.0, 1.0),
        lambda: evidence.BriefLocus(-1.0, 0.5),
        lambda: evidence.Goal("", "text"),
        lambda: evidence.Protection("", "t"),
        lambda: evidence.Protection("p1", "t", []),
        lambda: evidence.Brief("/b", SHA, [], ()),
        lambda: evidence.Brief("/b", SHA, (), []),
        lambda: evidence.Brief("/b", "bad", (), ()),
        lambda: evidence.Focus(1.0, 1.0),
        lambda: evidence.Focus(-0.5, 1.0),
        lambda: evidence.Request(None, None, [], False),
        lambda: evidence.Locus("", 0.0, 1.0),
        lambda: evidence.Locus("A", 2.0, 1.0),
        lambda: evidence.Locus("A", -1.0, 0.5),
        lambda: evidence.Check("", "pass", "d"),
        lambda: evidence.Check("x", "bogus", "d"),
        lambda: evidence.Transport("", "/p", SHA, "full", 0.0, 1.0, 48000, 2),
        lambda: evidence.Transport("A", "/p", "bad", "full", 0.0, 1.0, 48000, 2),
        lambda: evidence.Transport("A", "/p", SHA, "weird", 0.0, 1.0, 48000, 2),
        lambda: evidence.Transport("A", "/p", SHA, "full", -0.1, 1.0, 48000, 2),
        lambda: evidence.Transport("A", "/p", SHA, "full", 0.0, 0.0, 48000, 2),
        lambda: evidence.Transport("A", "/p", SHA, "full", 0.0, -1.0, 48000, 2),
        lambda: evidence.Transport("A", "/p", SHA, "full", 0.0, 1.0, 0, 2),
        lambda: evidence.Transport("A", "/p", SHA, "full", 0.0, 1.0, 48000, 0),
        lambda: evidence.Measurement("", "k", (), "m", {}, {}),
        lambda: evidence.Measurement("m", "", (), "m", {}, {}),
        lambda: evidence.Measurement("m", "k", [], "m", {}, {}),
        lambda: evidence.Assessment("", "met", (), "n"),
        lambda: evidence.Assessment("t", "bogus", (), "n"),
        lambda: evidence.Assessment("t", "met", [], "n"),
        lambda: evidence.Producer("p", "v", "m", "bogus", SHA, (), {}, 1.0, 1),
        lambda: evidence.Producer("p", "v", "m", "high", "bad", (), {}, 1.0, 1),
        lambda: evidence.Producer("p", "v", "m", "high", SHA, [], {}, 1.0, 1),
        lambda: _evidence_with(schema="other"),
        lambda: _evidence_with(version=2),
        lambda: _evidence_with(task="bogus"),
        lambda: _evidence_with(status="bogus"),
        lambda: _evidence_with(inputs=[]),
        lambda: _evidence_with(limitations=["x"]),
    ],
)
def test_invalid_construction_rejected(build):
    with pytest.raises(ContractError):
        build()


def test_boundary_valid_construction():
    evidence.AudioFormat("WAV", "PCM_16", 48000, 2, 0, 0.0)
    evidence.BriefLocus(0.0, 0.0)
    evidence.Locus("A", 0.0, 0.0)
    evidence.ContextFile("S1", "notes", "/x", SHA, 0)
    evidence.Transport("A", "/p", SHA, "excerpt", 0.0, 0.001, 48000, 2)
    evidence.Focus(0.0, 0.001)


@pytest.mark.parametrize(
    "text,expected", [("1:00:00-1:00:01", (3600.0, 3601.0)), ("2:30:15-2:30:16.25", (9015.0, 9016.25))]
)
def test_parse_span_hours(text, expected):
    assert evidence.parse_span(text) == pytest.approx(expected)


def test_claims_problem_messages():
    claims, problems = evidence.claims_from_model(
        _payload(
            [
                "not-a-dict",
                {**_good_claim(), "text": " "},
                {
                    **_good_claim(),
                    "aspect": "weird",
                    "scale": "weird",
                    "basis": "weird",
                    "confidence": "weird",
                    "relation": "weird",
                },
                {**_good_claim(), "loci": "nope"},
                {
                    **_good_claim(),
                    "loci": [42, {"clip": "Z", "start": 0, "end": 1}, {"clip": "A", "start": "x", "end": 1}],
                },
            ]
        ),
        {"A": _clip()},
        id_prefix="k",
    )
    assert problems == (
        "k0: claim is not an object",
        "k1: missing text",
        "k2: unknown aspect 'weird' mapped to 'other'",
        "k2: unknown scale 'weird' mapped to 'event'",
        "k2: unknown basis 'weird' mapped to 'audio'",
        "k2: unknown confidence 'weird' mapped to 'low'",
        "k2: unknown relation 'weird' dropped",
        "k3: loci missing or not a list",
        "k4: locus 0 is not an object",
        "k4: locus 1 names unknown clip 'Z'",
        "k4: locus 2 has non-numeric times",
    )
    assert [c.id for c in claims] == ["k2", "k3", "k4"]
    assert claims[1].checks[0].detail == "no locus"


def test_claims_locus_filtering_and_offset_clamp():
    clip = _clip(offset=10.0, duration=60.0)
    claims, _ = evidence.claims_from_model(
        _payload(
            [
                _good_claim(
                    loci=[
                        {"clip": "A", "start": 5.0, "end": 3.0},
                        {"clip": "A", "start": -20.0, "end": -5.0},
                    ]
                ),
                _good_claim(loci=[{"clip": "A", "start": -15.0, "end": 5.0, "voice": 123}]),
            ]
        ),
        {"A": clip},
    )
    assert claims[0].loci == ()
    loc = claims[1].loci[0]
    assert loc.start == 0.0 and loc.end == 15.0 and loc.voice is None


def test_claims_work_scale_no_clip():
    claims, problems = evidence.claims_from_model(_payload([_good_claim(scale="work", loci=[])]), {})
    assert claims == ()
    assert problems == ("c0: work-scale claim has no clip to ground",)


def test_apply_identity_check_details():
    differs = evidence.make_claim(
        id="c1",
        origin="model",
        text="t",
        aspect="timbre",
        scale="work",
        loci=[Locus("A", 0.0, 1.0)],
        relation="differs",
        basis="audio",
        confidence="low",
    )
    out = evidence.apply_identity_check([differs], identical=False, measurement_id="m1")
    assert out[0].checks == ()
    out = evidence.apply_identity_check([differs], identical=True, measurement_id="m1")
    chk = out[0].checks[-1]
    assert (chk.name, chk.result, chk.detail, chk.measurement) == (
        "pcm-identity",
        "fail",
        "inputs are PCM-identical",
        "m1",
    )


def test_apply_difference_check_boundaries():
    def claim(rel, start=1.0, end=2.0):
        return evidence.make_claim(
            id="c1",
            origin="model",
            text="t",
            aspect="timbre",
            scale="event",
            loci=[Locus("A", start, end)],
            relation=rel,
            basis="audio",
            confidence="low",
        )

    regions = {"A": [(3.5, 4.5)]}
    out = evidence.apply_difference_check(
        [claim("differs")], regions=regions, global_change=False, measurement_id="m1", tolerance_s=2.0
    )
    chk = out[0].checks[-1]
    assert (
        chk.result == "pass"
        and chk.detail
        == "measured waveform difference covers a locus by 0.50s (required 0.25s, tolerance 2.0s)"
    )
    out = evidence.apply_difference_check(
        [claim("differs")],
        regions={"A": [(9.0, 10.0)]},
        global_change=False,
        measurement_id="m1",
        tolerance_s=0.5,
    )
    chk = out[0].checks[-1]
    assert chk.result == "fail" and chk.detail == (
        "measured difference covers no locus by the required "
        "min(0.25 x locus duration, 0.5s) (tolerance 0.5s)"
    )
    # unchanged: overlap of exactly 0.5s is not a breach; >0.5 is
    out = evidence.apply_difference_check(
        [claim("unchanged", 1.0, 2.0)], regions={"A": [(1.5, 2.5)]}, global_change=False, measurement_id="m1"
    )
    assert out[0].checks[-1].result == "pass"
    out = evidence.apply_difference_check(
        [claim("unchanged", 1.0, 2.0)], regions={"A": [(1.4, 2.5)]}, global_change=False, measurement_id="m1"
    )
    chk = out[0].checks[-1]
    assert chk.result == "fail" and chk.detail == "locus overlaps a measured difference region by >0.5s"
    out = evidence.apply_difference_check(
        [claim("differs")], regions=regions, global_change=True, measurement_id="m1"
    )
    chk = out[0].checks[-1]
    assert chk.result == "n/a" and chk.detail == "global change: region check not applicable"


def test_apply_difference_check_coverage_requirement():
    """Differs support needs real region coverage, not mere proximity."""

    def claim(start, end, inp="A"):
        return evidence.make_claim(
            id="c1",
            origin="model",
            text="t",
            aspect="timbre",
            scale="event",
            loci=[Locus(inp, start, end)],
            relation="differs",
            basis="audio",
            confidence="low",
        )

    def check(c, waveform=None, spectral=None):
        return evidence.apply_difference_check(
            [c],
            regions=waveform or {},
            global_change=False,
            measurement_id="m1",
            spectral_regions=spectral,
        )[0].checks[-1]

    # holdout geometry: 0.1s sliver inside a 16.5s locus (needs 0.5s) -> fail
    chk = check(claim(4.1, 20.6), waveform={"A": [(20.35, 20.45)]})
    assert chk.result == "fail"
    # mute geometry: locus mostly covered -> pass
    chk = check(claim(7.8, 12.4), waveform={"A": [(7.95, 14.05)]})
    assert chk.result == "pass" and "waveform" in chk.detail
    # short event: 0.5s locus needs only 0.125s coverage -> pass
    chk = check(claim(3.0, 3.5), waveform={"A": [(3.1, 3.6)]})
    assert chk.result == "pass"
    # same short event with only proximity (region ends at locus start + tolerance) -> fail
    chk = check(claim(3.0, 3.5), waveform={"A": [(0.0, 1.05)]})
    assert chk.result == "fail"
    # zero-length locus: any coverage > 0 supports
    chk = check(claim(3.0, 3.0), waveform={"A": [(2.9, 3.1)]})
    assert chk.result == "pass"
    chk = check(claim(3.0, 3.0), waveform={"A": [(0.0, 1.0)]})
    assert chk.result == "fail"
    # spectral regions support on the same coverage rule
    chk = check(claim(1.0, 3.0), waveform={}, spectral={"A": [(1.2, 4.0)]})
    assert chk.result == "pass" and "spectral" in chk.detail
    chk = check(claim(1.0, 10.0), waveform={}, spectral={"A": [(9.9, 10.1)]})
    assert chk.result == "fail"
    # boundary: coverage exactly equal to the requirement supports the claim
    chk = check(claim(1.0, 3.0), waveform={"A": [(2.5, 3.0)]})
    assert chk.result == "pass"
    # when both sets cover the locus, the waveform set is reported first
    chk = check(claim(1.0, 3.0), waveform={"A": [(1.2, 4.0)]}, spectral={"A": [(1.2, 4.0)]})
    assert chk.result == "pass" and "waveform" in chk.detail


def test_apply_order_check_mismatch_and_details():
    def claim(cid, aspect, inp="A", start=1.0, end=2.0, text="B is higher pitch than A", voice=None):
        return evidence.make_claim(
            id=cid,
            origin="model",
            text=text,
            aspect=aspect,
            scale="event",
            loci=[Locus(inp, start, end, voice=voice)],
            relation="differs",
            basis="audio",
            confidence="low",
        )

    first, second = evidence.apply_order_check([claim("c0", "pitch")], [claim("k0", "timbre")])
    chk = first[0].checks[-1]
    assert chk.name == "order-consistency" and chk.result == "fail"
    assert chk.detail == "no matching differs-claim in counterbalanced run"
    first, second = evidence.apply_order_check([claim("c0", "pitch")], [claim("k0", "pitch")])
    assert first[0].checks[-1].result == "pass"
    assert first[0].checks[-1].detail == "matching differs-claim in counterbalanced run"
    assert second[0].checks[-1].result == "pass"
    # same aspect but locus on a different input does not match
    first, _ = evidence.apply_order_check([claim("c0", "pitch", "A")], [claim("k0", "pitch", "B")])
    assert first[0].checks[-1].result == "fail"
    # directionless / unparseable claims receive n/a, never pass
    df, ds = evidence.apply_order_check(
        [claim("c0", "pitch", text="pitch differs")], [claim("k0", "pitch", text="pitch differs")]
    )
    assert df[0].checks[-1].result == "n/a"
    assert ds[0].checks[-1].result == "n/a"
    assert df[0].checks[-1].detail == "time and aspect match in counterbalanced run; direction unchecked"
    # explicit conflicting voices fail
    vf, _ = evidence.apply_order_check(
        [claim("c0", "pitch", voice="bass")], [claim("k0", "pitch", voice="soprano")]
    )
    assert vf[0].checks[-1].result == "fail"
    # compatible voices pass
    vf2, _ = evidence.apply_order_check(
        [claim("c0", "pitch", voice="bass")], [claim("k0", "pitch", voice="low bass")]
    )
    assert vf2[0].checks[-1].result == "pass"


def test_to_json_float_rounding_and_voice_omission():
    claims, _ = evidence.claims_from_model(
        _payload([_good_claim(loci=[{"clip": "A", "start": 1.23456, "end": 2.0}])]), {"A": _clip()}
    )
    blob = evidence.to_json(_evidence_with(claims=claims))
    assert blob["claims"][0]["loci"][0]["start"] == 1.235
    assert "voice" not in blob["claims"][0]["loci"][0]
    claims2, _ = evidence.claims_from_model(
        _payload([_good_claim(loci=[{"clip": "A", "start": 1, "end": 2, "voice": "v"}])]), {"A": _clip()}
    )
    blob2 = evidence.to_json(_evidence_with(claims=claims2))
    assert blob2["claims"][0]["loci"][0]["voice"] == "v"


def test_from_json_strict_decode():
    blob = evidence.to_json(_evidence_with())
    bad = dict(blob, bogus_key=1)
    with pytest.raises(ContractError):
        evidence.from_json(bad)
    bad = json.loads(json.dumps(blob))
    del bad["summary"]
    with pytest.raises(ContractError):
        evidence.from_json(bad)
    bad = json.loads(json.dumps(blob))
    bad["summary"] = 5
    with pytest.raises(ContractError):
        evidence.from_json(bad)
    bad = json.loads(json.dumps(blob))
    bad["request"]["counterbalance"] = "yes"
    with pytest.raises(ContractError):
        evidence.from_json(bad)
    # omitted optional fields fall back to dataclass defaults
    claims, _ = evidence.claims_from_model(_payload([_good_claim()]), {"A": _clip()})
    blob = evidence.to_json(_evidence_with(claims=claims))
    blob["claims"][0]["loci"][0].pop("voice", None)
    ev = evidence.from_json(blob)
    assert ev.claims[0].loci[0].voice is None


def test_dumps_unicode_and_indent():
    text = evidence.dumps(_evidence_with(summary="café"))
    assert "café" in text and "\n  " in text


def test_boundary_valid_extra():
    evidence.AudioFormat("WAV", "PCM_16", 1, 1, 0, 0.0)
    evidence.Transport("A", "/p", SHA, "full", 0.0, 1.0, 1, 1)


def test_claim_field_tuples_enforced():
    with pytest.raises(ContractError):
        evidence.Claim(
            id="c1",
            origin="model",
            text="t",
            aspect="timbre",
            scale="event",
            loci=[],
            relation=None,
            basis="audio",
            confidence="low",
            checks=(),
            status="ungrounded",
        )
    with pytest.raises(ContractError):
        evidence.Claim(
            id="c1",
            origin="model",
            text="t",
            aspect="timbre",
            scale="event",
            loci=(),
            relation=None,
            basis="audio",
            confidence="low",
            checks=[],
            status="ungrounded",
        )


@pytest.mark.parametrize("bad", ["5-5", 5])
def test_parse_span_rejects_boundary(bad):
    with pytest.raises((ValueError, TypeError)):
        evidence.parse_span(bad)


def test_locus_in_range_tolerance_and_zero_start():
    clip = _clip(duration=10.0)
    # end beyond clip duration but inside LOCUS_TOLERANCE_S (0.5s) still passes
    claims, _ = evidence.claims_from_model(
        _payload([_good_claim(loci=[{"clip": "A", "start": 0.0, "end": 10.3}])]), {"A": clip}
    )
    assert claims[0].checks[0].result == "pass"
    # zero-length locus at clip start is in range
    claims, _ = evidence.claims_from_model(
        _payload([_good_claim(loci=[{"clip": "A", "start": 0.0, "end": 0.0}])]), {"A": clip}
    )
    assert claims[0].checks[0].result == "pass"
    # just outside the tolerance fails
    claims, _ = evidence.claims_from_model(
        _payload([_good_claim(loci=[{"clip": "A", "start": 0.0, "end": 10.6}])]), {"A": clip}
    )
    assert claims[0].checks[0].result == "fail"


def _diff_claim(relation, start=0.0, end=2.0):
    return evidence.make_claim(
        id="x",
        origin="model",
        text="t",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", start, end)],
        relation=relation,
        basis="audio",
        confidence="low",
    )


def test_difference_check_spectral_decision_table():
    wf_local = {"A": [(5.5, 6.5)], "B": [(5.5, 6.5)]}
    spec_local = {"A": [(1.0, 2.5)], "B": [(1.0, 2.5)]}
    spec_far = {"A": [(9.0, 9.5)], "B": [(9.0, 9.5)]}

    # differs: supported by either region set; n/a only when BOTH are global
    out = evidence.apply_difference_check(
        [_diff_claim("differs", 1.0, 2.0)],
        regions=wf_local,
        global_change=True,
        spectral_regions=spec_local,
        spectral_global=False,
        measurement_id="m2",
    )
    assert out[0].status == "consistent"
    assert "spectral" in out[0].checks[-1].detail

    out = evidence.apply_difference_check(
        [_diff_claim("differs", 5.6, 6.4)],
        regions=wf_local,
        global_change=False,
        spectral_regions=spec_local,
        spectral_global=False,
        measurement_id="m2",
    )
    assert out[0].status == "consistent"
    assert "waveform" in out[0].checks[-1].detail

    out = evidence.apply_difference_check(
        [_diff_claim("differs", 5.6, 6.4)],
        regions=wf_local,
        global_change=True,
        spectral_regions=spec_far,
        spectral_global=False,
        measurement_id="m2",
    )
    assert out[0].status == "contradicted"  # global waveform regions cannot support

    out = evidence.apply_difference_check(
        [_diff_claim("differs", 1.0, 2.0)],
        regions=wf_local,
        global_change=True,
        spectral_regions=spec_local,
        spectral_global=True,
        measurement_id="m2",
    )
    assert out[0].status == "unchecked"  # both global -> n/a

    out = evidence.apply_difference_check(
        [_diff_claim("differs", 0.0, 1.0)],
        regions=wf_local,
        global_change=False,
        spectral_regions=spec_far,
        spectral_global=False,
        measurement_id="m2",
    )
    assert out[0].status == "contradicted"

    # unchanged: spectral regions contradict, even under spectral global;
    # waveform regions contradict only when the waveform change is local
    out = evidence.apply_difference_check(
        [_diff_claim("unchanged", 0.0, 2.0)],
        regions=wf_local,
        global_change=True,
        spectral_regions=spec_local,
        spectral_global=False,
        measurement_id="m2",
    )
    assert out[0].status == "contradicted"

    out = evidence.apply_difference_check(
        [_diff_claim("unchanged", 0.0, 2.0)],
        regions=wf_local,
        global_change=True,
        spectral_regions=spec_local,
        spectral_global=True,
        measurement_id="m2",
    )
    assert out[0].status == "contradicted"

    out = evidence.apply_difference_check(
        [_diff_claim("unchanged", 5.5, 6.5)],
        regions=wf_local,
        global_change=False,
        spectral_regions=spec_far,
        spectral_global=False,
        measurement_id="m2",
    )
    # local waveform overlap with spectral clean -> contradicted
    assert out[0].status == "contradicted"
    assert "waveform" in out[0].checks[-1].detail

    out = evidence.apply_difference_check(
        [_diff_claim("unchanged", 5.5, 6.5)],
        regions=wf_local,
        global_change=True,
        spectral_regions=spec_far,
        spectral_global=False,
        measurement_id="m2",
    )
    # global waveform can never contradict, spectral is clean -> consistent
    assert out[0].status == "consistent"

    # no spectral data (older measurements): legacy waveform-only behaviour
    out = evidence.apply_difference_check(
        [_diff_claim("unchanged", 5.5, 6.5)],
        regions=wf_local,
        global_change=False,
        measurement_id="m2",
    )
    assert out[0].status == "contradicted"

    out = evidence.apply_difference_check(
        [_diff_claim("unchanged", 0.0, 2.0)],
        regions=wf_local,
        global_change=True,
        measurement_id="m2",
    )
    assert out[0].status == "unchecked"  # waveform global -> n/a as before


# --- hard interception screening, STL robustness, and Hypothesis adversarial properties ---


def test_filter_order_consistent_and_constants():
    assert evidence.MUSHRA_CHECK == "mushra-calibration"
    assert evidence.STL_CHECK == "stl-protect"
    c_pass = evidence.make_claim(
        id="c0",
        origin="model",
        text="pitch changed",
        aspect="pitch",
        scale="event",
        loci=[Locus("A", 1.0, 2.0)],
        relation="differs",
        basis="audio",
        confidence="high",
        checks=[Check(evidence.ORDER_CHECK, "pass", "ok")],
    )
    c_fail = evidence.make_claim(
        id="c1",
        origin="model",
        text="hallucinated",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", 1.0, 2.0)],
        relation="differs",
        basis="audio",
        confidence="high",
        checks=[Check(evidence.ORDER_CHECK, "fail", "missing")],
    )
    c_same = evidence.make_claim(
        id="c2",
        origin="model",
        text="same",
        aspect="timbre",
        scale="work",
        loci=[Locus("A", 0.0, 5.0)],
        relation="unchanged",
        basis="audio",
        confidence="high",
        checks=[Check(evidence.ORDER_CHECK, "fail", "irrelevant")],
    )
    c_meas = evidence.make_claim(
        id="m0",
        origin="measurement",
        text="measured",
        aspect="pitch",
        scale="event",
        loci=[Locus("A", 1.0, 2.0)],
        relation="differs",
        basis="audio",
        confidence="high",
        checks=[Check(evidence.ORDER_CHECK, "fail", "non-model")],
    )
    kept, intercepted = evidence.filter_order_consistent([c_pass, c_fail, c_same, c_meas])
    assert [c.id for c in kept] == ["c0", "c2", "m0"]
    assert [c.id for c in intercepted] == ["c1"]


def test_apply_mushra_screen_pass_and_hard_intercept():
    m_claim = evidence.make_claim(
        id="c0",
        origin="model",
        text="change",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", 1.0, 2.0)],
        relation="differs",
        basis="audio",
        confidence="high",
    )
    d_claim = evidence.make_claim(
        id="m0",
        origin="measurement",
        text="measured",
        aspect="timbre",
        scale="event",
        loci=[Locus("A", 1.0, 2.0)],
        relation="differs",
        basis="audio",
        confidence="high",
    )
    kept, dropped = evidence.apply_mushra_screen(
        [d_claim, m_claim], hidden_ref_ok=True, hidden_anchor_ok=True, detail="ok", measurement_id="m2"
    )
    assert len(kept) == 2 and dropped == ()
    assert kept[0] == d_claim
    assert kept[1].checks[-1] == Check(evidence.MUSHRA_CHECK, "pass", "ok", "m2")

    for ref_ok, anc_ok in ((False, True), (True, False), (False, False)):
        kept2, dropped2 = evidence.apply_mushra_screen(
            [d_claim, m_claim],
            hidden_ref_ok=ref_ok,
            hidden_anchor_ok=anc_ok,
            detail="bad",
            measurement_id="m2",
        )
        assert kept2 == (d_claim,)
        assert len(dropped2) == 1
        assert dropped2[0].checks[-1] == Check(evidence.MUSHRA_CHECK, "fail", "bad", "m2")


def test_stl_robustness_exact_and_boundaries():
    windows = [(0.0, 0.2, 1.0), (0.2, 0.4, 2.5), (0.4, 0.6, 4.0)]
    r_ok = evidence.stl_robustness(windows, 0.0, 0.35, 3.0)
    assert r_ok == {"satisfied": True, "robustness": 0.5, "worst_t": 0.2, "worst_value": 2.5, "samples": 2}
    r_touch = evidence.stl_robustness(windows, 0.2, 0.35, 3.5)
    assert r_touch == {"satisfied": True, "robustness": 1.0, "worst_t": 0.2, "worst_value": 2.5, "samples": 1}
    r_tiny_neg = evidence.stl_robustness([(0.0, 0.2, 3.00001)], 0.0, 0.2, 3.0)
    assert r_tiny_neg["satisfied"] is False and r_tiny_neg["robustness"] == -0.001
    r_bad = evidence.stl_robustness(windows, 0.0, 0.6, 3.0, upper_bound=True)
    assert r_bad == {"satisfied": False, "robustness": -1.0, "worst_t": 0.4, "worst_value": 4.0, "samples": 3}
    r_low = evidence.stl_robustness(windows, 0.0, 0.6, 1.5, upper_bound=False)
    assert r_low == {"satisfied": False, "robustness": -0.5, "worst_t": 0.0, "worst_value": 1.0, "samples": 3}
    r_low_ok = evidence.stl_robustness(windows, 0.25, 0.6, 2.0, upper_bound=False)
    assert r_low_ok == {
        "satisfied": True,
        "robustness": 0.5,
        "worst_t": 0.2,
        "worst_value": 2.5,
        "samples": 2,
    }
    r_empty = evidence.stl_robustness(windows, 5.0, 6.0, 3.0, upper_bound=True)
    assert r_empty == {
        "satisfied": False,
        "robustness": None,
        "worst_t": None,
        "worst_value": None,
        "samples": 0,
    }
    r_eq = evidence.stl_robustness([(1.0, 1.0, 2.0)], 1.0, 1.0, 2.0, upper_bound=True)
    assert r_eq["satisfied"] is True and r_eq["samples"] == 1 and r_eq["robustness"] == 0.0
    with pytest.raises(ContractError):
        evidence.stl_robustness(windows, -0.1, 1.0, 3.0)
    with pytest.raises(ContractError):
        evidence.stl_robustness(windows, 2.0, 1.0, 3.0)


@given(
    st.floats(min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_adversarial_no_differs_survives_outside_tolerance(loc_s, loc_d, reg_s, reg_d):
    """Adversarial property: differs-claim strictly outside tolerance_s is always contradicted."""
    loc_e = loc_s + loc_d
    reg_e = reg_s + reg_d
    if (
        reg_e < loc_s - evidence.DIFFERENCE_TOLERANCE_S - 0.01
        or reg_s > loc_e + evidence.DIFFERENCE_TOLERANCE_S + 0.01
    ):
        claim = _diff_claim("differs", loc_s, loc_e)
        out = evidence.apply_difference_check(
            [claim],
            regions={"A": [(reg_s, reg_e)]},
            global_change=False,
            spectral_regions={"A": [(reg_s, reg_e)]},
            spectral_global=False,
            measurement_id="m2",
        )
        assert out[0].status == "contradicted"


@given(
    st.floats(min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.6, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_adversarial_unchanged_over_spectral_edit_always_contradicted(start, dur):
    """Adversarial property: unchanged overlapping >0.5s spectral region is always contradicted."""
    claim = _diff_claim("unchanged", start, start + dur)
    out = evidence.apply_difference_check(
        [claim],
        regions={"A": [(0.0, 30.0)]},
        global_change=True,
        spectral_regions={"A": [(start, start + dur)]},
        spectral_global=True,
        measurement_id="m2",
    )
    assert out[0].status == "contradicted"


@given(
    st.lists(
        st.tuples(
            st.sampled_from(evidence.ASPECTS),
            st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=6,
    ),
    st.lists(
        st.tuples(
            st.sampled_from(evidence.ASPECTS),
            st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
        ),
        max_size=6,
    ),
)
def test_adversarial_order_gate_zero_inconsistent_differs(first_spec, second_spec):
    """Adversarial property: filter_order_consistent leaves 0 failed model differs-claims."""
    c1 = [
        evidence.make_claim(
            id=f"c{i}",
            origin="model",
            text="t",
            aspect=asp,
            scale="event",
            loci=[Locus("A", s, s + d)],
            relation="differs",
            basis="audio",
            confidence="high",
        )
        for i, (asp, s, d) in enumerate(first_spec)
    ]
    c2 = [
        evidence.make_claim(
            id=f"k{i}",
            origin="model",
            text="t",
            aspect=asp,
            scale="event",
            loci=[Locus("A", s, s + d)],
            relation="differs",
            basis="audio",
            confidence="high",
        )
        for i, (asp, s, d) in enumerate(second_spec)
    ]
    f1, f2 = evidence.apply_order_check(c1, c2)
    kept, _ = evidence.filter_order_consistent((*f1, *f2))
    assert not any(
        c.origin == "model"
        and c.relation == "differs"
        and any(ch.name == evidence.ORDER_CHECK and ch.result == "fail" for ch in c.checks)
        for c in kept
    )


@given(
    st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=-10.0, max_value=30.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=20,
    ),
    st.floats(min_value=-5.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    st.booleans(),
)
def test_adversarial_stl_monotonicity_and_sign(samples, threshold, upper):
    """Adversarial property: STL robustness is monotone in threshold and sign matches satisfied."""
    windows = [(t, t + 0.2, v) for t, v in samples]
    r1 = evidence.stl_robustness(windows, 0.0, 11.0, threshold, upper_bound=upper)
    r2 = evidence.stl_robustness(windows, 0.0, 11.0, threshold + 2.0, upper_bound=upper)
    assert r1["samples"] == len(windows)
    assert r1["satisfied"] == (r1["robustness"] >= 0.0)
    if upper:
        assert r2["robustness"] >= r1["robustness"] - 1e-3
    else:
        assert r2["robustness"] <= r1["robustness"] + 1e-3


def test_clip_info_time_scale_and_per_clip_bounds():
    """ClipInfo validates finite positive time_scale, checks per-clip bounds, and scales loci back."""
    for bad_scale in (0.0, -0.5, float("inf"), float("-inf"), float("nan"), True, False):
        with pytest.raises(ContractError, match="finite and positive"):
            ClipInfo("SLOW_A", "A", 1.0, 6.0, 10.0, time_scale=bad_scale)

    clips = {
        "A": ClipInfo("A", "A", 2.0, 3.0, 10.0, time_scale=1.0),
        "SLOW_A": ClipInfo("SLOW_A", "A", 2.0, 6.0, 10.0, time_scale=0.5),
    }
    # Non-finite locus timestamps are rejected with a diagnostic problem
    bad_claims, bad_problems = evidence.claims_from_model(
        _payload(
            [
                _good_claim(
                    loci=[
                        {"clip": "SLOW_A", "start": float("inf"), "end": 1.0},
                        {"clip": "SLOW_A", "start": 0.0, "end": float("nan")},
                    ]
                )
            ]
        ),
        clips,
    )
    assert bad_claims[0].loci == ()
    assert bad_claims[0].status == "ungrounded"
    assert len(bad_problems) == 2
    assert all("non-finite times" in p for p in bad_problems)
    # Locus on SLOW_A within SLOW_A bounds (even past A's 3.0 s) passes and maps by 0.5x
    claims, problems = evidence.claims_from_model(
        _payload(
            [
                _good_claim(loci=[{"clip": "SLOW_A", "start": 2.0, "end": 4.0}]),
                _good_claim(loci=[{"clip": "SLOW_A", "start": 4.0, "end": 5.5}]),
                _good_claim(loci=[{"clip": "SLOW_A", "start": 0.0, "end": 6.6}]),
                _good_claim(loci=[{"clip": "A", "start": 0.0, "end": 4.0}]),
            ]
        ),
        clips,
    )
    assert problems == ()
    assert claims[0].checks[0].result == "pass"
    assert claims[0].loci == (Locus("A", 3.0, 4.0),)
    assert claims[1].checks[0].result == "pass"
    assert claims[1].loci == (Locus("A", 4.0, 4.75),)
    # Exceeds SLOW_A duration + tolerance -> fail
    assert claims[2].checks[0].result == "fail"
    assert claims[2].status == "ungrounded"
    # Exceeds A's duration + tolerance (must not borrow SLOW_A's longer duration) -> fail
    assert claims[3].checks[0].result == "fail"
    assert claims[3].status == "ungrounded"

    # Implicit whole-clip work locus on a time-scaled first clip scales back to original span
    work_claims, _ = evidence.claims_from_model(
        _payload([_good_claim(scale="work", loci=[])]),
        {"SLOW_A": clips["SLOW_A"]},
    )
    assert work_claims[0].checks[0].result == "pass"
    assert work_claims[0].loci == (Locus("A", 2.0, 5.0),)


@given(
    offset_s=st.floats(min_value=0.0, max_value=30.0, allow_nan=False, allow_infinity=False),
    orig_dur=st.floats(min_value=1.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    rate=st.floats(min_value=0.25, max_value=2.0, allow_nan=False, allow_infinity=False),
    frac_s=st.floats(min_value=0.0, max_value=0.8, allow_nan=False, allow_infinity=False),
    frac_len=st.floats(min_value=0.0, max_value=0.2, allow_nan=False, allow_infinity=False),
)
def test_adversarial_time_scale_locus_mapping(offset_s, orig_dur, rate, frac_s, frac_len):
    """Adversarial property: valid loci on any time-scaled clip map accurately into original span."""
    clip_dur = orig_dur / rate
    s = frac_s * clip_dur
    e = min(clip_dur, (frac_s + frac_len) * clip_dur)
    clip = ClipInfo("SLOW_B", "B", offset_s, clip_dur, offset_s + orig_dur, time_scale=rate)
    claims, probs = evidence.claims_from_model(
        _payload([_good_claim(loci=[{"clip": "SLOW_B", "start": s, "end": e}])]),
        {"SLOW_B": clip},
    )
    assert probs == ()
    assert claims[0].checks[0].result == "pass"
    loc = claims[0].loci[0]
    assert loc.input == "B"
    assert loc.start == pytest.approx(offset_s + s * rate, abs=1e-9)
    assert loc.end == pytest.approx(offset_s + e * rate, abs=1e-9)
    assert offset_s - 1e-9 <= loc.start <= loc.end <= offset_s + orig_dur + 1e-9


def test_fuse_log_odds_exact_and_clamped():
    # Neutral prior (logit=0) + p=0.5 -> 0.5
    assert evidence.fuse_log_odds(0.0, 0.5) == pytest.approx(0.5, abs=1e-9)
    # Positive DSP logit + positive Decision-1 probability boosts posterior
    p_hi = evidence.fuse_log_odds(1.0, 0.8, weight=1.0)
    assert p_hi == pytest.approx(1.0 / (1.0 + math.exp(-(1.0 + math.log(0.8 / 0.2)))), abs=1e-9)
    # Weight scales the decision log-odds contribution
    p_w2 = evidence.fuse_log_odds(0.0, 0.75, weight=2.0)
    assert p_w2 == pytest.approx(1.0 / (1.0 + math.exp(-2.0 * math.log(3.0))), abs=1e-9)
    # Clamping prevents overflow/NaN at extremes 0.0 and 1.0, and guards non-finite inputs
    assert 0.0 < evidence.fuse_log_odds(-50.0, 0.0) < 1e-6
    assert 1.0 - 1e-6 < evidence.fuse_log_odds(50.0, 1.0) < 1.0
    assert evidence.fuse_log_odds(0.0, float("nan")) == pytest.approx(0.5, abs=1e-9)
    assert evidence.fuse_log_odds(float("nan"), 0.5) == pytest.approx(0.5, abs=1e-9)


def test_conformal_select_thresholds_and_ties():
    assert evidence.conformal_select({}, default="unclear") == ("unclear", 0.0, 0.0, False)
    # Accepted when both confidence and margin meet thresholds
    assert evidence.conformal_select({"A": 0.65, "B": 0.20, "C": 0.15}) == ("A", 0.65, 0.45, True)
    # Boundary exact equality passes
    assert evidence.conformal_select({"A": 0.58, "B": 0.38}, min_confidence=0.58, min_margin=0.20) == (
        "A",
        0.58,
        0.2,
        True,
    )
    # Below confidence threshold abstains
    assert evidence.conformal_select({"A": 0.57, "B": 0.20}, min_confidence=0.58, min_margin=0.20) == (
        "unclear",
        0.57,
        0.37,
        False,
    )
    # Below margin threshold abstains
    assert evidence.conformal_select({"A": 0.60, "B": 0.41}, min_confidence=0.58, min_margin=0.20) == (
        "unclear",
        0.6,
        0.19,
        False,
    )
    # Single option has second_prob=0.0 so margin == top_prob
    assert evidence.conformal_select({"only": 0.70}, min_confidence=0.58, min_margin=0.20) == (
        "only",
        0.7,
        0.7,
        True,
    )


def test_apply_atomic_checks_support_symmetry_and_context_attribution():
    c_ok = evidence.make_claim(
        id="c0",
        origin="model",
        text="bright upper line",
        aspect="timbre",
        scale="phrase",
        loci=[Locus("A", 0.0, 2.0)],
        relation=None,
        basis="audio",
        confidence="low",
    )
    c_ctx = evidence.make_claim(
        id="c1",
        origin="model",
        text="detuned bass",
        aspect="tuning",
        scale="work",
        loci=[Locus("A", 0.0, 2.0)],
        relation="differs",
        basis="audio+context",
        confidence="high",
    )
    c_asym = evidence.make_claim(
        id="c2",
        origin="model",
        text="louder ending",
        aspect="dynamics",
        scale="event",
        loci=[Locus("A", 1.0, 2.0)],
        relation="differs",
        basis="audio",
        confidence="high",
    )
    c_meas = evidence.make_claim(
        id="m0",
        origin="measurement",
        text="measured rms",
        aspect="dynamics",
        scale="work",
        loci=[Locus("A", 0.0, 2.0)],
        relation=None,
        basis="audio",
        confidence="high",
    )
    c_unscored = evidence.make_claim(
        id="c3",
        origin="model",
        text="unscored",
        aspect="form",
        scale="work",
        loci=[Locus("A", 0.0, 2.0)],
        relation=None,
        basis="audio",
        confidence="medium",
    )
    out, notes = evidence.apply_atomic_checks(
        [c_ok, c_ctx, c_asym, c_meas, c_unscored],
        {
            "c0": {"p_audio": 0.85, "p_text_only": 0.20},
            "c1": {"p_audio": 0.20, "p_text_only": 0.90},
            "c2": {"p_audio": 0.65, "p_swap": 0.15},
            "m0": {"p_audio": 0.01},
        },
        support_threshold=0.35,
        symmetry_tol=0.25,
        context_margin=0.20,
    )
    # c0 supported -> high confidence, basis retained, context check pass + atomic pass
    assert out[0].basis == "audio"
    assert out[0].confidence == "high"
    assert any(c.name == evidence.CONTEXT_CHECK and c.result == "pass" for c in out[0].checks)
    assert any(c.name == evidence.ATOMIC_CHECK and c.result == "pass" for c in out[0].checks)
    # c1 unsupported by audio but strongly supported by text -> basis downgraded to "context"
    assert out[1].basis == "context"
    assert out[1].confidence == "low"
    assert any(c.name == evidence.CONTEXT_CHECK and c.result == "fail" for c in out[1].checks)
    assert any(c.name == evidence.ATOMIC_CHECK and c.result == "fail" for c in out[1].checks)
    assert len(notes) == 1 and "c1" in notes[0]
    # c2 fails A<->B continuous symmetry (|0.65 - 0.15| = 0.50 > 0.25) -> atomic fail, low conf
    assert out[2].confidence == "low"
    assert any(
        c.name == evidence.ATOMIC_CHECK and c.result == "fail" and "swap=" in c.detail for c in out[2].checks
    )
    # Measurement and unscored claims untouched
    assert out[3] == c_meas
    assert out[4] == c_unscored
    # Medium confidence band (0.50 <= p < 0.78)
    out_med, _ = evidence.apply_atomic_checks([c_ok], {"c0": {"p_audio": 0.60, "p_swap": 0.55}})
    assert out_med[0].confidence == "medium"
    assert out_med[0].checks[-1].result == "pass"
    # Claim already marked basis="context" must not receive a misleading "audio support retained" check
    c_already_ctx = evidence.make_claim(
        id="c4",
        origin="model",
        text="composer note only",
        aspect="other",
        scale="work",
        loci=[Locus("A", 0.0, 2.0)],
        relation=None,
        basis="context",
        confidence="low",
    )
    out_ctx, notes_ctx = evidence.apply_atomic_checks(
        [c_already_ctx], {"c4": {"p_audio": 0.10, "p_text_only": 0.95}}
    )
    assert out_ctx[0].basis == "context"
    assert notes_ctx == ()
    assert not any(ch.name == evidence.CONTEXT_CHECK for ch in out_ctx[0].checks)


def test_evaluate_multi_anchor_mushra_pass_fail_and_null_rate():
    # Empty spans fail with p_null=1.0
    ok0, p0, d0 = evidence.evaluate_multi_anchor_mushra([])
    assert not ok0 and p0 == 1.0 and "no MUSHRA" in d0
    # Incomplete anchor set (<4 or missing ref/hp_1800) fails
    ok_inc, p_inc, _ = evidence.evaluate_multi_anchor_mushra(
        [{"ref": {"fidelity": 3.0}, "lp_700": {"fidelity": 2.0}}]
    )
    assert not ok_inc and p_inc == 1.0
    # 2 spans x 5 anchors passing -> exact permutation null rate = (1/20)^2 = 0.0025 < 0.004
    good_span = {
        "ref": {"fidelity": 3.2, "muffled": 0.15},
        "lp_3500": {"fidelity": 2.9, "muffled": 0.25},
        "lp_1200": {"fidelity": 2.6, "muffled": 0.35},
        "lp_700": {"fidelity": 2.3, "muffled": 0.45},
        "hp_1800": {"fidelity": 1.8, "muffled": 0.30},
    }
    ok_pass, p_pass, d_pass = evidence.evaluate_multi_anchor_mushra([good_span, good_span])
    assert ok_pass is True
    assert p_pass == pytest.approx(0.0025, abs=1e-6)
    assert "2/2" in d_pass
    # One failing span (ref not top) fails the whole screen
    bad_span = {**good_span, "lp_3500": {"fidelity": 3.5, "muffled": 0.2}}
    ok_fail, p_fail, d_fail = evidence.evaluate_multi_anchor_mushra([good_span, bad_span])
    assert ok_fail is False
    assert p_fail == pytest.approx(0.0025, abs=1e-6)
    assert "1/2" in d_fail


def test_apply_hearing_provenance_maps_structured_source_onto_basis():
    def item(source: object, basis: str = "audio") -> dict[str, object]:
        raw: dict[str, object] = {
            "text": f"t {source}",
            "aspect": "pitch",
            "scale": "event",
            "loci": [{"clip": "A", "start": 0.0, "end": 1.0}],
            "relation": "none",
            "basis": basis,
            "confidence": "low",
        }
        if source is not None:
            raw["evidence_source"] = source
        return raw

    payload = {
        "claims": [
            item("heard"),
            item("heard+seen", "context"),
            item("seen-only"),
            item("text-only", "audio+context"),
            item("unknown"),
            item(None),
            item(None, "context"),
            item("heard", "audio+context"),
            item(7),
        ]
    }
    claims, _ = evidence.claims_from_model(payload, {"A": _clip()}, id_prefix="f1_")
    measured = evidence.make_claim(
        id="f1_99",
        origin="measurement",
        text="m",
        aspect="pitch",
        scale="event",
        loci=[Locus("A", 0.0, 1.0)],
        relation=None,
        basis="audio",
        confidence="high",
    )
    out = evidence.apply_hearing_provenance((*claims, measured), payload, id_prefix="f1_")
    assert [(c.id, c.basis) for c in out.claims] == [
        ("f1_0", "audio"),
        ("f1_1", "audio+context"),
        ("f1_3", "context"),
        ("f1_6", "context"),
        ("f1_7", "audio+context"),
        ("f1_99", "audio"),
    ]
    assert (out.seen_only, out.unconfirmed) == (1, 3)
    assert all(c.status == o.status for c in out.claims for o in claims if o.id == c.id)
    wrong_prefix = evidence.apply_hearing_provenance(claims[:1], payload, id_prefix="c")
    assert (wrong_prefix.claims, wrong_prefix.unconfirmed) == ((), 1)
    no_payload = evidence.apply_hearing_provenance(claims[:2], None, id_prefix="f1_")
    assert [c.id for c in no_payload.claims] == ["f1_1"] and no_payload.unconfirmed == 1
    short = evidence.apply_hearing_provenance(claims[:1], {"claims": []}, id_prefix="f1_")
    assert short.unconfirmed == 1


def test_apply_hearing_provenance_default_prefix_order_and_counts():
    def item(source: str) -> dict[str, object]:
        return {
            "text": source,
            "aspect": "pitch",
            "scale": "event",
            "loci": [{"clip": "A", "start": 0.0, "end": 1.0}],
            "relation": "none",
            "basis": "audio",
            "confidence": "low",
            "evidence_source": source,
        }

    payload = {"claims": [item("seen-only"), item("seen-only"), item("heard")]}
    claims, _ = evidence.claims_from_model(payload, {"A": _clip()})
    measured = evidence.make_claim(
        id="m0",
        origin="measurement",
        text="m",
        aspect="pitch",
        scale="event",
        loci=[Locus("A", 0.0, 1.0)],
        relation=None,
        basis="audio",
        confidence="high",
    )
    out = evidence.apply_hearing_provenance((measured, *claims), payload)
    assert [c.id for c in out.claims] == ["m0", "c2"]
    assert out.seen_only == 2 and out.unconfirmed == 0


def test_apply_difference_check_unavailable_leaves_claims_unchecked():
    differs = evidence.make_claim(
        id="c0",
        origin="model",
        text="B is louder than A",
        aspect="dynamics",
        scale="phrase",
        loci=[Locus("A", 1.0, 2.0)],
        relation="differs",
        basis="audio",
        confidence="high",
    )
    same = evidence.make_claim(
        id="c1",
        origin="model",
        text="Level is unchanged",
        aspect="dynamics",
        scale="phrase",
        loci=[Locus("A", 1.0, 2.0)],
        relation="unchanged",
        basis="audio",
        confidence="high",
    )
    other = evidence.make_claim(
        id="c2",
        origin="model",
        text="Steady sine",
        aspect="timbre",
        scale="phrase",
        loci=[Locus("A", 1.0, 2.0)],
        relation=None,
        basis="audio",
        confidence="high",
    )
    out = evidence.apply_difference_check(
        [differs, same, other],
        regions={},
        global_change=False,
        measurement_id="m2",
        available=False,
        unavailable_reason="sample rates differ (48000 vs 16000)",
    )
    assert out[0].status == "unchecked" and out[0].checks[-1].result == "n/a"
    assert "sample rates differ (48000 vs 16000)" in out[0].checks[-1].detail
    assert out[1].status == "unchecked" and out[1].checks[-1].result == "n/a"
    assert out[2].checks == ()

    out_no_reason = evidence.apply_difference_check(
        [differs], regions={}, global_change=False, measurement_id="m2", available=False
    )
    assert out_no_reason[0].checks[-1].detail == "signal-difference unavailable"


@pytest.mark.parametrize(
    ("text1", "text2", "aspect", "expected"),
    [
        ("B is louder than A", "B is quieter than A", "dynamics", "fail"),
        ("B is louder than A", "A is louder than B", "dynamics", "fail"),
        ("B is louder than A", "A is quieter than B", "dynamics", "pass"),
        ("B 比 A 更响", "B 比 A 更轻", "dynamics", "fail"),
        ("A 比 B 更响", "B 比 A 更响", "dynamics", "fail"),
        ("B 比 A 更响", "A 比 B 更轻", "dynamics", "pass"),
        ("A 更响", "B 更响", "dynamics", "fail"),
        ("B 更响", "In B, level is raised", "dynamics", "pass"),
        ("from A to B louder", "from B to A louder", "dynamics", "fail"),
        ("from A to B louder", "from A to B stronger", "dynamics", "pass"),
        ("B is not louder than A", "B is louder than A", "dynamics", "fail"),
        ("A louder passage", "B is louder than A", "dynamics", "pass"),
        ("sharper attack in B", "softer attack in B", "articulation", "fail"),
        ("sharper attack in B", "harder attack in B", "articulation", "pass"),
        ("B is higher pitch than A", "B is lower pitch than A", "pitch", "fail"),
        ("B is brighter than A", "B is duller than A", "timbre", "fail"),
        ("B is faster than A", "B is slower than A", "rhythm", "fail"),
        ("B is wider than A", "B is narrower than A", "space", "fail"),
        ("Voice added in B", "Voice removed in B", "texture", "fail"),
        ("Level changed +6.0 dB", "Level changed -6.0 dB", "dynamics", "fail"),
        ("Level changed +6.0 dB", "Level changed +5.5 dB", "dynamics", "pass"),
        ("B gets louder then quieter", "B gets louder", "dynamics", "n/a"),
        ("B differs from A", "A differs from B", "dynamics", "n/a"),
        ("higher register voice changed", "lower register voice changed", "pitch", "n/a"),
    ],
)
def test_apply_order_check_directions_languages_and_swaps(text1, text2, aspect, expected):
    def mk(cid: str, txt: str) -> evidence.Claim:
        return evidence.make_claim(
            id=cid,
            origin="model",
            text=txt,
            aspect=aspect,
            scale="phrase",
            loci=[Locus("A", 1.0, 2.0), Locus("B", 1.0, 2.0)],
            relation="differs",
            basis="audio",
            confidence="high",
        )

    f1, f2 = evidence.apply_order_check([mk("c0", text1)], [mk("k0", text2)])
    assert f1[0].checks[-1].result == expected
    assert f2[0].checks[-1].result == expected
    if expected == "fail":
        assert f1[0].checks[-1].detail == "counterbalanced run states opposite direction"


def test_apply_order_check_second_inverted_for_deterministic_symmetry():
    c_ab = evidence.make_claim(
        id="m0",
        origin="measurement",
        text="Uniform loudness / dynamics change (+6.0 dB louder across all bands) (1.00-2.00 s).",
        aspect="dynamics",
        scale="event",
        loci=[Locus("A", 1.0, 2.0), Locus("B", 1.0, 2.0)],
        relation="differs",
        basis="audio",
        confidence="high",
    )
    c_ba = evidence.make_claim(
        id="mk0",
        origin="measurement",
        text="Uniform loudness / dynamics change (-6.0 dB quieter across all bands) (1.00-2.00 s).",
        aspect="dynamics",
        scale="event",
        loci=[Locus("B", 1.0, 2.0), Locus("A", 1.0, 2.0)],
        relation="differs",
        basis="audio",
        confidence="high",
    )
    f1, f2 = evidence.apply_order_check([c_ab], [c_ba], second_inverted=True)
    assert f1[0].checks[-1].result == "pass"
    assert f2[0].checks[-1].result == "pass"


def test_apply_atomic_checks_missing_or_nan_score_stays_unchecked():
    c0 = evidence.make_claim(
        id="c0",
        origin="model",
        text="Middle note gets louder",
        aspect="dynamics",
        scale="phrase",
        loci=[Locus("A", 1.0, 2.0)],
        relation=None,
        basis="audio",
        confidence="low",
    )
    updated, notes = evidence.apply_atomic_checks([c0], {"c0": {}})
    assert notes == ()
    assert updated[0].confidence == "low"
    assert updated[0].status == "unchecked"
    assert updated[0].checks[-1].name == evidence.ATOMIC_CHECK
    assert updated[0].checks[-1].result == "n/a"
    assert updated[0].checks[-1].detail == "decision-1 p_audio unavailable"

    updated_nan, _ = evidence.apply_atomic_checks([c0], {"c0": {"p_audio": float("nan")}})
    assert updated_nan[0].checks[-1].result == "n/a"
    assert updated_nan[0].confidence == "low"


def test_submillisecond_focus_and_transport_roundtrip_strict():
    h = "a" * 64
    ev = evidence.Evidence(
        schema=evidence.SCHEMA,
        version=evidence.VERSION,
        task="hear",
        status="partial",
        tool=evidence.Tool("agent-listening", "2.2.0"),
        created_at="2026-12-10T00:00:00+00:00",
        inputs=(
            evidence.Input(
                label="A",
                role="subject",
                path="/tmp/t.wav",
                sha256=h,
                pcm_sha256=h,
                format=evidence.AudioFormat("WAV", "PCM_16", 48000, 1, 20, 0.0004166667),
            ),
        ),
        context=(),
        brief=None,
        request=evidence.Request(
            question=None,
            focus=evidence.Focus(0.1, 0.1004),
            measures=(),
            counterbalance=False,
        ),
        transport=(
            evidence.Transport(
                input="A",
                path="/tmp/t.mp3",
                sha256=h,
                operation="excerpt",
                offset_s=0.1002,
                duration_s=0.0004166667,
                sample_rate=16000,
                channels=1,
            ),
        ),
        measurements=(),
        claims=(
            evidence.make_claim(
                id="c0",
                origin="model",
                text="brief click",
                aspect="articulation",
                scale="event",
                loci=[Locus("A", 0.1, 0.1004)],
                relation=None,
                basis="audio",
                confidence="high",
            ),
        ),
        assessments=(),
        answer=None,
        summary="",
        producer=None,
        limitations=(),
        error=None,
    )
    blob = evidence.to_json(ev)
    assert blob["request"]["focus"]["end"] > blob["request"]["focus"]["start"]
    assert blob["request"]["focus"] == {"start": 0.1, "end": 0.1004}
    assert blob["transport"][0]["duration_s"] > 0.0
    assert blob["transport"][0]["offset_s"] == 0.1002
    assert blob["inputs"][0]["format"]["duration_s"] > 0.0
    assert blob["claims"][0]["loci"][0]["end"] > blob["claims"][0]["loci"][0]["start"]
    restored = evidence.from_json(blob)
    assert restored.request.focus == evidence.Focus(0.1, 0.1004)
    assert restored.transport[0].duration_s > 0.0
    # Extreme tiny positive floats and equal spans stay safe.
    assert evidence._round_positive(0.0) == 0.0
    assert evidence._round_positive(1e-12) == 1e-12
    assert evidence._round_strict_span(1.0, 1.0) == (1.0, 1.0)
    assert evidence._round_strict_span(1.0, 1.0 + 1e-12) == (1.0, 1.0 + 1e-12)


@pytest.mark.parametrize(
    ("text1", "text2", "aspect", "exp1", "exp2", "detail_sub"),
    [
        ("B比A更响。", "A比B更轻。", "dynamics", "pass", "pass", "matching differs-claim"),
        ("B比A更响。", "B比A更轻。", "dynamics", "fail", "fail", "opposite direction"),
        ("与B相比\uff0cA的表现更响。", "B比A更轻。", "dynamics", "pass", "pass", "matching differs-claim"),
        ("与B相比\uff0cA的表现更响。", "B比A更响。", "dynamics", "fail", "fail", "opposite direction"),
        ("与A相比\uff0cB的表现更响。", "B比A更响。", "dynamics", "pass", "pass", "matching differs-claim"),
        ("从A到B变响", "从B到A变响", "dynamics", "fail", "fail", "opposite direction"),
        ("B->A更响", "A->B更轻", "dynamics", "pass", "pass", "matching differs-claim"),
        (
            "Clip B is brighter and its pitch is higher than clip A.",
            "Clip B is darker but its pitch is higher than clip A.",
            "pitch",
            "fail",
            "fail",
            "opposite direction",
        ),
        (
            "Clip B is brighter and its pitch is higher than clip A.",
            "Clip B is brighter and its pitch is higher than clip A.",
            "pitch",
            "pass",
            "pass",
            "matching differs-claim",
        ),
        (
            "Clip B is brighter and its pitch is higher than clip A.",
            "Clip B has higher pitch than clip A.",
            "pitch",
            "n/a",
            "pass",
            "direction unchecked",
        ),
        (
            "Clip B is brighter than clip A, but clip A is louder than clip B.",
            "Clip B is brighter than clip A, while clip B is quieter than clip A.",
            "timbre",
            "pass",
            "pass",
            "matching differs-claim",
        ),
        (
            "In B the clarinet is panned left.",
            "In B the clarinet is drier.",
            "space",
            "fail",
            "fail",
            "different physical dimension",
        ),
        (
            "In B the clarinet is panned left.",
            "In B the clarinet is shifted to the left.",
            "space",
            "pass",
            "pass",
            "matching differs-claim",
        ),
        (
            "In B the clarinet is panned left.",
            "In B the clarinet is panned right.",
            "space",
            "fail",
            "fail",
            "opposite direction",
        ),
        (
            "In B the clarinet is drier.",
            "In B the clarinet has less reverb.",
            "space",
            "pass",
            "pass",
            "matching differs-claim",
        ),
        (
            "In B the clarinet is wider.",
            "In B the clarinet is drier.",
            "space",
            "fail",
            "fail",
            "different physical dimension",
        ),
        (
            "The clarinet enters earlier in B than in A.",
            "The clarinet enters later in B than in A.",
            "rhythm",
            "fail",
            "fail",
            "opposite direction",
        ),
        (
            "The clarinet enters earlier in A than in B.",
            "The clarinet enters later in B than in A.",
            "rhythm",
            "pass",
            "pass",
            "matching differs-claim",
        ),
        (
            "B is louder than A by +3 dB.",
            "B is louder than A by +15 dB.",
            "dynamics",
            "fail",
            "fail",
            "incompatible magnitude",
        ),
        (
            "B is louder than A by +3 dB.",
            "B is louder than A by +5 dB.",
            "dynamics",
            "pass",
            "pass",
            "matching differs-claim",
        ),
        (
            "Pitch shifted +10 cents",
            "Pitch shifted +90 cents",
            "pitch",
            "fail",
            "fail",
            "incompatible magnitude",
        ),
        (
            "Pitch shifted +1 st",
            "Pitch shifted +6 st",
            "pitch",
            "fail",
            "fail",
            "incompatible magnitude",
        ),
        (
            "Delayed +10 ms",
            "Delayed +120 ms",
            "rhythm",
            "fail",
            "fail",
            "incompatible magnitude",
        ),
        (
            "Shifted +5 Hz",
            "Shifted +80 Hz",
            "pitch",
            "fail",
            "fail",
            "incompatible magnitude",
        ),
        (
            "Level changed +6.0 dB",
            "B is louder than A.",
            "dynamics",
            "pass",
            "pass",
            "matching differs-claim",
        ),
        ("Level changed +6.0 dB", "B is quieter than A.", "dynamics", "fail", "fail", "opposite direction"),
        ("B is louder than A.", "Level changed -6.0 dB", "dynamics", "fail", "fail", "opposite direction"),
        (
            "B is louder than A.",
            "Level changed +6.0 dB",
            "dynamics",
            "pass",
            "pass",
            "matching differs-claim",
        ),
        ("Level changed +0.0 dB", "Level changed +0.0 dB", "dynamics", "n/a", "n/a", "direction unchecked"),
        (
            "Level changed +3 dB then -3 dB",
            "Level changed +3 dB",
            "dynamics",
            "n/a",
            "n/a",
            "direction unchecked",
        ),
        ("B is louder than A.", "B is not quieter than A.", "dynamics", "n/a", "n/a", "direction unchecked"),
        (
            "B is not louder than A.",
            "B is not louder than A.",
            "dynamics",
            "n/a",
            "n/a",
            "direction unchecked",
        ),
        ("B is not +6 dB", "B is +6 dB", "dynamics", "fail", "fail", "opposite direction"),
        ("B is not +6 dB", "B is not +6 dB", "dynamics", "n/a", "n/a", "direction unchecked"),
        ("Level changed +6 dB", "B is not louder than A.", "dynamics", "fail", "fail", "opposite direction"),
        ("B is not louder than A.", "Level changed +6 dB", "dynamics", "fail", "fail", "opposite direction"),
    ],
)
def test_apply_order_check_bilingual_compound_spatial_magnitude_and_denial(
    text1, text2, aspect, exp1, exp2, detail_sub
):
    def mk(cid: str, txt: str) -> evidence.Claim:
        return evidence.make_claim(
            id=cid,
            origin="model",
            text=txt,
            aspect=aspect,
            scale="phrase",
            loci=[Locus("A", 1.0, 2.0), Locus("B", 1.0, 2.0)],
            relation="differs",
            basis="audio",
            confidence="high",
        )

    f1, f2 = evidence.apply_order_check([mk("c0", text1)], [mk("k0", text2)])
    assert f1[0].checks[-1].result == exp1
    assert f2[0].checks[-1].result == exp2
    assert detail_sub in f1[0].checks[-1].detail


def test_apply_order_check_intra_run_contradiction_and_explicit_identity_no_flip():
    def mk(cid: str, txt: str, aspect: str = "dynamics", loci: list[Locus] | None = None) -> evidence.Claim:
        return evidence.make_claim(
            id=cid,
            origin="model",
            text=txt,
            aspect=aspect,
            scale="phrase",
            loci=loci or [Locus("A", 1.0, 2.0), Locus("B", 1.0, 2.0)],
            relation="differs",
            basis="audio",
            confidence="high",
        )

    # Contradiction hidden inside a group fails all three claims
    f1, f2 = evidence.apply_order_check(
        [mk("c0", "B is louder than A.")],
        [mk("k0", "B is louder than A."), mk("k1", "B is quieter than A.")],
    )
    assert f1[0].checks[-1].result == "fail"
    assert f2[0].checks[-1].result == "fail"
    assert f2[1].checks[-1].result == "fail"

    # Intra-run magnitude contradiction fails all claims
    fm1, fm2 = evidence.apply_order_check(
        [mk("c0", "B is louder than A by +3 dB.")],
        [mk("k0", "B is louder than A by +3 dB."), mk("k1", "B is louder than A by +15 dB.")],
    )
    assert fm1[0].checks[-1].result == "fail"
    assert fm2[0].checks[-1].result == "fail"
    assert fm2[1].checks[-1].result == "fail"

    # Real-identity "Audio present only in B" is not flipped by second_inverted=True
    tail_a = mk("m0", "Audio present only in B (5.00-5.50 s).", "form", [Locus("B", 5.0, 5.5)])
    tail_b = mk("mk0", "Audio present only in B (5.00-5.50 s).", "form", [Locus("B", 5.0, 5.5)])
    tf1, tf2 = evidence.apply_order_check([tail_a], [tail_b], second_inverted=True)
    assert tf1[0].checks[-1].result == "pass"
    assert tf2[0].checks[-1].result == "pass"

    # Extract text dimensions merges compatible assertion + denial cleanly
    dims, amb = evidence.extract_text_dimensions(
        "gentle gradual swell onset without a hard strike", include_absolute=True
    )
    assert dims == {"attack": (-1, False)}
    assert amb == frozenset()
    dims_amb, amb2 = evidence.extract_text_dimensions("B gets louder then quieter")
    assert dims_amb == {} and "loudness" in amb2


def test_apply_measurement_order_check_owner_timebase_and_signed_metrics():
    def mk(
        cid: str,
        txt: str,
        aspect: str,
        loci: list[Locus],
        relation: str | None = "differs",
    ) -> evidence.Claim:
        return evidence.make_claim(
            id=cid,
            origin="measurement",
            text=txt,
            aspect=aspect,
            scale="event",
            loci=loci,
            relation=relation,
            basis="audio",
            confidence="high",
        )

    # 1. B-only tail matches in A->B and B->A without flipping owner
    c_tail = mk("m0", "Audio present only in B (5.00-5.50 s).", "form", [Locus("B", 5.0, 5.5)])
    k_tail = mk("mk0", "Audio present only in B (5.00-5.50 s).", "form", [Locus("B", 5.0, 5.5)])
    d_tail_b = {
        "aspect": "form",
        "change_kind": "duration-tail",
        "metrics": {"only_in": "B", "position": "tail", "time_base": "B"},
    }
    f1, f2 = evidence.apply_measurement_order_check(
        [c_tail],
        [k_tail],
        first_diagnoses={"m0": d_tail_b},
        second_diagnoses={"mk0": d_tail_b},
    )
    assert f1[0].checks[-1].result == "pass"
    assert f2[0].checks[-1].result == "pass"

    # 2. A-only head matches when both refer to owner A at head (with change_kind fallback for position)
    c_head = mk("m0", "Audio present only in A (0.00-0.50 s).", "form", [Locus("A", 0.0, 0.5)])
    k_head = mk("mk0", "Audio present only in A (0.00-0.50 s).", "form", [Locus("A", 0.0, 0.5)])
    d_head_a = {"aspect": "form", "change_kind": "duration-head", "metrics": {"only_in": "A"}}
    hf1, hf2 = evidence.apply_measurement_order_check(
        [c_head],
        [k_head],
        first_diagnoses={"m0": d_head_a},
        second_diagnoses={"mk0": d_head_a},
    )
    assert hf1[0].checks[-1].result == "pass"
    assert hf2[0].checks[-1].result == "pass"

    # 3. Negative: opposite owner at same position fails; head vs tail fails; only_in vs shared fails
    c_tail_a = mk("mk0", "Audio present only in A (5.00-5.50 s).", "form", [Locus("A", 5.0, 5.5)])
    d_tail_a = {"aspect": "form", "change_kind": "duration-tail", "metrics": {"only_in": "A"}}
    of1, of2 = evidence.apply_measurement_order_check(
        [c_tail],
        [c_tail_a],
        first_diagnoses={"m0": d_tail_b},
        second_diagnoses={"mk0": d_tail_a},
    )
    assert of1[0].checks[-1].result == "fail" and "opposite direction" in of1[0].checks[-1].detail
    assert of2[0].checks[-1].result == "fail"

    c_head_b = mk("mk0", "Audio present only in B (0.00-0.50 s).", "form", [Locus("B", 0.0, 0.5)])
    d_head_b = {"aspect": "form", "change_kind": "duration-head", "metrics": {"only_in": "B"}}
    ht1, _ = evidence.apply_measurement_order_check(
        [c_tail],
        [c_head_b],
        first_diagnoses={"m0": d_tail_b},
        second_diagnoses={"mk0": d_head_b},
    )
    assert ht1[0].checks[-1].result == "fail"

    shared_c = mk("mk0", "Change", "form", [Locus("A", 5.0, 5.5), Locus("B", 5.0, 5.5)])
    sh1, _ = evidence.apply_measurement_order_check(
        [c_tail],
        [shared_c],
        first_diagnoses={"m0": d_tail_b},
        second_diagnoses={"mk0": {"aspect": "form", "change_kind": "content"}},
    )
    assert sh1[0].checks[-1].result == "fail"

    # 4. Signed metrics across all change kinds: reversed sign passes, same sign fails
    loci_ab = [Locus("A", 1.0, 2.0), Locus("B", 1.0, 2.0)]
    loci_ba = [Locus("B", 1.0, 2.0), Locus("A", 1.0, 2.0)]
    signed_cases = [
        ("dynamics", "dynamics", {"dl_mean": 6.0}, {"dl_mean": -6.0}, {"dl_mean": 6.0}),
        ("dynamics", "dynamics", {"rms_db": 5.0}, {"rms_db": -5.0}, {"rms_db": 5.0}),
        ("dynamics", "balance", {"rms_db": 4.0}, {"rms_db": -4.0}, {"rms_db": 4.0}),
        ("pitch", "pitch", {"pitch_cents": 50.0}, {"pitch_cents": -50.0}, {"pitch_cents": 50.0}),
        ("timbre", "resonance", {"peak_ddb": 8.0, "rms_db": 1.0}, {"peak_ddb": -8.0}, {"peak_ddb": 8.0}),
        ("timbre", "resonance", {"peak_ddb": 0.1, "rms_db": 3.0}, {"rms_db": -3.0}, {"rms_db": 3.0}),
        ("articulation", "attack", {"rise_diff_db": 4.0}, {"rise_diff_db": -4.0}, {"rise_diff_db": 4.0}),
        ("articulation", "articulation", {"rms_db": -3.0}, {"rms_db": 3.0}, {"rms_db": -3.0}),
    ]
    for aspect, kind, m_fwd, m_rev_ok, m_rev_bad in signed_cases:
        c1 = mk("m0", f"{kind} fwd", aspect, loci_ab)
        c2 = mk("mk0", f"{kind} rev", aspect, loci_ba)
        ok1, ok2 = evidence.apply_measurement_order_check(
            [c1],
            [c2],
            first_diagnoses={"m0": {"aspect": aspect, "change_kind": kind, "metrics": m_fwd}},
            second_diagnoses={"mk0": {"aspect": aspect, "change_kind": kind, "metrics": m_rev_ok}},
        )
        assert ok1[0].checks[-1].result == "pass", (aspect, kind)
        assert ok2[0].checks[-1].result == "pass", (aspect, kind)
        bad1, _ = evidence.apply_measurement_order_check(
            [c1],
            [c2],
            first_diagnoses={"m0": {"aspect": aspect, "change_kind": kind, "metrics": m_fwd}},
            second_diagnoses={"mk0": {"aspect": aspect, "change_kind": kind, "metrics": m_rev_bad}},
        )
        assert bad1[0].checks[-1].result == "fail", (aspect, kind)

    # 5. entry <-> mute, time-varying-dynamics, channel-layout, fused orig_aspect, unsigned, non-differs
    e1, e2 = evidence.apply_measurement_order_check(
        [mk("m0", "Voice entered", "texture", loci_ab)],
        [mk("mk0", "Voice muted", "texture", loci_ba)],
        first_diagnoses={"m0": {"aspect": "texture", "change_kind": "entry"}},
        second_diagnoses={"mk0": {"aspect": "texture", "change_kind": "mute"}},
    )
    assert e1[0].checks[-1].result == "pass" and e2[0].checks[-1].result == "pass"

    tv_ok, _ = evidence.apply_measurement_order_check(
        [mk("m0", "TV", "dynamics", loci_ab)],
        [mk("mk0", "TV", "dynamics", loci_ba)],
        first_diagnoses={
            "m0": {
                "aspect": "dynamics",
                "change_kind": "time-varying-dynamics",
                "metrics": {"rms_db_min": -2.0, "rms_db_max": 5.0},
            }
        },
        second_diagnoses={
            "mk0": {
                "aspect": "dynamics",
                "change_kind": "time-varying-dynamics",
                "metrics": {"rms_db_min": -5.0, "rms_db_max": 2.0},
            }
        },
    )
    assert tv_ok[0].checks[-1].result == "pass"
    tv_bad, _ = evidence.apply_measurement_order_check(
        [mk("m0", "TV", "dynamics", loci_ab)],
        [mk("mk0", "TV", "dynamics", loci_ba)],
        first_diagnoses={
            "m0": {
                "aspect": "dynamics",
                "change_kind": "time-varying-dynamics",
                "metrics": {"rms_db_min": 2.0, "rms_db_max": 5.0},
            }
        },
        second_diagnoses={
            "mk0": {
                "aspect": "dynamics",
                "change_kind": "time-varying-dynamics",
                "metrics": {"rms_db_min": 2.0, "rms_db_max": 5.0},
            }
        },
    )
    assert tv_bad[0].checks[-1].result == "fail"

    cl_ok, _ = evidence.apply_measurement_order_check(
        [mk("m0", "layout", "space", loci_ab)],
        [mk("mk0", "layout", "space", loci_ba)],
        first_diagnoses={
            "m0": {
                "aspect": "space",
                "change_kind": "channel-layout",
                "metrics": {"extra_channel_owner": "B"},
            }
        },
        second_diagnoses={
            "mk0": {
                "aspect": "space",
                "change_kind": "channel-layout",
                "metrics": {"extra_channel_owner": "A"},
            }
        },
    )
    assert cl_ok[0].checks[-1].result == "pass"
    cl_bad, _ = evidence.apply_measurement_order_check(
        [mk("m0", "layout", "space", loci_ab)],
        [mk("mk0", "layout", "space", loci_ba)],
        first_diagnoses={
            "m0": {
                "aspect": "space",
                "change_kind": "channel-layout",
                "metrics": {"extra_channel_owner": "B"},
            }
        },
        second_diagnoses={
            "mk0": {
                "aspect": "space",
                "change_kind": "channel-layout",
                "metrics": {"extra_channel_owner": "B"},
            }
        },
    )
    assert cl_bad[0].checks[-1].result == "fail"

    # Different physical dimension when aspect matches via orig_aspect -> fail
    dd1, _ = evidence.apply_measurement_order_check(
        [mk("m0", "fused", "dynamics", loci_ab)],
        [mk("mk0", "rev", "articulation", loci_ba)],
        first_diagnoses={
            "m0": {"aspect": "articulation", "change_kind": "balance", "metrics": {"rms_db": 4.0}}
        },
        second_diagnoses={
            "mk0": {"aspect": "articulation", "change_kind": "attack", "metrics": {"rise_diff_db": -4.0}}
        },
    )
    assert dd1[0].checks[-1].result == "fail" and "different physical dimension" in dd1[0].checks[-1].detail

    # Unsigned timing diagnosis -> n/a; non-differs claim untouched
    u_na, _ = evidence.apply_measurement_order_check(
        [
            mk("m0", "Timing shift (~50 ms)", "rhythm", loci_ab),
            mk("m1", "Same", "rhythm", loci_ab, relation="unchanged"),
        ],
        [mk("mk0", "Timing shift (~50 ms)", "rhythm", loci_ba)],
        first_diagnoses={"m0": {"aspect": "rhythm", "change_kind": "timing"}},
        second_diagnoses={"mk0": {"aspect": "rhythm", "change_kind": "timing"}},
    )
    assert u_na[0].checks[-1].result == "n/a"
    assert u_na[1].checks == ()


@pytest.mark.parametrize(
    ("text", "include_abs", "expected"),
    [
        ("sharper attack in B", False, {"attack": (1, False)}),
        ("softer attack in B", False, {"attack": (-1, False)}),
        ("more staccato in B", False, {"articulation_length": (1, False)}),
        ("more legato in B", False, {"articulation_length": (-1, False)}),
        ("more prominent in B", False, {"loudness": (1, False)}),
        ("lower level in B", False, {"loudness": (-1, False)}),
        ("B is higher pitch than A", False, {"pitch": (1, False)}),
        ("B is lower pitch than A", False, {"pitch": (-1, False)}),
        ("B is brighter than A", False, {"brightness": (1, False)}),
        ("B is darker than A", False, {"brightness": (-1, False)}),
        ("resonance boost in B", False, {"resonance": (1, False)}),
        ("resonance cut in B", False, {"resonance": (-1, False)}),
        ("B is faster than A", False, {"tempo": (1, False)}),
        ("B is slower than A", False, {"tempo": (-1, False)}),
        ("B enters earlier than A", False, {"timing": (1, False)}),
        ("B enters later than A", False, {"timing": (-1, False)}),
        ("B is wider than A", False, {"stereo_width": (1, False)}),
        ("B is narrower than A", False, {"stereo_width": (-1, False)}),
        ("B is panned right", False, {"pan": (1, False)}),
        ("B is panned left", False, {"pan": (-1, False)}),
        ("B is wetter than A", False, {"reverb": (1, False)}),
        ("B is drier than A", False, {"reverb": (-1, False)}),
        ("Voice added in B", False, {"presence": (1, False)}),
        ("Voice removed in B", False, {"presence": (-1, False)}),
        ("hard strike onset", True, {"attack": (1, False)}),
        ("gentle swell onset", True, {"attack": (-1, False)}),
        ("loud foreground melody", True, {"loudness": (1, False)}),
        ("quiet subdued melody", True, {"loudness": (-1, False)}),
        ("bright crisp tone", True, {"brightness": (1, False)}),
        ("dark muffled tone", True, {"brightness": (-1, False)}),
        ("staccato articulation", True, {"articulation_length": (1, False)}),
        ("legato articulation", True, {"articulation_length": (-1, False)}),
        ("on the right channel", True, {"pan": (1, False)}),
        ("on the left channel", True, {"pan": (-1, False)}),
        ("wet reverberant hall", True, {"reverb": (1, False)}),
        ("dry close sound", True, {"reverb": (-1, False)}),
    ],
)
def test_extract_text_dimensions_all_physical_axes(text, include_abs, expected):
    dims, amb = evidence.extract_text_dimensions(text, include_absolute=include_abs)
    assert dims == expected
    assert amb == frozenset()


def test_order_and_measurement_boundaries_for_mutation_coverage():
    def mk(
        cid: str,
        txt: str,
        aspect: str = "dynamics",
        loci: list[Locus] | None = None,
        origin: str = "model",
        relation: str | None = "differs",
    ) -> evidence.Claim:
        return evidence.make_claim(
            id=cid,
            origin=origin,
            text=txt,
            aspect=aspect,
            scale="event",
            loci=loci or [Locus("A", 1.0, 2.0), Locus("B", 1.0, 2.0)],
            relation=relation,
            basis="audio",
            confidence="high",
        )

    # Exact magnitude tolerance boundaries per unit (db:3, cents:25, st:1, ms:30, hz:20) and 0.5*max rule
    assert evidence._magnitudes_compatible("db", 3.0, 6.0) is True
    assert evidence._magnitudes_compatible("db", 3.0, 6.1) is False
    assert evidence._magnitudes_compatible("db", 10.0, 15.0) is True
    assert evidence._magnitudes_compatible("db", 10.0, 21.0) is False
    assert evidence._magnitudes_compatible("cents", 10.0, 35.0) is True
    assert evidence._magnitudes_compatible("cents", 10.0, 36.0) is False
    assert evidence._magnitudes_compatible("st", 1.0, 2.0) is True
    assert evidence._magnitudes_compatible("st", 1.0, 2.2) is False
    assert evidence._magnitudes_compatible("ms", 10.0, 40.0) is True
    assert evidence._magnitudes_compatible("ms", 10.0, 41.0) is False
    assert evidence._magnitudes_compatible("hz", 10.0, 30.0) is True
    assert evidence._magnitudes_compatible("hz", 10.0, 31.0) is False

    # Singular cent + cross-links for cents/st/ms/hz + negative delta sign checks
    for t1, t2, asp, exp in (
        ("Pitch shifted +1 cent", "Pitch shifted +10 cents", "pitch", "pass"),
        ("Pitch shifted -20 cents", "Pitch shifted -25 cents", "pitch", "pass"),
        ("Pitch shifted -20 cents", "Pitch shifted +20 cents", "pitch", "fail"),
        ("Pitch shifted +20 cents", "B is higher pitch than A", "pitch", "pass"),
        ("Pitch shifted -20 cents", "B is lower pitch than A", "pitch", "pass"),
        ("Pitch shifted -20 cents", "B is higher pitch than A", "pitch", "fail"),
        ("Timing offset +10 ms", "B enters earlier than A", "rhythm", "pass"),
        ("Timing offset -10 ms", "B enters later than A", "rhythm", "pass"),
        ("B is not +6 dB", "B is -6 dB", "dynamics", "n/a"),
        ("B is +6 dB", "B is not -6 dB", "dynamics", "n/a"),
        ("Level changed -6 dB", "B is quieter than A", "dynamics", "pass"),
        ("Level changed -6 dB", "B is not quieter than A", "dynamics", "fail"),
        ("B is not quieter than A", "Level changed -6 dB", "dynamics", "fail"),
        ("B is not louder than A", "Level changed -6 dB", "dynamics", "n/a"),
        ("Level changed +3 dB; not +3 dB", "Level changed +3 dB", "dynamics", "n/a"),
    ):
        r1, r2 = evidence.apply_order_check([mk("c0", t1, asp)], [mk("k0", t2, asp)])
        assert r1[0].checks[-1].result == exp, (t1, t2)
        assert r2[0].checks[-1].result == exp, (t1, t2)

    # Exact detail messages on magnitude & physical-dimension failures
    m_f1, _ = evidence.apply_order_check(
        [mk("c0", "B is louder than A by +3 dB.")], [mk("k0", "B is louder than A by +15 dB.")]
    )
    assert m_f1[0].checks[-1].detail == "counterbalanced run states incompatible magnitude"
    d_f1, _ = evidence.apply_order_check(
        [mk("c0", "In B panned left.", "space")], [mk("k0", "In B drier.", "space")]
    )
    assert d_f1[0].checks[-1].detail == "counterbalanced run describes a different physical dimension"

    # apply_measurement_order_check: non-reversed second_pair, missing diag fallback, non-differs in second
    loci_ab = [Locus("A", 1.0, 2.0), Locus("B", 1.0, 2.0)]
    same_pair_1, same_pair_2 = evidence.apply_measurement_order_check(
        [mk("m0", "Uniform loudness (+6.0 dB louder)", "dynamics", loci_ab, origin="measurement")],
        [
            mk("mk0", "Uniform loudness (+6.0 dB louder)", "dynamics", loci_ab, origin="measurement"),
            mk("mk1", "Unchanged", "dynamics", loci_ab, origin="measurement", relation="unchanged"),
        ],
        first_diagnoses={
            "m0": {"aspect": "dynamics", "change_kind": "dynamics", "metrics": {"dl_mean": 6.0}}
        },
        second_diagnoses={
            "mk0": {"aspect": "dynamics", "change_kind": "dynamics", "metrics": {"dl_mean": 6.0}}
        },
        first_pair=("A", "B"),
        second_pair=("A", "B"),
    )
    assert same_pair_1[0].checks[-1].result == "pass"
    assert same_pair_2[0].checks[-1].result == "pass"
    assert same_pair_2[1].checks == ()

    # Fallback when diagnosis dict missing uses flipped text semantics
    fb1, fb2 = evidence.apply_measurement_order_check(
        [mk("m0", "Uniform (+6.0 dB louder)", "dynamics", loci_ab, origin="measurement")],
        [mk("mk0", "Uniform (-6.0 dB quieter)", "dynamics", loci_ab, origin="measurement")],
        first_diagnoses={},
        second_diagnoses={},
    )
    assert fb1[0].checks[-1].result == "pass" and fb2[0].checks[-1].result == "pass"

    # Non-overlapping loci fail in measurement order check
    no_ov, _ = evidence.apply_measurement_order_check(
        [mk("m0", "Loud", "dynamics", [Locus("A", 0.0, 1.0)], origin="measurement")],
        [mk("mk0", "Quiet", "dynamics", [Locus("A", 8.0, 9.0)], origin="measurement")],
        first_diagnoses={
            "m0": {"aspect": "dynamics", "change_kind": "dynamics", "metrics": {"dl_mean": 6.0}}
        },
        second_diagnoses={
            "mk0": {"aspect": "dynamics", "change_kind": "dynamics", "metrics": {"dl_mean": -6.0}}
        },
    )
    assert no_ov[0].checks[-1].result == "fail"
    assert no_ov[0].checks[-1].detail == "no matching differs-claim in counterbalanced run"

    # time-varying-dynamics strictly negative vs strictly positive fails
    tv_f, _ = evidence.apply_measurement_order_check(
        [mk("m0", "TV", "dynamics", loci_ab, origin="measurement")],
        [mk("mk0", "TV", "dynamics", loci_ab, origin="measurement")],
        first_diagnoses={
            "m0": {
                "aspect": "dynamics",
                "change_kind": "time-varying-dynamics",
                "metrics": {"rms_db_min": -5.0, "rms_db_max": -2.0},
            }
        },
        second_diagnoses={
            "mk0": {
                "aspect": "dynamics",
                "change_kind": "time-varying-dynamics",
                "metrics": {"rms_db_min": -5.0, "rms_db_max": -2.0},
            }
        },
    )
    assert tv_f[0].checks[-1].result == "fail"

    # apply_atomic_checks exact boundary thresholds (support=0.35, sym=0.25, ctx_margin=0.20, 0.78, 0.50)
    c_b = mk("c0", "steady", "dynamics", [Locus("A", 0.0, 1.0)], relation=None)
    b_hi, _ = evidence.apply_atomic_checks([c_b], {"c0": {"p_audio": 0.78, "p_swap": 0.53}})
    assert b_hi[0].confidence == "high"
    assert b_hi[0].checks[-1].result == "pass"
    assert b_hi[0].checks[-1].detail == "decision-1 p_audio=0.78, swap=0.53, |delta|=0.25"
    b_med, _ = evidence.apply_atomic_checks([c_b], {"c0": {"p_audio": 0.50, "p_swap": 0.24}})
    assert b_med[0].confidence == "low" and b_med[0].checks[-1].result == "fail"
    b_low, _ = evidence.apply_atomic_checks([c_b], {"c0": {"p_audio": 0.35, "p_text_only": 0.90}})
    assert b_low[0].basis == "audio" and b_low[0].confidence == "low"
    assert b_low[0].checks[0].detail == "audio support retained (audio=0.35, text=0.90)"
    b_ctx, notes_b = evidence.apply_atomic_checks([c_b], {"c0": {"p_audio": 0.34, "p_text_only": 0.54}})
    assert b_ctx[0].basis == "context"
    assert b_ctx[0].checks[0].detail == "context-only support (audio=0.34, text=0.54)"
    assert notes_b == ("c0: basis downgraded to context (audio=0.34, text=0.54)",)
    b_noctx, _ = evidence.apply_atomic_checks([c_b], {"c0": {"p_audio": 0.34, "p_text_only": 0.53}})
    assert b_noctx[0].basis == "audio"
