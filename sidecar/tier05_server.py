"""Standalone Commercial-Safe Tier 0.5 Neural-Symbolic HTTP Sidecar Server.

Runs strictly OUTSIDE `src/agent_listening/` in `tier05-venv` (Apache-2.0 Dettato + MIT Beat This!).
Exposes:
  GET  /health      -> server metadata, engine version, license tier, CRC calibration hash
  POST /v1/analyze  -> culture-neutral physical/event measurements + pilot-calibrated CRC choice posterior

Usage:
  ~/.cache/agent-listening-eval/tier05-venv/bin/python sidecar/tier05_server.py --port 8765
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from tier05_engine import ENGINE_VERSION, LICENSE_TAG, Tier05Engine, _softmax

DEFAULT_CRC_CONFIG: dict[str, Any] = {
    "calibration_source": "default_uncalibrated_conservative",
    "crc_alpha": 0.10,
    "temperatures": {
        "pitch_contour": 1.0,
        "pulse": 1.0,
        "tuning_grid": 1.0,
        "voice_count": 1.0,
        "register_extreme": 1.0,
        "articulation": 1.0,
        "entry_order": 1.0,
        "texture": 1.0,
        "motif_return": 1.0,
    },
    "thresholds": {
        "pitch_contour": {"min_confidence": 0.72, "min_margin": 0.35},
        "pulse": {"min_confidence": 0.72, "min_margin": 0.35},
        "tuning_grid": {"min_confidence": 0.72, "min_margin": 0.35},
        "voice_count": {"min_confidence": 0.65, "min_margin": 0.28},
        "register_extreme": {"min_confidence": 0.72, "min_margin": 0.35},
        "articulation": {"min_confidence": 0.72, "min_margin": 0.35},
        "entry_order": {"min_confidence": 0.70, "min_margin": 0.30},
        "texture": {"min_confidence": 0.70, "min_margin": 0.30},
        "motif_return": {"min_confidence": 0.68, "min_margin": 0.28},
    },
}

_OPT_RE = re.compile(r"\b([A-D])\.\s+")
_CLOCK_RE = re.compile(r"\b(\d+):(\d{2})\b")
_NUM_RE = re.compile(r"\b(\d+)\b")


def _parse_options(question: str) -> tuple[str, dict[str, str]] | None:
    ms = list(_OPT_RE.finditer(question))
    if len(ms) < 2:
        return None
    stem = question[: ms[0].start()].strip()
    opts: dict[str, str] = {}
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(question)
        txt = question[m.end() : end].strip()
        if txt:
            opts[m.group(1)] = txt
    return (stem, opts) if len(opts) >= 2 else None


def _match_option_letter(opts: Mapping[str, str], keywords: tuple[str, ...]) -> str | None:
    for letter, text in sorted(opts.items()):
        low = text.lower()
        if any(k in low for k in keywords):
            return letter
    return None


def _clock_to_s(text: str) -> float | None:
    m = _CLOCK_RE.search(text)
    if not m:
        return None
    return float(int(m.group(1)) * 60 + int(m.group(2)))


def _build_choice_decision(
    question: str,
    phys: Mapping[str, Any],
    crc_cfg: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Map strictly culture-neutral Tier 0.5 physical measurements to calibrated choice probabilities."""
    parsed = _parse_options(question)
    if parsed is None:
        return None
    stem, opts = parsed
    q_low = question.lower()
    s_low = stem.lower()
    temps = crc_cfg.get("temperatures") or {}
    thrs = crc_cfg.get("thresholds") or {}

    def _pack(
        family: str,
        aspect: str,
        logits_map: dict[str, float],
        detail: str,
    ) -> dict[str, Any]:
        keys = sorted(k for k in opts if k in logits_map)
        t = float(temps.get(family, 1.0))
        vec = np.array([logits_map[k] for k in keys], dtype=np.float64)
        probs = _softmax(vec, temp=t)
        pmap = {k: round(float(probs[i]), 4) for i, k in enumerate(keys)}
        t_cfg = thrs.get(family) or {"min_confidence": 0.72, "min_margin": 0.35}
        return {
            "task_family": family,
            "aspect": aspect,
            "probs": pmap,
            "min_confidence": float(t_cfg.get("min_confidence", 0.72)),
            "min_margin": float(t_cfg.get("min_margin", 0.35)),
            "crc_alpha": float(crc_cfg.get("crc_alpha", 0.10)),
            "detail": detail,
        }

    if "pitch contour" in s_low or ("arch" in q_low and "ascending" in q_low and "descending" in q_low):
        pc = phys.get("pitch_contour") or {}
        if pc.get("available") and isinstance(pc.get("contour_logits"), Mapping):
            raw_l = pc["contour_logits"]
            lmap: dict[str, float] = {}
            for k, txt in opts.items():
                tl = txt.lower()
                if "inverted" in tl:
                    lmap[k] = float(raw_l.get("B", 0.0)) * 4.5
                elif "arch" in tl:
                    lmap[k] = float(raw_l.get("A", 0.0)) * 4.5
                elif "ascend" in tl or "rises" in tl:
                    lmap[k] = float(raw_l.get("C", 0.0)) * 4.5
                elif "descend" in tl or "falls" in tl:
                    lmap[k] = float(raw_l.get("D", 0.0)) * 4.5
            if len(lmap) == len(opts):
                return _pack(
                    "pitch_contour",
                    "pitch",
                    lmap,
                    (
                        f"Measured note pitch trajectory ({pc.get('start_hz')} Hz -> {pc.get('end_hz')} Hz, "
                        f"net {pc.get('net_delta_cents')} cents, span {pc.get('span_cents')} cents)."
                    ),
                )

    if "steady" in s_low and "pulse" in s_low and len(opts) == 2:
        bt = phys.get("beats") or {}
        if bt.get("available"):
            score = float(bt.get("pulse_regularity_score") or 0.5)
            yes_k = _match_option_letter(opts, ("yes", "steady"))
            no_k = _match_option_letter(opts, ("no", "free"))
            if yes_k and no_k and yes_k != no_k:
                # Calibrated center around 0.52 (steady pulse > 0.65, free rhythm < 0.40)
                logit_yes = (score - 0.52) * 8.0
                return _pack(
                    "pulse",
                    "rhythm",
                    {yes_k: logit_yes, no_k: -logit_yes},
                    (
                        f"DBN-free beat tracker pulse regularity={score:.3f} "
                        f"(p98={bt.get('beat_prob_p98')}, autocorr={bt.get('autocorr_periodicity')}, "
                        f"ioi_cv={bt.get('ioi_cv')})."
                    ),
                )

    if ("tuning" in s_low or "equal temperament" in s_low) and len(opts) == 2:
        tp = phys.get("tuning_physics") or {}
        if tp.get("available") and tp.get("circular_resultant_r") is not None:
            r_val = float(tp["circular_resultant_r"])
            med_dev = float(tp.get("median_grid_dev_cents") or 25.0)
            yes_k = _match_option_letter(opts, ("yes", "compatible"))
            no_k = _match_option_letter(opts, ("no", "different"))
            if yes_k and no_k and yes_k != no_k:
                # 12-TET: high R (>0.55), low dev (<14c); Slendro/Pelog: R < 0.40, dev > 18c
                logit_yes = (r_val - 0.46) * 8.0 + (16.5 - med_dev) * 0.25
                return _pack(
                    "tuning_grid",
                    "tuning",
                    {yes_k: logit_yes, no_k: -logit_yes},
                    (
                        f"Continuous spectral peak 100-cent grid resultant R={r_val:.3f}, "
                        f"median grid deviation={med_dev:.1f} cents "
                        f"(ref offset {tp.get('ref_offset_cents')} c)."
                    ),
                )

    if "how many" in s_low and ("instrument" in s_low or "voice" in s_low) and "theme" not in s_low:
        poly = phys.get("polyphony") or {}
        if poly.get("available"):
            est = float(
                poly.get("p95_concurrent") if "fullest" in s_low else poly.get("p90_concurrent") or 0.0
            )
            lmap = {}
            for k, txt in opts.items():
                m = _NUM_RE.search(txt)
                if m:
                    val = float(int(m.group(1)))
                    lmap[k] = -3.0 * abs(val - est)
            if len(lmap) == len(opts):
                return _pack(
                    "voice_count",
                    "texture",
                    lmap,
                    (
                        f"Measured concurrent polyphonic event count p90={poly.get('p90_concurrent')}, "
                        f"p95={poly.get('p95_concurrent')}, max={poly.get('max_concurrent')}."
                    ),
                )

    if ("highest line" in s_low or "lowest line" in s_low) and "instrument" in s_low:
        poly = phys.get("polyphony") or {}
        tracks = poly.get("tracks") or []
        if poly.get("available") and tracks:
            want_high = "highest" in s_low
            target_tr = tracks[0] if want_high else tracks[-1]
            t_name = str(target_tr.get("track_name") or "").lower()
            t_hz = float(target_tr.get("median_pitch_hz") or 0.0)
            aliases: dict[str, tuple[str, ...]] = {
                "violin": ("violin", "fiddle", "string"),
                "clarinet": ("clarinet",),
                "saxophone": ("sax", "reed"),
                "bassoon": ("bassoon", "cello", "contrabass", "bass"),
            }
            lmap = {}
            matched_any = False
            for k, txt in opts.items():
                tl = txt.lower().strip()
                hit = tl in t_name or any(a in t_name for a in aliases.get(tl, (tl,)))
                if hit:
                    matched_any = True
                lmap[k] = 3.2 if hit else 0.0
            if matched_any and len(lmap) == len(opts):
                return _pack(
                    "register_extreme",
                    "voice",
                    lmap,
                    (
                        f"Extreme register track '{target_tr.get('track_name')}' measured at "
                        f"median {t_hz:.1f} Hz ({target_tr.get('note_count')} notes)."
                    ),
                )

    if ("shorter" in s_low or "detached" in s_low or "staccato" in s_low) and "which" in s_low:
        poly = phys.get("polyphony") or {}
        rv = poly.get("pitch_rank_voices") or []
        if poly.get("available") and len(rv) >= 4 and len(opts) == 4:
            inst_reg_rank = {
                "violin": 0,
                "flute": 0,
                "soprano": 0,
                "clarinet": 1,
                "oboe": 1,
                "alto": 1,
                "saxophone": 2,
                "sax": 2,
                "viola": 2,
                "tenor": 2,
                "bassoon": 3,
                "cello": 3,
                "bass": 3,
            }
            lmap = {}
            for k, txt in opts.items():
                tl = txt.lower().strip()
                rk = next((r for nm, r in inst_reg_rank.items() if nm in tl), None)
                if rk is not None and rk < len(rv) and rv[rk].get("median_duty_cycle") is not None:
                    duty = float(rv[rk]["median_duty_cycle"])
                    lmap[k] = -7.0 * duty
            if len(lmap) == len(opts):
                d_str = ", ".join(f"v{i}={rv[i].get('median_duty_cycle')}" for i in range(4))
                return _pack(
                    "articulation",
                    "articulation",
                    lmap,
                    f"Measured per-register note duty cycles (duration/IOI) on lossless PCM: {d_str}.",
                )

    if "register order" in s_low and "entries" in s_low:
        poly = phys.get("polyphony") or {}
        order = poly.get("register_entry_order") or []
        spread = float(poly.get("entry_spread_s") or 0.0)
        if poly.get("available") and len(order) == 3:
            seq_str = ", ".join({"mid": "middle", "high": "high", "low": "low"}.get(x, x) for x in order)
            lmap = {}
            for k, txt in opts.items():
                tl = txt.lower()
                if spread < 1.0 and "together" in tl:
                    lmap[k] = 2.8
                elif spread >= 1.0 and seq_str in tl:
                    lmap[k] = 2.6
                else:
                    lmap[k] = 0.0
            if max(lmap.values(), default=0.0) > 0.0:
                return _pack(
                    "entry_order",
                    "texture",
                    lmap,
                    (
                        f"Measured register entry timestamps "
                        f"{poly.get('register_entries_s')} (spread {spread:.2f}s)."
                    ),
                )

    if "texture" in s_low and "counterpoint" in q_low:
        poly = phys.get("polyphony") or {}
        if poly.get("available"):
            p90 = float(poly.get("p90_concurrent") or 0.0)
            spread = float(poly.get("entry_spread_s") or 0.0)
            imit_k = _match_option_letter(opts, ("imitative", "counterpoint"))
            mono_k = _match_option_letter(opts, ("unaccompanied", "single"))
            if imit_k and p90 >= 1.8 and spread >= 1.5:
                lmap = {k: (2.6 if k == imit_k else 0.0) for k in opts}
                return _pack(
                    "texture",
                    "texture",
                    lmap,
                    f"Staggered multi-voice entries (spread {spread:.2f}s, p90 concurrent={p90:.1f} voices).",
                )
            if mono_k and p90 <= 1.2:
                lmap = {k: (2.6 if k == mono_k else 0.0) for k in opts}
                return _pack(
                    "texture",
                    "texture",
                    lmap,
                    f"Monophonic event stream (p90 concurrent={p90:.1f}).",
                )

    mr = phys.get("motif_recurrence") or {}
    if mr.get("available"):
        rets = mr.get("motif_returns") or []
        non_open = [r for r in rets if r.get("transform") != "opening"]
        if "when does" in s_low and ("theme" in s_low or "return" in s_low or "come back" in s_low):
            first_ret = float(non_open[0]["start_s"]) if non_open else None
            lmap = {}
            for k, txt in opts.items():
                t_opt = _clock_to_s(txt)
                if t_opt is not None:
                    lmap[k] = (-0.25 * abs(first_ret - t_opt)) if first_ret is not None else -3.0
                elif "never" in txt.lower():
                    lmap[k] = 2.0 if first_ret is None else -3.0
            if len(lmap) == len(opts):
                return _pack(
                    "motif_return",
                    "form",
                    lmap,
                    (
                        f"Opening pitch-contour self-similarity first return at {first_ret}s "
                        f"(total {len(rets)})."
                    ),
                )
        if ("how is it changed" in s_low or "inverted" in q_low) and _CLOCK_RE.search(stem):
            t_q = _clock_to_s(stem)
            if t_q is not None and rets:
                nearest = min(rets, key=lambda r: abs(float(r["start_s"]) - t_q))
                if abs(float(nearest["start_s"]) - t_q) <= 12.0:
                    tf = str(nearest.get("transform") or "")
                    lmap = {}
                    for k, txt in opts.items():
                        tl = txt.lower()
                        if tf == "inverted" and "invert" in tl:
                            lmap[k] = 3.5 * float(nearest.get("inverted_corr") or 0.8)
                        elif (tf == "transposed" and "transpos" in tl) or (
                            tf == "unchanged" and "unchanged" in tl
                        ):
                            lmap[k] = 3.5 * float(nearest.get("normal_corr") or 0.8)
                        elif tf == "retrograde" and ("backwards" in tl or "retrograde" in tl):
                            lmap[k] = 3.5 * float(nearest.get("retrograde_corr") or 0.8)
                        else:
                            lmap[k] = 0.0
                    if max(lmap.values(), default=0.0) > 0.0:
                        return _pack(
                            "motif_return",
                            "motif",
                            lmap,
                            (
                                f"Theme recurrence near {nearest['start_s']}s classified as {tf} "
                                f"(normal_corr={nearest['normal_corr']}, "
                                f"inv_corr={nearest['inverted_corr']}, "
                                f"ret_corr={nearest['retrograde_corr']})."
                            ),
                        )
        if "how many times" in s_low and "theme" in s_low:
            cnt = float(mr.get("total_occurrences") or 0)
            lmap = {}
            for k, txt in opts.items():
                m = _NUM_RE.search(txt)
                if m:
                    lmap[k] = -2.5 * abs(float(int(m.group(1))) - cnt)
            if len(lmap) == len(opts):
                return _pack(
                    "motif_return",
                    "form",
                    lmap,
                    (
                        f"Measured opening-theme recurrence count={int(cnt)} across track "
                        f"({[r['start_s'] for r in rets]})."
                    ),
                )

    # Open-vocabulary world organology (guqin/shakuhachi/duduk/gamelan) abstains -> Tier 1
    return None


def _build_hear_claims(phys: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Derive strictly culture-neutral multi-scale physical claims for `hear`."""
    dur = float(phys.get("duration_s") or 0.0)
    claims: list[dict[str, Any]] = []
    poly = phys.get("polyphony") or {}
    if poly.get("available"):
        claims.append(
            {
                "text": (
                    f"Measured {poly['n_notes']} pitched note events with p90 concurrent polyphony "
                    f"{poly['p90_concurrent']} (max {poly['max_concurrent']}) and register entries "
                    f"{poly['register_entries_s']}."
                ),
                "aspect": "texture",
                "scale": "work",
                "loci": [{"start": 0.0, "end": dur}],
            }
        )
        tracks = poly.get("tracks") or []
        if tracks:
            t0 = tracks[0]
            claims.append(
                {
                    "text": (
                        f"Upper active stream median pitch {t0['median_pitch_hz']} Hz "
                        f"(p10={t0['p10_pitch_hz']} Hz, p90={t0['p90_pitch_hz']} Hz), "
                        f"median event duration {t0['median_duration_s']} s."
                    ),
                    "aspect": "articulation",
                    "scale": "event",
                    "loci": [
                        {
                            "start": float(t0.get("first_onset_s") or 0.0),
                            "end": min(dur, float(t0.get("first_onset_s") or 0.0) + 5.0),
                        }
                    ],
                }
            )
    bt = phys.get("beats") or {}
    if bt.get("available"):
        score = float(bt.get("pulse_regularity_score") or 0.0)
        pulse_desc = "regular steady pulse" if score >= 0.55 else "free or irregular pulse"
        claims.append(
            {
                "text": (
                    f"Beat-tracking analysis indicates {pulse_desc} (regularity={score:.2f}, "
                    f"median IOI={bt.get('ioi_median_s')} s, IOI CV={bt.get('ioi_cv')}, "
                    f"autocorr={bt.get('autocorr_periodicity')})."
                ),
                "aspect": "rhythm",
                "scale": "phrase",
                "loci": [{"start": 0.0, "end": min(dur, 45.0)}],
            }
        )
    tp = phys.get("tuning_physics") or {}
    if tp.get("available") and tp.get("circular_resultant_r") is not None:
        r_val = float(tp["circular_resultant_r"])
        claims.append(
            {
                "text": (
                    f"Continuous spectral peak 100-cent grid resultant R={r_val:.3f} with median "
                    f"deviation {tp['median_grid_dev_cents']} cents (ref offset {tp['ref_offset_cents']} c)."
                ),
                "aspect": "tuning",
                "scale": "work",
                "loci": [{"start": 0.0, "end": dur}],
            }
        )
    mr = phys.get("motif_recurrence") or {}
    if mr.get("available") and mr.get("motif_returns"):
        rets = mr["motif_returns"]
        for r in rets[1:4]:
            claims.append(
                {
                    "text": (
                        f"Opening pitch contour recurs at {r['start_s']:.1f}-{r['end_s']:.1f} s "
                        f"({r['transform']}, corr={max(r['normal_corr'], r['inverted_corr']):.2f})."
                    ),
                    "aspect": "motif",
                    "scale": "section",
                    "relation": "transforms" if r["transform"] in ("inverted", "retrograde") else "returns",
                    "loci": [
                        {"start": float(mr["opening_window_s"][0]), "end": float(mr["opening_window_s"][1])},
                        {"start": float(r["start_s"]), "end": float(r["end_s"])},
                    ],
                }
            )
    summary = " ".join(c["text"] for c in claims[:3]) or "Culture-neutral physical event analysis completed."
    return claims, summary


def _plan_extractors(task: str, question: str | None) -> dict[str, Any]:
    """Select the minimal set of Tier 0.5 sub-extractors needed for this task/question."""
    if task == "hear":
        return {
            "need_amt": True,
            "need_grouper": False,
            "need_beats": True,
            "need_tuning": True,
            "need_motif": True,
            "max_amt_s": 60.0,
            "use_active_window": False,
        }
    parsed = _parse_options(str(question)) if question else None
    if parsed is None:
        return {
            "need_amt": True,
            "need_grouper": False,
            "need_beats": True,
            "need_tuning": True,
            "need_motif": False,
            "max_amt_s": 30.0,
            "use_active_window": True,
        }
    stem, opts = parsed
    q_low = str(question).lower()
    s_low = stem.lower()
    if "pitch contour" in s_low or ("arch" in q_low and "ascending" in q_low):
        return {
            "need_amt": True,
            "need_grouper": False,
            "need_beats": False,
            "need_tuning": False,
            "need_motif": False,
            "max_amt_s": 15.0,
            "use_active_window": True,
        }
    if "steady" in s_low and "pulse" in s_low and len(opts) == 2:
        return {
            "need_amt": False,
            "need_grouper": False,
            "need_beats": True,
            "need_tuning": False,
            "need_motif": False,
            "max_amt_s": 45.0,
            "use_active_window": True,
        }
    if ("tuning" in s_low or "equal temperament" in s_low) and len(opts) == 2:
        return {
            "need_amt": False,
            "need_grouper": False,
            "need_beats": False,
            "need_tuning": True,
            "need_motif": False,
            "max_amt_s": 45.0,
            "use_active_window": True,
        }
    if "how many" in s_low and ("instrument" in s_low or "voice" in s_low) and "theme" not in s_low:
        return {
            "need_amt": True,
            "need_grouper": True,
            "need_beats": False,
            "need_tuning": False,
            "need_motif": False,
            "max_amt_s": 40.0,
            "use_active_window": False,
        }
    if ("highest line" in s_low or "lowest line" in s_low) and "instrument" in s_low:
        return {
            "need_amt": True,
            "need_grouper": True,
            "need_beats": False,
            "need_tuning": False,
            "need_motif": False,
            "max_amt_s": 40.0,
            "use_active_window": False,
        }
    if ("shorter" in s_low or "detached" in s_low or "staccato" in s_low) and "which" in s_low:
        return {
            "need_amt": True,
            "need_grouper": True,
            "need_beats": False,
            "need_tuning": False,
            "need_motif": False,
            "max_amt_s": 20.0,
            "use_active_window": True,
        }
    if "register order" in s_low and "entries" in s_low:
        return {
            "need_amt": True,
            "need_grouper": True,
            "need_beats": False,
            "need_tuning": False,
            "need_motif": False,
            "max_amt_s": 40.0,
            "use_active_window": False,
        }
    if "texture" in s_low and "counterpoint" in q_low:
        return {
            "need_amt": True,
            "need_grouper": True,
            "need_beats": False,
            "need_tuning": False,
            "need_motif": False,
            "max_amt_s": 40.0,
            "use_active_window": False,
        }
    if (
        ("when does" in s_low and ("theme" in s_low or "return" in s_low or "come back" in s_low))
        or (("how is it changed" in s_low or "inverted" in q_low) and _CLOCK_RE.search(stem) is not None)
        or ("how many times" in s_low and "theme" in s_low)
    ):
        return {
            "need_amt": True,
            "need_grouper": False,
            "need_beats": False,
            "need_tuning": False,
            "need_motif": True,
            "max_amt_s": 210.0,
            "use_active_window": False,
        }
    # Open-vocabulary choice (e.g. non-Western organology) abstains immediately at 0 ms GPU cost.
    return {
        "need_amt": False,
        "need_grouper": False,
        "need_beats": False,
        "need_tuning": False,
        "need_motif": False,
        "max_amt_s": 0.0,
        "use_active_window": True,
    }


def create_server(
    host: str,
    port: int,
    *,
    device: str = "auto",
    crc_config_path: Path | None = None,
    use_cache: bool = True,
) -> ThreadingHTTPServer:
    engine = Tier05Engine(device=device)
    engine.load()
    crc_cfg = dict(DEFAULT_CRC_CONFIG)
    if crc_config_path is not None and crc_config_path.is_file():
        loaded = json.loads(crc_config_path.read_text(encoding="utf-8"))
        crc_cfg.update(loaded)
    cfg_sha = hashlib.sha256(json.dumps(crc_cfg, sort_keys=True).encode()).hexdigest()[:16]

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, code: int, obj: Mapping[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "engine_version": ENGINE_VERSION,
                        "license": LICENSE_TAG,
                        "commercial_ok": True,
                        "device": engine.device,
                        "crc_config_sha16": cfg_sha,
                        "crc_alpha": crc_cfg.get("crc_alpha"),
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/analyze":
                self._send_json(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(n).decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"bad JSON: {exc}"})
                return
            audio_path = req.get("audio_path")
            if not audio_path or not Path(str(audio_path)).is_file():
                self._send_json(400, {"error": f"audio_path missing or unreadable: {audio_path}"})
                return
            raw_focus = req.get("focus")
            focus = (
                (float(raw_focus[0]), float(raw_focus[1]))
                if isinstance(raw_focus, list) and len(raw_focus) == 2
                else None
            )
            question = req.get("question")
            task = str(req.get("task") or "ask")
            plan = _plan_extractors(task, str(question) if question else None)

            t0 = time.monotonic()
            phys = engine.analyze_clip(
                audio_path,
                focus=focus,
                use_cache=use_cache,
                **plan,
            )
            choice_dec = _build_choice_decision(str(question), phys, crc_cfg) if question else None
            hear_claims, hear_summary = _build_hear_claims(phys) if task == "hear" else ([], "")
            resp: dict[str, Any] = {
                "ok": True,
                "latency_s": round(time.monotonic() - t0, 3),
                "physical": phys,
                "choice_decision": choice_dec,
                "hear_claims": hear_claims,
                "hear_summary": hear_summary,
            }
            self._send_json(200, resp)

    return ThreadingHTTPServer((host, port), _Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier 0.5 Commercial-Safe Neural-Symbolic HTTP Sidecar")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--crc-config", default=str(Path(__file__).resolve().parent / "crc_calibration.json"))
    ap.add_argument("--no-cache", action="store_true", help="Disable in-memory audio/AMT cache")
    args = ap.parse_args()
    cfg_p = Path(args.crc_config) if args.crc_config else None
    srv = create_server(
        args.host,
        args.port,
        device=args.device,
        crc_config_path=cfg_p,
        use_cache=not args.no_cache,
    )
    print(
        f"Tier 0.5 Sidecar listening on http://{args.host}:{args.port} ({ENGINE_VERSION}, {LICENSE_TAG})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
