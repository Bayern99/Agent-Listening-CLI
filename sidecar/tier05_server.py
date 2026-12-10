"""Standalone Commercial-Safe Tier 0.5 Neural-Symbolic HTTP Sidecar Server.

Runs strictly OUTSIDE `src/agent_listening/` in `tier05-venv` (Apache-2.0 Dettato + MIT Beat This!).
Exposes:
  GET  /health      -> server metadata, engine version, license tier, threshold config hash
  POST /v1/analyze  -> culture-neutral physical/event measurements + heuristic selective choice scores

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
    "threshold_basis": "heuristic_uncalibrated",
    "risk_guarantee": False,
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


def _extractor_local_span(
    section: Mapping[str, Any],
    *,
    off: float,
    dur: float,
    default_end: float | None = None,
) -> tuple[float, float]:
    """Resolve an extractor's true excerpt-relative [start, end] span clamped to [0, dur]."""
    raw_ls = section.get("local_start_s")
    raw_le = section.get("local_end_s")
    if isinstance(raw_ls, (int, float)) and isinstance(raw_le, (int, float)):
        s0 = max(0.0, min(dur, float(raw_ls)))
        s1 = max(s0, min(dur, float(raw_le)))
        return round(s0, 3), round(s1, 3)
    raw_as = section.get("analyzed_start_s")
    raw_ae = section.get("analyzed_end_s")
    if isinstance(raw_as, (int, float)) and isinstance(raw_ae, (int, float)):
        s0 = max(0.0, min(dur, float(raw_as) - off))
        s1 = max(s0, min(dur, float(raw_ae) - off))
        return round(s0, 3), round(s1, 3)
    fallback_e = dur if default_end is None else min(dur, default_end)
    return 0.0, round(max(0.0, fallback_e), 3)


def _covers_target_span(
    section: Mapping[str, Any],
    *,
    off: float,
    dur: float,
    tol_s: float = 1.0,
) -> bool:
    """Return True when extractor coverage spans the full requested target range [0, dur]."""
    if dur <= 0.0:
        return False
    ls, le = _extractor_local_span(section, off=off, dur=dur)
    return ls <= tol_s and (dur - le) <= tol_s


def _has_beat_evidence(bt: Mapping[str, Any]) -> bool:
    """Return True only when the beat tracker detected enough beats to measure pulse regularity."""
    if not (bt.get("available") and bt.get("has_signal", True)):
        return False
    if bt.get("has_beat_evidence") is False:
        return False
    raw_cnt = bt.get("beat_count")
    if isinstance(raw_cnt, (int, float)) and int(raw_cnt) < 3:
        return False
    ioi_med = bt.get("ioi_median_s")
    ioi_cv = bt.get("ioi_cv")
    return isinstance(ioi_med, (int, float)) and isinstance(ioi_cv, (int, float))


def _score_count_options(
    opts: Mapping[str, str],
    est: float,
    scale: float,
    *,
    allow_zero_words: bool = False,
) -> dict[str, float] | None:
    """Score exact-count choices; abstain on duplicate numbers, ranges, or missing measured count."""
    opt_vals: dict[str, int] = {}
    for k, txt in opts.items():
        low = txt.lower()
        if any(
            q in low for q in ("or more", "at least", "more than", "fewer than", "less than", "up to")
        ) or re.search(r"\d\s*(?:\+|[-\u2013]\s*\d|to\s+\d)", low):
            return None
        nums = _NUM_RE.findall(txt)
        if len(nums) == 1:
            opt_vals[k] = int(nums[0])
        elif len(nums) == 0 and allow_zero_words and any(w in low for w in ("never", "none", "zero")):
            opt_vals[k] = 0
        else:
            return None
    if len(opt_vals) != len(opts) or len(set(opt_vals.values())) != len(opt_vals):
        return None
    target = round(est)
    if abs(float(target) - est) > 0.45 or target not in opt_vals.values():
        return None
    return {k: -scale * abs(float(v) - est) for k, v in opt_vals.items()}


def _non_opening_returns(
    mr: Mapping[str, Any], *, open_abs_s: float | None = None
) -> list[Mapping[str, Any]]:
    """Return actual motif recurrences, handling profiles with or without an explicit opening entry."""
    raw_rets = mr.get("motif_returns") or []
    rets = [r for r in raw_rets if isinstance(r, Mapping) and isinstance(r.get("start_s"), (int, float))]
    if open_abs_s is None:
        open_win = mr.get("opening_window_s")
        if isinstance(open_win, (list, tuple)) and len(open_win) == 2:
            open_abs_s = float(open_win[0])
    out: list[Mapping[str, Any]] = []
    for r in rets:
        tf = str(r.get("transform") or "").strip().lower()
        if tf == "opening":
            continue
        if not tf and open_abs_s is not None and abs(float(r["start_s"]) - open_abs_s) <= 0.5:
            continue
        out.append(r)
    return out


def _build_choice_decision(
    question: str,
    phys: Mapping[str, Any],
    crc_cfg: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Map culture-neutral Tier 0.5 physical measurements to selective choice probabilities."""
    parsed = _parse_options(question)
    if parsed is None:
        return None
    stem, opts = parsed
    q_low = question.lower()
    s_low = stem.lower()
    temps = crc_cfg.get("temperatures") or {}
    thrs = crc_cfg.get("thresholds") or {}
    pilot_audit = crc_cfg.get("pilot_family_audit") or {}
    dur = float(phys.get("duration_s") or 0.0)
    off = float(phys.get("offset_s") or 0.0)

    def _pack(
        family: str,
        aspect: str,
        logits_map: dict[str, float],
        detail: str,
        cov_src: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        keys = sorted(k for k in opts if k in logits_map)
        t = float(temps.get(family, 1.0))
        vec = np.array([logits_map[k] for k in keys], dtype=np.float64)
        probs = _softmax(vec, temp=t)
        pmap = {k: round(float(probs[i]), 4) for i, k in enumerate(keys)}
        t_cfg = thrs.get(family) or {"min_confidence": 0.72, "min_margin": 0.35}
        fam_info = pilot_audit.get(family) if isinstance(pilot_audit, Mapping) else None
        pilot_n = int(fam_info.get("n", 0)) if isinstance(fam_info, Mapping) else 0
        out: dict[str, Any] = {
            "task_family": family,
            "aspect": aspect,
            "probs": pmap,
            "min_confidence": float(t_cfg.get("min_confidence", 0.72)),
            "min_margin": float(t_cfg.get("min_margin", 0.35)),
            "crc_alpha": float(crc_cfg.get("crc_alpha", 0.10)),
            "threshold_basis": str(crc_cfg.get("threshold_basis") or "heuristic_uncalibrated"),
            "risk_guarantee": bool(crc_cfg.get("risk_guarantee", False)),
            "pilot_family_n": pilot_n,
            "detail": detail,
        }
        if isinstance(cov_src, Mapping):
            ls, le = _extractor_local_span(cov_src, off=off, dur=dur)
            out["start_s"] = ls
            out["end_s"] = le
            out["analyzed_start_s"] = round(off + ls, 3)
            out["analyzed_end_s"] = round(off + le, 3)
        return out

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
                    cov_src=pc,
                )

    if "steady" in s_low and "pulse" in s_low and len(opts) == 2:
        bt = phys.get("beats") or {}
        if _has_beat_evidence(bt):
            score = float(bt.get("pulse_regularity_score") or 0.5)
            yes_k = _match_option_letter(opts, ("yes", "steady"))
            no_k = _match_option_letter(opts, ("no", "free"))
            if yes_k and no_k and yes_k != no_k:
                # Center around 0.52 (steady pulse > 0.65, free rhythm < 0.40)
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
                    cov_src=bt,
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
                    cov_src=tp,
                )

    if "how many" in s_low and ("instrument" in s_low or "voice" in s_low) and "theme" not in s_low:
        poly = phys.get("polyphony") or {}
        if (
            poly.get("available")
            and int(poly.get("n_notes") or 0) >= 4
            and _covers_target_span(poly, off=off, dur=dur)
        ):
            asks_inst = "instrument" in s_low
            grouper_used = bool(poly.get("grouper_used"))
            src_cnt = poly.get("source_count")
            p95_tr = poly.get("p95_concurrent_tracks")
            p90_tr = poly.get("p90_concurrent_tracks")
            p95_c = float(poly.get("p95_concurrent") or 0.0)
            p90_c = float(poly.get("p90_concurrent") or 0.0)
            sync_frac = float(poly.get("chord_synchrony_frac") or 0.0)
            est: float | None = None
            detail_vc = ""
            if asks_inst:
                # Instrument count must come from grouped sources, never chordal pitch polyphony alone.
                if grouper_used and isinstance(src_cnt, (int, float)) and src_cnt >= 1:
                    if "fullest" in s_low and isinstance(p95_tr, (int, float)) and p95_tr >= 1.0:
                        cand_est = float(p95_tr)
                    elif isinstance(p90_tr, (int, float)) and p90_tr >= 1.0:
                        cand_est = float(p90_tr)
                    else:
                        cand_est = float(src_cnt)
                    ref_poly = p95_c if "fullest" in s_low else p90_c
                    # Abstain when grouped tracks and non-chordal polyphony conflict (e.g. merged
                    # similar-timbre instruments or contrapuntal solo keyboard).
                    if abs(cand_est - ref_poly) < 0.8 or sync_frac >= 0.70:
                        est = cand_est
                        detail_vc = (
                            f"Measured grouped source count={int(src_cnt)} "
                            f"(p90 concurrent tracks={p90_tr}, p95 concurrent tracks={p95_tr}; "
                            f"pitch concurrency p95={p95_c}, chord synchrony={sync_frac:.2f})."
                        )
            else:
                # Abstain when one track plays synchronous block chords (chord polyphony != voices).
                single_chordal = (
                    (not grouper_used or (isinstance(src_cnt, (int, float)) and src_cnt <= 1))
                    and p95_c >= 1.8
                    and sync_frac >= 0.70
                )
                if not single_chordal:
                    est = p95_c if "fullest" in s_low else p90_c
                    detail_vc = (
                        f"Measured concurrent polyphonic voice count p90={p90_c}, "
                        f"p95={p95_c}, max={poly.get('max_concurrent')} "
                        f"(grouped sources={src_cnt}, chord synchrony={sync_frac:.2f})."
                    )
            if est is not None and est > 0.0:
                lmap_vc = _score_count_options(opts, est, scale=3.0)
                if lmap_vc is not None:
                    return _pack("voice_count", "texture", lmap_vc, detail_vc, cov_src=poly)

    if ("highest line" in s_low or "lowest line" in s_low) and "instrument" in s_low:
        poly = phys.get("polyphony") or {}
        tracks = poly.get("tracks") or []
        if poly.get("available") and poly.get("grouper_used") and len(tracks) >= 2:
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
                    cov_src=poly,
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
                    cov_src=poly,
                )

    if "register order" in s_low and "entries" in s_low:
        poly = phys.get("polyphony") or {}
        reg_entries = poly.get("register_entries_s") or {}
        order = poly.get("register_entry_order") or []
        raw_spread = poly.get("entry_spread_s")
        span_c = float(poly.get("pitch_span_cents") or 0.0)
        all_regs_present = (
            isinstance(reg_entries, Mapping)
            and all(isinstance(reg_entries.get(k), (int, float)) for k in ("low", "mid", "high"))
            and len(order) == 3
            and isinstance(raw_spread, (int, float))
            and span_c >= 400.0
        )
        if (
            poly.get("available")
            and all_regs_present
            and _extractor_local_span(poly, off=off, dur=dur)[0] <= 1.0
        ):
            spread = float(raw_spread)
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
                    (f"Measured register entry timestamps {reg_entries} (spread {spread:.2f}s)."),
                    cov_src=poly,
                )

    if "texture" in s_low and "counterpoint" in q_low:
        poly = phys.get("polyphony") or {}
        if poly.get("available"):
            p90 = float(poly.get("p90_concurrent") or 0.0)
            raw_spread = poly.get("entry_spread_s")
            sync_frac = float(poly.get("chord_synchrony_frac") or 0.0)
            imit_k = _match_option_letter(opts, ("imitative", "counterpoint"))
            mono_k = _match_option_letter(opts, ("unaccompanied", "single"))
            if (
                imit_k
                and p90 >= 1.8
                and isinstance(raw_spread, (int, float))
                and float(raw_spread) >= 1.5
                and sync_frac < 0.70
            ):
                lmap = {k: (2.6 if k == imit_k else 0.0) for k in opts}
                return _pack(
                    "texture",
                    "texture",
                    lmap,
                    (
                        f"Staggered multi-voice entries (spread {float(raw_spread):.2f}s, "
                        f"p90 concurrent={p90:.1f} voices)."
                    ),
                    cov_src=poly,
                )
            if mono_k and p90 <= 1.2 and _covers_target_span(poly, off=off, dur=dur):
                lmap = {k: (2.6 if k == mono_k else 0.0) for k in opts}
                return _pack(
                    "texture",
                    "texture",
                    lmap,
                    f"Monophonic event stream (p90 concurrent={p90:.1f}).",
                    cov_src=poly,
                )

    mr = phys.get("motif_recurrence") or {}
    if mr.get("available"):
        mr_lo, mr_hi = _extractor_local_span(mr, off=off, dur=dur)
        an_start, an_end = off + mr_lo, off + mr_hi
        full_cov = _covers_target_span(mr, off=off, dur=dur)
        rets = [r for r in (mr.get("motif_returns") or []) if isinstance(r, Mapping)]
        non_open = _non_opening_returns(mr)
        if "when does" in s_low and ("theme" in s_low or "return" in s_low or "come back" in s_low):
            asks_last = any(w in s_low for w in ("last ", "final ", "latest", "last time"))
            target_ret = (
                (float(non_open[-1]["start_s"]) if asks_last else float(non_open[0]["start_s"]))
                if non_open
                else None
            )
            cov_ok = full_cov if (target_ret is None or asks_last) else (mr_lo <= 1.0)
            if cov_ok:
                clock_opts: dict[str, float] = {}
                never_keys: list[str] = []
                valid_opts = True
                for k, txt in opts.items():
                    t_opt = _clock_to_s(txt)
                    if t_opt is not None:
                        clock_opts[k] = t_opt
                    elif "never" in txt.lower():
                        never_keys.append(k)
                    else:
                        valid_opts = False
                if valid_opts and len(set(clock_opts.values())) == len(clock_opts) and len(never_keys) <= 1:
                    if target_ret is None:
                        if never_keys:
                            lmap = {k: (2.0 if k in never_keys else -3.0) for k in opts}
                            return _pack(
                                "motif_return",
                                "form",
                                lmap,
                                (
                                    f"Opening pitch-contour self-similarity found no recurrence across "
                                    f"full target span {an_start:.1f}-{an_end:.1f}s (total {len(rets)})."
                                ),
                                cov_src=mr,
                            )
                    elif clock_opts:
                        best_k = min(clock_opts, key=lambda k: abs(clock_opts[k] - target_ret))
                        best_t = clock_opts[best_k]
                        if abs(best_t - target_ret) <= 20.0 and (an_start - 10.0) <= best_t <= (
                            an_end + 10.0
                        ):
                            lmap = {
                                k: (-0.25 * abs(target_ret - clock_opts[k]) if k in clock_opts else -3.0)
                                for k in opts
                            }
                            label_ret = "last" if asks_last else "first"
                            return _pack(
                                "motif_return",
                                "form",
                                lmap,
                                (
                                    f"Opening pitch-contour self-similarity {label_ret} return "
                                    f"at {target_ret}s (total {len(rets)})."
                                ),
                                cov_src=mr,
                            )
        if ("how is it changed" in s_low or "inverted" in q_low) and _CLOCK_RE.search(stem):
            t_q = _clock_to_s(stem)
            if t_q is not None and rets and (an_start - 2.0) <= t_q <= (an_end + 2.0):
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
                            cov_src=mr,
                        )
        if "how many times" in s_low and "theme" in s_low and full_cov:
            cnt = float(mr.get("total_occurrences") or 0)
            lmap_mc = _score_count_options(opts, cnt, scale=2.5, allow_zero_words=True)
            if lmap_mc is not None:
                return _pack(
                    "motif_return",
                    "form",
                    lmap_mc,
                    (
                        f"Measured opening-theme recurrence count={int(cnt)} across analyzed window "
                        f"({[r['start_s'] for r in rets]})."
                    ),
                    cov_src=mr,
                )

    # Open-vocabulary world organology (guqin/shakuhachi/duduk/gamelan) abstains -> Tier 1
    return None


def _build_hear_claims(phys: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Derive strictly culture-neutral multi-scale physical claims for `hear`.

    Every claim's `loci` and `start_s`/`end_s` are excerpt-relative seconds from `physical.offset_s`
    reflecting the actual window analyzed by its extractor, so `tasks.py` shifts by `offset_s` once.
    """
    dur = float(phys.get("duration_s") or 0.0)
    off = float(phys.get("offset_s") or 0.0)
    claims: list[dict[str, Any]] = []
    poly = phys.get("polyphony") or {}
    if poly.get("available"):
        p_lo, p_hi = _extractor_local_span(poly, off=off, dur=dur)
        p_scale = "section" if (p_hi - p_lo) < (dur - 0.5) else "work"
        cov_note = f" over {off + p_lo:.2f}-{off + p_hi:.2f} s" if (p_hi - p_lo) < (dur - 0.5) else ""
        claims.append(
            {
                "text": (
                    f"Measured {poly['n_notes']} pitched note events{cov_note} with p90 concurrent polyphony "
                    f"{poly['p90_concurrent']} (max {poly['max_concurrent']}) and register entries "
                    f"{poly['register_entries_s']}."
                ),
                "aspect": "texture",
                "scale": p_scale,
                "start_s": p_lo,
                "end_s": p_hi,
                "loci": [{"start": p_lo, "end": p_hi}],
            }
        )
        tracks = poly.get("tracks") or []
        if tracks:
            t0 = tracks[0]
            raw_t0_s = t0.get("first_onset_s")
            raw_t0_e = t0.get("last_offset_s")
            t0_s = max(p_lo, min(p_hi, float(raw_t0_s) - off)) if isinstance(raw_t0_s, (int, float)) else p_lo
            t0_e = max(t0_s, min(p_hi, float(raw_t0_e) - off)) if isinstance(raw_t0_e, (int, float)) else p_hi
            if t0_e <= t0_s:
                t0_s, t0_e = p_lo, p_hi
            t0_scale = (
                "event" if (t0_e - t0_s) < 3.0 else ("section" if (t0_e - t0_s) < (dur - 0.5) else "work")
            )
            claims.append(
                {
                    "text": (
                        f"Upper active stream median pitch {t0['median_pitch_hz']} Hz "
                        f"(p10={t0['p10_pitch_hz']} Hz, p90={t0['p90_pitch_hz']} Hz), "
                        f"median event duration {t0['median_duration_s']} s."
                    ),
                    "aspect": "articulation",
                    "scale": t0_scale,
                    "start_s": round(t0_s, 3),
                    "end_s": round(t0_e, 3),
                    "loci": [{"start": round(t0_s, 3), "end": round(t0_e, 3)}],
                }
            )
    bt = phys.get("beats") or {}
    if _has_beat_evidence(bt):
        bt_lo, bt_hi = _extractor_local_span(bt, off=off, dur=dur, default_end=min(dur, 45.0))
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
                "start_s": bt_lo,
                "end_s": bt_hi,
                "loci": [{"start": bt_lo, "end": bt_hi}],
            }
        )
    tp = phys.get("tuning_physics") or {}
    if tp.get("available") and tp.get("circular_resultant_r") is not None:
        tp_lo, tp_hi = _extractor_local_span(tp, off=off, dur=dur)
        tp_scale = "section" if (tp_hi - tp_lo) < (dur - 0.5) else "work"
        r_val = float(tp["circular_resultant_r"])
        claims.append(
            {
                "text": (
                    f"Continuous spectral peak 100-cent grid resultant R={r_val:.3f} with median "
                    f"deviation {tp['median_grid_dev_cents']} cents (ref offset {tp['ref_offset_cents']} c)."
                ),
                "aspect": "tuning",
                "scale": tp_scale,
                "start_s": tp_lo,
                "end_s": tp_hi,
                "loci": [{"start": tp_lo, "end": tp_hi}],
            }
        )
    mr = phys.get("motif_recurrence") or {}
    if mr.get("available") and mr.get("motif_returns"):
        mr_lo, mr_hi = _extractor_local_span(mr, off=off, dur=dur)
        open_win = mr.get("opening_window_s")
        if isinstance(open_win, (list, tuple)) and len(open_win) == 2:
            open_abs_s = float(open_win[0])
            open_abs_e = float(open_win[1])
        else:
            open_abs_s, open_abs_e = off + mr_lo, off + mr_lo
        op0 = max(mr_lo, min(mr_hi, round(open_abs_s - off, 3)))
        op1 = max(op0, min(mr_hi, round(open_abs_e - off, 3)))
        actual_rets = _non_opening_returns(
            mr, open_abs_s=open_abs_s if isinstance(open_win, (list, tuple)) else None
        )
        for r in actual_rets[:3]:
            rs0 = max(mr_lo, min(mr_hi, round(float(r["start_s"]) - off, 3)))
            rs1 = max(rs0, min(mr_hi, round(float(r["end_s"]) - off, 3)))
            tf = str(r.get("transform") or "unchanged")
            loci_mr = (
                [{"start": op0, "end": op1}, {"start": rs0, "end": rs1}]
                if op1 > op0
                else [{"start": rs0, "end": rs1}]
            )
            best_c = max(float(r.get("normal_corr", 0.0)), float(r.get("inverted_corr", 0.0)))
            claims.append(
                {
                    "text": (
                        f"Opening pitch contour recurs at {float(r['start_s']):.1f}-"
                        f"{float(r['end_s']):.1f} s ({tf}, corr={best_c:.2f})."
                    ),
                    "aspect": "motif",
                    "scale": "section",
                    "relation": "transforms" if tf in ("inverted", "retrograde") else "returns",
                    "start_s": rs0,
                    "end_s": rs1,
                    "loci": loci_mr,
                }
            )
    summary = " ".join(c["text"] for c in claims[:3])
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
                        "threshold_basis": crc_cfg.get("threshold_basis", "heuristic_uncalibrated"),
                        "risk_guarantee": bool(crc_cfg.get("risk_guarantee", False)),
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
