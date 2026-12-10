"""Build leak-proof Benchmark v0.1 in $AGENT_LISTENING_EVAL_DIR/bench_v01.

Integrates 7 datasets with SHA-256 pinning, recording-grouped GroupKFold(5),
explicit pretraining contamination flags (isolating Dettato x URMP), commercial/NC
license tags, and JAMS ground-truth containers:
  1. MusicListenBench (Apache-2.0): real + rendered FLIP/STAY pairs (320 pairs = 640 clips)
  2. MUSE (Research-only): 24 contour clips (6 pilot, 18 holdout_locked)
  3. PitchBench (CC-BY-4.0): 120 clips across a1, c1, c2, c3
  4. URMP (CC-BY-NC-4.0, CONTAMINATED for Dettato): 6 validation ensemble mixes + MIDI -> JAMS
  5. MusicNet (PD/CC-BY-4.0, CLEAN AMT): 10 canonical test pieces (30s excerpts) + CSV -> JAMS
  6. Bach10 (Research, CLEAN AMT + 4-Level Oracle Ladder): 4 pieces (Mix + 4 Stems + aligned JAMS)
  7. MuSP-Bench-P (CC-BY-NC-SA-4.0): bundled audio-only P recordings & 93 questions (excl. 3 BSED)

Run with the isolated tier05-venv:
  ~/.cache/agent-listening-eval/tier05-venv/bin/python eval/bench_v01/build_bench.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cache_provenance
import contamination_matrix
import cv_splits
import scorer

EVAL_DIR = Path(
    os.environ.get("AGENT_LISTENING_EVAL_DIR") or (Path.home() / ".cache" / "agent-listening-eval")
)
BENCH_DIR = EVAL_DIR / "bench_v01"
REPO_BENCH_DIR = Path(__file__).resolve().parent

MLB_PAIRS_PER_TASK = 40  # 40 pairs x 4 tasks = 160 pairs (320 clips) per split (real + rendered = 640)
PITCHBENCH_PER_SUBTASK = 30  # 30 x 4 subtasks = 120 clips
URMP_PIECES = [
    "data/validation/01_Jupiter_vn_vc",
    "data/validation/02_Sonata_vn_vn",
    "data/validation/12_Spring_vn_vn_vc",
    "data/validation/13_Hark_vn_vn_va",
    "data/validation/24_Pirates_vn_vn_va_vc",
    "data/validation/38_Jerusalem_vn_vn_va_vc_db",
]
MUSICNET_TEST_IDS = ["1759", "1819", "2106", "2191", "2298", "2303", "2382", "2416", "2556", "2628"]
BACH10_PIECES = {
    "01": ("pilot", "01-AchGottundHerr"),
    "03": ("holdout_locked", "03-ChristederdubistTagundLicht"),
    "05": ("holdout_locked", "05-DieNacht"),
    "08": ("holdout_locked", "08-FuerDeinenThron"),
}
BACH10_INSTS = ("violin", "clarinet", "saxphone", "bassoon")
MUSE_CONTOUR = {"Arch": "A", "InvArch": "B", "Asc": "C", "Desc": "D"}
MUSE_STIMULI = (
    "AMaj_Arp_Asc_Piano.wav",
    "AbMaj_Arp_Asc_Bass.wav",
    "Abmin_Arp_Asc_Bass.wav",
    "Amin_Arp_Asc_Piano.wav",
    "BbMaj_Scale_Arch_Bass.wav",
    "Bbmin_Scale_Arch_Bass.wav",
    "Bmaj_Scale_InvArch_Piano.wav",
    "Bmin_Scale_InvArch_Piano.wav",
    "CMaj_Scale_Arch.wav",
    "Cmin_Scale_Arch.wav",
    "DMaj_Arp_Desc.wav",
    "Dbmaj_Scale_InvArch_Bass.wav",
    "Dbmin_Scale_InvArch_Bass.wav",
    "Dm_Arp_Desc.wav",
    "EMaj_Arp_Desc_Bass.wav",
    "Ebmaj_Scale_Arch_Piano.wav",
    "Ebmin_Scale_Arch_Piano.wav",
    "Emin_Arp_Desc_Bass.wav",
    "FMaj_Scale_InvArch.wav",
    "Fm_Scale_InvArch.wav",
    "GMaj_Arp_Asc.wav",
    "GbMaj_Arp_Desc_Piano.wav",
    "Gbmin_Arp_Desc_Piano.wav",
    "Gm_Arp_Asc.wav",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def audio_duration_s(path: Path) -> float:
    info = sf.info(str(path))
    return round(float(info.frames) / float(info.samplerate), 4)


def _download_hf_dataset_file(repo_id: str, filename: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    cached = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))
    shutil.copy2(cached, dest)
    return dest


def _select_stratified_pairs(
    metas: list[dict[str, Any]],
    *,
    split: str,
    n_pairs_per_task: int,
) -> list[dict[str, Any]]:
    """Select matched FLIP+STAY pairs stratified evenly across STAY factors per task."""
    by_task_item: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for m in metas:
        task = m["task"]
        item_id = m.get("item") or m.get("item_id")
        kind = m.get("kind") or m.get("condition")
        if item_id and kind in ("flip", "stay"):
            by_task_item[task][item_id][kind] = m

    selected: list[dict[str, Any]] = []
    for task in sorted(by_task_item):
        complete = [
            (item_id, pair)
            for item_id, pair in sorted(by_task_item[task].items())
            if "flip" in pair and "stay" in pair
        ]
        by_factor: dict[str, list[tuple[str, dict[str, dict[str, Any]]]]] = defaultdict(list)
        for item_id, pair in complete:
            fac = str(pair["stay"].get("factor") or pair["stay"].get("factor_changed") or "other")
            by_factor[fac].append((item_id, pair))
        factors = sorted(by_factor)
        picked_ids: list[tuple[str, dict[str, dict[str, Any]]]] = []
        idx_map = {f: 0 for f in factors}
        while len(picked_ids) < n_pairs_per_task:
            progressed = False
            for f in factors:
                if len(picked_ids) >= n_pairs_per_task:
                    break
                if idx_map[f] < len(by_factor[f]):
                    picked_ids.append(by_factor[f][idx_map[f]])
                    idx_map[f] += 1
                    progressed = True
            if not progressed:
                break
        for item_id, pair in picked_ids:
            for kind in ("flip", "stay"):
                rec = dict(pair[kind])
                rec["_split"] = split
                rec["_item_id"] = item_id
                rec["_kind"] = kind
                selected.append(rec)
    return selected


def build_musiclistenbench() -> list[dict[str, Any]]:
    print("==> [1/7] Building MusicListenBench (real + rendered FLIP/STAY)...")
    samples: list[dict[str, Any]] = []
    jobs: list[tuple[str, str, Path, dict[str, Any]]] = []

    for split in ("real", "rendered"):
        meta_rel = f"data/{split}/items/eval_perturb.meta.jsonl"
        meta_dest = BENCH_DIR / "musiclistenbench" / split / "eval_perturb.meta.jsonl"
        _download_hf_dataset_file("amaai-lab/MusicListenBench", meta_rel, meta_dest)
        items_rel = f"data/{split}/items/eval_perturb.json"
        items_dest = BENCH_DIR / "musiclistenbench" / split / "eval_perturb.json"
        _download_hf_dataset_file("amaai-lab/MusicListenBench", items_rel, items_dest)
        prompt_by_voice: dict[str, tuple[str, str]] = {}
        for it in json.loads(items_dest.read_text(encoding="utf-8")):
            v_key = it["voice"][0]
            prompt_by_voice[v_key] = (
                str(it["conversations"][0]["value"]),
                str(it["conversations"][1]["value"]),
            )
        metas = [
            json.loads(line) for line in meta_dest.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        picked = _select_stratified_pairs(metas, split=split, n_pairs_per_task=MLB_PAIRS_PER_TASK)
        for m in picked:
            voice_rel = m["voice"]
            p_txt, g_txt = prompt_by_voice.get(voice_rel, ("", str(m["gold"])))
            m["_prompt"] = p_txt
            m["_item_gold"] = g_txt
            hf_path = f"data/{split}/test_flip_stay/{voice_rel}"
            local_path = BENCH_DIR / "musiclistenbench" / split / voice_rel
            jobs.append(("amaai-lab/MusicListenBench", hf_path, local_path, m))

    def _fetch(job: tuple[str, str, Path, dict[str, Any]]) -> tuple[Path, dict[str, Any]]:
        repo_id, hf_path, local_path, meta = job
        _download_hf_dataset_file(repo_id, hf_path, local_path)
        return local_path, meta

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(_fetch, jobs))

    for local_path, m in results:
        split = m["_split"]
        item_id = m["_item_id"]
        kind = m["_kind"]
        task = m["task"]
        src_obj = m.get("source")
        if isinstance(src_obj, dict) and src_obj.get("src"):
            # Bind all clips derived from the same source recording regardless of task.
            rec_group = f"mlb:{split}:src:{src_obj['src']}"
        else:
            rec_group = f"mlb:{split}:item:{task}:{item_id}"
        factor = str(m.get("factor") or m.get("factor_changed") or "")
        samples.append(
            {
                "sample_id": f"mlb-{split}-{item_id}-{kind}",
                "dataset": "MusicListenBench",
                "subset": f"{split}_flip_stay",
                "task": task,
                "item_id": item_id,
                "kind": kind,
                "factor": factor,
                "prompt": str(m.get("_prompt") or ""),
                "gold": str(m.get("_item_gold") or m["gold"]),
                "meta_gold": str(m["gold"]),
                "answer_text": str(m.get("answer") or m.get("base_answer") or ""),
                "recording_group_id": rec_group,
                "split_policy": "cv",
                "license": "Apache-2.0",
                "commercial_ok": True,
                "contaminated_models": [],
                "audio_relpath": str(local_path.relative_to(BENCH_DIR)),
                "sha256": sha256_file(local_path),
                "duration_s": audio_duration_s(local_path),
            }
        )
    print(f"    MusicListenBench: {len(samples)} clips ({len(samples) // 2} FLIP/STAY pairs)")
    return samples


def build_muse() -> list[dict[str, Any]]:
    print("==> [2/7] Building MUSE (24 clips: 6 pilot, 18 holdout_locked)...")
    src_dir = EVAL_DIR / "sources" / "muse"
    out_dir = BENCH_DIR / "muse"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    for index, name in enumerate(sorted(MUSE_STIMULI)):
        src = src_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing local MUSE stimulus: {src}")
        dst = out_dir / name
        if not dst.is_file():
            shutil.copy2(src, dst)
        stem = name.removesuffix(".wav")
        parts = stem.split("_")
        contour_name = parts[2]
        is_pilot = index % 4 == 0
        samples.append(
            {
                "sample_id": f"muse-{stem}",
                "dataset": "MUSE",
                "subset": "pilot" if is_pilot else "holdout_locked",
                "task": "pitch_contour_4way",
                "item_id": stem,
                "gold": MUSE_CONTOUR[contour_name],
                "contour_label": contour_name,
                "recording_group_id": f"muse:{stem}",
                "split_policy": "pilot" if is_pilot else "holdout_locked",
                "license": "Research/Benchmarking only (no training)",
                "commercial_ok": False,
                "contaminated_models": [],
                "audio_relpath": str(dst.relative_to(BENCH_DIR)),
                "sha256": sha256_file(dst),
                "duration_s": audio_duration_s(dst),
            }
        )
    print(f"    MUSE: {len(samples)} clips (6 pilot, 18 holdout_locked)")
    return samples


def build_pitchbench() -> list[dict[str, Any]]:
    print("==> [3/7] Building PitchBench (120 stratified clips across a1, c1, c2, c3)...")
    subtasks = [
        ("pitchbench_a1_single_pitch_id", "a1_single_pitch", "gt_midi"),
        ("pitchbench_c1_chord_count_pitches", "c1_chord_count", "gt_n"),
        ("pitchbench_c2_chord_dyad_interval", "c2_dyad_interval", "gt_interval_st"),
        ("pitchbench_c3_chord_quality", "c3_chord_quality", "gt_quality"),
    ]
    samples: list[dict[str, Any]] = []
    for hf_sub, short_name, gt_col in subtasks:
        pq_dest = BENCH_DIR / "pitchbench" / "parquet" / f"{hf_sub}.parquet"
        _download_hf_dataset_file("vaclis/PitchBench", f"{hf_sub}/test-00000-of-00001.parquet", pq_dest)
        tbl = pq.read_table(pq_dest)
        rows = tbl.to_pylist()
        # Deterministic evenly spaced sampling across sorted labels for balanced coverage
        rows.sort(
            key=lambda r: (
                str(r.get(gt_col)),
                str(r.get("source", "")),
                str((r.get("audio") or {}).get("path", "")),
            )
        )
        step = max(1, len(rows) // PITCHBENCH_PER_SUBTASK)
        picked = [rows[min(len(rows) - 1, i * step)] for i in range(PITCHBENCH_PER_SUBTASK)]
        sub_dir = BENCH_DIR / "pitchbench" / short_name
        sub_dir.mkdir(parents=True, exist_ok=True)
        for idx, r in enumerate(picked):
            aud = r["audio"]
            raw_bytes = aud["bytes"]
            wav_path = sub_dir / f"{short_name}_{idx:03d}.wav"
            if not wav_path.is_file():
                wav_path.write_bytes(raw_bytes)
            gt_val = r[gt_col]
            midis = r.get("midis") or ([r["gt_midi"]] if "gt_midi" in r else [])
            src_name = str(r.get("source") or "unknown")
            rec_group = f"pitchbench:{short_name}:{src_name}:{r.get('root_midi', r.get('gt_midi', idx))}"
            samples.append(
                {
                    "sample_id": f"pitchbench-{short_name}-{idx:03d}",
                    "dataset": "PitchBench",
                    "subset": short_name,
                    "task": short_name,
                    "gold": gt_val,
                    "midis": [int(m) for m in midis] if isinstance(midis, list) else [],
                    "gt_freq_hz": float(r["gt_freq"])
                    if "gt_freq" in r and r["gt_freq"] is not None
                    else None,
                    "source_timbre": src_name,
                    "recording_group_id": rec_group,
                    "split_policy": "cv",
                    "license": "CC-BY-4.0",
                    "commercial_ok": True,
                    "contaminated_models": [],
                    "audio_relpath": str(wav_path.relative_to(BENCH_DIR)),
                    "sha256": sha256_file(wav_path),
                    "duration_s": audio_duration_s(wav_path),
                }
            )
    print(f"    PitchBench: {len(samples)} clips")
    return samples


def _excerpt_wav(src_wav: Path, dst_wav: Path, start_s: float, max_dur_s: float) -> tuple[float, float]:
    info = sf.info(str(src_wav))
    sr = info.samplerate
    total_s = info.frames / sr
    s0 = min(start_s, max(0.0, total_s - 5.0))
    dur = min(max_dur_s, total_s - s0)
    if not dst_wav.is_file():
        data, sr_read = sf.read(str(src_wav), start=int(s0 * sr), frames=int(dur * sr), dtype="float32")
        dst_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst_wav), data, sr_read, subtype="PCM_16")
    return round(s0, 4), round(dur, 4)


URMP_ALIGNED_NOTES: dict[str, list[str]] = {
    "01_Jupiter_vn_vc": [
        "01_Jupiter_vn_vc/Notes_1_vn_01_Jupiter.txt",
        "01_Jupiter_vn_vc/Notes_2_vc_01_Jupiter.txt",
    ],
    "02_Sonata_vn_vn": [
        "02_Sonata_vn_vn/Notes_1_vn_02_Sonata.txt",
        "02_Sonata_vn_vn/Notes_2_vn_02_Sonata.txt",
    ],
    "12_Spring_vn_vn_vc": [
        "12_Spring_vn_vn_vc/Notes_1_vn_12_Spring.txt",
        "12_Spring_vn_vn_vc/Notes_2_vn_12_Spring.txt",
        "12_Spring_vn_vn_vc/Notes_3_vc_12_Spring.txt",
    ],
    "13_Hark_vn_vn_va": [
        "13_Hark_vn_vn_va/Notes_1_vn_13_Hark.txt",
        "13_Hark_vn_vn_va/Notes_2_vn_13_Hark.txt",
        "13_Hark_vn_vn_va/Notes_3_va_13_Hark.txt",
    ],
    "24_Pirates_vn_vn_va_vc": [
        "24_Pirates_vn_vn_va_vc/Notes_1_vn_24_Pirates.txt",
        "24_Pirates_vn_vn_va_vc/Notes_2_vn_24_Pirates.txt",
        "24_Pirates_vn_vn_va_vc/Notes_3_va_24_Pirates.txt",
        "24_Pirates_vn_vn_va_vc/Notes_4_vc_24_Pirates.txt",
    ],
    "38_Jerusalem_vn_vn_va_vc_db": [
        "38_Jerusalem_vn_vn_va_vc_db/Notes_1_vn_38_Jerusalem.txt",
        "38_Jerusalem_vn_vn_va_vc_db/Notes_2_vn_38_Jerusalem.txt",
        "38_Jerusalem_vn_vn_va_vc_db/Notes_3_va_38_Jerusalem.txt",
        "38_Jerusalem_vn_vn_va_vc_db/Notes_4_vc_38_Jerusalem.txt",
        "38_Jerusalem_vn_vn_va_vc_db/Notes_5_db_38_Jerusalem.txt",
    ],
}


def build_urmp() -> list[dict[str, Any]]:
    print(
        "==> [4/7] Building URMP validation (audio-aligned Notes_*.txt; ISOLATED CONTAMINATED for Dettato)..."
    )
    samples: list[dict[str, Any]] = []
    for piece_dir in URMP_PIECES:
        piece_name = Path(piece_dir).name
        wav_hf = f"{piece_dir}/AuMix_{piece_name}.wav"
        raw_wav = BENCH_DIR / "urmp" / "raw" / f"AuMix_{piece_name}.wav"
        try:
            _download_hf_dataset_file("DreamyWanderer/URMP-Reduced", wav_hf, raw_wav)
        except Exception as exc:
            print(f"    [warn] skipping URMP piece {piece_name}: {exc}")
            continue
        clip_wav = BENCH_DIR / "urmp" / "clips" / f"{piece_name}_30s.wav"
        s0, dur = _excerpt_wav(raw_wav, clip_wav, start_s=0.0, max_dur_s=30.0)
        notes: list[tuple[float, float, float]] = []
        voices: list[str] = []
        note_files = URMP_ALIGNED_NOTES.get(piece_name, [])
        for nf in note_files:
            dst_txt = BENCH_DIR / "urmp" / "notes" / nf
            _download_hf_dataset_file("Eredis02/URMP", nf, dst_txt)
            v_label = Path(nf).stem
            for line in dst_txt.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                on_raw, hz, dur_n = float(parts[0]), float(parts[1]), float(parts[2])
                off_raw = on_raw + dur_n
                if off_raw <= s0 or on_raw >= s0 + dur or hz <= 0.0:
                    continue
                on = max(0.0, on_raw - s0)
                off = min(dur, off_raw - s0)
                if off - on >= 0.02:
                    notes.append((on, off, hz))
                    voices.append(v_label)
        jams_path = BENCH_DIR / "urmp" / "jams" / f"{piece_name}_30s.jams"
        jam = scorer.notes_to_jams(
            notes, duration_s=dur, source_label="urmp_aligned_notes_txt", voice_ids=voices
        )
        scorer.save_jams(jam, jams_path)
        samples.append(
            {
                "sample_id": f"urmp-{piece_name}",
                "dataset": "URMP",
                "subset": "validation_contaminated_for_dettato",
                "task": "multi_instrument_amt",
                "n_ref_notes": len(notes),
                "n_instruments": len(note_files),
                "recording_group_id": f"urmp:{piece_name}",
                "split_policy": "contaminated_diagnostic",
                "license": "CC-BY-NC-4.0 / Research",
                "commercial_ok": False,
                "contaminated_models": ["dettato-v2.0.1"],
                "audio_relpath": str(clip_wav.relative_to(BENCH_DIR)),
                "jams_relpath": str(jams_path.relative_to(BENCH_DIR)),
                "sha256": sha256_file(clip_wav),
                "jams_sha256": sha256_file(jams_path),
                "duration_s": audio_duration_s(clip_wav),
            }
        )
    print(f"    URMP (CONTAMINATED diagnostic, audio-aligned): {len(samples)} pieces")
    return samples


def build_musicnet() -> list[dict[str, Any]]:
    print("==> [5/7] Building MusicNet canonical test (CLEAN AMT, 10 pieces x 30s)...")
    samples: list[dict[str, Any]] = []
    for piece_id in MUSICNET_TEST_IDS:
        raw_wav = BENCH_DIR / "musicnet" / "raw" / f"{piece_id}.wav"
        raw_csv = BENCH_DIR / "musicnet" / "raw" / f"{piece_id}.csv"
        _download_hf_dataset_file("DreamyWanderer/MusicNet", f"data/test/{piece_id}.wav", raw_wav)
        _download_hf_dataset_file("DreamyWanderer/MusicNet", f"data/test/{piece_id}.csv", raw_csv)
        info = sf.info(str(raw_wav))
        sr = info.samplerate
        # Find first note time to start active 30s excerpt cleanly
        raw_rows: list[tuple[float, float, int, str]] = []
        with raw_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                st = float(row["start_time"]) / sr
                en = float(row["end_time"]) / sr
                midi_p = int(row["note"])
                inst = str(row["instrument"])
                raw_rows.append((st, en, midi_p, inst))
        first_onset = min((r[0] for r in raw_rows), default=0.0)
        start_s = max(0.0, first_onset - 0.5)
        clip_wav = BENCH_DIR / "musicnet" / "clips" / f"{piece_id}_30s.wav"
        s0, dur = _excerpt_wav(raw_wav, clip_wav, start_s=start_s, max_dur_s=30.0)
        notes: list[tuple[float, float, float]] = []
        voices: list[str] = []
        for st, en, midi_p, inst in raw_rows:
            if en <= s0 or st >= s0 + dur:
                continue
            on = max(0.0, st - s0)
            off = min(dur, en - s0)
            if off - on >= 0.02:
                hz = 440.0 * (2.0 ** ((midi_p - 69.0) / 12.0))
                notes.append((on, off, hz))
                voices.append(f"gm_{inst}")
        jams_path = BENCH_DIR / "musicnet" / "jams" / f"{piece_id}_30s.jams"
        jam = scorer.notes_to_jams(notes, duration_s=dur, source_label="musicnet_csv", voice_ids=voices)
        scorer.save_jams(jam, jams_path)
        samples.append(
            {
                "sample_id": f"musicnet-{piece_id}",
                "dataset": "MusicNet",
                "subset": "canonical_test_clean",
                "task": "multi_instrument_amt",
                "n_ref_notes": len(notes),
                "excerpt_offset_s": s0,
                "recording_group_id": f"musicnet:{piece_id}",
                "split_policy": "cv",
                "license": "Public Domain recordings / CC-BY-4.0 annotations",
                "commercial_ok": True,
                "contaminated_models": [],
                "audio_relpath": str(clip_wav.relative_to(BENCH_DIR)),
                "jams_relpath": str(jams_path.relative_to(BENCH_DIR)),
                "sha256": sha256_file(clip_wav),
                "jams_sha256": sha256_file(jams_path),
                "duration_s": audio_duration_s(clip_wav),
            }
        )
    print(f"    MusicNet (CLEAN): {len(samples)} pieces")
    return samples


def _parse_bach10_notes(
    txt_path: Path, duration_s: float
) -> tuple[list[tuple[float, float, float]], list[str]]:
    by_voice: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        onset_s = float(parts[0]) / 1000.0
        midi_p = int(float(parts[2]))
        voice = int(float(parts[3]))
        by_voice[voice].append((onset_s, midi_p))
    notes: list[tuple[float, float, float]] = []
    voices: list[str] = []
    for voice, evs in sorted(by_voice.items()):
        evs.sort()
        vname = BACH10_INSTS[voice - 1] if 1 <= voice <= 4 else f"v{voice}"
        for idx, (on, midi_p) in enumerate(evs):
            off = evs[idx + 1][0] - 0.01 if idx + 1 < len(evs) else min(duration_s, on + 1.0)
            off = max(on + 0.05, min(duration_s, off))
            hz = 440.0 * (2.0 ** ((midi_p - 69.0) / 12.0))
            notes.append((on, off, hz))
            voices.append(vname)
    return notes, voices


def build_bach10() -> list[dict[str, Any]]:
    print("==> [6/7] Building Bach10 (4-Level Oracle Modality Ablation Ladder)...")
    samples: list[dict[str, Any]] = []
    for num, (split_pol, piece) in sorted(BACH10_PIECES.items()):
        src_dir = EVAL_DIR / "sources" / "bach10" / piece
        dst_dir = BENCH_DIR / "bach10" / piece
        dst_dir.mkdir(parents=True, exist_ok=True)
        mix_src = src_dir / f"{piece}.wav"
        mix_dst = dst_dir / f"{piece}.wav"
        if not mix_dst.is_file():
            shutil.copy2(mix_src, mix_dst)
        dur = audio_duration_s(mix_dst)
        stem_relpaths: dict[str, str] = {}
        for inst in BACH10_INSTS:
            st_src = src_dir / f"{piece}-{inst}.wav"
            st_dst = dst_dir / f"{piece}-{inst}.wav"
            if not st_dst.is_file():
                shutil.copy2(st_src, st_dst)
            stem_relpaths[inst] = str(st_dst.relative_to(BENCH_DIR))
        txt_src = src_dir / f"{piece}.txt"
        notes, voices = _parse_bach10_notes(txt_src, dur)
        jams_path = dst_dir / f"{piece}.oracle.jams"
        jam = scorer.notes_to_jams(notes, duration_s=dur, source_label="bach10_aligned_txt", voice_ids=voices)
        scorer.save_jams(jam, jams_path)
        samples.append(
            {
                "sample_id": f"bach10-{num}",
                "dataset": "Bach10",
                "subset": split_pol,
                "task": "oracle_modality_ablation",
                "piece": piece,
                "n_ref_notes": len(notes),
                "stem_relpaths": stem_relpaths,
                "recording_group_id": f"bach10:{piece}",
                "split_policy": split_pol,
                "license": "Research use (Bach10_v1.1)",
                "commercial_ok": False,
                "contaminated_models": [],
                "audio_relpath": str(mix_dst.relative_to(BENCH_DIR)),
                "jams_relpath": str(jams_path.relative_to(BENCH_DIR)),
                "sha256": sha256_file(mix_dst),
                "jams_sha256": sha256_file(jams_path),
                "duration_s": dur,
            }
        )
    print(f"    Bach10: {len(samples)} pieces with Mix + 4 Stems + Oracle JAMS")
    return samples


def build_musp_audio_only() -> list[dict[str, Any]]:
    print("==> [7/7] Building MuSP-Bench audio-only P subset (CC-BY-NC-SA-4.0)...")
    qs_path = BENCH_DIR / "musp_p" / "questions.jsonl"
    _download_hf_dataset_file("bryel-labs/MuSP-Bench", "data/questions.jsonl", qs_path)
    qs = [json.loads(ln) for ln in qs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Filter to audio-only Performance subset P on bundled recordings (excluding external BSED 19, 20, 23)
    p_qs = [
        q
        for q in qs
        if q.get("reporting_subset") == "P" and int(q.get("piece_number", -1)) not in (19, 20, 23)
    ]
    # Select representative short/mid/long audio-only pieces (up to 6 compact pieces)
    piece_nums = sorted({int(q["piece_number"]) for q in p_qs})
    # Check piece durations from pieces.jsonl first to pick compact pieces covering Short/Mid/Long cleanly
    pieces_meta_path = BENCH_DIR / "musp_p" / "pieces.jsonl"
    _download_hf_dataset_file("bryel-labs/MuSP-Bench", "data/pieces.jsonl", pieces_meta_path)
    pieces_meta = {
        int(p["piece_number"]): p
        for p in (
            json.loads(ln) for ln in pieces_meta_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
    }
    # Download bundled audio files for pieces that have Short or Mid P questions (compact <= 240s)
    selected_pieces: list[int] = []
    for pn in piece_nums:
        pm = pieces_meta.get(pn, {})
        dur = float(pm.get("audio_duration_seconds") or pm.get("duration_seconds") or 999.0)
        if dur <= 240.0 or len(selected_pieces) < 6:
            selected_pieces.append(pn)
    selected_pieces = sorted(set(selected_pieces))[:8]
    piece_audio: dict[int, Path] = {}
    for pn in selected_pieces:
        rel_hf = f"inputs/audio/piece-{pn:02d}.wav"
        dst = BENCH_DIR / "musp_p" / "audio" / f"piece-{pn:02d}.wav"
        try:
            _download_hf_dataset_file("bryel-labs/MuSP-Bench", rel_hf, dst)
            piece_audio[pn] = dst
        except Exception as exc:
            print(f"    [warn] skipping MuSP piece {pn}: {exc}")

    samples: list[dict[str, Any]] = []
    for q in p_qs:
        pn = int(q["piece_number"])
        if pn not in piece_audio:
            continue
        ap = piece_audio[pn]
        samples.append(
            {
                "sample_id": f"musp-{q['id']}",
                "dataset": "MuSP-Bench-P",
                "subset": "audio_only_P",
                "task": str(q.get("category") or "performance_qa"),
                "operation": str(q.get("operation") or ""),
                "horizon": str(q.get("horizon") or ""),
                "piece_number": pn,
                "question": str(q.get("question") or ""),
                "answers": q.get("answers") or [],
                "answer_format": str(q.get("answer_format") or ""),
                "recording_group_id": f"musp:piece-{pn:02d}",
                "split_policy": "cv",
                "license": "CC-BY-NC-SA-4.0",
                "commercial_ok": False,
                "contaminated_models": [],
                "audio_relpath": str(ap.relative_to(BENCH_DIR)),
                "sha256": sha256_file(ap),
                "duration_s": audio_duration_s(ap),
            }
        )
    print(f"    MuSP-Bench-P: {len(samples)} audio-only P questions across {len(piece_audio)} bundled pieces")
    return samples


def attach_audio_and_segment_identities(
    samples: list[dict[str, Any]],
    audio_root: Path,
    *,
    include_24k: bool = True,
) -> None:
    """Compute and bind file, PCM, and constituent segment identities directly from audio files."""
    for s in samples:
        wav = audio_root / s["audio_relpath"]
        is_mlb = s.get("dataset") == "MusicListenBench"
        ident = cache_provenance.compute_audio_identity(
            wav,
            is_mlb=is_mlb,
            include_24k=include_24k,
        )
        prev_sha = s.get("sha256")
        if prev_sha and prev_sha != ident["sha256"]:
            raise ValueError(
                f"Audio SHA-256 mismatch on disk for {s['sample_id']}: "
                f"disk={ident['sha256']} != source_manifest={prev_sha}"
            )
        s.update(ident)


def assign_group_k_fold(samples: list[dict[str, Any]], n_splits: int = 5) -> dict[str, Any]:
    """Assign GroupKFold(n_splits) over recording/pair/full-audio/segment connected components."""
    return cv_splits.assign_connected_component_folds(samples, n_splits=n_splits)


def render_benchmark_md(manifest: dict[str, Any]) -> str:
    lines = [
        "# Benchmark v0.1 — Leak-Proof Multi-Dataset Music Perception Suite",
        "",
        f"- Manifest SHA-256: `{manifest['manifest_sha256']}`",
        f"- Split Method: `{manifest.get('split_method', '')}`",
        f"- Total Samples: **{manifest['total_samples']}**",
        f"- Unique Audio Files: **{manifest['unique_audio_files']}**",
        (
            "- GroupKFold Zero-Leakage Verified (Full/Segment/Pair/Recording): "
            f"**{manifest['group_kfold_verified']}**"
        ),
        "",
        "## Dataset Breakdown",
        "",
        (
            "| Dataset | Samples | Recording Groups | Connected Components | "
            "Split Policy | License | Commercial OK | Contaminated |"
        ),
        "|---|---:|---:|---:|---|---|---|---|",
    ]
    for ds, info in manifest["by_dataset"].items():
        comm = "YES" if info["commercial_ok"] else "NO (NC/Research)"
        contam = ", ".join(info["contaminated_models"]) if info["contaminated_models"] else "None"
        rec_g = info.get("n_recording_groups", info["n_groups"])
        lines.append(
            f"| `{ds}` | {info['n_samples']} | {rec_g} | {info['n_groups']} | {info['split_policies']} | "
            f"{info['license']} | {comm} | {contam} |"
        )
    lines += [
        "",
        "## Anti-Leakage & Contamination Safeguards",
        "1. **Constituent-Segment Connected-Component `GroupKFold`**: Every CV dataset groups samples by "
        "connected components of `recording_group_id`, paired `(subset, task, item_id)`, full-WAV `sha256` / "
        "`pcm_sha256`, and non-silent constituent A/B segment PCM hashes (native Track A + 24kHz Track B, "
        "including A-matches-B and cross-task links, excluding silent segments below RMS/peak threshold).",
        "2. **Holdout Firewall**: `MUSE` holdout (18 clips) and `Bach10` holdout (`03, 05, 08`) are "
        "tagged `holdout_locked` (`cv_fold: null`) and excluded from all probe training / calibration.",
        "3. **`Dettato x URMP` Isolation**: `URMP` is tagged `split_policy: contaminated_diagnostic` and "
        "`contaminated_models: ['dettato-v2.0.1']` so it is never pooled into clean AMT metrics.",
        "4. **Commercial/NC Labeling**: Every sample carries explicit `license` and `commercial_ok` tags.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from-manifest",
        default="",
        help="Re-split samples from an existing local manifest without modifying the original",
    )
    parser.add_argument(
        "--audio-root",
        default="",
        help="Root directory containing audio_relpath files (default: $BENCH_DIR)",
    )
    parser.add_argument(
        "--out-dir",
        default="",
        help="Write manifest.json and BENCHMARK_V01.md into a new output directory",
    )
    parser.add_argument(
        "--write-repo",
        action="store_true",
        help="Also overwrite eval/bench_v01/manifest_v01.json and BENCHMARK_V01.md (disabled by default)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else BENCH_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_root = Path(args.audio_root) if args.audio_root else BENCH_DIR
    contamination_matrix.write_artifacts(out_dir)
    if args.write_repo:
        contamination_matrix.write_artifacts(REPO_BENCH_DIR)

    src_manifest_sha: str | None = None
    if args.from_manifest:
        src_manifest = json.loads(Path(args.from_manifest).read_text(encoding="utf-8"))
        src_manifest_sha = src_manifest.get("manifest_sha256")
        samples = [dict(s) for s in src_manifest["samples"]]
        # Normalize MLB recording_group_id when source recording is embedded, preserving sha256 & relpaths.
        for s in samples:
            if s.get("dataset") == "MusicListenBench":
                parts = str(s.get("recording_group_id") or "").split(":", 3)
                if len(parts) == 4 and parts[0] == "mlb" and parts[3] != s.get("item_id"):
                    s["recording_group_id"] = f"mlb:{parts[1]}:src:{parts[3]}"
    else:
        samples = []
        samples.extend(build_musiclistenbench())
        samples.extend(build_muse())
        samples.extend(build_pitchbench())
        samples.extend(build_urmp())
        samples.extend(build_musicnet())
        samples.extend(build_bach10())
        samples.extend(build_musp_audio_only())

    attach_audio_and_segment_identities(samples, audio_root, include_24k=True)
    fold_audit = assign_group_k_fold(samples, n_splits=5)

    by_dataset: dict[str, Any] = {}
    for ds in sorted({s["dataset"] for s in samples}):
        ds_rows = [s for s in samples if s["dataset"] == ds]
        contam = sorted({m for r in ds_rows for m in r["contaminated_models"]})
        by_dataset[ds] = {
            "n_samples": len(ds_rows),
            "n_recording_groups": len({r["recording_group_id"] for r in ds_rows}),
            "n_groups": len({r.get("cv_group_id") or r["recording_group_id"] for r in ds_rows}),
            "split_policies": ", ".join(sorted({r["split_policy"] for r in ds_rows})),
            "license": ds_rows[0]["license"],
            "commercial_ok": bool(ds_rows[0]["commercial_ok"]),
            "contaminated_models": contam,
            "cv_audit": fold_audit.get(ds),
        }

    manifest_sha = cv_splits.manifest_digest(samples)
    manifest = {
        "schema": "agent-listening/benchmark-manifest/v0.1",
        "split_method": (
            "connected_components(recording_group_id, paired_item_id, sha256, pcm_sha256, "
            "constituent_segments_native_and_24k_nonsilent)"
        ),
        "source_manifest_sha256": src_manifest_sha,
        "manifest_sha256": manifest_sha,
        "total_samples": len(samples),
        "unique_audio_files": len({s["sha256"] for s in samples}),
        "group_kfold_verified": all(v["zero_leakage"] for v in fold_audit.values()),
        "by_dataset": by_dataset,
        "samples": samples,
    }
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (out_dir / "manifest.json").write_text(text, encoding="utf-8")
    md = render_benchmark_md(manifest)
    (out_dir / "BENCHMARK_V01.md").write_text(md, encoding="utf-8")
    if args.write_repo:
        (REPO_BENCH_DIR / "manifest_v01.json").write_text(text, encoding="utf-8")
        (REPO_BENCH_DIR / "BENCHMARK_V01.md").write_text(md, encoding="utf-8")
    print("\n=== Benchmark v0.1 Built Successfully ===")
    print(f"out_dir:         {out_dir}")
    print(f"manifest_sha256: {manifest_sha}")
    print(f"total_samples:   {len(samples)}")
    print(f"unique_audio:    {manifest['unique_audio_files']}")
    print(f"zero_leakage:    {manifest['group_kfold_verified']}")
    print(f"cv_audit:        {json.dumps(fold_audit, indent=2)}")


if __name__ == "__main__":
    main()
