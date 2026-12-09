"""Extract all-layer frozen representations from MERT-v2-30s and MuQ-large-msd-iter on Colab GPU.

NON-COMMERCIAL RESEARCH TRACK ONLY (both checkpoints are CC-BY-NC-4.0).
Extracts:
  - MusicListenBench (640 clips): splits [clip A] and [clip B] by silence gap and saves
    per-layer mean embeddings for A and B separately -> shape (N, L, D) float16 for A & B,
    plus exact per-layer cosine similarity & L2 distance!
  - MUSE (24 clips): saves 3-segment temporal pooled all-layer embeddings (start/mid/end thirds)
    so probes can capture pitch contour direction without holdout fitting.
  - PitchBench (120 clips): saves full-clip all-layer mean embeddings.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
import torch


def split_mlb_clips(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    hop = max(1, int(0.02 * sr))
    n_fr = n // hop
    env = np.array([float(np.sqrt(np.mean(y[i * hop : (i + 1) * hop] ** 2))) for i in range(n_fr)])
    win_fr = max(5, int(0.60 / 0.02))
    lo = max(1, int(0.20 * n_fr))
    hi = min(n_fr - win_fr - 1, int(0.80 * n_fr))
    if hi <= lo:
        mid = n // 2
        return y[:mid], y[mid:]
    csum = np.concatenate([[0.0], np.cumsum(env)])
    win_means = (csum[lo + win_fr : hi + win_fr] - csum[lo:hi]) / win_fr
    gap_start = lo + int(np.argmin(win_means))
    gap_end = gap_start + win_fr
    thr = max(1e-4, float(np.max(env)) * 0.03)
    while gap_start > int(0.15 * n_fr) and env[gap_start - 1] < thr:
        gap_start -= 1
    while gap_end < int(0.85 * n_fr) and env[gap_end] < thr:
        gap_end += 1
    ca, cb = y[: gap_start * hop], y[gap_end * hop :]
    if len(ca) < sr // 4 or len(cb) < sr // 4:
        mid = n // 2
        return y[:mid], y[mid:]
    return ca, cb


def load_24k(path: Path, max_s: float = 30.0) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1, dtype=np.float32)
    if len(y) > int(max_s * sr):
        y = y[: int(max_s * sr)]
    if sr != 24000:
        y = soxr.resample(y, sr, 24000).astype(np.float32)
    return np.ascontiguousarray(y, dtype=np.float32)


def pool_3_segments(layer_tensor: torch.Tensor) -> np.ndarray:
    """Pool (L, T, D) into 3 temporal thirds -> (L, 3, D) float16."""
    L, T, D = layer_tensor.shape
    if T < 3:
        m = layer_tensor.mean(dim=1, keepdim=True).expand(L, 3, D)
        return m.float().cpu().numpy().astype(np.float16)
    cuts = [0, T // 3, (2 * T) // 3, T]
    segs = [layer_tensor[:, cuts[i] : max(cuts[i] + 1, cuts[i + 1]), :].mean(dim=1) for i in range(3)]
    return torch.stack(segs, dim=1).float().cpu().numpy().astype(np.float16)


def extract_mert2(
    items: list[dict[str, Any]], audio_root: Path, out_path: Path, device: str
) -> dict[str, Any]:
    from transformers import AutoFeatureExtractor, AutoModel

    t0 = time.monotonic()
    repo = "m-a-p/MERT-v2-30s"
    processor = AutoFeatureExtractor.from_pretrained(repo, trust_remote_code=True)
    model = AutoModel.from_pretrained(repo, trust_remote_code=True).eval().to(device)
    print(f"[MERT-v2-30s] Loaded in {time.monotonic() - t0:.1f}s on {device}", flush=True)

    @torch.inference_mode()
    def _forward_layers(wav_24k: np.ndarray) -> torch.Tensor:
        if len(wav_24k) < 2400:
            wav_24k = np.pad(wav_24k, (0, 2400 - len(wav_24k)))
        inputs = processor(wav_24k, sampling_rate=24000, return_tensors="pt").to(device)
        amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
            out = model(**inputs, output_hidden_states=True)
        # Stack hidden states -> (L, T, D)
        hs = torch.stack([h[0] for h in out.hidden_states], dim=0)
        return hs

    return _run_extraction("mert-v2-30s", _forward_layers, items, audio_root, out_path)


def extract_muq(items: list[dict[str, Any]], audio_root: Path, out_path: Path, device: str) -> dict[str, Any]:
    from muq import MuQ

    t0 = time.monotonic()
    model = MuQ.from_pretrained("OpenMuQ/MuQ-large-msd-iter").eval().to(device)
    print(f"[MuQ-large] Loaded in {time.monotonic() - t0:.1f}s on {device}", flush=True)

    @torch.inference_mode()
    def _forward_layers(wav_24k: np.ndarray) -> torch.Tensor:
        if len(wav_24k) < 4800:
            wav_24k = np.pad(wav_24k, (0, 4800 - len(wav_24k)))
        wavs = torch.from_numpy(wav_24k).unsqueeze(0).to(device)
        amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
            out = model(wavs, output_hidden_states=True)
        hs = torch.stack([h[0] for h in out.hidden_states], dim=0)
        return hs

    return _run_extraction("muq-large-msd-iter", _forward_layers, items, audio_root, out_path)


def _run_extraction(
    model_tag: str,
    forward_fn: Any,
    items: list[dict[str, Any]],
    audio_root: Path,
    out_path: Path,
) -> dict[str, Any]:
    t0 = time.monotonic()
    mlb_ids: list[str] = []
    mlb_a_list: list[np.ndarray] = []
    mlb_b_list: list[np.ndarray] = []
    mlb_cos_list: list[np.ndarray] = []
    mlb_l2_list: list[np.ndarray] = []

    muse_ids: list[str] = []
    muse_segs: list[np.ndarray] = []

    pb_ids: list[str] = []
    pb_vecs: list[np.ndarray] = []

    for idx, it in enumerate(items):
        ds = it["dataset"]
        sid = it["sample_id"]
        wav = load_24k(audio_root / it["audio_relpath"], max_s=30.0)
        if ds == "MusicListenBench":
            wa, wb = split_mlb_clips(wav, 24000)
            ha = forward_fn(wa)  # (L, Ta, D)
            hb = forward_fn(wb)  # (L, Tb, D)
            ma = ha.mean(dim=1).float()  # (L, D)
            mb = hb.mean(dim=1).float()  # (L, D)
            cos = torch.nn.functional.cosine_similarity(ma, mb, dim=-1).cpu().numpy().astype(np.float32)
            l2 = torch.norm(ma - mb, dim=-1).cpu().numpy().astype(np.float32)
            mlb_ids.append(sid)
            mlb_a_list.append(ma.cpu().numpy().astype(np.float16))
            mlb_b_list.append(mb.cpu().numpy().astype(np.float16))
            mlb_cos_list.append(cos)
            mlb_l2_list.append(l2)
        elif ds == "MUSE":
            h = forward_fn(wav)
            muse_ids.append(sid)
            muse_segs.append(pool_3_segments(h))
        elif ds == "PitchBench":
            h = forward_fn(wav)
            pb_ids.append(sid)
            pb_vecs.append(h.mean(dim=1).float().cpu().numpy().astype(np.float16))
        if (idx + 1) % 100 == 0 or (idx + 1) == len(items):
            print(f"[{model_tag}] {idx + 1}/{len(items)} ({time.monotonic() - t0:.1f}s)", flush=True)

    elapsed = round(time.monotonic() - t0, 2)
    np.savez_compressed(
        out_path,
        model_tag=np.array(model_tag),
        elapsed_s=np.array(elapsed),
        mlb_ids=np.array(mlb_ids),
        mlb_a=np.stack(mlb_a_list, axis=0) if mlb_a_list else np.zeros((0, 1, 1), dtype=np.float16),
        mlb_b=np.stack(mlb_b_list, axis=0) if mlb_b_list else np.zeros((0, 1, 1), dtype=np.float16),
        mlb_cos=np.stack(mlb_cos_list, axis=0) if mlb_cos_list else np.zeros((0, 1), dtype=np.float32),
        mlb_l2=np.stack(mlb_l2_list, axis=0) if mlb_l2_list else np.zeros((0, 1), dtype=np.float32),
        muse_ids=np.array(muse_ids),
        muse_segs=np.stack(muse_segs, axis=0) if muse_segs else np.zeros((0, 1, 3, 1), dtype=np.float16),
        pb_ids=np.array(pb_ids),
        pb_vecs=np.stack(pb_vecs, axis=0) if pb_vecs else np.zeros((0, 1, 1), dtype=np.float16),
    )
    meta = {
        "model_tag": model_tag,
        "elapsed_s": elapsed,
        "n_mlb": len(mlb_ids),
        "n_muse": len(muse_ids),
        "n_pitchbench": len(pb_ids),
        "n_layers": int(mlb_a_list[0].shape[0]) if mlb_a_list else 0,
        "dim": int(mlb_a_list[0].shape[1]) if mlb_a_list else 0,
    }
    print(f"[{model_tag}] Saved {out_path} ({meta})", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", nargs="+", default=["mert2", "muq"])
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    target_ds = {"MusicListenBench", "MUSE", "PitchBench"}
    items = [s for s in manifest["samples"] if s["dataset"] in target_ds]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_root = Path(args.audio_root)

    summary = {}
    if "mert2" in args.models:
        summary["mert2"] = extract_mert2(items, audio_root, out_dir / "mert_v2_30s_layers.npz", device)
        torch.cuda.empty_cache() if device == "cuda" else None
    if "muq" in args.models:
        summary["muq"] = extract_muq(items, audio_root, out_dir / "muq_large_layers.npz", device)
        torch.cuda.empty_cache() if device == "cuda" else None
    (out_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(summary))


if __name__ == "__main__":
    main()
