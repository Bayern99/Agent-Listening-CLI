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
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
import torch

TRACK_B_PROVENANCE_SCHEMA = "agent-listening/track-b-embeddings/v0.2"
EXTRACTOR_VERSION = "colab_extract_embeddings/v0.2"
MLB_SPLITTER_VERSION = "split_mlb_clips_v1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _sha256_f32(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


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


def _model_revision(repo: str) -> str:
    from huggingface_hub import hf_hub_download

    config = Path(hf_hub_download(repo_id=repo, filename="config.json"))
    return config.parent.name


def extract_mert2(
    items: list[dict[str, Any]],
    audio_root: Path,
    out_path: Path,
    device: str,
    *,
    manifest_sha256: str = "",
) -> dict[str, Any]:
    from transformers import AutoFeatureExtractor, AutoModel

    t0 = time.monotonic()
    repo = "m-a-p/MERT-v2-30s"
    revision = _model_revision(repo)
    processor = AutoFeatureExtractor.from_pretrained(repo, revision=revision, trust_remote_code=True)
    model = AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=True).eval().to(device)
    print(f"[MERT-v2-30s] Loaded in {time.monotonic() - t0:.1f}s on {device} (rev={revision})", flush=True)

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

    return _run_extraction(
        "mert-v2-30s",
        _forward_layers,
        items,
        audio_root,
        out_path,
        model_repo=repo,
        model_revision=revision,
        manifest_sha256=manifest_sha256,
    )


def extract_muq(
    items: list[dict[str, Any]],
    audio_root: Path,
    out_path: Path,
    device: str,
    *,
    manifest_sha256: str = "",
) -> dict[str, Any]:
    from muq import MuQ

    t0 = time.monotonic()
    repo = "OpenMuQ/MuQ-large-msd-iter"
    revision = _model_revision(repo)
    model = MuQ.from_pretrained(repo, revision=revision).eval().to(device)
    print(f"[MuQ-large] Loaded in {time.monotonic() - t0:.1f}s on {device} (rev={revision})", flush=True)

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

    return _run_extraction(
        "muq-large-msd-iter",
        _forward_layers,
        items,
        audio_root,
        out_path,
        model_repo=repo,
        model_revision=revision,
        manifest_sha256=manifest_sha256,
    )


def _run_extraction(
    model_tag: str,
    forward_fn: Any,
    items: list[dict[str, Any]],
    audio_root: Path,
    out_path: Path,
    *,
    model_repo: str = "",
    model_revision: str = "",
    manifest_sha256: str = "",
) -> dict[str, Any]:
    t0 = time.monotonic()
    mlb_ids: list[str] = []
    mlb_audio_sha: list[str] = []
    mlb_pcm_24k_sha: list[str] = []
    mlb_seg_a_sha: list[str] = []
    mlb_seg_b_sha: list[str] = []
    mlb_seg_a_frames: list[int] = []
    mlb_seg_b_frames: list[int] = []
    mlb_a_list: list[np.ndarray] = []
    mlb_b_list: list[np.ndarray] = []
    mlb_cos_list: list[np.ndarray] = []
    mlb_l2_list: list[np.ndarray] = []

    muse_ids: list[str] = []
    muse_audio_sha: list[str] = []
    muse_pcm_24k_sha: list[str] = []
    muse_segs: list[np.ndarray] = []

    pb_ids: list[str] = []
    pb_audio_sha: list[str] = []
    pb_pcm_24k_sha: list[str] = []
    pb_vecs: list[np.ndarray] = []

    seen_ids: set[str] = set()
    for idx, it in enumerate(items):
        ds = it["dataset"]
        sid = str(it["sample_id"])
        if sid in seen_ids:
            raise ValueError(f"[{model_tag}] Duplicate sample_id in extraction manifest: {sid}")
        seen_ids.add(sid)
        wav_path = audio_root / it["audio_relpath"]
        actual_sha = _sha256_file(wav_path)
        if it.get("sha256") and actual_sha != it["sha256"]:
            raise ValueError(
                f"[{model_tag}] Audio SHA-256 mismatch for {sid}: "
                f"disk={actual_sha} != manifest={it['sha256']}"
            )
        wav = load_24k(wav_path, max_s=30.0)
        wav_24k_sha = _sha256_f32(wav)
        if ds == "MusicListenBench":
            wa, wb = split_mlb_clips(wav, 24000)
            ha = forward_fn(wa)  # (L, Ta, D)
            hb = forward_fn(wb)  # (L, Tb, D)
            ma = ha.mean(dim=1).float()  # (L, D)
            mb = hb.mean(dim=1).float()  # (L, D)
            cos = torch.nn.functional.cosine_similarity(ma, mb, dim=-1).cpu().numpy().astype(np.float32)
            l2 = torch.norm(ma - mb, dim=-1).cpu().numpy().astype(np.float32)
            mlb_ids.append(sid)
            mlb_audio_sha.append(actual_sha)
            mlb_pcm_24k_sha.append(wav_24k_sha)
            mlb_seg_a_sha.append(_sha256_f32(wa))
            mlb_seg_b_sha.append(_sha256_f32(wb))
            mlb_seg_a_frames.append(len(wa))
            mlb_seg_b_frames.append(len(wb))
            mlb_a_list.append(ma.cpu().numpy().astype(np.float16))
            mlb_b_list.append(mb.cpu().numpy().astype(np.float16))
            mlb_cos_list.append(cos)
            mlb_l2_list.append(l2)
        elif ds == "MUSE":
            h = forward_fn(wav)
            muse_ids.append(sid)
            muse_audio_sha.append(actual_sha)
            muse_pcm_24k_sha.append(wav_24k_sha)
            muse_segs.append(pool_3_segments(h))
        elif ds == "PitchBench":
            h = forward_fn(wav)
            pb_ids.append(sid)
            pb_audio_sha.append(actual_sha)
            pb_pcm_24k_sha.append(wav_24k_sha)
            pb_vecs.append(h.mean(dim=1).float().cpu().numpy().astype(np.float16))
        if (idx + 1) % 100 == 0 or (idx + 1) == len(items):
            print(f"[{model_tag}] {idx + 1}/{len(items)} ({time.monotonic() - t0:.1f}s)", flush=True)

    elapsed = round(time.monotonic() - t0, 2)
    preprocess_cfg = {
        "sample_rate": 24000,
        "max_s": 30.0,
        "mlb_splitter": MLB_SPLITTER_VERSION,
    }
    np.savez_compressed(
        out_path,
        schema=np.array(TRACK_B_PROVENANCE_SCHEMA),
        extractor_version=np.array(EXTRACTOR_VERSION),
        model_tag=np.array(model_tag),
        model_repo=np.array(model_repo),
        model_revision=np.array(model_revision),
        manifest_sha256=np.array(manifest_sha256),
        preprocess_config=np.array(json.dumps(preprocess_cfg, sort_keys=True)),
        elapsed_s=np.array(elapsed),
        mlb_ids=np.array(mlb_ids),
        mlb_audio_sha256=np.array(mlb_audio_sha),
        mlb_pcm_24k_sha256=np.array(mlb_pcm_24k_sha),
        mlb_seg_a_pcm_sha256=np.array(mlb_seg_a_sha),
        mlb_seg_b_pcm_sha256=np.array(mlb_seg_b_sha),
        mlb_seg_a_frames=np.array(mlb_seg_a_frames, dtype=np.int64),
        mlb_seg_b_frames=np.array(mlb_seg_b_frames, dtype=np.int64),
        mlb_a=np.stack(mlb_a_list, axis=0) if mlb_a_list else np.zeros((0, 1, 1), dtype=np.float16),
        mlb_b=np.stack(mlb_b_list, axis=0) if mlb_b_list else np.zeros((0, 1, 1), dtype=np.float16),
        mlb_cos=np.stack(mlb_cos_list, axis=0) if mlb_cos_list else np.zeros((0, 1), dtype=np.float32),
        mlb_l2=np.stack(mlb_l2_list, axis=0) if mlb_l2_list else np.zeros((0, 1), dtype=np.float32),
        muse_ids=np.array(muse_ids),
        muse_audio_sha256=np.array(muse_audio_sha),
        muse_pcm_24k_sha256=np.array(muse_pcm_24k_sha),
        muse_segs=np.stack(muse_segs, axis=0) if muse_segs else np.zeros((0, 1, 3, 1), dtype=np.float16),
        pb_ids=np.array(pb_ids),
        pb_audio_sha256=np.array(pb_audio_sha),
        pb_pcm_24k_sha256=np.array(pb_pcm_24k_sha),
        pb_vecs=np.stack(pb_vecs, axis=0) if pb_vecs else np.zeros((0, 1, 1), dtype=np.float16),
    )
    meta = {
        "schema": TRACK_B_PROVENANCE_SCHEMA,
        "extractor_version": EXTRACTOR_VERSION,
        "model_tag": model_tag,
        "model_repo": model_repo,
        "model_revision": model_revision,
        "manifest_sha256": manifest_sha256,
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
    man_sha = str(manifest.get("manifest_sha256") or "")
    if "mert2" in args.models:
        summary["mert2"] = extract_mert2(
            items, audio_root, out_dir / "mert_v2_30s_layers.npz", device, manifest_sha256=man_sha
        )
        torch.cuda.empty_cache() if device == "cuda" else None
    if "muq" in args.models:
        summary["muq"] = extract_muq(
            items, audio_root, out_dir / "muq_large_layers.npz", device, manifest_sha256=man_sha
        )
        torch.cuda.empty_cache() if device == "cuda" else None
    (out_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(summary))


if __name__ == "__main__":
    main()
