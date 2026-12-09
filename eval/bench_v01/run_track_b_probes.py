"""Stage 2b: Fixed-Budget Weighted-Layer Probes + Temperature Scaling for MERT-v2-30s and MuQ.

NON-COMMERCIAL RESEARCH TRACK ONLY (both MERT-v2-30s and MuQ-large-msd-iter are CC-BY-NC-4.0).
Strictly enforces recording-grouped GroupKFold(5) from Benchmark v0.1 manifest, fits post-hoc
Temperature Scaling strictly on inner calibration folds, and NEVER trains on holdout_locked splits.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorer  # noqa: E402

EVAL_DIR = Path(
    os.environ.get("AGENT_LISTENING_EVAL_DIR") or (Path.home() / ".cache" / "agent-listening-eval")
)
BENCH_DIR = EVAL_DIR / "bench_v01"
REPO_BENCH_DIR = Path(__file__).resolve().parent


class WeightedLayerProbe(nn.Module):
    """Learnable softmax layer weights alpha_l + linear classifier head (fixed budget)."""

    def __init__(self, n_layers: int, feat_dim: int, n_classes: int) -> None:
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(feat_dim)
        self.head = nn.Linear(feat_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input tensor shape: (B, L, D)
        w = torch.softmax(self.layer_logits, dim=0)
        pooled = torch.einsum("l,bld->bd", w, x)
        return self.head(self.norm(pooled))

    def layer_weights(self) -> np.ndarray:
        with torch.no_grad():
            return torch.softmax(self.layer_logits, dim=0).cpu().numpy()


def _train_weighted_probe(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    n_classes: int,
    steps: int = 160,
    lr: float = 2e-2,
    weight_decay: float = 2e-2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-budget PyTorch training on CPU/MPS; returns (val_logits, layer_weights)."""
    torch.manual_seed(seed)
    n_layers, feat_dim = x_tr.shape[1], x_tr.shape[2]
    # Standardize per-dimension using training statistics only
    mean = x_tr.mean(axis=0, keepdims=True)
    std = x_tr.std(axis=0, keepdims=True) + 1e-5
    xtr_t = torch.from_numpy(((x_tr - mean) / std).astype(np.float32))
    ytr_t = torch.from_numpy(y_tr.astype(np.int64))
    xva_t = torch.from_numpy(((x_va - mean) / std).astype(np.float32))

    model = WeightedLayerProbe(n_layers, feat_dim, n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        logits = model(xtr_t)
        loss = loss_fn(logits, ytr_t)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        va_logits = model(xva_t).cpu().numpy().astype(np.float64)
    return va_logits, model.layer_weights()


def eval_mlb_ssl(
    model_name: str,
    npz_path: Path,
    mlb_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    data = np.load(npz_path, allow_pickle=False)
    id_to_idx = {str(s): i for i, s in enumerate(data["mlb_ids"].tolist())}
    mlb_a = data["mlb_a"].astype(np.float32)  # (N, L, D)
    mlb_b = data["mlb_b"].astype(np.float32)
    mlb_cos = data["mlb_cos"].astype(np.float32)  # (N, L)
    mlb_l2 = data["mlb_l2"].astype(np.float32)
    n_layers = int(mlb_a.shape[1])

    raw_records: list[dict[str, Any]] = []
    cal_records: list[dict[str, Any]] = []
    sim_records: list[dict[str, Any]] = []
    layer_weights_by_task: dict[str, list[np.ndarray]] = defaultdict(list)
    temps_by_task: dict[str, list[float]] = defaultdict(list)

    for task in ("Q1_melody", "Q2_harmony", "Q3_timbre", "Q4_rhythm"):
        t_samples = [s for s in mlb_samples if s["task"] == task and s["sample_id"] in id_to_idx]
        idxs = [id_to_idx[s["sample_id"]] for s in t_samples]
        a_sub = mlb_a[idxs]
        b_sub = mlb_b[idxs]
        cos_sub = mlb_cos[idxs]
        l2_sub = mlb_l2[idxs]
        # Build task-appropriate pair interaction tensor (N, L, F):
        # Symmetric tasks (Q1/Q2/Q3): [|a - b|, a * b, cos, l2] (reduced via dim-chunk or full |a-b|)
        # Directional task (Q4_rhythm: A faster vs B faster): [a - b] preserves A vs B direction!
        if task == "Q4_rhythm":
            # Honor exact faster vs slower/leisurely prompt polarity so Track B is evaluated fairly!
            pols = np.array(
                [
                    -1.0
                    if (
                        "slower" in str(s.get("prompt", "")).lower()
                        or "leisurely" in str(s.get("prompt", "")).lower()
                    )
                    else 1.0
                    for s in t_samples
                ],
                dtype=np.float32,
            )[:, None, None]
            x_full = (a_sub - b_sub) * pols  # (N, L, D)
        else:
            # Concatenate |a-b| with scalar cos & l2 broadcast? Better: |a - b| + (a*b) normalized
            a_n = a_sub / (np.linalg.norm(a_sub, axis=-1, keepdims=True) + 1e-6)
            b_n = b_sub / (np.linalg.norm(b_sub, axis=-1, keepdims=True) + 1e-6)
            x_full = np.abs(a_n - b_n)  # (N, L, D)

        x_sim = np.concatenate([cos_sub, l2_sub], axis=1)  # (N, 2L)
        y = np.array([0 if s["gold"] == "A" else 1 for s in t_samples], dtype=np.int64)
        folds = np.array([int(s["cv_fold"]) for s in t_samples], dtype=np.int64)
        unique_folds = sorted(set(folds.tolist()))

        for val_f in unique_folds:
            tr_m = folds != val_f
            va_m = folds == val_f
            # Inner fold strictly inside tr_m for Temperature Scaling
            tr_idxs = np.where(tr_m)[0]
            tr_folds = folds[tr_idxs]
            inner_f = sorted(set(tr_folds.tolist()))[0]
            in_tr = tr_folds != inner_f
            in_cal = tr_folds == inner_f

            cal_logits, _ = _train_weighted_probe(
                x_full[tr_idxs[in_tr]], y[tr_idxs[in_tr]], x_full[tr_idxs[in_cal]], n_classes=2, seed=val_f
            )
            t_star = scorer.fit_temperature(cal_logits, y[tr_idxs[in_cal]])
            temps_by_task[task].append(round(t_star, 3))

            va_logits, lw = _train_weighted_probe(
                x_full[tr_m], y[tr_m], x_full[va_m], n_classes=2, seed=val_f
            )
            layer_weights_by_task[task].append(lw)
            p_raw = scorer.softmax(va_logits, temperature=1.0)
            p_cal = scorer.softmax(va_logits, temperature=t_star)

            # Also scalar similarity-only logistic probe (only for symmetric Q1-Q3; for Q4 use full)
            if task != "Q4_rhythm":
                sc = StandardScaler()
                clf = LogisticRegression(C=0.5, max_iter=500, random_state=val_f)
                clf.fit(sc.fit_transform(x_sim[tr_m]), y[tr_m])
                dec = clf.decision_function(sc.transform(x_sim[va_m]))
                p_sim = scorer.softmax(np.stack([-dec, dec], axis=1), temperature=1.0)
            else:
                p_sim = p_cal

            for pos, orig_i in enumerate(np.where(va_m)[0]):
                s = t_samples[orig_i]
                base = {
                    "sample_id": s["sample_id"],
                    "item_id": s["item_id"],
                    "split": "real" if s["subset"].startswith("real") else "rendered",
                    "task": s["task"],
                    "kind": s["kind"],
                    "factor": s["factor"],
                    "gold": s["gold"],
                }
                raw_records.append(
                    {
                        **base,
                        "pred": "A" if p_raw[pos, 0] >= 0.5 else "B",
                        "probs": [round(float(p_raw[pos, 0]), 4), round(float(p_raw[pos, 1]), 4)],
                    }
                )
                cal_records.append(
                    {
                        **base,
                        "pred": "A" if p_cal[pos, 0] >= 0.5 else "B",
                        "probs": [round(float(p_cal[pos, 0]), 4), round(float(p_cal[pos, 1]), 4)],
                    }
                )
                sim_records.append(
                    {
                        **base,
                        "pred": "A" if p_sim[pos, 0] >= 0.5 else "B",
                        "probs": [round(float(p_sim[pos, 0]), 4), round(float(p_sim[pos, 1]), 4)],
                    }
                )

    raw_sc = scorer.score_musiclistenbench(raw_records)
    cal_sc = scorer.score_musiclistenbench(cal_records)
    sim_sc = scorer.score_musiclistenbench(sim_records)
    top_layers = {}
    for task, lws in layer_weights_by_task.items():
        mean_w = np.mean(np.stack(lws, axis=0), axis=0)
        order = np.argsort(-mean_w)[:5]
        top_layers[task] = [{"layer": int(idx), "weight": round(float(mean_w[idx]), 4)} for idx in order]

    print(
        f"  [{model_name}] MLB Weighted-Layer Raw:  Acc={raw_sc['overall']['overall']['rate']:.1%}, "
        f"Joint={raw_sc['overall']['joint_consistency']['rate']:.1%}, "
        f"ECE={raw_sc['overall']['calibration']['ece_uniform']}"
    )
    print(
        f"  [{model_name}] MLB Weighted-Layer TCal: Acc={cal_sc['overall']['overall']['rate']:.1%}, "
        f"Joint={cal_sc['overall']['joint_consistency']['rate']:.1%}, "
        f"ECE={cal_sc['overall']['calibration']['ece_uniform']}, "
        f"Brier={cal_sc['overall']['calibration']['brier']}"
    )
    for t in ("Q1_melody", "Q2_harmony", "Q3_timbre", "Q4_rhythm"):
        cj = cal_sc["by_task"][t]["joint_consistency"]["rate"]
        ca = cal_sc["by_task"][t]["overall"]["rate"]
        sj = sim_sc["by_task"][t]["joint_consistency"]["rate"]
        print(
            f"      {t:12s}: cal_joint={cj:.1%} cal_acc={ca:.1%} "
            f"sim_only_joint={sj:.1%} top_layer={top_layers[t][0]}"
        )

    return {
        "n_layers": n_layers,
        "weighted_probe_raw": raw_sc,
        "weighted_probe_calibrated": cal_sc,
        "sim_probe": sim_sc,
        "median_temperatures": {t: round(float(np.median(v)), 3) for t, v in temps_by_task.items()},
        "top_layers_by_task": top_layers,
        "cal_records": cal_records,
    }


def eval_muse_ssl(model_name: str, npz_path: Path, muse_samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit ONLY on 6 pilot MUSE clips (never holdout!) and evaluate blind on 18 holdout clips."""
    data = np.load(npz_path, allow_pickle=False)
    id_to_idx = {str(s): i for i, s in enumerate(data["muse_ids"].tolist())}
    segs = data["muse_segs"].astype(np.float32)  # (N, L, 3, D)
    # Build temporal difference features: [seg1 - seg0, seg2 - seg1] -> (N, L, 2D)
    diffs = np.concatenate(
        [segs[:, :, 1, :] - segs[:, :, 0, :], segs[:, :, 2, :] - segs[:, :, 1, :]], axis=-1
    )
    lbls = ("A", "B", "C", "D")
    pilot = [s for s in muse_samples if s["subset"] == "pilot" and s["sample_id"] in id_to_idx]
    hold = [s for s in muse_samples if s["subset"] == "holdout_locked" and s["sample_id"] in id_to_idx]

    x_p = diffs[[id_to_idx[s["sample_id"]] for s in pilot]]
    y_p = np.array([lbls.index(s["gold"]) for s in pilot], dtype=np.int64)
    x_h = diffs[[id_to_idx[s["sample_id"]] for s in hold]]
    y_h = np.array([lbls.index(s["gold"]) for s in hold], dtype=np.int64)

    va_logits, _lw = _train_weighted_probe(
        x_p, y_p, x_h, n_classes=4, steps=120, lr=1e-2, weight_decay=0.1, seed=0
    )
    probs_h = scorer.softmax(va_logits, temperature=1.5)
    preds_h = np.argmax(probs_h, axis=1)
    k = int(np.sum(preds_h == y_h))
    cal = scorer.compute_ece(probs_h, y_h, n_bins=5)
    print(
        f"  [{model_name}] MUSE (pilot 6 -> blind holdout 18): "
        f"{k}/18 ({k / 18:.1%}), ECE={cal['ece_uniform']}"
    )
    return {
        "train_split": "pilot_6_only (missing 1 class or 1-2 examples/class)",
        "holdout_18_accuracy": scorer.wilson_ci(k, len(hold)),
        "calibration": cal,
    }


def eval_pitchbench_ssl(model_name: str, npz_path: Path, pb_samples: list[dict[str, Any]]) -> dict[str, Any]:
    data = np.load(npz_path, allow_pickle=False)
    id_to_idx = {str(s): i for i, s in enumerate(data["pb_ids"].tolist())}
    vecs = data["pb_vecs"].astype(np.float32)  # (N, L, D)

    by_sub: dict[str, Any] = {}
    tot_k = 0
    tot_n = 0
    for sub in ("a1_single_pitch", "c1_chord_count", "c2_dyad_interval", "c3_chord_quality"):
        s_rows = [s for s in pb_samples if s["subset"] == sub and s["sample_id"] in id_to_idx]
        uniq_cls = sorted({str(s["gold"]) for s in s_rows})
        cls_map = {c: i for i, c in enumerate(uniq_cls)}
        x = vecs[[id_to_idx[s["sample_id"]] for s in s_rows]]
        y = np.array([cls_map[str(s["gold"])] for s in s_rows], dtype=np.int64)
        folds = np.array([int(s["cv_fold"]) for s in s_rows], dtype=np.int64)
        all_probs = np.zeros((len(s_rows), len(uniq_cls)), dtype=np.float64)
        for val_f in sorted(set(folds.tolist())):
            tr_m = folds != val_f
            va_m = folds == val_f
            logits, _ = _train_weighted_probe(
                x[tr_m], y[tr_m], x[va_m], n_classes=len(uniq_cls), steps=140, seed=val_f
            )
            all_probs[va_m] = scorer.softmax(logits, temperature=1.0)
        preds = np.argmax(all_probs, axis=1)
        k = int(np.sum(preds == y))
        tot_k += k
        tot_n += len(s_rows)
        by_sub[sub] = {
            "n_classes": len(uniq_cls),
            "accuracy": scorer.wilson_ci(k, len(s_rows)),
            "calibration": scorer.compute_ece(all_probs, y, n_bins=5),
        }
        print(f"  [{model_name}] PitchBench/{sub}: {k}/{len(s_rows)} ({k / len(s_rows):.1%})")
    return {"by_subtask": by_sub, "overall": scorer.wilson_ci(tot_k, tot_n)}


def eval_track_a_plus_b_fusion(
    track_a_feats_path: Path,
    ssl_cal_records: list[dict[str, Any]],
    ssl_name: str,
) -> dict[str, Any]:
    """Late log-odds fusion of Track A commercial neural-symbolic + Track B NC SSL probe (GroupKFold)."""
    if not track_a_feats_path.is_file():
        return {}
    ta_rows = json.loads(track_a_feats_path.read_text(encoding="utf-8"))
    if len(ta_rows) < 600:
        return {}
    ssl_by_id = {r["sample_id"]: r for r in ssl_cal_records}
    # Fuse Track A zero-shot + SSL calibrated probs strictly via GroupKFold
    fused: list[dict[str, Any]] = []
    for task in ("Q1_melody", "Q2_harmony", "Q3_timbre", "Q4_rhythm"):
        rows = [r for r in ta_rows if r["task"] == task and r["sample_id"] in ssl_by_id]
        feat_keys = sorted(
            k for k, v in rows[0]["features"].items() if isinstance(v, (int, float)) or v is None
        )
        x_list = []
        for r in rows:
            f = r["features"]
            pol = (
                -1.0
                if (
                    task == "Q4_rhythm"
                    and (
                        "slower" in str(r.get("prompt", "")).lower()
                        or "leisurely" in str(r.get("prompt", "")).lower()
                    )
                )
                else 1.0
            )
            vec = []
            for k in feat_keys:
                val = float(f.get(k) or 0.0) if f.get(k) is not None else 0.0
                if k in (
                    "max_shift_resid_st",
                    "mean_shift_resid_st",
                    "dtw_interval",
                    "dtw_centered",
                    "f0_dtw_st",
                ):
                    val = float(np.log1p(max(0.0, val)))
                if task == "Q4_rhythm" and k in (
                    "beat_log_ratio",
                    "onset_log_ratio",
                    "rate_log_ratio",
                    "onset_warp_log_rho",
                    "ac_lag_log_ratio",
                    "peak_rate_log_ratio",
                ):
                    val *= pol
                vec.append(val)
            x_list.append(vec)
        x_ta = np.asarray(x_list, dtype=np.float64)
        p_ssl = np.array([ssl_by_id[r["sample_id"]]["probs"][0] for r in rows], dtype=np.float64)
        logit_ssl = np.log(np.clip(p_ssl, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - p_ssl, 1e-4, 1.0 - 1e-4))[:, None]
        X = np.concatenate([x_ta, logit_ssl], axis=1)
        y = np.array([0 if r["gold"] == "A" else 1 for r in rows], dtype=np.int64)
        folds = np.array([int(r["cv_fold"]) for r in rows], dtype=np.int64)
        for val_f in sorted(set(folds.tolist())):
            tr_m = folds != val_f
            va_m = folds == val_f
            sc = StandardScaler()
            clf = LogisticRegression(C=0.5, max_iter=500, random_state=val_f)
            clf.fit(sc.fit_transform(X[tr_m]), y[tr_m])
            dec = clf.decision_function(sc.transform(X[va_m]))
            probs = scorer.softmax(np.stack([-dec, dec], axis=1), temperature=1.0)
            for pos, idx in enumerate(np.where(va_m)[0]):
                r = rows[idx]
                fused.append(
                    {
                        "sample_id": r["sample_id"],
                        "item_id": r["item_id"],
                        "split": r["split"],
                        "task": r["task"],
                        "kind": r["kind"],
                        "factor": r["factor"],
                        "gold": r["gold"],
                        "pred": "A" if probs[pos, 0] >= 0.5 else "B",
                        "probs": [round(float(probs[pos, 0]), 4), round(float(probs[pos, 1]), 4)],
                    }
                )
    sc_f = scorer.score_musiclistenbench(fused)
    print(
        f"  [Fusion TrackA+{ssl_name} (NC)] MLB Overall={sc_f['overall']['overall']['rate']:.1%}, "
        f"Joint={sc_f['overall']['joint_consistency']['rate']:.1%}, "
        f"ECE={sc_f['overall']['calibration']['ece_uniform']}"
    )
    return sc_f


def main() -> None:
    manifest = json.loads((BENCH_DIR / "manifest.json").read_text(encoding="utf-8"))
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in manifest["samples"]:
        by_ds[s["dataset"]].append(s)

    emb_dir = BENCH_DIR / "embeddings"
    ext_meta = (
        json.loads((emb_dir / "extraction_summary.json").read_text(encoding="utf-8"))
        if (emb_dir / "extraction_summary.json").is_file()
        else {}
    )
    out: dict[str, Any] = {
        "schema": "agent-listening/track-b-probes/v0.1",
        "license_notice": (
            "NON-COMMERCIAL RESEARCH ONLY: MERT-v2-30s and MuQ-large-msd-iter carry CC-BY-NC-4.0 weights."
        ),
        "commercial_ok": False,
        "colab_extraction": ext_meta,
        "models": {},
        "fusions_nc": {},
    }

    for tag, fname in (
        ("mert-v2-30s", "mert_v2_30s_layers.npz"),
        ("muq-large-msd-iter", "muq_large_layers.npz"),
    ):
        p = emb_dir / fname
        if not p.is_file():
            print(f"[warn] missing {p}, skipping {tag}")
            continue
        t0 = time.monotonic()
        print(f"\n==> [Track B - CC-BY-NC] Running GroupKFold(5) Weighted-Layer Probes for {tag}...")
        mlb_res = eval_mlb_ssl(tag, p, by_ds["MusicListenBench"])
        muse_res = eval_muse_ssl(tag, p, by_ds["MUSE"])
        pb_res = eval_pitchbench_ssl(tag, p, by_ds["PitchBench"])
        cal_recs = mlb_res.pop("cal_records")
        out["models"][tag] = {
            "license": "CC-BY-NC-4.0",
            "commercial_ok": False,
            "probe_train_wall_s": round(time.monotonic() - t0, 2),
            "musiclistenbench": mlb_res,
            "muse_pilot6_to_holdout18": muse_res,
            "pitchbench": pb_res,
        }
        ta_feat = BENCH_DIR / "track_a_mlb_features.json"
        if ta_feat.is_file():
            out["fusions_nc"][f"track_a_plus_{tag}"] = eval_track_a_plus_b_fusion(ta_feat, cal_recs, tag)

    text = json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    (BENCH_DIR / "results_track_b.json").write_text(text, encoding="utf-8")
    (REPO_BENCH_DIR / "results_track_b.json").write_text(text, encoding="utf-8")
    print("\n=== Track B Weighted-Layer Probe Evaluation Complete ===")
    print("Wrote eval/bench_v01/results_track_b.json")


if __name__ == "__main__":
    main()
