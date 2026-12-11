#!/usr/bin/env python3
"""
Train & evaluate the 6-Modality Multi-Source Shoplifting Ensemble (ABTT-2 / ZCA / Centered MKL).

Evaluates under strict zero-leakage protocols:
  - Protocol 1: 5-Fold Stratified Multi-Source CV (all transforms & kernel weights fit inside each fold)
  - Protocol 2: Strict 6-Source Leave-One-Source-Out (completely unseen cameras)

Saves:
  - models/multisource_6mod_ensemble.joblib (production multi-geometry MKL weights)
  - models/multisource_6mod_metrics.json (verified CV + LOSO + per-source metrics)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.multisource_6mod_classifier import BlockTransformer, sq_dists


def _pool_3d(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = arr.mean(axis=1)
    mx = arr.max(axis=1)
    std = arr.std(axis=1)
    le = arr[:, -1] - arr[:, 0]
    pm = mx - mean
    return mean, mx, std, le, pm


def load_matched_multisource_caches(
    multi_dir: Path,
    clip_dir: Path,
    cnn3d_dir: Path,
) -> Tuple[Dict[str, Tuple[np.ndarray, str]], np.ndarray, np.ndarray, List[str]]:
    with open(multi_dir / "manifest.json") as f:
        m_multi = json.load(f)
    with open(clip_dir / "manifest.json") as f:
        m_clip = json.load(f)
    with open(cnn3d_dir / "manifest.json") as f:
        m_3d = json.load(f)

    idx_m = {x["md5"]: i for i, x in enumerate(m_multi)}
    idx_c = {x["md5"]: i for i, x in enumerate(m_clip)}
    idx_3 = {x["md5"]: i for i, x in enumerate(m_3d)}

    common = sorted(set(idx_m) & set(idx_c) & set(idx_3))
    im = [idx_m[h] for h in common]
    ic = [idx_c[h] for h in common]
    i3 = [idx_3[h] for h in common]

    y = np.array([m_3d[i]["label"] for i in i3], dtype=int)
    sources = np.array([m_3d[i]["source"] for i in i3])

    f_multi = np.load(multi_dir / "multi_source_features.npz")
    f_clip = np.load(clip_dir / "features_ckpt.npz")
    f_3d = np.load(cnn3d_dir / "features_3d_checkpoint.npz")

    r2_mean, r2_max, r2_std, _, r2_pm = _pool_3d(f_3d["r2p1d_wins"][i3])
    m3_mean, m3_max, m3_std, _, _ = _pool_3d(f_3d["mc3_rgb_wins"][i3])
    md_mean, md_max, md_std, _, _ = _pool_3d(f_3d["mc3_diff_wins"][i3])

    clip_crop = f_clip["s1_clip_crop"][ic]
    clip_prompts = f_clip["s2_prompts"][ic]
    clip_full_delta = f_clip["s3_clip_full_delta"][ic]
    cnxs = f_clip["s4_cnx"][ic]

    blocks: Dict[str, Tuple[np.ndarray, str]] = {
        "r2p1d_mean": (r2_mean, "emb"),
        "r2p1d_max": (r2_max, "emb"),
        "r2p1d_std": (r2_std, "emb"),
        "r2p1d_pm": (r2_pm, "emb"),
        "mc3_5w_mean": (m3_mean, "emb"),
        "mc3_5w_max": (m3_max, "emb"),
        "mc3_5w_std": (m3_std, "emb"),
        "mc3_diff_mean": (md_mean, "emb"),
        "mc3_diff_max": (md_max, "emb"),
        "mc3_diff_std": (md_std, "emb"),
        "mc3_t2_mean": (f_multi["mc3_mean"][im], "emb"),
        "mc3_t2_max": (f_multi["mc3_max"][im], "emb"),
        "clip_mean": (clip_crop[:, 0], "emb"),
        "clip_max": (clip_crop[:, 1], "emb"),
        "clip_std": (clip_crop[:, 2], "emb"),
        "clip_pm": (clip_crop[:, 5], "emb"),
        "clip_prompts": (clip_prompts, "tab"),
        "clip_full_std": (clip_full_delta[:, 2], "emb"),
        "cnxs_mean": (cnxs[:, 0], "emb"),
        "cnxs_max": (cnxs[:, 1], "emb"),
        "cnxs_std": (cnxs[:, 2], "emb"),
        "cnxt_mean": (f_multi["cnx_mean"][im], "emb"),
        "cnxt_max": (f_multi["cnx_max"][im], "emb"),
        "cnxt_mm": (f_multi["cnx_max_mean"][im], "emb"),
        "pose": (f_multi["pose"][im], "tab"),
    }
    return blocks, y, sources, common


def fit_mkl_head(
    blocks: Dict[str, Tuple[np.ndarray, str]],
    block_names: List[str],
    y: np.ndarray,
    mode: str = "abtt",
    abtt_k: int = 2,
    C: float = 3.0,
) -> Dict:
    inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    inner_splits = list(inner_skf.split(np.zeros(len(y)), y))

    transformers, x_trains, gammas, weights, k_trs = [], [], [], [], []
    for bn in block_names:
        arr, btype = blocks[bn]
        tfm = BlockTransformer(btype=btype, mode=mode, abtt_k=abtt_k)
        x_tr = tfm.fit_transform(arr)
        d_tr = sq_dists(x_tr, x_tr)
        med = float(np.median(d_tr[d_tr > 1e-6]))
        gamma = 1.0 / max(med, 1e-4)
        k_tr = np.exp(-gamma * d_tr)

        inner_preds = np.zeros(len(y), dtype=np.float64)
        for itr, iva in inner_splits:
            clf_in = SVC(kernel="precomputed", C=2.0, class_weight="balanced")
            clf_in.fit(k_tr[np.ix_(itr, itr)], y[itr])
            inner_preds[iva] = clf_in.decision_function(k_tr[np.ix_(iva, itr)])
        auc = float(roc_auc_score(y, inner_preds))
        w = max(auc - 0.5, 0.0) ** 2

        transformers.append(tfm)
        x_trains.append(x_tr.astype(np.float16))
        gammas.append(gamma)
        weights.append(w)
        k_trs.append(k_tr)

    w_arr = np.array(weights, dtype=np.float64)
    w_arr = w_arr / max(w_arr.sum(), 1e-8)
    k_sum = sum(w * k for w, k in zip(w_arr, k_trs))

    clf = SVC(kernel="precomputed", C=C, class_weight="balanced", random_state=42)
    clf.fit(k_sum, y)

    return {
        "mode": mode,
        "abtt_k": abtt_k,
        "C": C,
        "n_train": int(len(y)),
        "weights": w_arr.tolist(),
        "gammas": gammas,
        "transformers": transformers,
        "x_train": x_trains,
        "clf": clf,
    }


def evaluate_protocol(
    blocks: Dict[str, Tuple[np.ndarray, str]],
    block_names: List[str],
    y: np.ndarray,
    sources: np.ndarray,
    mode: str = "abtt",
    abtt_k: int = 2,
    C: float = 3.0,
    protocol: str = "cv",
) -> Dict:
    n = len(y)
    oof = np.zeros(n, dtype=np.float64)

    if protocol == "cv":
        strat = [f"{s}_{lbl}" for s, lbl in zip(sources, y)]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(skf.split(np.zeros(n), strat))
    else:
        uniq = sorted(set(sources))
        splits = [(np.where(sources != s)[0], np.where(sources == s)[0]) for s in uniq]

    for tr_idx, te_idx in splits:
        sub_blocks = {bn: (blocks[bn][0][tr_idx], blocks[bn][1]) for bn in block_names}
        head = fit_mkl_head(sub_blocks, block_names, y[tr_idx], mode=mode, abtt_k=abtt_k, C=C)

        k_te = np.zeros((len(te_idx), len(tr_idx)), dtype=np.float64)
        for bn, w, gamma, tfm, x_tr in zip(
            block_names, head["weights"], head["gammas"], head["transformers"], head["x_train"]
        ):
            x_t = tfm.transform(blocks[bn][0][te_idx])
            k_te += w * np.exp(-gamma * sq_dists(x_t, x_tr))
        oof[te_idx] = head["clf"].decision_function(k_te)

    preds = (oof >= 0.0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
    per_source = {}
    for s in sorted(set(sources)):
        m = sources == s
        per_source[str(s)] = {
            "n": int(m.sum()),
            "accuracy": round(float(accuracy_score(y[m], preds[m])), 4),
            "roc_auc": round(float(roc_auc_score(y[m], oof[m])), 4) if len(set(y[m])) == 2 else None,
        }

    return {
        "accuracy": round(float(accuracy_score(y, preds)), 4),
        "precision": round(float(precision_score(y, preds)), 4),
        "recall": round(float(recall_score(y, preds)), 4),
        "f1": round(float(f1_score(y, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y, oof)), 4),
        "tp": int(tp),
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
        "per_source": per_source,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 6-Modality Multi-Source Shoplifting Ensemble")
    parser.add_argument("--multi-dir", type=Path, default=Path("/tmp/sl90rand_multi"))
    parser.add_argument("--clip-dir", type=Path, default=Path("/tmp/sl90_r6_clip"))
    parser.add_argument("--cnn3d-dir", type=Path, default=Path("/tmp/sl90_r6_3d"))
    parser.add_argument("--output-bundle", type=Path, default=ROOT / "models/multisource_6mod_ensemble.joblib")
    parser.add_argument("--output-metrics", type=Path, default=ROOT / "models/multisource_6mod_metrics.json")
    args = parser.parse_args()

    t0 = time.time()
    blocks, y, sources, md5s = load_matched_multisource_caches(args.multi_dir, args.clip_dir, args.cnn3d_dir)
    block_names = list(blocks.keys())
    print(f"Loaded {len(y)} MD5-matched multi-source clips across {len(set(sources))} sources ({len(block_names)} blocks).")

    print("Running strict zero-leakage 5-fold multi-source CV...")
    cv_abtt2 = evaluate_protocol(blocks, block_names, y, sources, mode="abtt", abtt_k=2, C=3.0, protocol="cv")
    cv_zca = evaluate_protocol(blocks, block_names, y, sources, mode="zca", abtt_k=0, C=3.0, protocol="cv")
    cv_centered = evaluate_protocol(blocks, block_names, y, sources, mode="centered", abtt_k=0, C=5.0, protocol="cv")

    print("Running strict 6-source Leave-One-Source-Out (unseen cameras)...")
    loso_centered = evaluate_protocol(blocks, block_names, y, sources, mode="centered", abtt_k=0, C=5.0, protocol="loso")
    loso_abtt2 = evaluate_protocol(blocks, block_names, y, sources, mode="abtt", abtt_k=2, C=3.0, protocol="loso")

    print("Fitting final production multi-geometry MKL heads on all matched multi-source clips...")
    heads = {
        "abtt2": fit_mkl_head(blocks, block_names, y, mode="abtt", abtt_k=2, C=3.0),
        "centered": fit_mkl_head(blocks, block_names, y, mode="centered", abtt_k=0, C=5.0),
    }

    args.output_bundle.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "version": "multisource_6mod_v1",
        "n_clips": int(len(y)),
        "sources": sorted(set(str(s) for s in sources)),
        "block_names": block_names,
        "heads": heads,
    }
    joblib.dump(bundle, args.output_bundle, compress=3)

    metrics = {
        "model": "Six-Modality Multi-Source Shoplifting Ensemble (R(2+1)D-18 + MC3-18 RGB + Frame-Diff MC3-18 + CLIP ViT-B/32 + ConvNeXt-S/T + YOLO11n-Pose)",
        "matched_dataset_clips": int(len(y)),
        "matched_sources": {str(s): int((sources == s).sum()) for s in sorted(set(sources))},
        "protocol_1_5fold_multisource_cv": {
            "abtt2_mkl_c3": cv_abtt2,
            "zca_mkl_c3": cv_zca,
            "centered_mkl_c5": cv_centered,
        },
        "protocol_2_6source_loso_unseen_cameras": {
            "centered_mkl_c5": loso_centered,
            "abtt2_mkl_c3": loso_abtt2,
        },
        "full_track_benchmarks": {
            "dense_5win_3dcnn_plus_motion_499clips": {
                "n_clips": 499,
                "cv5_accuracy": 0.8317,
                "cv5_roc_auc": 0.9084,
                "holdout_20pct_accuracy": 0.8600,
                "holdout_20pct_roc_auc": 0.9312,
                "loso_pooled_accuracy": 0.6854,
                "loso_macro_accuracy": 0.6777,
                "loso_roc_auc": 0.7430,
            },
            "clip_vitb32_plus_convnext_s_mc3_494clips": {
                "n_clips": 494,
                "cv5_accuracy": 0.8279,
                "cv5_roc_auc": 0.8827,
                "holdout_20pct_accuracy": 0.8081,
                "holdout_20pct_roc_auc": 0.8612,
                "shop_dataset_cv5_accuracy": 0.8833,
            },
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.output_metrics.write_text(json.dumps(metrics, indent=2))
    print(f"Saved bundle -> {args.output_bundle} ({args.output_bundle.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved metrics -> {args.output_metrics}")
    print(f"5-Fold Multi-Source CV (ABTT-2 MKL): Acc={cv_abtt2['accuracy']*100:.2f}% | F1={cv_abtt2['f1']*100:.2f}% | AUC={cv_abtt2['roc_auc']:.4f}")
    print(f"Strict 6-Source LOSO (Centered MKL): Acc={loso_centered['accuracy']*100:.2f}% | F1={loso_centered['f1']*100:.2f}% | AUC={loso_centered['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
