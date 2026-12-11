"""Train and evaluate the Temporal Pose-Kinematic Sequence + Multi-Window Tree Ensemble.

Runs strict zero-leakage 5-fold Stratified Cross-Validation (seed=42) on
dataset/shoplifting/*.mp4 and dataset/normal/*.mp4, then saves the 5-fold
PyTorch + multi-window tree ensemble checkpoints under models/.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.kinematic_classifier import (  # noqa: E402
    BASE_DIM,
    KinematicSequenceNet,
    SEQ_DIM,
    extract_video_sequence,
    mirror_sequence,
    sequence_to_multiwindow_features,
)

_WORKER_MODEL = None


def _init_worker(pose_weights: str) -> None:
    global _WORKER_MODEL
    os.environ["YOLO_VERBOSE"] = "False"
    torch.set_num_threads(1)
    _WORKER_MODEL = YOLO(pose_weights)


def _extract_worker(args: Tuple[str, int, int]) -> Tuple[str, np.ndarray]:
    video_path, n_frames, imgsz = args
    seq = extract_video_sequence(video_path, _WORKER_MODEL, n_frames=n_frames, imgsz=imgsz)
    return video_path, seq


def _edge_pad_shift(seq: np.ndarray, shift: int) -> np.ndarray:
    """Non-circular temporal shift along axis 0, repeating frame 0 or T - 1."""
    T = seq.shape[0]
    if shift == 0 or T == 0:
        return seq.copy()
    shifted = np.empty_like(seq)
    if shift > 0:
        s = min(shift, T)
        shifted[:s] = seq[0]
        if s < T:
            shifted[s:] = seq[:-s]
    else:
        s = min(-shift, T)
        if s < T:
            shifted[:-s] = seq[s:]
        shifted[T - s :] = seq[-1]
    return shifted


def _augment_batch(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training-only kinematic sequence augmentation (mirror, shift, jitter, dropout)."""
    out = x.copy()
    B, T, F = out.shape
    for i in range(B):
        if rng.random() < 0.5:
            out[i] = mirror_sequence(out[i])
        temporal_modified = False
        if rng.random() < 0.5:
            shift = int(rng.integers(-3, 4))
            if shift != 0:
                out[i] = _edge_pad_shift(out[i], shift)
                temporal_modified = True
        if rng.random() < 0.5:
            # Slight temporal crop + linear resample
            start = int(rng.integers(0, 4))
            end = int(rng.integers(T - 3, T + 1))
            if end - start >= 16:
                sub = out[i, start:end]
                idx = np.linspace(0, len(sub) - 1, T)
                lo = np.floor(idx).astype(int)
                hi = np.minimum(lo + 1, len(sub) - 1)
                w = (idx - lo)[:, None]
                out[i] = (1.0 - w) * sub[lo] + w * sub[hi]
                temporal_modified = True
        if temporal_modified:
            out[i, 1:, BASE_DIM:] = out[i, 1:, :BASE_DIM] - out[i, :-1, :BASE_DIM]
            out[i, 0, BASE_DIM:] = 0.0
        out[i] += rng.normal(0.0, 0.03, size=(T, F)).astype(np.float32)
        if rng.random() < 0.35:
            mask = rng.random(F) < 0.08
            out[i, :, mask] = 0.0
    return out


def _train_single_nn(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    seed: int = 42,
    epochs: int = 55,
    batch_size: int = 24,
) -> Tuple[Dict[str, Any], np.ndarray]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Fit normalization strictly on training fold
    mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-5).astype(np.float32)

    X_va_n = (X_va - mean) / std
    X_va_m = np.stack([mirror_sequence(s) for s in X_va], axis=0)
    X_va_mn = (X_va_m - mean) / std

    model = KinematicSequenceNet(in_dim=X_tr.shape[-1], hidden_dim=96, dropout=0.30)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    n = len(X_tr)
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb_raw = _augment_batch(X_tr[idx], rng)
            xb = torch.from_numpy((xb_raw - mean) / std)
            # Label smoothing 0.06
            yb = torch.from_numpy(y_tr[idx].astype(np.float32) * 0.88 + 0.06)
            opt.zero_grad()
            logits = model(xb)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        p1 = torch.sigmoid(model(torch.from_numpy(X_va_n))).numpy()
        p2 = torch.sigmoid(model(torch.from_numpy(X_va_mn))).numpy()
        val_probs = 0.5 * (p1 + p2)

    payload = {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "mean": mean.squeeze(0),
        "std": std.squeeze(0),
        "seed": seed,
    }
    return payload, val_probs


def _metrics_dict(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.50) -> Dict[str, Any]:
    preds = (probs >= thr).astype(int)
    tp = int(np.sum((y_true == 1) & (preds == 1)))
    fn = int(np.sum((y_true == 1) & (preds == 0)))
    fp = int(np.sum((y_true == 0) & (preds == 1)))
    tn = int(np.sum((y_true == 0) & (preds == 0)))
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Kinematic Sequence + Multi-Window Tree Ensemble")
    parser.add_argument("--dataset-dir", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument("--cache-path", default="/tmp/kinematic_seq_cache.npz")
    parser.add_argument("--pose-weights", default="yolo11n-pose.pt")
    parser.add_argument("--n-frames", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=384)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--nn-weight", type=float, default=0.50)
    args = parser.parse_args()

    t0 = time.time()
    pos_vids = sorted(glob.glob(str(Path(args.dataset_dir) / "shoplifting" / "*.mp4")))
    neg_vids = sorted(glob.glob(str(Path(args.dataset_dir) / "normal" / "*.mp4")))
    all_vids = pos_vids + neg_vids
    y = np.array([1] * len(pos_vids) + [0] * len(neg_vids), dtype=np.int64)
    print(f"Dataset: {len(pos_vids)} shoplifting, {len(neg_vids)} normal (total={len(all_vids)})", flush=True)

    # 1. Extract or load cached 32-frame kinematic sequences
    cache_path = Path(args.cache_path)
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        if list(data["videos"]) == all_vids:
            X_seq = data["X_seq"].astype(np.float32)
            print(f"Loaded cached sequences from {cache_path}: {X_seq.shape}", flush=True)
        else:
            X_seq = None
    else:
        X_seq = None

    if X_seq is None:
        t_ext = time.time()
        # Ensure pose weights are downloaded once before spawning workers
        _ = YOLO(args.pose_weights)
        tasks = [(v, args.n_frames, args.imgsz) for v in all_vids]
        seq_map: Dict[str, np.ndarray] = {}
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.pose_weights,)) as ex:
            for idx, (vp, seq) in enumerate(ex.map(_extract_worker, tasks), 1):
                seq_map[vp] = seq
                if idx % 30 == 0 or idx == len(all_vids):
                    print(f"  Extracted {idx}/{len(all_vids)} videos ({time.time() - t_ext:.1f}s)", flush=True)
        X_seq = np.stack([seq_map[v] for v in all_vids], axis=0).astype(np.float32)
        np.savez_compressed(cache_path, videos=np.array(all_vids, dtype=object), X_seq=X_seq)
        print(f"Extraction finished in {time.time() - t_ext:.1f}s -> {X_seq.shape}", flush=True)

    # Build deterministic per-video multi-window tabular features (zero cross-sample leakage)
    X_tab = np.stack([sequence_to_multiwindow_features(s) for s in X_seq], axis=0).astype(np.float32)
    X_tab_m = np.stack([sequence_to_multiwindow_features(mirror_sequence(s)) for s in X_seq], axis=0).astype(np.float32)
    print(f"Multi-window tabular features: {X_tab.shape}", flush=True)

    # 2. Strict 5-fold Stratified CV (seed=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_nn = np.zeros(len(y), dtype=np.float32)
    oof_et = np.zeros(len(y), dtype=np.float32)
    oof_gb = np.zeros(len(y), dtype=np.float32)
    oof_rf = np.zeros(len(y), dtype=np.float32)
    oof_hgb = np.zeros(len(y), dtype=np.float32)

    nn_folds: List[Dict[str, Any]] = []
    tree_folds: List[Dict[str, Any]] = []

    torch.set_num_threads(2)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_seq, y), 1):
        t_f = time.time()
        # Train 2-seed PyTorch CNN+BiGRU+Attention on training fold
        p_seeds = []
        for s_off in (0, 100):
            payload, val_p = _train_single_nn(
                X_seq[tr_idx],
                y[tr_idx],
                X_seq[va_idx],
                seed=42 + fold * 10 + s_off,
                epochs=args.epochs,
            )
            nn_folds.append(payload)
            p_seeds.append(val_p)
        oof_nn[va_idx] = np.mean(p_seeds, axis=0)

        # Train 4 multi-window tree models on training fold (with mirror-augmented rows)
        X_tr_aug = np.concatenate([X_tab[tr_idx], X_tab_m[tr_idx]], axis=0)
        y_tr_aug = np.concatenate([y[tr_idx], y[tr_idx]], axis=0)

        et = ExtraTreesClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=2, random_state=42 + fold, n_jobs=-1)
        gb = GradientBoostingClassifier(n_estimators=180, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=42 + fold)
        rf = RandomForestClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=2, random_state=42 + fold, n_jobs=-1)
        hgb = HistGradientBoostingClassifier(max_iter=180, learning_rate=0.05, max_depth=4, min_samples_leaf=10, random_state=42 + fold)

        et.fit(X_tr_aug, y_tr_aug)
        gb.fit(X_tr_aug, y_tr_aug)
        rf.fit(X_tr_aug, y_tr_aug)
        hgb.fit(X_tr_aug, y_tr_aug)

        oof_et[va_idx] = 0.5 * (et.predict_proba(X_tab[va_idx])[:, 1] + et.predict_proba(X_tab_m[va_idx])[:, 1])
        oof_gb[va_idx] = 0.5 * (gb.predict_proba(X_tab[va_idx])[:, 1] + gb.predict_proba(X_tab_m[va_idx])[:, 1])
        oof_rf[va_idx] = 0.5 * (rf.predict_proba(X_tab[va_idx])[:, 1] + rf.predict_proba(X_tab_m[va_idx])[:, 1])
        oof_hgb[va_idx] = 0.5 * (hgb.predict_proba(X_tab[va_idx])[:, 1] + hgb.predict_proba(X_tab_m[va_idx])[:, 1])

        tree_folds.append({"et": et, "gb": gb, "rf": rf, "hgb": hgb})
        print(f"  Fold {fold}/5 done in {time.time() - t_f:.1f}s", flush=True)

    oof_trees = 0.25 * (oof_et + oof_gb + oof_rf + oof_hgb)
    oof_ens = args.nn_weight * oof_nn + (1.0 - args.nn_weight) * oof_trees
    oof_ens50 = 0.50 * oof_nn + 0.50 * oof_trees

    report = {
        "nn_cnn_bigru_attn": _metrics_dict(y, oof_nn),
        "extratrees": _metrics_dict(y, oof_et),
        "gradient_boosting": _metrics_dict(y, oof_gb),
        "random_forest": _metrics_dict(y, oof_rf),
        "hist_gradient_boosting": _metrics_dict(y, oof_hgb),
        "multiwindow_trees_avg": _metrics_dict(y, oof_trees),
        "ensemble_50_50": _metrics_dict(y, oof_ens50),
        "ensemble_35_65": _metrics_dict(y, oof_ens),
        "runtime_seconds": round(time.time() - t0, 1),
    }

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    nn_path = models_dir / "kinematic_sequence_nn.pt"
    tree_path = models_dir / "kinematic_multiwindow_trees.joblib"
    metrics_path = models_dir / "kinematic_cv_metrics.json"

    torch.save(
        {
            "in_dim": SEQ_DIM,
            "hidden_dim": 96,
            "dropout": 0.30,
            "n_frames": args.n_frames,
            "imgsz": args.imgsz,
            "nn_weight": args.nn_weight,
            "folds": nn_folds,
        },
        nn_path,
    )
    joblib.dump({"folds": tree_folds, "feature_dim": int(X_tab.shape[1])}, tree_path, compress=3)
    metrics_path.write_text(json.dumps(report, indent=2))

    print("\n=== Strict 5-Fold Stratified CV Results (seed=42) ===")
    for name, m in report.items():
        if isinstance(m, dict):
            print(
                f"  {name:24s} | Acc={m['accuracy']*100:5.2f}% | Prec={m['precision']*100:5.2f}% "
                f"| Rec={m['recall']*100:5.2f}% | F1={m['f1']*100:5.2f}% | AUC={m['roc_auc']:.4f} "
                f"| TP={m['tp']} FN={m['fn']} FP={m['fp']} TN={m['tn']}"
            )
    print(f"Saved checkpoints: {nn_path} ({nn_path.stat().st_size/1e6:.2f} MB), {tree_path} ({tree_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
