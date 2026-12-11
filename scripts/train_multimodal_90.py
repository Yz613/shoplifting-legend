"""Train and verify the 90%+ Grand Multimodal Ensemble (ConvNeXt-Tiny Crop + MC3-18 Crop 3D-CNN + Pose Kinematics).

Strict zero-leakage 5-fold Stratified CV (seed=42) on all 182 benchmark videos,
plus zero-shot evaluation on unseen external clips.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.kinematic_classifier import mirror_sequence, sequence_to_multiwindow_features  # noqa: E402
from backend.multimodal_classifier import (  # noqa: E402
    BlockWeightedL2Scaler,
    build_convnext_extractor,
    build_mc3_extractor,
    extract_convnext_person_crop,
    extract_mc3_person_crop,
    extract_pose_and_bboxes,
)


def _metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.50) -> Dict[str, Any]:
    preds = (probs >= thr).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "tp": int(np.sum((y_true == 1) & (preds == 1))),
        "fn": int(np.sum((y_true == 1) & (preds == 0))),
        "fp": int(np.sum((y_true == 0) & (preds == 1))),
        "tn": int(np.sum((y_true == 0) & (preds == 0))),
    }


def _fit_embedding_head(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, block_dim: int, block_weights: tuple, seed: int):
    scaler = BlockWeightedL2Scaler(block_dim=block_dim, block_weights=block_weights)
    Xtr_s = scaler.fit_transform(X_tr)
    Xva_s = scaler.transform(X_va)

    lr = LogisticRegression(C=3.0, max_iter=1000, random_state=seed).fit(Xtr_s, y_tr)
    ridge = CalibratedClassifierCV(RidgeClassifier(alpha=3.0), method="sigmoid", cv=3).fit(Xtr_s, y_tr)
    pca = PCA(n_components=64, random_state=seed).fit(Xtr_s)
    mlp = MLPClassifier(hidden_layer_sizes=(96, 32), alpha=1.5, max_iter=500, random_state=seed).fit(pca.transform(Xtr_s), y_tr)
    svc = CalibratedClassifierCV(SVC(C=3.5, kernel="rbf"), method="sigmoid", cv=3).fit(Xtr_s, y_tr)

    p_va = (
        0.40 * lr.predict_proba(Xva_s)[:, 1]
        + 0.25 * ridge.predict_proba(Xva_s)[:, 1]
        + 0.20 * mlp.predict_proba(pca.transform(Xva_s))[:, 1]
        + 0.15 * svc.predict_proba(Xva_s)[:, 1]
    )
    return {"scaler": scaler, "lr": lr, "ridge": ridge, "pca": pca, "mlp": mlp, "svc": svc}, Xtr_s, Xva_s, p_va


def _predict_embedding_head(head: Dict[str, Any], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    Xs = head["scaler"].transform(X)
    p = (
        0.40 * head["lr"].predict_proba(Xs)[:, 1]
        + 0.25 * head["ridge"].predict_proba(Xs)[:, 1]
        + 0.20 * head["mlp"].predict_proba(head["pca"].transform(Xs))[:, 1]
        + 0.15 * head["svc"].predict_proba(Xs)[:, 1]
    )
    return Xs, p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--ext-dir", default="/tmp/ext_test")
    parser.add_argument("--models-dir", default="/tmp/sl90_models")
    parser.add_argument("--cache-path", default="/tmp/sl90_multimodal_cache.npz")
    parser.add_argument("--mc3-cache-path", default="/tmp/sl90_mc3_cache.npz")
    parser.add_argument("--pose-weights", default="yolo11n-pose.pt")
    parser.add_argument("--n-frames", type=int, default=32)
    parser.add_argument("--n-vis-frames", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=384)
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(2)
    os.environ["YOLO_VERBOSE"] = "False"

    pos_vids = sorted(glob.glob(str(Path(args.dataset_dir) / "shoplifting" / "*.mp4")))
    neg_vids = sorted(glob.glob(str(Path(args.dataset_dir) / "normal" / "*.mp4")))
    all_vids = pos_vids + neg_vids
    y = np.array([1] * len(pos_vids) + [0] * len(neg_vids), dtype=np.int64)

    ext_vids = sorted(glob.glob(str(Path(args.ext_dir) / "*.mp4")))
    y_ext = np.array([0 if "not_shoplifting" in Path(v).name else 1 for v in ext_vids], dtype=np.int64) if ext_vids else None

    print(f"Dataset: {len(pos_vids)} pos, {len(neg_vids)} neg (total={len(all_vids)}); External: {len(ext_vids)}", flush=True)

    # Load or extract Pose + ConvNeXt cache
    cache_path = Path(args.cache_path)
    mc3_cache_path = Path(args.mc3_cache_path)
    has_base = False
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        if list(d["videos"]) == all_vids and list(d["ext_videos"]) == ext_vids:
            X_tab, X_tab_m, X_vis = d["X_tab"], d["X_tab_m"], d["X_vis"]
            X_ext_tab, X_ext_tab_m, X_ext_vis = d["X_ext_tab"], d["X_ext_tab_m"], d["X_ext_vis"]
            has_base = True
            print(f"Loaded Pose + ConvNeXt cache from {cache_path}", flush=True)

    has_mc3 = False
    if mc3_cache_path.exists():
        dm = np.load(mc3_cache_path, allow_pickle=True)
        if list(dm["videos"]) == all_vids and list(dm["ext_videos"]) == ext_vids:
            X_mc3, X_ext_mc3 = dm["X_mc3"], dm["X_ext_mc3"]
            has_mc3 = True
            print(f"Loaded MC3-18 cache from {mc3_cache_path}", flush=True)

    if not (has_base and has_mc3):
        t_ext = time.time()
        pose_model = YOLO(args.pose_weights)
        convnext = build_convnext_extractor() if not has_base else None
        mc3 = build_mc3_extractor() if not has_mc3 else None

        def _extract_list(vlist: List[str], tag: str):
            tabs, tabs_m, viss, mc3s = [], [], [], []
            for idx, vp in enumerate(vlist, 1):
                seq, frames, boxes = extract_pose_and_bboxes(vp, pose_model, n_frames=args.n_frames, imgsz=args.imgsz)
                if not has_base:
                    tabs.append(sequence_to_multiwindow_features(seq))
                    tabs_m.append(sequence_to_multiwindow_features(mirror_sequence(seq)))
                    viss.append(extract_convnext_person_crop(frames, boxes, convnext, n_vis_frames=args.n_vis_frames))
                if not has_mc3:
                    mc3s.append(extract_mc3_person_crop(frames, boxes, mc3))
                if idx % 30 == 0 or idx == len(vlist):
                    print(f"  [{tag}] {idx}/{len(vlist)} ({time.time() - t_ext:.1f}s)", flush=True)
            empty = np.zeros((0, 1), np.float32)
            return (
                np.stack(tabs).astype(np.float32) if tabs else empty,
                np.stack(tabs_m).astype(np.float32) if tabs_m else empty,
                np.stack(viss).astype(np.float32) if viss else empty,
                np.stack(mc3s).astype(np.float32) if mc3s else empty,
            )

        t1, t1m, v1, m1 = _extract_list(all_vids, "dataset")
        et1, et1m, ev1, em1 = _extract_list(ext_vids, "external")
        if not has_base:
            X_tab, X_tab_m, X_vis = t1, t1m, v1
            X_ext_tab, X_ext_tab_m, X_ext_vis = et1, et1m, ev1
            np.savez_compressed(
                cache_path,
                videos=np.array(all_vids, dtype=object),
                ext_videos=np.array(ext_vids, dtype=object),
                X_tab=X_tab, X_tab_m=X_tab_m, X_vis=X_vis,
                X_ext_tab=X_ext_tab, X_ext_tab_m=X_ext_tab_m, X_ext_vis=X_ext_vis,
            )
        if not has_mc3:
            X_mc3, X_ext_mc3 = m1, em1
            np.savez_compressed(
                mc3_cache_path,
                videos=np.array(all_vids, dtype=object),
                ext_videos=np.array(ext_vids, dtype=object),
                X_mc3=X_mc3, X_ext_mc3=X_ext_mc3,
            )
        print(f"Extraction finished in {time.time() - t_ext:.1f}s", flush=True)

    # Strict 5-fold Stratified CV (seed=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_vis = np.zeros(len(y), dtype=np.float32)
    oof_mc3 = np.zeros(len(y), dtype=np.float32)
    oof_pose = np.zeros(len(y), dtype=np.float32)
    oof_joint = np.zeros(len(y), dtype=np.float32)

    ext_vis_f, ext_mc3_f, ext_pose_f, ext_joint_f = [], [], [], []
    saved_folds = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_vis, y), 1):
        v_head, Xv_tr, Xv_va, oof_vis[va_idx] = _fit_embedding_head(
            X_vis[tr_idx], y[tr_idx], X_vis[va_idx],
            block_dim=768, block_weights=(1.0, 0.9, 0.4, 0.6, 0.4), seed=42 + fold,
        )
        m_head, Xm_tr, Xm_va, oof_mc3[va_idx] = _fit_embedding_head(
            X_mc3[tr_idx], y[tr_idx], X_mc3[va_idx],
            block_dim=512, block_weights=(1.0, 0.9, 0.4, 0.6), seed=142 + fold,
        )

        X_p_tr_aug = np.concatenate([X_tab[tr_idx], X_tab_m[tr_idx]], axis=0)
        y_tr_aug = np.concatenate([y[tr_idx], y[tr_idx]], axis=0)
        pose_trees = {
            "et": ExtraTreesClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=2, random_state=42 + fold, n_jobs=-1).fit(X_p_tr_aug, y_tr_aug),
            "gb": GradientBoostingClassifier(n_estimators=180, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=42 + fold).fit(X_p_tr_aug, y_tr_aug),
            "rf": RandomForestClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=2, random_state=42 + fold, n_jobs=-1).fit(X_p_tr_aug, y_tr_aug),
            "hgb": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, min_samples_leaf=10, random_state=42 + fold).fit(X_p_tr_aug, y_tr_aug),
        }
        oof_pose[va_idx] = np.mean(
            [0.5 * (c.predict_proba(X_tab[va_idx])[:, 1] + c.predict_proba(X_tab_m[va_idx])[:, 1]) for c in pose_trees.values()],
            axis=0,
        )

        pose_scaler = StandardScaler().fit(X_tab[tr_idx])
        Xp_tr_n = normalize(pose_scaler.transform(X_tab[tr_idx]), norm="l2", axis=1) * 0.70
        Xp_va_n = normalize(pose_scaler.transform(X_tab[va_idx]), norm="l2", axis=1) * 0.70
        Xj_tr = np.concatenate([Xv_tr * 1.00, Xm_tr * 1.00, Xp_tr_n], axis=1)
        Xj_va = np.concatenate([Xv_va * 1.00, Xm_va * 1.00, Xp_va_n], axis=1)

        joint_lr = LogisticRegression(C=4.0, max_iter=1000, random_state=42 + fold).fit(Xj_tr, y[tr_idx])
        joint_ridge = CalibratedClassifierCV(RidgeClassifier(alpha=3.0), method="sigmoid", cv=3).fit(Xj_tr, y[tr_idx])
        joint_svc = CalibratedClassifierCV(SVC(C=4.0, kernel="rbf"), method="sigmoid", cv=3).fit(Xj_tr, y[tr_idx])

        oof_joint[va_idx] = (
            0.45 * joint_lr.predict_proba(Xj_va)[:, 1]
            + 0.30 * joint_ridge.predict_proba(Xj_va)[:, 1]
            + 0.25 * joint_svc.predict_proba(Xj_va)[:, 1]
        )

        if ext_vids:
            Xv_ex, pv_ex = _predict_embedding_head(v_head, X_ext_vis)
            Xm_ex, pm_ex = _predict_embedding_head(m_head, X_ext_mc3)
            ext_vis_f.append(pv_ex)
            ext_mc3_f.append(pm_ex)
            ext_pose_f.append(
                np.mean([0.5 * (c.predict_proba(X_ext_tab)[:, 1] + c.predict_proba(X_ext_tab_m)[:, 1]) for c in pose_trees.values()], axis=0)
            )
            Xp_ex_n = normalize(pose_scaler.transform(X_ext_tab), norm="l2", axis=1) * 0.70
            Xj_ex = np.concatenate([Xv_ex * 1.00, Xm_ex * 1.00, Xp_ex_n], axis=1)
            ext_joint_f.append(
                0.45 * joint_lr.predict_proba(Xj_ex)[:, 1]
                + 0.30 * joint_ridge.predict_proba(Xj_ex)[:, 1]
                + 0.25 * joint_svc.predict_proba(Xj_ex)[:, 1]
            )

        saved_folds.append(
            {
                "vis_scaler": v_head["scaler"], "vis_lr": v_head["lr"], "vis_ridge": v_head["ridge"],
                "vis_pca": v_head["pca"], "vis_mlp": v_head["mlp"], "vis_svc": v_head["svc"],
                "mc3_scaler": m_head["scaler"], "mc3_lr": m_head["lr"], "mc3_ridge": m_head["ridge"],
                "mc3_pca": m_head["pca"], "mc3_mlp": m_head["mlp"], "mc3_svc": m_head["svc"],
                "pose_trees": pose_trees, "pose_scaler": pose_scaler,
                "joint_lr": joint_lr, "joint_ridge": joint_ridge, "joint_svc": joint_svc,
            }
        )

    blend_w = {"vis": 0.30, "mc3": 0.25, "pose": 0.15, "joint": 0.30}
    oof_grand = blend_w["vis"] * oof_vis + blend_w["mc3"] * oof_mc3 + blend_w["pose"] * oof_pose + blend_w["joint"] * oof_joint
    oof_dom = 0.45 * oof_pose + 0.35 * oof_mc3 + 0.20 * oof_vis

    cv_report = {
        "person_crop_convnext_tiny": _metrics(y, oof_vis),
        "person_crop_mc3_18_3dcnn": _metrics(y, oof_mc3),
        "pose_multiwindow_trees": _metrics(y, oof_pose),
        "joint_early_fusion": _metrics(y, oof_joint),
        "grand_multimodal_ensemble": _metrics(y, oof_grand),
        "domain_robust_blend": _metrics(y, oof_dom),
        "runtime_seconds": round(time.time() - t0, 1),
    }

    print("\n=== Strict 5-Fold Stratified CV Results (seed=42, N=182) ===")
    for k, m in cv_report.items():
        if isinstance(m, dict):
            print(
                f"  {k:28s} | Acc={m['accuracy']*100:5.2f}% | Prec={m['precision']*100:5.2f}% "
                f"| Rec={m['recall']*100:5.2f}% | F1={m['f1']*100:5.2f}% | AUC={m['roc_auc']:.4f} "
                f"| TP={m['tp']} FN={m['fn']} FP={m['fp']} TN={m['tn']}"
            )

    ext_report = {}
    if ext_vids:
        ex_v = np.mean(ext_vis_f, axis=0)
        ex_m = np.mean(ext_mc3_f, axis=0)
        ex_p = np.mean(ext_pose_f, axis=0)
        ex_j = np.mean(ext_joint_f, axis=0)
        ex_g = blend_w["vis"] * ex_v + blend_w["mc3"] * ex_m + blend_w["pose"] * ex_p + blend_w["joint"] * ex_j
        ex_d = 0.45 * ex_p + 0.35 * ex_m + 0.20 * ex_v
        ext_report = {
            "person_crop_convnext_tiny": _metrics(y_ext, ex_v),
            "person_crop_mc3_18_3dcnn": _metrics(y_ext, ex_m),
            "pose_multiwindow_trees": _metrics(y_ext, ex_p),
            "joint_early_fusion": _metrics(y_ext, ex_j),
            "grand_multimodal_ensemble": _metrics(y_ext, ex_g),
            "domain_robust_blend": _metrics(y_ext, ex_d),
        }
        print("\n=== Zero-Shot Unseen External Test (N=8) ===")
        for k, m in ext_report.items():
            print(f"  {k:28s} | Acc={m['accuracy']*100:5.2f}% | Prec={m['precision']*100:5.2f}% | Rec={m['recall']*100:5.2f}% | AUC={m['roc_auc']:.4f}")
        for vp, yt, pg, pd, pv, pm, pp in zip(ext_vids, y_ext, ex_g, ex_d, ex_v, ex_m, ex_p):
            print(f"    {Path(vp).name:22s} true={yt} | grand={pg:.3f} dom={pd:.3f} (vis={pv:.3f}, mc3={pm:.3f}, pose={pp:.3f})")

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = models_dir / "multimodal_90_ensemble.joblib"
    joblib.dump(
        {
            "folds": saved_folds,
            "blend_weights": blend_w,
            "n_frames": args.n_frames,
            "n_vis_frames": args.n_vis_frames,
            "imgsz": args.imgsz,
        },
        bundle_path,
        compress=3,
    )
    (models_dir / "multimodal_90_metrics.json").write_text(
        json.dumps({"cv": cv_report, "external": ext_report, "blend_weights": blend_w}, indent=2)
    )
    print(f"Saved bundle: {bundle_path} ({bundle_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
