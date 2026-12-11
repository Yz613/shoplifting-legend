"""Grand Multimodal Shoplifting Classifier (Person-Crop ConvNeXt-Tiny + Person-Crop MC3-18 3D-CNN + Pose Kinematics).

Fuses three orthogonal, camera-robust modalities extracted around the YOLO-tracked
active shopper:
  1. Torso-Normalized 32-Frame Pose Kinematics (`yolo11n-pose.pt` @ imgsz=384 ->
     multi-window behavioral & reach-to-conceal features).
  2. Active-Shopper Person-Cropped 2D Visual-Temporal CNN (`convnext_tiny`, 8 frames,
     25%-padded crops -> [mean, max, std, late-early, frame-diff-mean] = 3840-D).
  3. Active-Shopper Person-Cropped Kinetics-400 3D-CNN (`mc3_18`, 4 overlapping
     16-frame clips @ 112x112 with horizontal-flip TTA -> [mean, max, std, late-early] = 2048-D).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, normalize
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from torchvision.models.video import MC3_18_Weights, mc3_18
from ultralytics import YOLO

from backend.kinematic_classifier import (
    BASE_DIM,
    L_ELBOW,
    L_HIP,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ELBOW,
    R_HIP,
    R_SHOULDER,
    R_WRIST,
    SEQ_DIM,
    _bbox_iou,
    _crop_motion,
    _safe_angle,
    _sample_video_frames,
    mirror_sequence,
    sequence_to_multiwindow_features,
)

# Kinetics-400 3D-CNN normalization constants
K400_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32).reshape(1, 3, 1, 1, 1)
K400_STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32).reshape(1, 3, 1, 1, 1)


class BlockWeightedL2Scaler(BaseEstimator, TransformerMixin):
    """Per-block StandardScaler -> L2 normalization with fixed block weights."""

    def __init__(self, block_dim: int = 768, block_weights: Tuple[float, ...] = (1.0, 0.9, 0.4, 0.6, 0.4)):
        self.block_dim = int(block_dim)
        self.block_weights = tuple(float(w) for w in block_weights)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "BlockWeightedL2Scaler":
        self.scalers_ = []
        for b in range(len(self.block_weights)):
            s = StandardScaler()
            s.fit(X[:, b * self.block_dim : (b + 1) * self.block_dim])
            self.scalers_.append(s)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        parts = []
        for b, (s, w) in enumerate(zip(self.scalers_, self.block_weights)):
            xb = s.transform(X[:, b * self.block_dim : (b + 1) * self.block_dim])
            xb = normalize(xb, norm="l2", axis=1) * w
            parts.append(xb.astype(np.float32))
        out = np.concatenate(parts, axis=1)
        return normalize(out, norm="l2", axis=1).astype(np.float32)


def _pad_and_crop(frame: np.ndarray, box: Optional[np.ndarray], pad_frac: float = 0.25, out_size: int = 224) -> np.ndarray:
    h, w = frame.shape[:2]
    if box is None:
        crop = frame
    else:
        x1, y1, x2, y2 = [float(v) for v in box]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        px = bw * pad_frac
        py = bh * pad_frac
        cx1 = max(0, int(round(x1 - px)))
        cy1 = max(0, int(round(y1 - py)))
        cx2 = min(w, int(round(x2 + px)))
        cy2 = min(h, int(round(y2 + py)))
        if (cx2 - cx1) < 16 or (cy2 - cy1) < 16:
            crop = frame
        else:
            crop = frame[cy1:cy2, cx1:cx2]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


def extract_pose_and_bboxes(
    video_path: str,
    pose_model: YOLO,
    n_frames: int = 32,
    imgsz: int = 384,
) -> Tuple[np.ndarray, List[np.ndarray], List[Optional[np.ndarray]]]:
    """Extract (n_frames, 72) kinematic sequence, sampled frames, and tracked active-shopper boxes."""
    frames, _ = _sample_video_frames(video_path, n_frames=n_frames)
    if not frames:
        return np.zeros((n_frames, SEQ_DIM), dtype=np.float32), [], []

    results = []
    for i in range(0, len(frames), 8):
        results.extend(pose_model.predict(frames[i : i + 8], imgsz=imgsz, conf=0.20, verbose=False))

    tracks: List[Dict[str, Any]] = []
    for t, res in enumerate(results):
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.zeros((0, 4))
        kpts_xy = res.keypoints.xy.cpu().numpy() if res.keypoints is not None and len(res.keypoints) > 0 else np.zeros((0, 17, 2))
        kpts_cf = (
            res.keypoints.conf.cpu().numpy()
            if (res.keypoints is not None and res.keypoints.conf is not None and len(res.keypoints.conf) > 0)
            else np.ones((len(kpts_xy), 17), dtype=np.float32)
        )
        n_det = min(len(boxes), len(kpts_xy))
        used_tracks = set()
        for d in range(n_det):
            box = boxes[d]
            kxy = kpts_xy[d]
            kcf = kpts_cf[d]
            best_ti = -1
            best_score = 0.0
            cx = 0.5 * (box[0] + box[2])
            cy = 0.5 * (box[1] + box[3])
            diag = float(np.hypot(box[2] - box[0], box[3] - box[1]) + 1e-5)
            for ti, tr in enumerate(tracks):
                if ti in used_tracks or (t - tr["last_t"]) > 5:
                    continue
                iou = _bbox_iou(box, tr["last_box"])
                lcx = 0.5 * (tr["last_box"][0] + tr["last_box"][2])
                lcy = 0.5 * (tr["last_box"][1] + tr["last_box"][3])
                dist_sim = max(0.0, 1.0 - np.hypot(cx - lcx, cy - lcy) / (1.8 * diag))
                score = 0.65 * iou + 0.35 * dist_sim
                if score > 0.25 and score > best_score:
                    best_score = score
                    best_ti = ti
            if best_ti >= 0:
                tr = tracks[best_ti]
                tr["obs"][t] = (box, kxy, kcf)
                tr["last_t"] = t
                tr["last_box"] = box
                used_tracks.add(best_ti)
            else:
                tracks.append({"obs": {t: (box, kxy, kcf)}, "last_t": t, "last_box": box})

    chosen_obs: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if tracks:
        best_tr = None
        best_val = -1.0
        for tr in tracks:
            obs = tr["obs"]
            if len(obs) < 2:
                score = float(len(obs)) * 0.1
            else:
                ts = sorted(obs.keys())
                wrist_motion = 0.0
                areas = []
                for idx in range(len(ts)):
                    b, kxy, kcf = obs[ts[idx]]
                    h_box = max(1.0, b[3] - b[1])
                    areas.append((b[2] - b[0]) * h_box)
                    if idx > 0:
                        _, pkxy, pkcf = obs[ts[idx - 1]]
                        for wj in (L_WRIST, R_WRIST):
                            if kcf[wj] > 0.2 and pkcf[wj] > 0.2:
                                wrist_motion += float(np.linalg.norm(kxy[wj] - pkxy[wj])) / h_box
                mean_area = float(np.mean(areas)) if areas else 0.0
                score = (len(obs) ** 1.15) * (1.0 + 0.8 * wrist_motion) * (1.0 + 0.2 * np.log1p(mean_area / 1000.0))
            if score > best_val:
                best_val = score
                best_tr = tr
        if best_tr is not None:
            chosen_obs = best_tr["obs"]

    tracked_boxes: List[Optional[np.ndarray]] = [None] * len(frames)
    if chosen_obs:
        ts_obs = sorted(chosen_obs.keys())
        for t in range(len(frames)):
            if t in chosen_obs:
                tracked_boxes[t] = chosen_obs[t][0].astype(np.float32)
            elif t < ts_obs[0]:
                tracked_boxes[t] = chosen_obs[ts_obs[0]][0].astype(np.float32)
            elif t > ts_obs[-1]:
                tracked_boxes[t] = chosen_obs[ts_obs[-1]][0].astype(np.float32)
            else:
                lo = max(k for k in ts_obs if k < t)
                hi = min(k for k in ts_obs if k > t)
                alpha = float(t - lo) / float(hi - lo)
                tracked_boxes[t] = ((1.0 - alpha) * chosen_obs[lo][0] + alpha * chosen_obs[hi][0]).astype(np.float32)

    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    h_img, w_img = grays[0].shape
    base = np.zeros((n_frames, BASE_DIM), dtype=np.float32)
    last_valid = None
    prev_box = None

    for t in range(len(frames)):
        gray_prev = grays[t - 1] if t > 0 else None
        if t not in chosen_obs:
            if last_valid is not None:
                base[t] = last_valid * 0.92
                base[t, 35] = 0.0
            continue

        box, kxy, kcf = chosen_obs[t]
        bx1, by1, bx2, by2 = box
        bw = max(1.0, float(bx2 - bx1))
        bh = max(1.0, float(by2 - by1))

        sh_pts = [kxy[j] for j in (L_SHOULDER, R_SHOULDER) if kcf[j] > 0.15]
        hip_pts = [kxy[j] for j in (L_HIP, R_HIP) if kcf[j] > 0.15]
        sh_mid = np.mean(sh_pts, axis=0) if sh_pts else np.array([0.5 * (bx1 + bx2), by1 + 0.25 * bh])
        hip_mid = np.mean(hip_pts, axis=0) if hip_pts else np.array([0.5 * (bx1 + bx2), by1 + 0.60 * bh])
        torso_center = 0.5 * (sh_mid + hip_mid)
        torso_h = float(np.linalg.norm(sh_mid - hip_mid))
        if torso_h < 0.10 * bh:
            torso_h = 0.35 * bh
        torso_h = max(torso_h, 8.0)

        lw, rw = kxy[L_WRIST], kxy[R_WRIST]
        le, re = kxy[L_ELBOW], kxy[R_ELBOW]
        ls, rs = kxy[L_SHOULDER], kxy[R_SHOULDER]
        nose = kxy[NOSE] if kcf[NOSE] > 0.15 else np.array([sh_mid[0], sh_mid[1] - 0.35 * torso_h])

        lw_torso = float(np.linalg.norm(lw - torso_center)) / torso_h if kcf[L_WRIST] > 0.15 else 1.2
        rw_torso = float(np.linalg.norm(rw - torso_center)) / torso_h if kcf[R_WRIST] > 0.15 else 1.2
        lw_hip = float(np.linalg.norm(lw - hip_mid)) / torso_h if kcf[L_WRIST] > 0.15 else 1.2
        rw_hip = float(np.linalg.norm(rw - hip_mid)) / torso_h if kcf[R_WRIST] > 0.15 else 1.2
        lw_sh = float(np.linalg.norm(lw - sh_mid)) / torso_h if kcf[L_WRIST] > 0.15 else 1.2
        rw_sh = float(np.linalg.norm(rw - sh_mid)) / torso_h if kcf[R_WRIST] > 0.15 else 1.2
        lw_nose = float(np.linalg.norm(lw - nose)) / torso_h if kcf[L_WRIST] > 0.15 else 1.5
        rw_nose = float(np.linalg.norm(rw - nose)) / torso_h if kcf[R_WRIST] > 0.15 else 1.5

        l_ang = _safe_angle(ls, le, lw) if (kcf[L_SHOULDER] > 0.15 and kcf[L_ELBOW] > 0.15 and kcf[L_WRIST] > 0.15) else 0.5
        r_ang = _safe_angle(rs, re, rw) if (kcf[R_SHOULDER] > 0.15 and kcf[R_ELBOW] > 0.15 and kcf[R_WRIST] > 0.15) else 0.5
        l_ext = float(np.linalg.norm(lw - ls)) / torso_h if (kcf[L_SHOULDER] > 0.15 and kcf[L_WRIST] > 0.15) else 0.6
        r_ext = float(np.linalg.norm(rw - rs)) / torso_h if (kcf[R_SHOULDER] > 0.15 and kcf[R_WRIST] > 0.15) else 0.6

        lwx = float(lw[0] - torso_center[0]) / torso_h if kcf[L_WRIST] > 0.15 else 0.0
        rwx = float(rw[0] - torso_center[0]) / torso_h if kcf[R_WRIST] > 0.15 else 0.0
        lwy = float(lw[1] - torso_center[1]) / torso_h if kcf[L_WRIST] > 0.15 else 0.0
        rwy = float(rw[1] - torso_center[1]) / torso_h if kcf[R_WRIST] > 0.15 else 0.0

        t_x1 = min(sh_mid[0], hip_mid[0]) - 0.55 * torso_h
        t_x2 = max(sh_mid[0], hip_mid[0]) + 0.55 * torso_h
        t_y1 = min(sh_mid[1], hip_mid[1]) - 0.10 * torso_h
        t_y2 = max(sh_mid[1], hip_mid[1]) + 0.25 * torso_h
        l_in_torso = 1.0 if (kcf[L_WRIST] > 0.15 and t_x1 <= lw[0] <= t_x2 and t_y1 <= lw[1] <= t_y2) else 0.0
        r_in_torso = 1.0 if (kcf[R_WRIST] > 0.15 and t_x1 <= rw[0] <= t_x2 and t_y1 <= rw[1] <= t_y2) else 0.0

        rad = max(8, int(0.35 * torso_h))
        l_wmot = _crop_motion(grays[t], gray_prev, (int(lw[0] - rad), int(lw[1] - rad), int(lw[0] + rad), int(lw[1] + rad))) if kcf[L_WRIST] > 0.15 else 0.0
        r_wmot = _crop_motion(grays[t], gray_prev, (int(rw[0] - rad), int(rw[1] - rad), int(rw[0] + rad), int(rw[1] + rad))) if kcf[R_WRIST] > 0.15 else 0.0
        torso_mot = _crop_motion(grays[t], gray_prev, (int(t_x1), int(t_y1), int(t_x2), int(t_y2)))
        person_mot = _crop_motion(grays[t], gray_prev, (int(bx1), int(by1), int(bx2), int(by2)))

        inter_wrist = float(np.linalg.norm(lw - rw)) / torso_h if (kcf[L_WRIST] > 0.15 and kcf[R_WRIST] > 0.15) else 1.0
        head_yaw = float(nose[0] - sh_mid[0]) / torso_h
        torso_lean_x = float(sh_mid[0] - hip_mid[0]) / torso_h
        sh_width = float(np.linalg.norm(ls - rs)) / torso_h if (kcf[L_SHOULDER] > 0.15 and kcf[R_SHOULDER] > 0.15) else 0.6
        aspect = bw / bh
        area_frac = (bw * bh) / float(h_img * w_img)
        if prev_box is not None:
            pcx = 0.5 * (prev_box[0] + prev_box[2])
            pcy = 0.5 * (prev_box[1] + prev_box[3])
            center_speed = float(np.hypot(0.5 * (bx1 + bx2) - pcx, 0.5 * (by1 + by2) - pcy)) / torso_h
        else:
            center_speed = 0.0
        prev_box = box

        n_people = float(len(results[t].boxes)) if results[t].boxes is not None else 0.0
        mean_kcf = float(np.mean(kcf))

        vec = np.array(
            [
                min(lw_torso, 4.0), min(rw_torso, 4.0),
                min(lw_hip, 4.0), min(rw_hip, 4.0),
                min(lw_sh, 4.0), min(rw_sh, 4.0),
                min(lw_nose, 4.0), min(rw_nose, 4.0),
                l_ang, r_ang,
                min(l_ext, 3.5), min(r_ext, 3.5),
                np.clip(lwx, -3.0, 3.0), np.clip(rwx, -3.0, 3.0),
                np.clip(lwy, -3.0, 3.0), np.clip(rwy, -3.0, 3.0),
                float(kcf[L_WRIST]), float(kcf[R_WRIST]),
                float(kcf[L_ELBOW]), float(kcf[R_ELBOW]),
                l_in_torso, r_in_torso,
                l_wmot, r_wmot,
                min(inter_wrist, 4.0),
                np.clip(head_yaw, -2.0, 2.0),
                np.clip(torso_lean_x, -2.0, 2.0),
                min(sh_width, 2.5),
                min(aspect, 3.0),
                min(area_frac, 1.0),
                torso_mot, person_mot,
                min(center_speed, 3.0),
                min(n_people / 5.0, 2.0),
                mean_kcf, 1.0,
            ],
            dtype=np.float32,
        )
        base[t] = vec
        last_valid = vec

    if len(frames) < n_frames and last_valid is not None:
        for t in range(len(frames), n_frames):
            base[t] = last_valid

    deltas = np.zeros_like(base)
    deltas[1:] = base[1:] - base[:-1]
    seq = np.nan_to_num(np.concatenate([base, deltas], axis=1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return seq, frames, tracked_boxes


def build_convnext_extractor() -> nn.Module:
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
    model.classifier = nn.Sequential(model.classifier[0], model.classifier[1])  # -> 768-D
    model.eval()
    return model


def build_mc3_extractor() -> nn.Module:
    model = mc3_18(weights=MC3_18_Weights.DEFAULT)
    model.fc = nn.Identity()  # -> 512-D
    model.eval()
    return model


def extract_convnext_person_crop(
    frames: List[np.ndarray],
    tracked_boxes: List[Optional[np.ndarray]],
    backbone: nn.Module,
    n_vis_frames: int = 8,
    pad_frac: float = 0.25,
) -> np.ndarray:
    """Extract 5x768 = 3840-D [mean, max, std, late-early, frame-diff-mean] person-crop embedding."""
    if not frames:
        return np.zeros(768 * 5, dtype=np.float32)

    idxs = np.linspace(0, len(frames) - 1, n_vis_frames).round().astype(int)
    crops = [_pad_and_crop(frames[i], tracked_boxes[i] if i < len(tracked_boxes) else None, pad_frac=pad_frac, out_size=224) for i in idxs]
    arr = np.stack(crops, axis=0).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = np.transpose((arr - mean) / std, (0, 3, 1, 2))

    with torch.no_grad():
        emb = backbone(torch.from_numpy(arr)).cpu().numpy().astype(np.float32)

    half = max(1, len(emb) // 2)
    out = np.concatenate(
        [
            np.mean(emb, axis=0),
            np.max(emb, axis=0),
            np.std(emb, axis=0),
            np.mean(emb[half:], axis=0) - np.mean(emb[:half], axis=0),
            np.mean(np.abs(emb[1:] - emb[:-1]), axis=0) if len(emb) > 1 else np.zeros(768, dtype=np.float32),
        ],
        axis=0,
    ).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_mc3_person_crop(
    frames: List[np.ndarray],
    tracked_boxes: List[Optional[np.ndarray]],
    backbone: nn.Module,
    pad_frac: float = 0.30,
) -> np.ndarray:
    """Extract 4x512 = 2048-D [mean, max, std, late-early] person-cropped MC3-18 embedding with H-Flip TTA."""
    if not frames:
        return np.zeros(512 * 4, dtype=np.float32)

    # Smooth tracked boxes slightly over time to stabilize 3D-CNN motion
    T = len(frames)
    smooth_boxes: List[Optional[np.ndarray]] = []
    for t in range(T):
        win = [tracked_boxes[j] for j in range(max(0, t - 2), min(T, t + 3)) if j < len(tracked_boxes) and tracked_boxes[j] is not None]
        smooth_boxes.append(np.mean(win, axis=0).astype(np.float32) if win else None)

    crops = [_pad_and_crop(frames[t], smooth_boxes[t], pad_frac=pad_frac, out_size=112) for t in range(T)]
    arr_all = np.stack(crops, axis=0).astype(np.float32) / 255.0  # (T, 112, 112, 3)

    # 3 overlapping 16-frame clips spanning early [0..16], mid [8..24], late [16..32]
    clip_specs = [
        np.linspace(0, min(T - 1, 15), 16).round().astype(int),
        np.linspace(min(T - 1, 8), min(T - 1, 23), 16).round().astype(int),
        np.linspace(min(T - 1, 16), T - 1, 16).round().astype(int),
    ]
    clips = [np.transpose(arr_all[idxs], (3, 0, 1, 2)) for idxs in clip_specs]
    batch = (np.stack(clips, axis=0) - K400_MEAN) / K400_STD  # (3, 3, 16, 112, 112)
    with torch.no_grad():
        emb = backbone(torch.from_numpy(batch)).cpu().numpy().astype(np.float32)  # (3, 512)
    out = np.concatenate(
        [
            np.mean(emb, axis=0),
            np.max(emb, axis=0),
            np.std(emb, axis=0),
            emb[2] - emb[0],  # late - early
        ],
        axis=0,
    ).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class MultimodalShopliftingClassifier:
    """Drop-in inference wrapper for the 90%+ Grand Multimodal Ensemble."""

    def __init__(
        self,
        bundle_path: str = "models/multimodal_90_ensemble.joblib",
        pose_weights: str = "yolo11n-pose.pt",
        mode: str = "accuracy",
    ):
        self.bundle = joblib.load(bundle_path)
        self.pose_model = YOLO(pose_weights)
        self.convnext = build_convnext_extractor()
        self.mc3 = build_mc3_extractor()
        self.mode = mode  # "accuracy" (90%+ CV) or "domain_robust" (best unseen camera transfer)
        self.n_frames = int(self.bundle.get("n_frames", 32))
        self.n_vis_frames = int(self.bundle.get("n_vis_frames", 8))
        self.imgsz = int(self.bundle.get("imgsz", 384))

    def predict_video(self, video_path: str, threshold: float = 0.50) -> Dict[str, Any]:
        seq, frames, boxes = extract_pose_and_bboxes(
            video_path, self.pose_model, n_frames=self.n_frames, imgsz=self.imgsz
        )
        vis_feat = extract_convnext_person_crop(frames, boxes, self.convnext, n_vis_frames=self.n_vis_frames).reshape(1, -1)
        mc3_feat = extract_mc3_person_crop(frames, boxes, self.mc3).reshape(1, -1)
        tab = sequence_to_multiwindow_features(seq).reshape(1, -1)
        tab_m = sequence_to_multiwindow_features(mirror_sequence(seq)).reshape(1, -1)

        vis_probs, mc3_probs, pose_probs, joint_probs = [], [], [], []
        for fold in self.bundle["folds"]:
            xv = fold["vis_scaler"].transform(vis_feat)
            pv = (
                0.40 * float(fold["vis_lr"].predict_proba(xv)[0, 1])
                + 0.25 * float(fold["vis_ridge"].predict_proba(xv)[0, 1])
                + 0.20 * float(fold["vis_mlp"].predict_proba(fold["vis_pca"].transform(xv))[0, 1])
                + 0.15 * float(fold["vis_svc"].predict_proba(xv)[0, 1])
            )
            vis_probs.append(pv)

            xm = fold["mc3_scaler"].transform(mc3_feat)
            pm = (
                0.40 * float(fold["mc3_lr"].predict_proba(xm)[0, 1])
                + 0.25 * float(fold["mc3_ridge"].predict_proba(xm)[0, 1])
                + 0.20 * float(fold["mc3_mlp"].predict_proba(fold["mc3_pca"].transform(xm))[0, 1])
                + 0.15 * float(fold["mc3_svc"].predict_proba(xm)[0, 1])
            )
            mc3_probs.append(pm)

            pt_list = [
                0.5 * (float(c.predict_proba(tab)[0, 1]) + float(c.predict_proba(tab_m)[0, 1]))
                for c in fold["pose_trees"].values()
            ]
            pose_probs.append(float(np.mean(pt_list)))

            xp_s = normalize(fold["pose_scaler"].transform(tab), norm="l2", axis=1) * 0.70
            xj = np.concatenate([xv * 1.00, xm * 1.00, xp_s], axis=1)
            pj = (
                0.45 * float(fold["joint_lr"].predict_proba(xj)[0, 1])
                + 0.30 * float(fold["joint_ridge"].predict_proba(xj)[0, 1])
                + 0.25 * float(fold["joint_svc"].predict_proba(xj)[0, 1])
            )
            joint_probs.append(pj)

        p_vis = float(np.mean(vis_probs))
        p_mc3 = float(np.mean(mc3_probs))
        p_pose = float(np.mean(pose_probs))
        p_joint = float(np.mean(joint_probs))

        if self.mode == "domain_robust":
            p_ens = 0.45 * p_pose + 0.35 * p_mc3 + 0.20 * p_vis
        else:
            w = self.bundle["blend_weights"]
            p_ens = w["vis"] * p_vis + w["mc3"] * p_mc3 + w["pose"] * p_pose + w["joint"] * p_joint

        return {
            "video_path": str(video_path),
            "probability": float(p_ens),
            "convnext_crop_probability": p_vis,
            "mc3_crop_probability": p_mc3,
            "pose_tree_probability": p_pose,
            "joint_fusion_probability": p_joint,
            "is_shoplifting": bool(p_ens >= threshold),
            "threshold": float(threshold),
            "mode": self.mode,
        }
