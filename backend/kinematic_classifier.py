"""Temporal Pose-Kinematic Sequence + Multi-Window Tree Ensemble for Shoplifting Detection.

Extracts camera-invariant, torso-normalized 32-frame pose kinematics and local
motion-energy features using YOLO11-Pose, then scores videos with a 5-fold
ensemble combining:
  1. Multi-scale 1D-CNN + BiGRU + Temporal Attention (PyTorch)
  2. Multi-Window Tree Ensemble (ExtraTrees, GradientBoosting, RandomForest,
     HistGradientBoosting) on ordered temporal-window & reach-to-conceal features.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

# COCO 17-keypoint indices
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12

# Left/right symmetric channel pairs in the 36-dim base per-frame feature vector
# (the 72-dim sequence is [base_36, delta_36], so mirror swap applies to both halves)
BASE_DIM = 36
SEQ_DIM = 72
LR_SWAP_PAIRS = [
    (0, 1),   # l/r wrist -> torso dist
    (2, 3),   # l/r wrist -> hip dist
    (4, 5),   # l/r wrist -> shoulder dist
    (6, 7),   # l/r wrist -> nose dist
    (8, 9),   # l/r elbow angle
    (10, 11), # l/r arm extension
    (12, 13), # l/r wrist x rel torso (also sign-flipped)
    (14, 15), # l/r wrist y rel torso
    (16, 17), # l/r wrist conf
    (18, 19), # l/r elbow conf
    (20, 21), # l/r wrist inside torso bbox
    (22, 23), # l/r wrist zone motion energy
]
SIGN_FLIP_IDXS = [12, 13, 25, 26]  # wrist_x rel torso, head yaw proxy, torso lean x


def _safe_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at joint b (in radians / pi -> [0, 1]) formed by a-b-c."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-5 or n2 < 1e-5:
        return 0.5
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cos_a) / np.pi)


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-6 else 0.0


def _sample_video_frames(video_path: str, n_frames: int = 32) -> Tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frames: list[np.ndarray] = []

    if total > 0:
        idxs = np.linspace(0, max(total - 1, 0), n_frames).round().astype(int)
        target_set = set(idxs.tolist())
        max_idx = int(idxs[-1])
        grabbed: Dict[int, np.ndarray] = {}
        cur = 0
        while cur <= max_idx:
            ok = cap.grab()
            if not ok:
                break
            if cur in target_set:
                ok_ret, frame = cap.retrieve()
                if ok_ret and frame is not None:
                    grabbed[cur] = frame
            cur += 1
        for idx in idxs:
            if int(idx) in grabbed:
                frames.append(grabbed[int(idx)])
            elif frames:
                frames.append(frames[-1])
    else:
        all_f = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            all_f.append(frame)
        if all_f:
            idxs = np.linspace(0, len(all_f) - 1, n_frames).round().astype(int)
            frames = [all_f[int(i)] for i in idxs]

    cap.release()
    duration = (total / fps) if (total > 0 and fps > 0) else (len(frames) / 25.0)
    return frames, float(duration)


def _crop_motion(gray_curr: np.ndarray, gray_prev: Optional[np.ndarray], box: Tuple[int, int, int, int]) -> float:
    if gray_prev is None:
        return 0.0
    h, w = gray_curr.shape
    x1 = max(0, min(w - 1, box[0]))
    y1 = max(0, min(h - 1, box[1]))
    x2 = max(x1 + 1, min(w, box[2]))
    y2 = max(y1 + 1, min(h, box[3]))
    diff = cv2.absdiff(gray_curr[y1:y2, x1:x2], gray_prev[y1:y2, x1:x2])
    return float(np.mean(diff) / 255.0)


def _track_priority_score(obs: Dict[int, tuple]) -> float:
    """Rank tracks by observation count and torso-normalized wrist motion."""
    n_obs = len(obs)
    if n_obs < 2:
        return float(n_obs) * 0.1
    ts = sorted(obs.keys())
    wrist_motion = 0.0
    for idx in range(1, len(ts)):
        b, kxy, kcf = obs[ts[idx]][:3]
        _, pkxy, pkcf = obs[ts[idx - 1]][:3]
        h_box = max(1.0, float(b[3] - b[1]))
        for wj in (L_WRIST, R_WRIST):
            if kcf[wj] > 0.2 and pkcf[wj] > 0.2:
                wrist_motion += float(np.linalg.norm(kxy[wj] - pkxy[wj])) / h_box
    return float(n_obs) * (1.0 + 0.6 * wrist_motion)


def _extract_tracks_from_frames(
    frames: list,
    pose_model: YOLO,
    n_frames: int = 32,
    imgsz: int = 384,
) -> Tuple[Dict[int, Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, int]]], list[np.ndarray]]:
    """Run YOLO-Pose on frames and return per-track observations and grayscale frames."""
    if not frames:
        return {}, []
    if len(frames) > n_frames:
        idxs = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
        frames = [frames[int(i)] for i in idxs]

    # Run pose inference in mini-batches for speed
    results = []
    batch_size = 8
    for i in range(0, len(frames), batch_size):
        batch = frames[i : i + batch_size]
        res = pose_model.predict(batch, imgsz=imgsz, conf=0.20, verbose=False)
        results.extend(res)

    # Track persons across frames with simple IoU + center proximity matching
    tracks: list[Dict[str, Any]] = []
    for t, res in enumerate(results):
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.zeros((0, 4))
        kpts_xy = res.keypoints.xy.cpu().numpy() if res.keypoints is not None and len(res.keypoints) > 0 else np.zeros((0, 17, 2))
        kpts_cf = (
            res.keypoints.conf.cpu().numpy()
            if (res.keypoints is not None and res.keypoints.conf is not None and len(res.keypoints.conf) > 0)
            else np.ones((len(kpts_xy), 17), dtype=np.float32)
        )
        n_people = int(len(res.boxes)) if res.boxes is not None else 0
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
                tr["obs"][t] = (box, kxy, kcf, n_people)
                tr["last_t"] = t
                tr["last_box"] = box
                used_tracks.add(best_ti)
            else:
                tracks.append({"obs": {t: (box, kxy, kcf, n_people)}, "last_t": t, "last_box": box})

    track_obs = {ti + 1: tr["obs"] for ti, tr in enumerate(tracks)}
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    return track_obs, grays


def build_sequence_from_observations(
    obs: Dict[int, tuple],
    grays: list[np.ndarray],
    n_frames: int = 32,
    people_counts: Optional[list[int]] = None,
) -> np.ndarray:
    """Build a (n_frames, 72) float32 torso-normalized kinematic sequence from
    per-track pose observations and synchronized grayscale frames.

    Each entry in `obs` maps frame index `t` -> `(box, kxy, kcf)` or
    `(box, kxy, kcf, n_people)`. Produces the exact 36 base channels + 36
    delta channels expected by the trained kinematic ensemble checkpoints.
    """
    if not grays:
        return np.zeros((n_frames, SEQ_DIM), dtype=np.float32)

    h_img, w_img = grays[0].shape
    num_steps = min(len(grays), n_frames)

    base = np.zeros((n_frames, BASE_DIM), dtype=np.float32)
    last_valid = None
    prev_box = None

    for t in range(num_steps):
        gray_prev = grays[t - 1] if t > 0 else None
        if t not in obs:
            if last_valid is not None:
                base[t] = last_valid * 0.92  # gentle decay when briefly occluded
                base[t, 35] = 0.0  # person_present = 0
            continue

        entry = obs[t]
        box, kxy, kcf = entry[0], entry[1], entry[2]
        if len(entry) >= 4:
            n_people = float(entry[3])
        elif people_counts is not None and t < len(people_counts):
            n_people = float(people_counts[t])
        else:
            n_people = 1.0

        bx1, by1, bx2, by2 = box
        bw = max(1.0, float(bx2 - bx1))
        bh = max(1.0, float(by2 - by1))

        # Torso center & torso height (scale-invariant normalizer)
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
        lh, rh = kxy[L_HIP], kxy[R_HIP]
        nose = kxy[NOSE] if kcf[NOSE] > 0.15 else np.array([sh_mid[0], sh_mid[1] - 0.35 * torso_h])

        # Distances normalized by torso height
        lw_torso = float(np.linalg.norm(lw - torso_center)) / torso_h if kcf[L_WRIST] > 0.15 else 1.2
        rw_torso = float(np.linalg.norm(rw - torso_center)) / torso_h if kcf[R_WRIST] > 0.15 else 1.2
        lw_hip = float(np.linalg.norm(lw - hip_mid)) / torso_h if kcf[L_WRIST] > 0.15 else 1.2
        rw_hip = float(np.linalg.norm(rw - hip_mid)) / torso_h if kcf[R_WRIST] > 0.15 else 1.2
        lw_sh = float(np.linalg.norm(lw - sh_mid)) / torso_h if kcf[L_WRIST] > 0.15 else 1.2
        rw_sh = float(np.linalg.norm(rw - sh_mid)) / torso_h if kcf[R_WRIST] > 0.15 else 1.2
        lw_nose = float(np.linalg.norm(lw - nose)) / torso_h if kcf[L_WRIST] > 0.15 else 1.5
        rw_nose = float(np.linalg.norm(rw - nose)) / torso_h if kcf[R_WRIST] > 0.15 else 1.5

        # Elbow angles & arm extension
        l_ang = _safe_angle(ls, le, lw) if (kcf[L_SHOULDER] > 0.15 and kcf[L_ELBOW] > 0.15 and kcf[L_WRIST] > 0.15) else 0.5
        r_ang = _safe_angle(rs, re, rw) if (kcf[R_SHOULDER] > 0.15 and kcf[R_ELBOW] > 0.15 and kcf[R_WRIST] > 0.15) else 0.5
        l_ext = float(np.linalg.norm(lw - ls)) / torso_h if (kcf[L_SHOULDER] > 0.15 and kcf[L_WRIST] > 0.15) else 0.6
        r_ext = float(np.linalg.norm(rw - rs)) / torso_h if (kcf[R_SHOULDER] > 0.15 and kcf[R_WRIST] > 0.15) else 0.6

        # Relative wrist coordinates
        lwx = float(lw[0] - torso_center[0]) / torso_h if kcf[L_WRIST] > 0.15 else 0.0
        rwx = float(rw[0] - torso_center[0]) / torso_h if kcf[R_WRIST] > 0.15 else 0.0
        lwy = float(lw[1] - torso_center[1]) / torso_h if kcf[L_WRIST] > 0.15 else 0.0
        rwy = float(rw[1] - torso_center[1]) / torso_h if kcf[R_WRIST] > 0.15 else 0.0

        # Wrist inside torso rectangle
        t_x1 = min(sh_mid[0], hip_mid[0]) - 0.55 * torso_h
        t_x2 = max(sh_mid[0], hip_mid[0]) + 0.55 * torso_h
        t_y1 = min(sh_mid[1], hip_mid[1]) - 0.10 * torso_h
        t_y2 = max(sh_mid[1], hip_mid[1]) + 0.25 * torso_h
        l_in_torso = 1.0 if (kcf[L_WRIST] > 0.15 and t_x1 <= lw[0] <= t_x2 and t_y1 <= lw[1] <= t_y2) else 0.0
        r_in_torso = 1.0 if (kcf[R_WRIST] > 0.15 and t_x1 <= rw[0] <= t_x2 and t_y1 <= rw[1] <= t_y2) else 0.0

        # Local motion energy around left wrist, right wrist, torso, and full person crop
        rad = max(8, int(0.35 * torso_h))
        l_wmot = _crop_motion(grays[t], gray_prev, (int(lw[0] - rad), int(lw[1] - rad), int(lw[0] + rad), int(lw[1] + rad))) if kcf[L_WRIST] > 0.15 else 0.0
        r_wmot = _crop_motion(grays[t], gray_prev, (int(rw[0] - rad), int(rw[1] - rad), int(rw[0] + rad), int(rw[1] + rad))) if kcf[R_WRIST] > 0.15 else 0.0
        torso_mot = _crop_motion(grays[t], gray_prev, (int(t_x1), int(t_y1), int(t_x2), int(t_y2)))
        person_mot = _crop_motion(grays[t], gray_prev, (int(bx1), int(by1), int(bx2), int(by2)))

        # Inter-wrist distance, head yaw proxy, torso lean, shoulder width ratio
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

        mean_kcf = float(np.mean(kcf))

        vec = np.array(
            [
                min(lw_torso, 4.0),
                min(rw_torso, 4.0),
                min(lw_hip, 4.0),
                min(rw_hip, 4.0),
                min(lw_sh, 4.0),
                min(rw_sh, 4.0),
                min(lw_nose, 4.0),
                min(rw_nose, 4.0),
                l_ang,
                r_ang,
                min(l_ext, 3.5),
                min(r_ext, 3.5),
                np.clip(lwx, -3.0, 3.0),
                np.clip(rwx, -3.0, 3.0),
                np.clip(lwy, -3.0, 3.0),
                np.clip(rwy, -3.0, 3.0),
                float(kcf[L_WRIST]),
                float(kcf[R_WRIST]),
                float(kcf[L_ELBOW]),
                float(kcf[R_ELBOW]),
                l_in_torso,
                r_in_torso,
                l_wmot,
                r_wmot,
                min(inter_wrist, 4.0),
                np.clip(head_yaw, -2.0, 2.0),
                np.clip(torso_lean_x, -2.0, 2.0),
                min(sh_width, 2.5),
                min(aspect, 3.0),
                min(area_frac, 1.0),
                torso_mot,
                person_mot,
                min(center_speed, 3.0),
                min(n_people / 5.0, 2.0),
                mean_kcf,
                1.0,  # person_present
            ],
            dtype=np.float32,
        )
        base[t] = vec
        last_valid = vec

    # Pad if video had fewer than n_frames
    if num_steps < n_frames and last_valid is not None:
        for t in range(num_steps, n_frames):
            base[t] = last_valid

    deltas = np.zeros_like(base)
    deltas[1:] = base[1:] - base[:-1]
    seq = np.concatenate([base, deltas], axis=1).astype(np.float32)
    return np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)


def _sequence_from_frames(
    frames: list,
    pose_model: YOLO,
    n_frames: int = 32,
    imgsz: int = 384,
) -> np.ndarray:
    """Build a (n_frames, 72) kinematic sequence from in-memory BGR frames.

    Shared by extract_video_sequence (video file) and extract_frames_sequence
    (live frames). If more than n_frames are supplied, take n_frames evenly
    spaced across them; if fewer, the last valid frame is repeated.
    """
    track_obs, grays = _extract_tracks_from_frames(
        frames, pose_model, n_frames=n_frames, imgsz=imgsz
    )
    if not grays:
        return np.zeros((n_frames, SEQ_DIM), dtype=np.float32)

    chosen_obs: Dict[int, tuple] = {}
    if track_obs:
        best_obs = None
        best_val = -1.0
        for obs in track_obs.values():
            if len(obs) < 2:
                score = float(len(obs)) * 0.1
            else:
                ts = sorted(obs.keys())
                wrist_motion = 0.0
                areas = []
                for idx in range(len(ts)):
                    b, kxy, kcf = obs[ts[idx]][:3]
                    h_box = max(1.0, float(b[3] - b[1]))
                    areas.append((b[2] - b[0]) * h_box)
                    if idx > 0:
                        _, pkxy, pkcf = obs[ts[idx - 1]][:3]
                        for wj in (L_WRIST, R_WRIST):
                            if kcf[wj] > 0.2 and pkcf[wj] > 0.2:
                                wrist_motion += float(np.linalg.norm(kxy[wj] - pkxy[wj])) / h_box
                mean_area = float(np.mean(areas)) if areas else 0.0
                score = len(obs) * (1.0 + 0.6 * wrist_motion) * (1.0 + 0.15 * np.log1p(mean_area / 1000.0))
            if score > best_val:
                best_val = score
                best_obs = obs
        if best_obs is not None:
            chosen_obs = best_obs

    return build_sequence_from_observations(chosen_obs, grays, n_frames=n_frames)


def extract_video_sequence(
    video_path: str,
    pose_model: YOLO,
    n_frames: int = 32,
    imgsz: int = 384,
) -> np.ndarray:
    """Extract a (n_frames, 72) float32 torso-normalized kinematic sequence."""
    frames, _ = _sample_video_frames(video_path, n_frames=n_frames)
    return _sequence_from_frames(frames, pose_model, n_frames=n_frames, imgsz=imgsz)


def extract_frames_sequence(
    frames: list,
    pose_model: YOLO,
    n_frames: int = 32,
    imgsz: int = 384,
) -> np.ndarray:
    """Extract a (n_frames, 72) float32 torso-normalized kinematic sequence
    from a list of in-memory BGR frames (e.g. a live rolling window)."""
    return _sequence_from_frames(list(frames), pose_model, n_frames=n_frames, imgsz=imgsz)


def mirror_sequence(seq: np.ndarray) -> np.ndarray:
    """Exact left-right limb mirror augmentation / TTA for a (T, 72) sequence."""
    out = seq.copy()
    for offset in (0, BASE_DIM):
        for a, b in LR_SWAP_PAIRS:
            tmp = out[:, offset + a].copy()
            out[:, offset + a] = out[:, offset + b]
            out[:, offset + b] = tmp
        for idx in SIGN_FLIP_IDXS:
            out[:, offset + idx] = -out[:, offset + idx]
    return out


def sequence_to_multiwindow_features(seq: np.ndarray) -> np.ndarray:
    """Convert a (T, 72) sequence into deterministic per-video multi-window features."""
    T = seq.shape[0]
    base = seq[:, :BASE_DIM]
    deltas = seq[:, BASE_DIM:]

    # Key composite kinematic signals across time (T,)
    min_w_torso = np.minimum(base[:, 0], base[:, 1])
    min_w_hip = np.minimum(base[:, 2], base[:, 3])
    max_arm_ext = np.maximum(base[:, 10], base[:, 11])
    min_w_conf = np.minimum(base[:, 16], base[:, 17])
    any_in_torso = np.maximum(base[:, 20], base[:, 21])
    max_w_mot = np.maximum(base[:, 22], base[:, 23])
    inter_wrist = base[:, 24]
    torso_mot = base[:, 30]
    person_mot = base[:, 31]
    center_speed = base[:, 32]
    w_speed = np.hypot(deltas[:, 12], deltas[:, 14]) + np.hypot(deltas[:, 13], deltas[:, 15])
    conf_asym = np.abs(base[:, 16] - base[:, 17])

    # Selected core channels for global + 3-window statistics
    core_channels = np.column_stack(
        [
            min_w_torso,
            min_w_hip,
            max_arm_ext,
            min_w_conf,
            any_in_torso,
            max_w_mot,
            inter_wrist,
            torso_mot,
            person_mot,
            center_speed,
            w_speed,
            conf_asym,
            base[:, 8],   # l_elbow_ang
            base[:, 9],   # r_elbow_ang
            base[:, 25],  # head_yaw
            base[:, 26],  # torso_lean_x
            base[:, 27],  # sh_width
            base[:, 28],  # bbox_aspect
            base[:, 29],  # bbox_area_frac
            base[:, 33],  # n_people
            base[:, 34],  # mean_kcf
            base[:, 35],  # person_present
        ]
    )  # (T, 22)

    feats: list[np.ndarray] = []

    # 1. Global percentiles & moments over all 22 core channels (22 * 6 = 132)
    feats.append(np.mean(core_channels, axis=0))
    feats.append(np.std(core_channels, axis=0))
    feats.append(np.percentile(core_channels, 10, axis=0))
    feats.append(np.percentile(core_channels, 50, axis=0))
    feats.append(np.percentile(core_channels, 90, axis=0))
    feats.append(np.max(core_channels, axis=0) - np.min(core_channels, axis=0))

    # 2. Ordered temporal thirds: early, middle, late + transitions (22 * 6 = 132)
    t1 = T // 3
    t2 = (2 * T) // 3
    m_early = np.mean(core_channels[:t1], axis=0)
    m_mid = np.mean(core_channels[t1:t2], axis=0)
    m_late = np.mean(core_channels[t2:], axis=0)
    feats.extend([m_early, m_mid, m_late, m_mid - m_early, m_late - m_mid, m_late - m_early])

    # 3. Raw base 36-channel mean & std + delta abs-mean (36 * 3 = 108)
    feats.append(np.mean(base, axis=0))
    feats.append(np.std(base, axis=0))
    feats.append(np.mean(np.abs(deltas), axis=0))

    # 4. Explicit ordered behavioral sequence scores (reach -> conceal / retract / occlude)
    reach_score = np.maximum(0.0, max_arm_ext - 0.85)
    retract_torso = np.maximum(0.0, 0.85 - min_w_torso) + 0.5 * any_in_torso
    hip_prox = np.maximum(0.0, 0.85 - min_w_hip)
    wrist_occ = np.maximum(0.0, 0.45 - min_w_conf)
    hands_close = np.maximum(0.0, 0.75 - inter_wrist)

    def _ordered_pair(a: np.ndarray, b: np.ndarray, min_lag: int = 1, max_lag: int = 12) -> Tuple[float, float]:
        best = 0.0
        accum = 0.0
        cnt = 0
        for lag in range(min_lag, min(max_lag + 1, T)):
            prod = a[:-lag] * b[lag:]
            if prod.size > 0:
                best = max(best, float(np.max(prod)))
                accum += float(np.mean(prod))
                cnt += 1
        return best, (accum / max(cnt, 1))

    seq_scores = []
    for a, b in [
        (reach_score, retract_torso),
        (reach_score, hip_prox),
        (reach_score, wrist_occ),
        (reach_score, torso_mot),
        (hands_close, hip_prox),
        (hands_close, any_in_torso),
        (max_w_mot, retract_torso),
    ]:
        mx, mn = _ordered_pair(a, b)
        seq_scores.extend([mx, mn])

    # Dwell / lingering with hand activity + 3-frame motion burstiness + peak timing offsets
    low_body_speed = (center_speed < 0.15).astype(np.float32)
    hand_active = (w_speed > np.percentile(w_speed, 60)).astype(np.float32)
    dwell_hand_frac = float(np.mean(low_body_speed * hand_active))
    in_torso_frac = float(np.mean(any_in_torso))
    ext_frac = float(np.mean(max_arm_ext > 1.0))

    # 3-frame rolling burst ratio
    if T >= 3:
        k3 = np.ones(3, dtype=np.float32) / 3.0
        w_burst = float(np.max(np.convolve(w_speed, k3, mode="valid")) / (np.mean(w_speed) + 1e-4))
        t_burst = float(np.max(np.convolve(torso_mot, k3, mode="valid")) / (np.mean(torso_mot) + 1e-4))
    else:
        w_burst, t_burst = 0.0, 0.0

    # Peak timing offsets (normalized to [-1, 1])
    t_peak_reach = float(np.argmax(max_arm_ext)) / max(T - 1, 1)
    t_peak_retract = float(np.argmin(min_w_torso)) / max(T - 1, 1)
    t_peak_hip = float(np.argmin(min_w_hip)) / max(T - 1, 1)
    t_peak_tmot = float(np.argmax(torso_mot)) / max(T - 1, 1)

    extra = np.array(
        seq_scores
        + [
            dwell_hand_frac,
            in_torso_frac,
            ext_frac,
            w_burst,
            t_burst,
            t_peak_reach,
            t_peak_retract,
            t_peak_retract - t_peak_reach,
            t_peak_hip - t_peak_reach,
            t_peak_tmot - t_peak_reach,
        ],
        dtype=np.float32,
    )
    feats.append(extra)
    out = np.concatenate(feats, axis=0).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class KinematicSequenceNet(nn.Module):
    """Multi-scale 1D-CNN + BiGRU + Temporal Attention classifier."""

    def __init__(self, in_dim: int = SEQ_DIM, hidden_dim: int = 96, dropout: float = 0.30):
        super().__init__()
        self.conv3 = nn.Conv1d(in_dim, 64, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(in_dim, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(dropout)

        self.conv_proj = nn.Conv1d(128, 96, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(96)
        self.drop2 = nn.Dropout(dropout)

        self.gru = nn.GRU(
            input_size=96,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        xt = x.transpose(1, 2)  # (B, F, T)
        h = torch.cat([self.conv3(xt), self.conv5(xt)], dim=1)
        h = self.drop1(F.gelu(self.bn1(h)))
        h = self.drop2(F.gelu(self.bn2(self.conv_proj(h))))
        h = h.transpose(1, 2)  # (B, T, 96)

        gru_out, _ = self.gru(h)  # (B, T, 2H)
        w = torch.softmax(self.attn(gru_out), dim=1)  # (B, T, 1)
        attn_pool = torch.sum(w * gru_out, dim=1)
        max_pool, _ = torch.max(gru_out, dim=1)
        feat = torch.cat([attn_pool, max_pool], dim=1)
        return self.head(feat).squeeze(-1)


class KinematicShopliftingClassifier:
    """Drop-in inference wrapper for the 5-fold Kinematic Sequence + Tree Ensemble."""

    def __init__(
        self,
        nn_checkpoint_path: str = "models/kinematic_sequence_nn.pt",
        tree_checkpoint_path: str = "models/kinematic_multiwindow_trees.joblib",
        pose_weights: Optional[str] = "yolo11n-pose.pt",
        nn_weight: float = 0.50,
        imgsz: int = 384,
        n_frames: int = 32,
    ):
        self.nn_weight = float(nn_weight)
        self.imgsz = int(imgsz)
        self.n_frames = int(n_frames)
        self.pose_model = YOLO(pose_weights) if pose_weights else None

        ckpt = torch.load(nn_checkpoint_path, map_location="cpu", weights_only=False)
        self.nn_folds = []
        for fold_item in ckpt["folds"]:
            model = KinematicSequenceNet(
                in_dim=int(ckpt.get("in_dim", SEQ_DIM)),
                hidden_dim=int(ckpt.get("hidden_dim", 96)),
                dropout=float(ckpt.get("dropout", 0.30)),
            )
            model.load_state_dict(fold_item["state_dict"])
            model.eval()
            self.nn_folds.append(
                {
                    "model": model,
                    "mean": fold_item["mean"].astype(np.float32),
                    "std": fold_item["std"].astype(np.float32),
                }
            )

        tree_bundle = joblib.load(tree_checkpoint_path)
        self.tree_folds = tree_bundle["folds"]

    def predict_proba_from_sequences(self, seqs: list[np.ndarray]) -> list[Dict[str, float]]:
        """Score a batch of (T, 72) sequences in one batched NN pass and one batched tree pass."""
        if not seqs:
            return []

        n = len(seqs)
        seqs_m = [mirror_sequence(s) for s in seqs]
        arr = np.stack(seqs + seqs_m, axis=0).astype(np.float32)  # (2N, T, 72)

        nn_fold_probs = []
        with torch.no_grad():
            for item in self.nn_folds:
                normed = (arr - item["mean"]) / item["std"]
                xb = torch.from_numpy(normed)
                probs = torch.sigmoid(item["model"](xb)).numpy()
                nn_fold_probs.append(0.5 * (probs[:n] + probs[n:]))
        p_nn_arr = np.mean(np.stack(nn_fold_probs, axis=0), axis=0)

        tab_orig = np.stack([sequence_to_multiwindow_features(s) for s in seqs], axis=0)
        tab_mirr = np.stack([sequence_to_multiwindow_features(s) for s in seqs_m], axis=0)
        tab_all = np.concatenate([tab_orig, tab_mirr], axis=0)

        tree_clf_probs = []
        for fold_models in self.tree_folds:
            for clf in fold_models.values():
                probs = clf.predict_proba(tab_all)[:, 1]
                tree_clf_probs.append(0.5 * (probs[:n] + probs[n:]))
        p_tree_arr = np.mean(np.stack(tree_clf_probs, axis=0), axis=0)

        results: list[Dict[str, float]] = []
        for i in range(n):
            p_nn = float(p_nn_arr[i])
            p_tree = float(p_tree_arr[i])
            p_ens = self.nn_weight * p_nn + (1.0 - self.nn_weight) * p_tree
            results.append(
                {
                    "probability": float(p_ens),
                    "nn_probability": p_nn,
                    "tree_probability": p_tree,
                }
            )
        return results

    def predict_proba_from_sequence(self, seq: np.ndarray) -> Dict[str, float]:
        return self.predict_proba_from_sequences([seq])[0]

    def predict_track_sequences(
        self,
        track_obs: Dict[Any, Dict[int, tuple]],
        grays: list[np.ndarray],
        threshold: float = 0.50,
        max_tracks: Optional[int] = None,
        min_obs: int = 1,
    ) -> Dict[Any, Dict[str, Any]]:
        """Convert `{tid: obs}` + grayscale frames into `(n_frames, 72)` sequences
        and score them in one batched NN pass and tree-ensemble pass."""
        if not track_obs or not grays:
            return {}

        eligible = [(tid, obs) for tid, obs in track_obs.items() if len(obs) >= min_obs]
        if not eligible:
            return {}

        if max_tracks is not None and len(eligible) > max_tracks:
            eligible.sort(
                key=lambda item: (-_track_priority_score(item[1]), item[0])
            )
            eligible = eligible[:max_tracks]

        tids = [tid for tid, _ in eligible]
        seqs = [
            build_sequence_from_observations(obs, grays, n_frames=self.n_frames)
            for _, obs in eligible
        ]
        batch_scores = self.predict_proba_from_sequences(seqs)

        out: Dict[Any, Dict[str, Any]] = {}
        for tid, (_, obs), scores in zip(tids, eligible, batch_scores):
            prob = float(scores["probability"])
            out[tid] = {
                "track_id": tid,
                "probability": prob,
                "nn_probability": float(scores["nn_probability"]),
                "tree_probability": float(scores["tree_probability"]),
                "is_shoplifting": bool(prob >= threshold),
                "threshold": float(threshold),
                "num_observations": len(obs),
            }
        return out

    def _predict_multi_track_frames(
        self,
        frames: list,
        threshold: float = 0.50,
    ) -> Dict[str, Any]:
        if self.pose_model is None:
            raise RuntimeError("pose_model is required for frame/video prediction")
        track_obs, grays = _extract_tracks_from_frames(
            frames,
            pose_model=self.pose_model,
            n_frames=self.n_frames,
            imgsz=self.imgsz,
        )
        eligible_obs = {tid: obs for tid, obs in track_obs.items() if len(obs) >= 2}
        if not eligible_obs and track_obs:
            eligible_obs = track_obs

        track_scores = self.predict_track_sequences(
            eligible_obs,
            grays,
            threshold=threshold,
            max_tracks=None,
            min_obs=1,
        )
        if track_scores:
            tracks_list = sorted(
                track_scores.values(),
                key=lambda item: (-item["probability"], item["track_id"]),
            )
            best = tracks_list[0]
            return {
                "probability": float(best["probability"]),
                "nn_probability": float(best["nn_probability"]),
                "tree_probability": float(best["tree_probability"]),
                "is_shoplifting": bool(best["probability"] >= threshold),
                "threshold": float(threshold),
                "tracks": tracks_list,
            }

        zero_seq = np.zeros((self.n_frames, SEQ_DIM), dtype=np.float32)
        scores = self.predict_proba_from_sequence(zero_seq)
        scores["is_shoplifting"] = bool(scores["probability"] >= threshold)
        scores["threshold"] = float(threshold)
        scores["tracks"] = []
        return scores

    def predict_video(self, video_path: str, threshold: float = 0.50) -> Dict[str, Any]:
        frames, _ = _sample_video_frames(video_path, n_frames=self.n_frames)
        scores = self._predict_multi_track_frames(frames, threshold=threshold)
        scores["video_path"] = str(video_path)
        return scores

    def predict_frames(self, frames: list, threshold: float = 0.50) -> Dict[str, Any]:
        """Score a list of in-memory BGR frames across all eligible tracks;
        same result dict as predict_video (probability, nn_probability,
        tree_probability, is_shoplifting, threshold, tracks), without video_path."""
        return self._predict_multi_track_frames(list(frames), threshold=threshold)
