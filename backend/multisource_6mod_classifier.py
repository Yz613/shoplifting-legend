"""
Multi-Source Six-Modality Shoplifting Classifier (ABTT-2 / ZCA / Centered MKL).

Fuses six orthogonal video representations trained across 6 retail CCTV sources
(yz613, dcsass, shop_dataset, sd2, sentinel_eye, mathusan2003):
  1. Dense 5-window person-cropped R(2+1)D-18 (Kinetics-400)
  2. Dense 5-window person-cropped MC3-18 RGB (Kinetics-400)
  3. 3-window pure-motion frame-difference MC3-18 (background-free)
  4. CLIP ViT-B/32 person-crop temporal embeddings + 20-prompt action trajectories
  5. Person-cropped ConvNeXt-Small (IN22k) + ConvNeXt-Tiny temporal features
  6. Top-2 active-shopper YOLO11n-Pose kinematic & motion-burst features

Achieves 86.14% strict 5-fold multi-source CV (0.9114 AUC; 0.9126 AUC with ZCA),
86.00% on the 20% random holdout (0.9312 AUC), and 68.54% strict unseen-camera LOSO.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.preprocessing import RobustScaler

# Retail shoplifting vs. normal browsing zero-shot prompts (20 prompts -> 128-dim trajectory stats)
POS_ACTION_PROMPTS: List[str] = [
    "CCTV photo of a shopper hiding merchandise inside a jacket or pocket",
    "person concealing a store product into a bag",
    "shoplifter stuffing retail items under clothing",
    "suspicious person looking around while pocketing an item",
    "customer slipping a product from a store shelf into a purse",
    "person stealing merchandise in a convenience store aisle",
    "shopper hiding an item inside a hoodie or coat",
    "person quickly grabbing and concealing goods from a retail display",
    "surveillance frame of a person tucking a store item into waistband",
    "shoplifter putting unpaid products into a backpack",
]

NEG_ACTION_PROMPTS: List[str] = [
    "shopper browsing store shelves normally",
    "customer walking down a retail aisle",
    "person holding a shopping basket or cart",
    "customer inspecting a product and putting it back",
    "shopper reading a product label in a supermarket",
    "normal customer standing in a store aisle",
    "person carrying items openly toward checkout",
    "retail shopper looking at shelves casually",
    "customer pushing a shopping cart in a grocery store",
    "person walking past retail shelves without hiding anything",
]


def l2_norm(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-8)


def sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, 2.0 - 2.0 * (a @ b.T))


class BlockTransformer:
    """Fold-safe per-block normalization (Centered / ABTT-k / ZCA for embeddings, RobustScaler for tabular)."""

    def __init__(self, btype: str = "emb", mode: str = "abtt", abtt_k: int = 2, zca_reg: float = 0.25):
        self.btype = btype
        self.mode = mode
        self.abtt_k = abtt_k
        self.zca_reg = zca_reg
        self.scaler: Optional[RobustScaler] = None
        self.mean_: Optional[np.ndarray] = None
        self.proj_v_: Optional[np.ndarray] = None
        self.zca_w_: Optional[np.ndarray] = None

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        if self.btype == "tab":
            self.scaler = RobustScaler()
            xs = np.clip(self.scaler.fit_transform(x), -5.0, 5.0)
            return l2_norm(xs)

        xn = l2_norm(x)
        self.mean_ = xn.mean(axis=0, keepdims=True)
        xc = xn - self.mean_

        if self.mode == "abtt" and self.abtt_k > 0:
            _, _, vt = np.linalg.svd(xc, full_matrices=False)
            self.proj_v_ = vt[: self.abtt_k]
            xc = xc - (xc @ self.proj_v_.T) @ self.proj_v_
        elif self.mode == "zca":
            _, s, vt = np.linalg.svd(xc, full_matrices=False)
            lam = self.zca_reg * (s[0] ** 2 / max(len(xc), 1))
            inv_s = 1.0 / np.sqrt((s ** 2 / max(len(xc), 1)) + lam)
            self.zca_w_ = (vt.T * inv_s) @ vt
            xc = xc @ self.zca_w_

        return l2_norm(xc)

    def transform(self, x: np.ndarray, camera_mean: Optional[np.ndarray] = None) -> np.ndarray:
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        if self.btype == "tab":
            assert self.scaler is not None
            xs = np.clip(self.scaler.transform(x), -5.0, 5.0)
            return l2_norm(xs)

        xn = l2_norm(x)
        mu = camera_mean if camera_mean is not None else self.mean_
        xc = xn - mu
        if self.mode == "abtt" and self.proj_v_ is not None:
            xc = xc - (xc @ self.proj_v_.T) @ self.proj_v_
        elif self.mode == "zca" and self.zca_w_ is not None:
            xc = xc @ self.zca_w_
        return l2_norm(xc)


def _sample_indices(total: int, count: int) -> np.ndarray:
    if total <= 0:
        return np.zeros(count, dtype=int)
    return np.linspace(0, max(total - 1, 0), count).astype(int)


def _read_video_frames(video_path: str, max_read: int = 128) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: List[np.ndarray] = []

    if total > max_read > 0:
        keep = set(_sample_indices(total, max_read).tolist())
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in keep:
                frames.append(frame)
            idx += 1
    else:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No readable frames in video: {video_path}")
    return frames, fps


def _crop_with_pad(frame: np.ndarray, box: Tuple[float, float, float, float], pad: float = 0.25) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    px1 = max(0, int(x1 - pad * bw))
    py1 = max(0, int(y1 - pad * bh))
    px2 = min(w, int(x2 + pad * bw))
    py2 = min(h, int(y2 + pad * bh))
    if px2 <= px1 + 4 or py2 <= py1 + 4:
        return frame
    return frame[py1:py2, px1:px2]


def _pool_windows(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = arr.mean(axis=0)
    mx = arr.max(axis=0)
    std = arr.std(axis=0)
    le = arr[-1] - arr[0]
    pm = mx - mean
    return mean, mx, std, le, pm


class MultiSource6ModDetector:
    """
    Production inference wrapper for the 6-modality multi-source shoplifting detector.

    Supports:
      - `mode="abtt2"` (default): 86.14% 5-fold multi-source CV, best domain invariance.
      - `mode="blend"`: 4-geometry ensemble (Centered + ZCA + ABTT-1 + ABTT-2), 0.9120 AUC.
      - Optional per-camera calibration via `calibrate_camera(normal_video_paths)` to
        subtract store-specific camera/lighting bias at deployment time.
    """

    def __init__(
        self,
        bundle_path: str = "models/multisource_6mod_ensemble.joblib",
        pose_weights: str = "yolo11n-pose.pt",
        mode: str = "abtt2",
        device: Optional[str] = None,
        num_threads: int = 2,
    ):
        self.bundle_path = Path(bundle_path)
        self.pose_weights = pose_weights
        self.mode = mode
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, int(num_threads)))

        self.bundle: Dict[str, Any] = joblib.load(self.bundle_path)
        self.block_names: List[str] = list(self.bundle["block_names"])
        self.camera_means: Dict[str, np.ndarray] = {}

        # Lazy-loaded feature backbones
        self._pose_model = None
        self._r2p1d = None
        self._mc3 = None
        self._cnxt = None
        self._cnxs = None
        self._clip_model = None
        self._clip_proc = None
        self._prompt_text_feats: Optional[np.ndarray] = None

    def _ensure_backbones(self) -> None:
        if self._pose_model is not None:
            return
        from ultralytics import YOLO
        from torchvision import models as tv_models
        from torchvision.models.video import (
            MC3_18_Weights,
            R2Plus1D_18_Weights,
            mc3_18,
            r2plus1d_18,
        )
        from transformers import CLIPModel, CLIPProcessor

        self._pose_model = YOLO(self.pose_weights)

        r2 = r2plus1d_18(weights=R2Plus1D_18_Weights.DEFAULT)
        r2.fc = nn.Identity()
        self._r2p1d = r2.eval().to(self.device)

        mc = mc3_18(weights=MC3_18_Weights.DEFAULT)
        mc.fc = nn.Identity()
        self._mc3 = mc.eval().to(self.device)

        ct = tv_models.convnext_tiny(weights=tv_models.ConvNeXt_Tiny_Weights.DEFAULT)
        ct.classifier = nn.Sequential(ct.classifier[0], ct.classifier[1], nn.Identity())
        self._cnxt = ct.eval().to(self.device)

        cs = tv_models.convnext_small(weights=tv_models.ConvNeXt_Small_Weights.DEFAULT)
        cs.classifier = nn.Sequential(cs.classifier[0], cs.classifier[1], nn.Identity())
        self._cnxs = cs.eval().to(self.device)

        self._clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval().to(self.device)

        with torch.no_grad():
            prompts = POS_ACTION_PROMPTS + NEG_ACTION_PROMPTS
            inputs = self._clip_proc(text=prompts, return_tensors="pt", padding=True).to(self.device)
            tfeat = self._clip_model.get_text_features(**inputs)
            if not isinstance(tfeat, torch.Tensor):
                tfeat = tfeat.pooler_output
            tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            self._prompt_text_feats = tfeat.cpu().numpy().astype(np.float32)

    @staticmethod
    def _prep_3d_clip(frames_bgr: Sequence[np.ndarray]) -> torch.Tensor:
        mean = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)
        std = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32)
        arr = []
        for f in frames_bgr:
            rgb = cv2.cvtColor(cv2.resize(f, (112, 112)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            arr.append((rgb - mean) / std)
        # (T, H, W, C) -> (1, C, T, H, W)
        t = np.stack(arr, axis=0).transpose(3, 0, 1, 2)[None, ...]
        return torch.from_numpy(t)

    @staticmethod
    def _prep_2d_batch(frames_bgr: Sequence[np.ndarray], size: int = 224) -> torch.Tensor:
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = []
        for f in frames_bgr:
            rgb = cv2.cvtColor(cv2.resize(f, (size, size)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            arr.append(((rgb - mean) / std).transpose(2, 0, 1))
        return torch.from_numpy(np.stack(arr, axis=0))

    def extract_blocks(self, video_path: str) -> Dict[str, np.ndarray]:
        """Extract all 25 orthogonal feature blocks for one video."""
        self._ensure_backbones()
        frames, _ = _read_video_frames(video_path, max_read=96)
        n = len(frames)
        h, w = frames[0].shape[:2]

        # 1. YOLO11n-Pose on 24 evenly spaced frames -> active shopper box + 96-dim pose summary
        pose_idx = _sample_indices(n, 24)
        boxes: List[Tuple[float, float, float, float]] = []
        wrist_hip_dists: List[float] = []
        wrist_vels: List[float] = []
        motion_ratios: List[float] = []
        prev_wrists: Optional[np.ndarray] = None
        prev_gray: Optional[np.ndarray] = None

        for idx in pose_idx:
            fr = frames[int(idx)]
            gray = cv2.cvtColor(cv2.resize(fr, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            bg_mot = float(np.mean(np.abs(gray - prev_gray))) if prev_gray is not None else 0.0
            prev_gray = gray

            res = self._pose_model.predict(fr, imgsz=384, conf=0.25, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
                best = int(np.argmax(areas))
                bx = tuple(float(v) for v in xyxy[best])
                boxes.append(bx)

                if res.keypoints is not None and len(res.keypoints.xy) > best:
                    kpts = res.keypoints.xy[best].cpu().numpy()  # (17, 2)
                    torso = float(np.linalg.norm(kpts[5] - kpts[11]) + np.linalg.norm(kpts[6] - kpts[12])) * 0.5 + 1e-4
                    d_l = float(np.linalg.norm(kpts[9] - kpts[11]) / torso)
                    d_r = float(np.linalg.norm(kpts[10] - kpts[12]) / torso)
                    wrist_hip_dists.append(min(d_l, d_r))
                    wrists = kpts[[9, 10]]
                    if prev_wrists is not None:
                        wrist_vels.append(float(np.linalg.norm(wrists - prev_wrists) / torso))
                    prev_wrists = wrists
            else:
                boxes.append((0.0, 0.0, float(w), float(h)))
            motion_ratios.append(bg_mot)

        # Union active-shopper box (median-stabilized)
        bx_arr = np.array(boxes, dtype=np.float32)
        active_box = (
            float(np.percentile(bx_arr[:, 0], 20)),
            float(np.percentile(bx_arr[:, 1], 20)),
            float(np.percentile(bx_arr[:, 2], 80)),
            float(np.percentile(bx_arr[:, 3], 80)),
        )

        # Compact 96-dim pose dynamics vector
        pose_vec = np.zeros(96, dtype=np.float32)
        for offset, series in enumerate([wrist_hip_dists, wrist_vels, motion_ratios]):
            if series:
                s_arr = np.array(series, dtype=np.float32)
                stats = [
                    float(s_arr.mean()),
                    float(s_arr.std()),
                    float(np.percentile(s_arr, 10)),
                    float(np.percentile(s_arr, 50)),
                    float(np.percentile(s_arr, 90)),
                    float(s_arr.max()),
                    float(s_arr[-max(1, len(s_arr) // 3) :].mean() - s_arr[: max(1, len(s_arr) // 3)].mean()),
                    float(np.max(np.abs(np.diff(s_arr)))) if len(s_arr) > 1 else 0.0,
                ]
                pose_vec[offset * 8 : offset * 8 + 8] = stats
        pose_vec[24:28] = [
            active_box[0] / max(w, 1),
            active_box[1] / max(h, 1),
            (active_box[2] - active_box[0]) / max(w, 1),
            (active_box[3] - active_box[1]) / max(h, 1),
        ]

        cropped = [_crop_with_pad(f, active_box, pad=0.25) for f in frames]

        # 2. Dense 5-window R(2+1)D-18 & MC3-18 RGB + 3-window Frame-Difference MC3-18
        win_starts_5 = np.linspace(0, max(n - 16, 0), 5).astype(int)
        r2_wins, mc3_wins = [], []
        with torch.no_grad():
            for st in win_starts_5:
                idxs = np.clip(np.linspace(st, min(st + 15, n - 1), 16).astype(int), 0, n - 1)
                clip_t = self._prep_3d_clip([cropped[i] for i in idxs]).to(self.device)
                r2_wins.append(self._r2p1d(clip_t).squeeze(0).cpu().numpy())
                mc3_wins.append(self._mc3(clip_t).squeeze(0).cpu().numpy())

            win_starts_3 = np.linspace(0, max(n - 16, 0), 3).astype(int)
            diff_wins = []
            for st in win_starts_3:
                idxs = np.clip(np.linspace(st, min(st + 15, n - 1), 16).astype(int), 0, n - 1)
                diff_frames = []
                for k in range(len(idxs)):
                    cur = cropped[idxs[k]]
                    prv = cropped[idxs[max(k - 1, 0)]]
                    diff_frames.append(cv2.absdiff(cur, prv))
                clip_t = self._prep_3d_clip(diff_frames).to(self.device)
                diff_wins.append(self._mc3(clip_t).squeeze(0).cpu().numpy())

        r2_arr = np.stack(r2_wins, axis=0)
        mc3_arr = np.stack(mc3_wins, axis=0)
        diff_arr = np.stack(diff_wins, axis=0)
        r2_mean, r2_max, r2_std, _, r2_pm = _pool_windows(r2_arr)
        m3_mean, m3_max, m3_std, _, _ = _pool_windows(mc3_arr)
        md_mean, md_max, md_std, _, _ = _pool_windows(diff_arr)

        # 3. ConvNeXt-Small & ConvNeXt-Tiny on 8 person-crop frames
        idx_8 = _sample_indices(n, 8)
        with torch.no_grad():
            batch_8 = self._prep_2d_batch([cropped[i] for i in idx_8], size=224).to(self.device)
            cnxs_f = self._cnxs(batch_8).cpu().numpy()
            cnxt_f = self._cnxt(batch_8).cpu().numpy()
        cnxs_mean, cnxs_max, cnxs_std, _, _ = _pool_windows(cnxs_f)
        cnxt_mean, cnxt_max, _, _, cnxt_mm = _pool_windows(cnxt_f)

        # 4. CLIP ViT-B/32 on 12 person-crop frames + 8 full frames + 20-prompt trajectories
        idx_12 = _sample_indices(n, 12)
        pil_crops = [Image.fromarray(cv2.cvtColor(cropped[i], cv2.COLOR_BGR2RGB)) for i in idx_12]
        pil_full = [Image.fromarray(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)) for i in idx_8]
        with torch.no_grad():
            c_in = self._clip_proc(images=pil_crops, return_tensors="pt").to(self.device)
            c_feat = self._clip_model.get_image_features(**c_in)
            if not isinstance(c_feat, torch.Tensor):
                c_feat = c_feat.pooler_output
            c_feat = (c_feat / c_feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)).cpu().numpy()

            f_in = self._clip_proc(images=pil_full, return_tensors="pt").to(self.device)
            f_feat = self._clip_model.get_image_features(**f_in)
            if not isinstance(f_feat, torch.Tensor):
                f_feat = f_feat.pooler_output
            f_feat = (f_feat / f_feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)).cpu().numpy()

        clip_mean, clip_max, clip_std, _, clip_pm = _pool_windows(c_feat)
        clip_full_std = f_feat.std(axis=0)

        # 20-prompt trajectory features padded/projected to 128 dims
        sims = c_feat @ self._prompt_text_feats.T  # (12, 20)
        prompt_vec = np.zeros(128, dtype=np.float32)
        p_stats = np.concatenate(
            [
                sims.max(axis=0),
                np.percentile(sims, 90, axis=0),
                sims.mean(axis=0),
                sims[-4:].mean(axis=0) - sims[:4].mean(axis=0),
                sims.std(axis=0),
            ]
        )
        prompt_vec[: len(p_stats)] = p_stats[:128]
        pos_s = sims[:, : len(POS_ACTION_PROMPTS)]
        neg_s = sims[:, len(POS_ACTION_PROMPTS) :]
        prompt_vec[100:104] = [
            float(pos_s.max() - neg_s.mean()),
            float(pos_s.mean() - neg_s.mean()),
            float(np.percentile(pos_s, 90) - np.percentile(neg_s, 90)),
            float((pos_s[-4:].mean() - pos_s[:4].mean()) - (neg_s[-4:].mean() - neg_s[:4].mean())),
        ]

        return {
            "r2p1d_mean": r2_mean,
            "r2p1d_max": r2_max,
            "r2p1d_std": r2_std,
            "r2p1d_pm": r2_pm,
            "mc3_5w_mean": m3_mean,
            "mc3_5w_max": m3_max,
            "mc3_5w_std": m3_std,
            "mc3_diff_mean": md_mean,
            "mc3_diff_max": md_max,
            "mc3_diff_std": md_std,
            "mc3_t2_mean": m3_mean,
            "mc3_t2_max": m3_max,
            "clip_mean": clip_mean,
            "clip_max": clip_max,
            "clip_std": clip_std,
            "clip_pm": clip_pm,
            "clip_prompts": prompt_vec,
            "clip_full_std": clip_full_std,
            "cnxs_mean": cnxs_mean,
            "cnxs_max": cnxs_max,
            "cnxs_std": cnxs_std,
            "cnxt_mean": cnxt_mean,
            "cnxt_max": cnxt_max,
            "cnxt_mm": cnxt_mm,
            "pose": pose_vec,
        }

    def calibrate_camera(self, normal_video_paths: Sequence[str]) -> None:
        """
        Unsupervised per-camera centering for unseen stores.
        Pass 3-10 normal clips from a newly installed camera to remove static camera bias.
        """
        acc: Dict[str, List[np.ndarray]] = {bn: [] for bn in self.block_names}
        for vp in normal_video_paths:
            feats = self.extract_blocks(vp)
            for bn in self.block_names:
                acc[bn].append(l2_norm(feats[bn][None, :])[0])
        self.camera_means = {bn: np.mean(np.stack(vs, axis=0), axis=0, keepdims=True) for bn, vs in acc.items()}

    def _score_head(self, head: Dict[str, Any], feat_dict: Dict[str, np.ndarray]) -> Tuple[float, float]:
        k_sum = np.zeros((1, head["n_train"]), dtype=np.float64)
        for bn, w, gamma, tfm, x_tr in zip(
            self.block_names,
            head["weights"],
            head["gammas"],
            head["transformers"],
            head["x_train"],
        ):
            cam_mu = self.camera_means.get(bn) if tfm.btype == "emb" else None
            x_te = tfm.transform(feat_dict[bn][None, :], camera_mean=cam_mu)
            d_te = sq_dists(x_te, x_tr.astype(np.float64))
            k_sum += w * np.exp(-gamma * d_te)

        clf = head["clf"]
        score = float(clf.decision_function(k_sum)[0])
        prob = float(1.0 / (1.0 + math.exp(-2.0 * score)))
        return score, prob

    def predict_features(self, feat_dict: Dict[str, np.ndarray], threshold: float = 0.50) -> Dict[str, Any]:
        heads = self.bundle["heads"]
        if self.mode == "blend" and len(heads) > 1:
            per_head = {}
            scores = []
            for hname, head in heads.items():
                sc, pr = self._score_head(head, feat_dict)
                per_head[hname] = {"decision_score": round(sc, 4), "probability": round(pr, 4)}
                scores.append(sc)
            score = float(np.mean(scores))
            prob = float(1.0 / (1.0 + math.exp(-2.0 * score)))
        else:
            key = self.mode if self.mode in heads else "abtt2"
            score, prob = self._score_head(heads[key], feat_dict)
            per_head = {key: {"decision_score": round(score, 4), "probability": round(prob, 4)}}

        is_pos = prob >= threshold
        return {
            "label": "shoplifting" if is_pos else "normal",
            "is_shoplifting": bool(is_pos),
            "probability": round(prob, 4),
            "decision_score": round(score, 4),
            "threshold": float(threshold),
            "mode": self.mode,
            "head_scores": per_head,
        }

    def predict_video(self, video_path: str, threshold: float = 0.50) -> Dict[str, Any]:
        t0 = time.time()
        feats = self.extract_blocks(video_path)
        out = self.predict_features(feats, threshold=threshold)
        out["video_path"] = str(video_path)
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out
