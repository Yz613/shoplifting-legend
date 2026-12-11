#!/usr/bin/env python3
"""
Ready-to-Run GPU Fine-Tuning Script: VideoMAE-v2 / VideoMAE + SigLIP Dual-Branch Detector.

Designed to push random multi-camera shoplifting accuracy past 90%+ (and unseen-camera
generalization past 80%+) by fine-tuning high-resolution temporal & spatial transformers
end-to-end on a CUDA GPU (T4 / L4 / A10G / A100, >=16 GB VRAM recommended).

Key anti-overfitting & cross-camera design choices:
  1. Dual orthogonal backbones:
       - Video temporal transformer (`MCG-NJU/videomae-base-finetuned-kinetics` or
         `OpenGVLab/VideoMAEv2-Base`) with selective top-K block unfreezing.
       - Fine-patch spatial vision encoder (`google/siglip-so400m-patch14-384` or
         `google/siglip-base-patch16-224`) with gated attention temporal pooling.
  2. Strict camera-grouped / source-stratified splitting (zero camera leakage).
  3. Domain-generalization augmentations: random horizontal flip, color/brightness jitter,
     simulated CCTV JPEG/downscale blur, and temporal clip-offset jitter.
  4. Cosine-normalized classifier head + label smoothing + domain-balanced sampler.

Example usage (single A100 / L4 / T4 GPU):
    pip install torch torchvision transformers timm opencv-python-headless scikit-learn tqdm
    python scripts/finetune_gpu_videomae_siglip.py \\
        --manifest data/multisource_manifest.json \\
        --video-backbone MCG-NJU/videomae-base-finetuned-kinetics \\
        --image-backbone google/siglip-base-patch16-224 \\
        --epochs 12 --batch-size 4 --grad-accum 4 --unfreeze-blocks 4 --amp bf16 \\
        --output-dir models/gpu_videomae_siglip

Manifest JSON format (list of dicts):
    [
      {"path": "/abs/or/rel/clip1.mp4", "label": 1, "source": "dcsass", "camera_id": "cam_03"},
      {"path": "/abs/or/rel/clip2.mp4", "label": 0, "source": "yz613",  "camera_id": "yz_01"}
    ]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_clip_frames(
    video_path: str,
    num_frames: int = 16,
    img_size: int = 224,
    is_train: bool = True,
) -> np.ndarray:
    """Decode and sample `num_frames` RGB frames with temporal jitter during training."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: List[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"Empty video: {video_path}")

    n = len(frames)
    if is_train and n > num_frames:
        # Random temporal window jitter so the model sees varied theft timings
        span = random.uniform(0.65, 1.0)
        win_len = max(num_frames, int(n * span))
        start = random.randint(0, max(0, n - win_len))
        idxs = np.linspace(start, start + win_len - 1, num_frames).astype(int)
    else:
        idxs = np.linspace(0, max(n - 1, 0), num_frames).astype(int)

    rgb_list = []
    do_flip = is_train and random.random() < 0.5
    do_blur = is_train and random.random() < 0.25
    bright = random.uniform(0.82, 1.18) if is_train else 1.0
    contrast = random.uniform(0.85, 1.15) if is_train else 1.0

    for i in idxs:
        fr = cv2.cvtColor(frames[int(i)], cv2.COLOR_BGR2RGB)
        if do_flip:
            fr = np.ascontiguousarray(fr[:, ::-1, :])
        fr = cv2.resize(fr, (img_size, img_size), interpolation=cv2.INTER_AREA)
        if do_blur:
            # Simulate low-bitrate CCTV downscale/upscale
            small = cv2.resize(fr, (img_size // 2, img_size // 2), interpolation=cv2.INTER_AREA)
            fr = cv2.resize(small, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        if is_train:
            fr = np.clip((fr.astype(np.float32) * contrast + (bright - 1.0) * 128.0), 0, 255).astype(np.uint8)
        rgb_list.append(fr)

    return np.stack(rgb_list, axis=0)  # (T, H, W, 3) uint8


class MultiSourceVideoDataset(Dataset):
    def __init__(
        self,
        records: List[Dict],
        num_video_frames: int = 16,
        num_image_frames: int = 8,
        video_size: int = 224,
        image_size: int = 224,
        is_train: bool = True,
    ):
        self.records = records
        self.num_video_frames = num_video_frames
        self.num_image_frames = num_image_frames
        self.video_size = video_size
        self.image_size = image_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        frames = sample_clip_frames(
            rec["path"],
            num_frames=self.num_video_frames,
            img_size=self.video_size,
            is_train=self.is_train,
        )  # (T, H, W, 3)

        # VideoMAE expects ImageNet normalization: (T, 3, H, W)
        vid = frames.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        vid = ((vid - mean) / std).transpose(0, 3, 1, 2)

        # SigLIP expects [-1, 1] normalization on `num_image_frames` subsampled frames
        img_idx = np.linspace(0, len(frames) - 1, self.num_image_frames).astype(int)
        imgs = []
        for i in img_idx:
            im = frames[int(i)]
            if self.image_size != self.video_size:
                im = cv2.resize(im, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
            im = (im.astype(np.float32) / 127.5) - 1.0
            imgs.append(im.transpose(2, 0, 1))
        img_tensor = np.stack(imgs, axis=0)  # (K, 3, H_i, W_i)

        return {
            "video": torch.from_numpy(vid),
            "images": torch.from_numpy(img_tensor),
            "label": torch.tensor(int(rec["label"]), dtype=torch.long),
        }


class GatedTemporalAttentionPool(nn.Module):
    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.v = nn.Linear(dim, hidden)
        self.u = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, K, D)
        attn = self.w(torch.tanh(self.v(x)) * torch.sigmoid(self.u(x)))  # (B, K, 1)
        weights = torch.softmax(attn, dim=1)
        return torch.sum(weights * x, dim=1)


class DualBranchVideoMAESigLIP(nn.Module):
    """Dual-branch VideoMAE (temporal motion) + SigLIP (fine-patch spatial semantics)."""

    def __init__(
        self,
        video_backbone: str = "MCG-NJU/videomae-base-finetuned-kinetics",
        image_backbone: str = "google/siglip-base-patch16-224",
        unfreeze_blocks: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        from transformers import AutoModel, VideoMAEModel

        self.video_enc = VideoMAEModel.from_pretrained(video_backbone)
        siglip = AutoModel.from_pretrained(image_backbone)
        self.image_enc = siglip.vision_model if hasattr(siglip, "vision_model") else siglip

        # Freeze lower layers, unfreeze top `unfreeze_blocks` transformer layers
        self._freeze_except_top(self.video_enc, unfreeze_blocks)
        self._freeze_except_top(self.image_enc, unfreeze_blocks)

        v_dim = int(self.video_enc.config.hidden_size)
        i_dim = int(self.image_enc.config.hidden_size)

        self.img_pool = GatedTemporalAttentionPool(i_dim, hidden=256)
        self.v_proj = nn.Sequential(nn.LayerNorm(v_dim), nn.Dropout(dropout), nn.Linear(v_dim, 512))
        self.i_proj = nn.Sequential(nn.LayerNorm(i_dim), nn.Dropout(dropout), nn.Linear(i_dim, 512))

        # Cosine-similarity classification head (domain-shift resistant)
        self.cls_weight = nn.Parameter(torch.randn(2, 1024) * 0.02)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0)))

    @staticmethod
    def _freeze_except_top(module: nn.Module, k: int) -> None:
        for p in module.parameters():
            p.requires_grad = False
        layers = None
        if hasattr(module, "encoder") and hasattr(module.encoder, "layer"):
            layers = module.encoder.layer
        elif hasattr(module, "encoder") and hasattr(module.encoder, "layers"):
            layers = module.encoder.layers
        if layers is not None and k > 0:
            for blk in layers[-k:]:
                for p in blk.parameters():
                    p.requires_grad = True
        for name, p in module.named_parameters():
            if "layernorm" in name.lower() or "post_layernorm" in name.lower():
                p.requires_grad = True

    def forward(self, video: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        # video: (B, T, 3, H, W), images: (B, K, 3, H_i, W_i)
        v_out = self.video_enc(pixel_values=video).last_hidden_state.mean(dim=1)

        b, k, c, h, w = images.shape
        i_flat = images.view(b * k, c, h, w)
        i_out = self.image_enc(pixel_values=i_flat)
        i_feat = i_out.pooler_output if hasattr(i_out, "pooler_output") and i_out.pooler_output is not None else i_out.last_hidden_state.mean(dim=1)
        i_seq = i_feat.view(b, k, -1)
        i_pooled = self.img_pool(i_seq)

        v_emb = F.normalize(self.v_proj(v_out), dim=-1)
        i_emb = F.normalize(self.i_proj(i_pooled), dim=-1)
        fused = F.normalize(torch.cat([v_emb, i_emb], dim=-1), dim=-1)
        w_norm = F.normalize(self.cls_weight, dim=-1)
        scale = self.logit_scale.exp().clamp(1.0, 30.0)
        return scale * (fused @ w_norm.T)


def build_domain_balanced_sampler(records: List[Dict]) -> WeightedRandomSampler:
    """Balance both class (shoplifting vs normal) AND camera source during training."""
    counts: Dict[Tuple[str, int], int] = {}
    for r in records:
        key = (str(r.get("source", "default")), int(r["label"]))
        counts[key] = counts.get(key, 0) + 1
    weights = [1.0 / counts[(str(r.get("source", "default")), int(r["label"]))] for r in records]
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype: Optional[torch.dtype]) -> Dict[str, float]:
    model.eval()
    ys, probs = [], []
    for batch in loader:
        video = batch["video"].to(device, non_blocking=True)
        images = batch["images"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(video, images)
            p = torch.softmax(logits, dim=-1)[:, 1]
        ys.extend(batch["label"].numpy().tolist())
        probs.extend(p.float().cpu().numpy().tolist())

    y_arr = np.array(ys)
    p_arr = np.array(probs)
    preds = (p_arr >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_arr, preds)),
        "precision": float(precision_score(y_arr, preds, zero_division=0)),
        "recall": float(recall_score(y_arr, preds, zero_division=0)),
        "f1": float(f1_score(y_arr, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_arr, p_arr)) if len(set(ys)) == 2 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU Fine-Tuning: Dual-Branch VideoMAE + SigLIP Shoplifting Detector")
    parser.add_argument("--manifest", type=Path, required=True, help="JSON manifest with path, label, source, camera_id.")
    parser.add_argument("--video-backbone", type=str, default="MCG-NJU/videomae-base-finetuned-kinetics")
    parser.add_argument("--image-backbone", type=str, default="google/siglip-base-patch16-224")
    parser.add_argument("--video-size", type=int, default=224)
    parser.add_argument("--image-size", type=int, default=224, help="Set 384 if using google/siglip-so400m-patch14-384.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=1.5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--unfreeze-blocks", type=int, default=4)
    parser.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    parser.add_argument("--group-by-camera", action="store_true", help="Use camera_id grouped validation (zero camera overlap).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("models/gpu_videomae_siglip"))
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: No CUDA GPU detected. This script is designed for GPU fine-tuning (T4/L4/A100).")

    records: List[Dict] = json.loads(args.manifest.read_text())
    labels = np.array([int(r["label"]) for r in records])

    if args.group_by_camera and all("camera_id" in r for r in records):
        groups = [str(r["camera_id"]) for r in records]
        splitter = StratifiedGroupKFold(n_splits=5)
        tr_idx, va_idx = next(splitter.split(records, labels, groups))
    else:
        strat = [f"{r.get('source', 'src')}_{r['label']}" for r in records]
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        tr_idx, va_idx = next(splitter.split(records, strat))

    tr_recs = [records[i] for i in tr_idx]
    va_recs = [records[i] for i in va_idx]
    print(f"Split: train={len(tr_recs)}, val={len(va_recs)} (device={device})")

    tr_ds = MultiSourceVideoDataset(tr_recs, video_size=args.video_size, image_size=args.image_size, is_train=True)
    va_ds = MultiSourceVideoDataset(va_recs, video_size=args.video_size, image_size=args.image_size, is_train=False)

    sampler = build_domain_balanced_sampler(tr_recs)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = DualBranchVideoMAESigLIP(
        video_backbone=args.video_backbone,
        image_backbone=args.image_backbone,
        unfreeze_blocks=args.unfreeze_blocks,
    ).to(device)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("video_enc.") or name.startswith("image_enc."):
            backbone_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.08)

    amp_dtype = None
    if device.type == "cuda" and args.amp == "bf16":
        amp_dtype = torch.bfloat16
    elif device.type == "cuda" and args.amp == "fp16":
        amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_auc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss = 0.0

        for step, batch in enumerate(tr_loader, start=1):
            video = batch["video"].to(device, non_blocking=True)
            images = batch["images"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(video, images)
                loss = criterion(logits, y) / args.grad_accum

            scaler.scale(loss).backward()
            tr_loss += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        val_m = evaluate(model, va_loader, device, amp_dtype)
        row = {"epoch": epoch, "train_loss": round(tr_loss / max(len(tr_loader), 1), 4), **val_m, "sec": round(time.time() - t0, 1)}
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={row['train_loss']:.4f} | "
            f"val_acc={val_m['accuracy']*100:.2f}% | val_f1={val_m['f1']*100:.2f}% | "
            f"val_auc={val_m['roc_auc']:.4f} ({row['sec']}s)"
        )

        if val_m["roc_auc"] > best_auc:
            best_auc = val_m["roc_auc"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": vars(args),
                    "val_metrics": val_m,
                },
                args.output_dir / "best_videomae_siglip.pt",
            )

    (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2))
    print(f"Finished! Best Val ROC-AUC: {best_auc:.4f} -> saved to {args.output_dir / 'best_videomae_siglip.pt'}")


if __name__ == "__main__":
    main()
