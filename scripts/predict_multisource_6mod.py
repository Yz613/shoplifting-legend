#!/usr/bin/env python3
"""CLI inference for the 6-Modality Multi-Source Shoplifting Detector."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.multisource_6mod_classifier import MultiSource6ModDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-modality multi-source shoplifting prediction on a video.")
    parser.add_argument("video", type=str, help="Path to input .mp4/.avi video clip.")
    parser.add_argument(
        "--bundle",
        type=str,
        default=str(ROOT / "models/multisource_6mod_ensemble.joblib"),
        help="Path to trained multisource_6mod_ensemble.joblib.",
    )
    parser.add_argument("--pose-weights", type=str, default="yolo11n-pose.pt", help="YOLO pose weights path.")
    parser.add_argument("--mode", choices=["abtt2", "abtt1", "zca", "centered", "blend"], default="abtt2")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument(
        "--calibrate-normal",
        nargs="*",
        default=[],
        help="Optional normal clips from the same camera for unsupervised per-camera centering.",
    )
    args = parser.parse_args()

    clf = MultiSource6ModDetector(
        bundle_path=args.bundle,
        pose_weights=args.pose_weights,
        mode=args.mode,
    )
    if args.calibrate_normal:
        clf.calibrate_camera(args.calibrate_normal)

    result = clf.predict_video(args.video, threshold=args.threshold)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
