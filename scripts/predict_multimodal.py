"""Standalone CLI to score videos with the 90.66% Grand Multimodal Shoplifting Ensemble."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["YOLO_VERBOSE"] = "False"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.multimodal_classifier import MultimodalShopliftingClassifier  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Score videos with the 90.66% Grand Multimodal Ensemble.")
    parser.add_argument("videos", nargs="+", help="One or more video file paths.")
    parser.add_argument("--bundle", default=str(REPO_ROOT / "models" / "multimodal_90_ensemble.joblib"))
    parser.add_argument("--pose-weights", default="yolo11n-pose.pt")
    parser.add_argument("--mode", choices=["accuracy", "domain_robust"], default="accuracy")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    clf = MultimodalShopliftingClassifier(
        bundle_path=args.bundle,
        pose_weights=args.pose_weights,
        mode=args.mode,
    )

    outputs = []
    for vp in args.videos:
        t0 = time.time()
        res = clf.predict_video(vp, threshold=args.threshold)
        res["elapsed_seconds"] = round(time.time() - t0, 2)
        outputs.append(res)
        if not args.json:
            label = "SHOPLIFTING" if res["is_shoplifting"] else "NORMAL"
            print(
                f"{vp}: {label} (prob={res['probability']:.4f}, "
                f"convnext={res['convnext_crop_probability']:.4f}, "
                f"mc3={res['mc3_crop_probability']:.4f}, "
                f"pose={res['pose_tree_probability']:.4f}, "
                f"time={res['elapsed_seconds']:.2f}s)"
            )

    if args.json:
        print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
