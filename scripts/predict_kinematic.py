"""Standalone CLI to score one or more retail CCTV videos with the Kinematic Ensemble."""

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

from backend.kinematic_classifier import KinematicShopliftingClassifier  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict shoplifting probability on video files.")
    parser.add_argument("videos", nargs="+", help="One or more video file paths.")
    parser.add_argument("--nn-ckpt", default=str(REPO_ROOT / "models" / "kinematic_sequence_nn.pt"))
    parser.add_argument("--tree-ckpt", default=str(REPO_ROOT / "models" / "kinematic_multiwindow_trees.joblib"))
    parser.add_argument("--pose-weights", default="yolo11n-pose.pt")
    parser.add_argument("--nn-weight", type=float, default=0.50)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    clf = KinematicShopliftingClassifier(
        nn_checkpoint_path=args.nn_ckpt,
        tree_checkpoint_path=args.tree_ckpt,
        pose_weights=args.pose_weights,
        nn_weight=args.nn_weight,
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
                f"nn={res['nn_probability']:.4f}, tree={res['tree_probability']:.4f}, "
                f"time={res['elapsed_seconds']:.2f}s)"
            )

    if args.json:
        print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
