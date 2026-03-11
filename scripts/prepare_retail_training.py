#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_CLASSES = [
    "person",
    "handbag",
    "backpack",
    "basket",
    "shopping_cart",
    "merch_small",
    "merch_box",
    "merch_bottle",
    "shelf_fixture",
    "checkout_zone",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bootstrap a YOLO training workspace for retail detector experiments."
    )
    parser.add_argument(
        "--workspace",
        default="dataset/training_workspace",
        help="Directory that will contain YOLO data config, manifests, and notes.",
    )
    parser.add_argument(
        "--detector-base",
        default="yolo26m.pt",
        help="Recommended detector checkpoint to fine-tune first.",
    )
    parser.add_argument(
        "--pose-base",
        default="yolo26s-pose.pt",
        help="Recommended pose checkpoint to keep separate from the detector.",
    )
    parser.add_argument(
        "--class-name",
        action="append",
        help="Override the training taxonomy. Pass more than once.",
    )
    return parser.parse_args()


def data_yaml(classes: list[str]) -> str:
    names_block = "\n".join(f"  {index}: {name}" for index, name in enumerate(classes))
    return (
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        f"{names_block}\n"
    )


def teacher_prompts(classes: list[str]) -> str:
    prompt_labels = [
        "person carrying basket",
        "person carrying handbag",
        "shopper reaching shelf",
        "small boxed product",
        "bottle or can product",
        "shopping cart",
        "checkout counter",
    ]
    prompt_labels.extend(classes)
    deduped = []
    seen = set()
    for label in prompt_labels:
        if label not in seen:
            deduped.append(label)
            seen.add(label)
    return "\n".join(deduped) + "\n"


def training_plan(workspace: Path, detector_base: str, pose_base: str) -> str:
    return f"""# Retail Detector Training Plan

## 1. Export labeling frames
```bash
python scripts/extract_labeling_frames.py \\
  --input-glob 'dataset/shoplifting/*.mp4' \\
  --input-glob 'dataset/normal/*.mp4' \\
  --output-dir '{workspace / "frame_exports"}'
```

## 2. Pseudo-label with internet teacher models
- GroundingDINO: bootstrap open-set boxes for products, carts, baskets, shelves, and purses.
- YOLO-World v2: prompt-based pass for hard negatives and vocabulary expansion.
- Review all pseudo-labels before training; teacher output should seed annotation, not replace it.

Suggested prompt file: `{workspace / "teacher_prompts.txt"}`

## 3. Promote reviewed labels into train/val splits
```bash
python scripts/promote_reviewed_labels.py \\
  --images-dir '{workspace / "hard_cases"}' \\
  --labels-dir '{workspace / "pseudo_labels" / "hard_cases_seed"}' \\
  --workspace '{workspace}'
```

This copies corrected frame/label pairs into `images/{{train,val,test}}` and
`labels/{{train,val,test}}` and writes `{workspace / "manifests" / "reviewed_split.csv"}`.

## 4. Train the custom object detector
```bash
yolo detect train \\
  model={detector_base} \\
  data='{workspace / "retail_detector.yaml"}' \\
  epochs=80 \\
  imgsz=960 \\
  batch=8 \\
  project='{workspace / "runs"}' \\
  name='yolo26m-retail'
```

## 5. Keep pose separate
```bash
yolo pose train \\
  model={pose_base} \\
  data='coco8-pose.yaml' \\
  epochs=40 \\
  imgsz=640
```

## 6. Benchmark with the repo detector
```bash
DETECTOR_WEIGHTS='{workspace / "runs" / "detect" / "yolo26m-retail" / "weights" / "best.pt"}' \\
DETECTOR_POSE_WEIGHTS={pose_base} \\
DETECTOR_TRACKER=bytetrack.yaml \\
DETECTOR_IMGSZ=640 \\
BENCHMARK_MODE=true \\
EVAL_MODEL=yolo26m \\
python eval_dataset.py
```

## 7. Temporal second stage
- Export confirmed alerts and false positives into `temporal_manifest.csv`.
- Train an X3D or SlowFast verifier offline and use it only on candidate alert clips.
- Do not gate real-time tracking on the temporal model until you have labeled clip data.
"""


def ensure_structure(workspace: Path) -> None:
    for relative in (
        "images/train",
        "images/val",
        "images/test",
        "labels/train",
        "labels/val",
        "labels/test",
        "frame_exports",
        "pseudo_labels",
        "manifests",
        "runs",
    ):
        (workspace / relative).mkdir(parents=True, exist_ok=True)


def write_text(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)


def main() -> None:
    args = parse_args()
    workspace = Path(args.workspace)
    classes = args.class_name or DEFAULT_CLASSES
    ensure_structure(workspace)

    write_text(workspace / "retail_detector.yaml", data_yaml(classes))
    write_text(workspace / "teacher_prompts.txt", teacher_prompts(classes))
    write_text(workspace / "TRAINING_PLAN.md", training_plan(workspace, args.detector_base, args.pose_base))
    write_text(
        workspace / "manifests" / "README.md",
        "# Manifest Notes\n\n"
        "Store frame exports, reviewed pseudo-label manifests, and train/val/test splits here.\n\n"
        "- `latest_hard_case_summary.json`: merged benchmark and hard-case counts from the latest GitHub mining run.\n"
        "- `latest_hard_case_details.json`: per-video outcomes for the latest GitHub mining run.\n"
        "- `reviewed_split.csv`: promoted frame/label pairs copied into YOLO `train` / `val` / `test` directories.\n",
    )

    print(f"Training workspace ready: {workspace}")
    print(f"Detector base: {args.detector_base}")
    print(f"Pose base: {args.pose_base}")
    print(f"Classes: {', '.join(classes)}")


if __name__ == "__main__":
    main()
