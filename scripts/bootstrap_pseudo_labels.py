#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


DEFAULT_CLASS_MAP = {
    0: 0,   # person -> person
    24: 1,  # backpack -> handbag/backpack bucket 1 in training workspace
    26: 1,  # handbag -> same bucket
    28: 2,  # suitcase -> backpack-style carry item bucket
    72: 8,  # refrigerator -> shelf fixture bucket
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bootstrap YOLO-format pseudo-labels for exported hard-case frames."
    )
    parser.add_argument("--images-dir", required=True, help="Root directory containing JPG frames.")
    parser.add_argument(
        "--model",
        default="yolo11s.pt",
        help="Ultralytics detector checkpoint for pseudo-label bootstrapping.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum confidence for keeping pseudo-label detections.",
    )
    parser.add_argument(
        "--labels-dir",
        default="dataset/training_workspace/pseudo_labels",
        help="Output directory for YOLO txt labels and raw JSON detections.",
    )
    return parser.parse_args()


def yolo_row(class_id: int, box: list[float], width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    xc = ((x1 + x2) * 0.5) / width
    yc = ((y1 + y2) * 0.5) / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    return f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def main() -> None:
    args = parse_args()
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = labels_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(images_dir.rglob("*.jpg"))
    if not image_paths:
        raise SystemExit(f"No JPG images found under {images_dir}")

    model = YOLO(args.model)
    kept = 0
    for image_path in image_paths:
        results = model.predict(str(image_path), conf=args.confidence, verbose=False)
        detections = []
        label_lines = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for idx in range(len(boxes)):
                coco_class = int(boxes.cls[idx])
                if coco_class not in DEFAULT_CLASS_MAP:
                    continue
                remapped_class = DEFAULT_CLASS_MAP[coco_class]
                xyxy = boxes.xyxy[idx].tolist()
                conf = float(boxes.conf[idx])
                detections.append(
                    {
                        "source_class": coco_class,
                        "target_class": remapped_class,
                        "confidence": conf,
                        "xyxy": xyxy,
                    }
                )
                label_lines.append(yolo_row(remapped_class, xyxy, results[0].orig_shape[1], results[0].orig_shape[0]))

        relative = image_path.relative_to(images_dir)
        label_path = labels_dir / relative.with_suffix(".txt")
        raw_path = raw_dir / relative.with_suffix(".json")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""))
        raw_path.write_text(json.dumps({"image": str(image_path), "detections": detections}, indent=2))
        kept += len(label_lines)

    print(f"Images processed: {len(image_paths)}")
    print(f"Pseudo-label boxes written: {kept}")
    print(f"Label root: {labels_dir}")


if __name__ == "__main__":
    main()
