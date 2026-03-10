# Model Improvement Roadmap (2026-03-10)

## Why This Exists
The runtime is now configurable enough to benchmark detector, pose, tracker, and image-size combinations without editing code. This note records the recommended order for model work.

## Recommended Runtime Order
1. `yolo11n.pt` + `yolo11n-pose.pt` + `botsort.yaml` + `imgsz=480`
2. `yolo11n.pt` + `yolo11n-pose.pt` + `bytetrack.yaml` + `imgsz=640`
3. `yolo26s.pt` + `yolo26s-pose.pt` + `bytetrack.yaml` + `imgsz=640`
4. `yolo26m.pt` + `yolo26s-pose.pt` + `bytetrack.yaml` + `imgsz=640`
5. `yolo26m-seg.pt` + `yolo26s-pose.pt` + `bytetrack.yaml` + `imgsz=640`
6. `rtdetr-l.pt` + `yolo26s-pose.pt` + `bytetrack.yaml` + `imgsz=640` as an accuracy-only reference

## Custom Detector Plan
1. Export benchmark frames with `scripts/extract_labeling_frames.py`.
2. Pseudo-label with GroundingDINO or YOLO-World.
3. Manually review the hard positives and hard negatives.
4. Fine-tune `yolo26m.pt` on retail-specific classes.
5. Keep pose on a lighter model unless pose recall becomes the bottleneck.

## Temporal Verifier Plan
1. Build a labeled clip manifest with `scripts/build_temporal_manifest.py`.
2. Train an offline X3D or SlowFast verifier on alert candidates only.
3. Insert the temporal model as a second-stage confirmation layer, not as the first-stage detector.
