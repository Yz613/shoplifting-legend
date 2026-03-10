# Fine-Tuning Seed Artifacts (2026-03-10)

## Source Benchmark
- Runtime profile:
  - `DETECTOR_WEIGHTS=yolo11s.pt`
  - `DETECTOR_POSE_WEIGHTS=yolo11s-pose.pt`
  - `DETECTOR_TRACKER=bytetrack.yaml`
  - `DETECTOR_IMGSZ=480`
  - `DETECTOR_CONFIDENCE=0.35`
  - `BENCHMARK_MODE=true`
- Slice:
  - first 20 `dataset/shoplifting/*.mp4`
  - first 20 `dataset/normal/*.mp4`
- Summary:
  - TP `8`
  - FN `12`
  - FP `2`
  - TN `18`
  - F1 `0.53`

## Artifacts Produced
- Per-video benchmark details:
  - `tmp/finetune_seed_20x20_details.json`
- Aggregate benchmark summary:
  - `tmp/finetune_seed_20x20_summary.json`
- Training workspace scaffold:
  - `dataset/training_workspace/`
- Hard-case frame export:
  - `dataset/training_workspace/hard_cases/hard_case_frames.csv`
  - `108` exported frames total
  - `92` frames from false negatives
  - `16` frames from false positives
- Pseudo-label seed:
  - `dataset/training_workspace/pseudo_labels/hard_cases_seed/`
  - `108` YOLO txt files
  - `108` raw detection JSON files
  - `219` pseudo-label boxes

## Why This Matters
The hard positives and false positives are now isolated into a bounded training set. The next training pass should start from these artifacts rather than from the full dataset.

## Next Recommended Training Loop
1. Review and correct the pseudo-labels under `dataset/training_workspace/pseudo_labels/hard_cases_seed/`.
2. Promote approved labels into the YOLO train/val split under `dataset/training_workspace/labels/`.
3. Fine-tune `yolo26m.pt` or `yolo11s.pt` on the reviewed retail taxonomy.
4. Re-run `eval_dataset.py` with the new checkpoint and compare against `ISSUES/10_detector_ablation_2026-03-10.md`.
