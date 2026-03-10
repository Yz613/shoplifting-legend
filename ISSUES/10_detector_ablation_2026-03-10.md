# Detector Ablation Results (2026-03-10)

## Goal
Find a better operating point before making more invasive heuristic changes.

## Common Conditions
- Benchmark mode enabled
- Subset A: first 10 shoplifting + first 10 normal
- Subset B: first 20 shoplifting + first 20 normal
- Device: Apple MPS

## Subset A (10 positives / 10 negatives)

### `yolo11n` sweep
- `botsort.yaml`, `imgsz=480`, `conf=0.35`
  - TP 4 / FN 6 / FP 0 / TN 10
  - F1 `0.57`
- `botsort.yaml`, `imgsz=640`, `conf=0.35`
  - TP 6 / FN 4 / FP 2 / TN 8
  - F1 `0.67`
- `bytetrack.yaml`, `imgsz=480`, `conf=0.35`
  - TP 6 / FN 4 / FP 0 / TN 10
  - F1 `0.75`
- `bytetrack.yaml`, `imgsz=640`, `conf=0.35`
  - TP 6 / FN 4 / FP 2 / TN 8
  - F1 `0.67`

### `yolo11n` confidence check with `bytetrack.yaml`, `imgsz=480`
- `conf=0.30`
  - TP 6 / FN 4 / FP 0 / TN 10
  - F1 `0.75`
- `conf=0.35`
  - TP 6 / FN 4 / FP 0 / TN 10
  - F1 `0.75`
- `conf=0.40`
  - TP 6 / FN 4 / FP 0 / TN 10
  - F1 `0.75`

### `yolo11s` comparison with `bytetrack.yaml`, `imgsz=480`, `conf=0.35`
- TP 7 / FN 3 / FP 1 / TN 9
- F1 `0.78`

### `yolo26s` check with `bytetrack.yaml`, `imgsz=480`, `conf=0.35`
- TP 5 / FN 5 / FP 1 / TN 9
- F1 `0.62`

## Subset B (20 positives / 20 negatives)

### `yolo11s` with `bytetrack.yaml`, `imgsz=480`, `conf=0.35`
- TP 8 / FN 12 / FP 2 / TN 18
- F1 `0.53`

### `yolo11n` with `bytetrack.yaml`, `imgsz=480`, `conf=0.35`
- TP 6 / FN 14 / FP 1 / TN 19
- F1 `0.44`

### Recall-biased heuristic profile on `yolo11s` + `bytetrack.yaml`
- Overrides:
  - `DETECTOR_CONCEAL_CONFIRM_FRAMES=3`
  - `DETECTOR_CONCEAL_FORCE_FRAMES=8`
  - `DETECTOR_CHAIN_TIMEOUT_FRAMES=150`
  - `DETECTOR_HOLD_CONF_LOW=0.25`
  - `DETECTOR_RECENT_SOURCE_WINDOW=120`
  - `DETECTOR_RECENT_HOLD_WINDOW=120`
- Result:
  - TP 8 / FN 12 / FP 2 / TN 18
  - F1 `0.53`

## Takeaways
1. `ByteTrack` is a real improvement over `BoTSORT` on the easier benchmark slice and is the safest default change.
2. `yolo11s` is the best measured family on the 10/10 slice, but the gain does not hold strongly on the harder 20/20 slice.
3. `yolo26s` did not outperform the current `yolo11` profiles in this repo on March 10, 2026.
4. Heuristic relaxation alone did not recover the harder missed positives.
5. The next likely F1 gains will come from better retail-specific object labeling/fine-tuning, not more threshold-only tuning.
