# A/B Test (20-clip subset) - 2026-03-09

## Goal
Compare detector behavior before vs after the new pickup-chain logic.

## Setup
- Subset size: 20 videos total
  - 10 shoplifting: first 10 sorted clips from `dataset/shoplifting`
  - 10 normal: first 10 sorted clips from `dataset/normal`
- Model for both arms: `yolo11n` (controlled A/B)
- Confidence: `0.35`
- Side effects disabled (Supabase/SMTP/Twilio envs blanked)
- Device: MPS GPU (`Compute Device: MPS (FP16: True)`)

## Arms
- **A (baseline):** commit `3cd56cd` (pre pickup-chain update)
- **B (current):** commit `e3a49bc` (pickup-chain update)

## Results

### A - Baseline (`3cd56cd`)
- TP: 4
- FN: 6
- FP: 3
- TN: 7
- Precision: 0.5714
- Recall: 0.4000
- F1: 0.4706
- Runtime: 328.9s

### B - Current Pickup-Chain (`e3a49bc`)
- TP: 0
- FN: 10
- FP: 1
- TN: 9
- Precision: 0.0000
- Recall: 0.0000
- F1: 0.0000
- Runtime: 341.6s

## Delta (B - A)
- TP: -4
- FN: +4
- FP: -2
- TN: +2
- Precision: -0.5714
- Recall: -0.4000
- F1: -0.4706

## Interpretation
The pickup-chain logic is currently over-constrained for this subset: it reduces false positives but completely suppresses positive detections.

Likely reasons:
1. Empty-hand -> source-touch -> hold -> conceal chain is too strict for real clip noise.
2. Hold/conceal thresholds and frame windows are too aggressive.
3. `yolo11n` is weak at stable hand-item detection on small/occluded objects.

## Immediate Tuning Directions
1. Relax chain gates: reduce required source/hold/conceal frame counts.
2. Allow partial-path alerts (e.g., source-touch + hold + strong conceal touch) without strict disappearance.
3. Re-run the same A/B subset with `yolo11s` for the B arm.

