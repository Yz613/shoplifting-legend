# Phase 16: Consolidated Integration Plan

## Review of Advanced Detection Flows

The objective was to evaluate three distinct advanced heuristic pipelines to decrease False Positives (improve Precision) on our 40-video benchmark sample (20 TP, 20 TN). 

### Baseline Metrics (Before Advanced Flows)
- **Precision:** ~58%
- **Recall:** ~62%
- **F1 Score:** ~60%

### Flow 1: Evidence-Chain State Machine
- **Approach:** Replaced raw bounding box overlaps with tracked object IDs and a rigid Person FSM (`IDLE` -> `HAS_ITEM` -> `ATTEMPT_CONCEAL` -> `CONCEAL_LIKELY`).
- **Precision:** 66.67%
- **Recall:** 60.0%
- **F1 Score:** 63.15%
- **Verdict:** PASS. Successfully tracked container ownership but was occasionally held back by YOLOv11n dropping small object IDs.

### Flow 2: Two-Stage Temporal Verification
- **Approach:** Gathered 15 consecutive frames of overlapping kinematics before granting an alert.
- **Precision:** 25.0%
- **Recall:** 5.0%
- **F1 Score:** 8.0%
- **Verdict:** FAIL (Discard). The low framerate and motion blur of real CCTV meant 15 perfect frames of bounding box intersection almost never occurred. Strict temporal chunking destroyed our Recall.

### Flow 3: Context-Aware Store Zones & Scaling
- **Approach:** Replaced raw 40px thresholds with dynamic bounding box width scaling (`w * 0.18`), and heavily penalized overlaps occurring in a designated "Checkout Zone."
- **Precision:** 80.0%
- **Recall:** 60.0%
- **F1 Score:** 68.57%
- **Verdict:** MASSIVE SUCCESS. The dynamic scale fixed perspective bugs, and the checkout zone eliminated the most common false positive (packing groceries). 

## Integration Action Plan
1. Switch to `main` branch.
2. Merge `feature/flow1-evidence-chain` into `main`.
3. Merge `feature/flow3-context-aware-zones` into `main`.
4. Resolve merge conflicts in `detector.py` (specifically around the `_evaluate_suspicious` method, combining the FSM state loop with the dynamic `w * 0.18` hip radius and checkout zone suppression).
5. Run a final global evaluation across the entire 182-video dataset to confirm our state-of-the-art free-tier shoplifting detector.
