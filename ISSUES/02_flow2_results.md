# Flow 2 Results: Two-Stage Temporal Verification

## Evaluation Parameters
- **Subset:** 20 Shoplifting videos (Positives), 20 Normal videos (Negatives)
- **Modifications:** Replaced immediate intersection alerts with a `PROPOSAL_THRESHOLD` (5 frames) that triggers a `VERIFICATION_FRAMES` (15 frames) temporal collection buffer. The `ALERTING` sequence requires the majority of the subsequent 15 frames to show active holding and deep intersection.

## Results Matrix (40 Video Sample)
- **True Positives:** 1
- **False Negatives:** 19
- **False Positives:** 3
- **True Negatives:** 17

## Calculated Metrics
- **Precision:** 25.0%
- **Recall:** 5.0%
- **F1 Score:** 8.0%

## Observations
- **Pros:** Conceptually isolates raw proposals from final firing decisions.
- **Cons:** A massive failure in Recall. The strict requirement that a "concealment event" takes 15 solid frames of trackable wrist-in-bag overlapping is incompatible with real-world CCTV. Real concealments are often lightning-fast (5-8 frames), occluded by the body, or drop keypoints due to motion blur, immediately failing the temporal strictness gate.
- **Verdict:** Unusable for low-framerate, highly-occluded security camera footage. Flow 1 (State changes rather than strict frame counting) was significantly more robust.

## Next Steps
This branch will serve as a documented negative result. We will push this branch and move to testing Flow 3 (Context-Aware Zones).
