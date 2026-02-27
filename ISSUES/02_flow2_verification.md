# Flow 2: Two-Stage Decision (Verification)
### Goal
Keep high recall on heuristic proposals but require a second stage validation checking temporal features to reduce false alerts.

### Implementation Steps
1. Detect + track persons and bags.
2. Calculate heuristic proposal scores (combines IoU overlap, behavioral loitering, and kinematic velocity).
3. If proposal score > `PROPOSAL_THRESHOLD` (e.g. 5 frames):
   - Do NOT alert yet.
   - Begin collecting a `verification_buffer` for this `track_id`.
   - Store normalized wrist coordinates, wrist-to-bag distance, and item visibility probability.
4. Once the buffer hits M frames (e.g. 15 frames), run a secondary validation check.
5. Verification logic:
   - Does the sequence show the wrist moving specifically toward the bag center?
   - Does the wrist overlap the bag for the majority of the second half of the sequence?
   - Is an item visibly held?
6. Only trigger the WebSocket alert if `p(concealment)` from the validation stage passes.
