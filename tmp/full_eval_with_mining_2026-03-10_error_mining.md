# Error Mining Report

## Top False Negatives
- `shoplifting-45.mp4` | score=2668 | alerts=0 | No conceal evidence confirmation (bag/pocket stage missing).
- `shoplifting-23.mp4` | score=2439 | alerts=0 | No conceal evidence confirmation (bag/pocket stage missing).
- `shoplifting-51.mp4` | score=2297 | alerts=0 | No conceal evidence confirmation (bag/pocket stage missing).
- `shoplifting-28.mp4` | score=2188 | alerts=0 | No conceal evidence confirmation (bag/pocket stage missing).
- `shoplifting-74.mp4` | score=2057 | alerts=0 | Never entered REACH_EMPTY (weak source evidence while empty-hand).
- `shoplifting-20.mp4` | score=2047 | alerts=0 | No conceal evidence confirmation (bag/pocket stage missing).
- `shoplifting-44.mp4` | score=1999 | alerts=0 | No conceal evidence confirmation (bag/pocket stage missing).
- `shoplifting-24.mp4` | score=1984 | alerts=0 | No conceal evidence confirmation (bag/pocket stage missing).
- `shoplifting-42.mp4` | score=1959 | alerts=0 | No conceal evidence confirmation (bag/pocket stage missing).
- `shoplifting-2.mp4` | score=1916 | alerts=0 | No conceal evidence confirmation (bag/pocket stage missing).

## Top False Positives
- `normal-69.mp4` | score=90 | alerts=1 | Bag conceal evidence fired with weak explicit source contact.
- `normal-21.mp4` | score=80 | alerts=1 | Bag conceal evidence fired with weak explicit source contact.
- `normal-45.mp4` | score=30 | alerts=1 | Bag conceal evidence fired with weak explicit source contact.
- `normal-34.mp4` | score=20 | alerts=1 | Bag conceal evidence fired with weak explicit source contact.
- `normal-7.mp4` | score=20 | alerts=1 | Bag conceal evidence fired with weak explicit source contact.
- `normal-70.mp4` | score=20 | alerts=1 | Bag conceal evidence fired with weak explicit source contact.

## Aggregate Stage Counters
- `alert_candidates_blocked`: 357
- `alerts_emitted`: 46
- `bag_conceal_confirmed_frames`: 1191
- `bag_conceal_evidence_frames`: 403
- `bag_conceal_touch_frames`: 4365
- `bag_force_confirmed_frames`: 589
- `chain_and_conceal_frames`: 403
- `chain_evidence_frames`: 27119
- `chain_without_conceal_frames`: 26716
- `conceal_touch_frames`: 15367
- `empty_conf_frames`: 66436
- `frames_processed`: 60702
- `frames_with_person`: 58377
- `frames_with_wrists`: 79461
- `frames_without_valid_tid_or_wrists`: 2993
- `holding_conf_frames`: 12364
- `holding_now_frames`: 11985
- `item_disappeared_frames`: 27624
- `person_detections`: 82454
- `pocket_conceal_confirmed_frames`: 1326
- `pocket_conceal_touch_frames`: 11002
- `reach_like_frames`: 28346
- `recent_hold_frames`: 6555
- `recent_return_frames`: 26312
- `recent_source_frames`: 29223
- `reset_empty_conf_decay`: 672
- `reset_has_item_timeout`: 4
- `reset_reach_empty_timeout_or_decay`: 42
- `return_to_body_frames`: 75419
- `source_evidence_frames`: 24278
- `transition_HAS_ITEM_to_IDLE`: 722
- `transition_IDLE_to_REACH_EMPTY`: 923
- `transition_REACH_EMPTY_to_HAS_ITEM`: 860
- `transition_REACH_EMPTY_to_IDLE`: 42

## Aggregate State Transitions
- `HAS_ITEM->IDLE`: 722
- `IDLE->REACH_EMPTY`: 923
- `REACH_EMPTY->HAS_ITEM`: 860
- `REACH_EMPTY->IDLE`: 42
