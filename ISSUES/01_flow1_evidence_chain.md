# Flow 1: Evidence-chain state machine (item acquisition → hand-to-container → item disappearance)
### Goal
Stop firing on generic "hand near bag/pocket" motions and instead require an evidence chain that strongly indicates concealment.

### New components
- Track merchandise objects over time (BoTSORT/ByteTrack) instead of frame-only boxes.
- Container tracking (bag) and container-to-person binding that is persistent over time.
- A per-person finite state machine (FSM) with timers and explicit transitions.

### Step-by-step flow
1. Detect + track persons.
2. Detect + track bags.
3. Detect + track merchandise items.
4. Item acquisition event (hard gate): Transition person FSM from IDLE → HAS_ITEM.
5. Hand-to-container attempt event: Transition HAS_ITEM → ATTEMPT_CONCEAL.
6. Item disappearance verification: Transition ATTEMPT_CONCEAL → CONCEAL_LIKELY.
7. Return-to-normal suppression.
8. Alert only in CONCEAL_LIKELY with a short confirmation window.
