# Flow 1 Results: Evidence-Chain FSM

## Evaluation Parameters
- **Subset:** 20 Shoplifting videos (Positives), 20 Normal videos (Negatives)
- **Modifications:** Explicit `model_bag.track(persist=True)`, Bag-to-Person Binding, Person FSM (`IDLE` -> `HAS_ITEM` -> `ATTEMPT_CONCEAL` -> `CONCEAL_LIKELY`).

## Results Matrix (40 Video Sample)
- **True Positives:** 12
- **False Negatives:** 8
- **False Positives:** 6
- **True Negatives:** 14

## Calculated Metrics
- **Precision:** 66.67%
- **Recall:** 60.0%
- **F1 Score:** 63.15%

## Observations
- **Pros:** The FSM explicitly tracking that the *same object* went into the *same associated bag* proved to be highly rigorous.
- **Cons:** A major source of False Negatives (8 missed thefts) resulted from the object tracker dropping the merchandise ID right before the concealment, meaning the FSM never recorded a disappearance since the ID was already lost.
- **Verdict:** Highly effective logical flow, but slightly bottled by the ability of a 10MB YOLO-Nano model to persistently track tiny objects with BoTSORT across occlusions.

## Next Steps
This framework provides an excellent foundation. We will push this branch and move to testing Flow 2.
