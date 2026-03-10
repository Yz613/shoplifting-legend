import os
import glob
import json
import time
from pathlib import Path
from typing import Any

os.environ["YOLO_VERBOSE"] = "False"

from backend.alert_manager import AlertManager
from backend.detector import Detector

def evaluate_video(video_path: str, detector: Detector) -> dict[str, Any]:
    """Run one video and return prediction + debug telemetry."""
    manager = AlertManager()
    detector.reset_for_new_source(
        alert_manager=manager,
        camera_id="EVAL",
        debug_context=video_path,
    )

    start = time.time()
    run_error = ""
    try:
        frame_gen = detector.process_source(video_path)
        for _ in frame_gen:
            pass  # Force generator to yield all frames
    except Exception as e:
        print(f"Error on {video_path}: {e}")
        run_error = str(e)

    return {
        "alerted": manager.total_count > 0,
        "alerts": manager.total_count,
        "runtime_s": round(time.time() - start, 3),
        "error": run_error,
        "debug": detector.get_debug_snapshot(),
    }

def _slice_videos(videos: list[str], start: int, end: int) -> list[str]:
    start = max(0, start)
    end = len(videos) if end < 0 else min(len(videos), end)
    return videos[start:end]

def _add_counts(target: dict[str, int], src: dict[str, int]):
    for key, value in src.items():
        target[key] = target.get(key, 0) + int(value)

def _fn_near_miss_score(rec: dict[str, Any]) -> int:
    events = rec.get("debug", {}).get("events", {})
    return (
        (8 * int(events.get("transition_REACH_EMPTY_to_HAS_ITEM", 0)))
        + (5 * int(events.get("chain_evidence_frames", 0)))
        + (3 * int(events.get("bag_conceal_touch_frames", 0)))
        + (3 * int(events.get("pocket_conceal_touch_frames", 0)))
        + (2 * int(events.get("source_touch_frames", 0)))
        + (2 * int(events.get("holding_now_frames", 0)))
    )

def _fp_risk_score(rec: dict[str, Any]) -> int:
    events = rec.get("debug", {}).get("events", {})
    return (
        (10 * int(rec.get("alerts", 0)))
        + (6 * int(events.get("chain_and_conceal_frames", 0)))
        + (4 * int(events.get("bag_conceal_evidence_frames", 0)))
        + (4 * int(events.get("pocket_conceal_evidence_frames", 0)))
    )

def _fn_reason(rec: dict[str, Any]) -> str:
    events = rec.get("debug", {}).get("events", {})
    if int(events.get("transition_IDLE_to_REACH_EMPTY", 0)) == 0:
        return "Never entered REACH_EMPTY (weak source evidence while empty-hand)."
    if int(events.get("transition_REACH_EMPTY_to_HAS_ITEM", 0)) == 0:
        return "Entered REACH_EMPTY but never confirmed HAS_ITEM."
    if int(events.get("chain_evidence_frames", 0)) == 0:
        return "Reached HAS_ITEM but chain evidence did not hold."
    if (int(events.get("bag_conceal_evidence_frames", 0)) + int(events.get("pocket_conceal_evidence_frames", 0))) == 0:
        return "No conceal evidence confirmation (bag/pocket stage missing)."
    if int(events.get("alert_candidates_blocked", 0)) > 0:
        return "Alert candidate formed but blocked (likely cooldown/person dedupe)."
    return "Near-miss across chain stages; thresholds are likely too strict for this clip."

def _fp_reason(rec: dict[str, Any]) -> str:
    events = rec.get("debug", {}).get("events", {})
    bag_ev = int(events.get("bag_conceal_evidence_frames", 0))
    pocket_ev = int(events.get("pocket_conceal_evidence_frames", 0))
    explicit_source = int(events.get("recent_explicit_source_frames", 0))
    if bag_ev > pocket_ev and explicit_source == 0:
        return "Bag conceal evidence fired with weak explicit source contact."
    if pocket_ev >= bag_ev and pocket_ev > 0:
        return "Pocket conceal evidence dominated; hip-distance threshold may be too permissive."
    if int(events.get("chain_and_conceal_frames", 0)) > 0:
        return "Full chain+conceal evidence appeared in negative clip (heuristic overfit)."
    return "False-positive evidence was sparse/unstable; review this clip manually."

def _compact_error_row(rec: dict[str, Any], score: int, reason: str) -> dict[str, Any]:
    debug = rec.get("debug", {})
    events = debug.get("events", {})
    return {
        "video": rec["video"],
        "outcome": rec["outcome"],
        "alerts": rec["alerts"],
        "runtime_s": rec["runtime_s"],
        "score": score,
        "reason": reason,
        "state_transitions": debug.get("state_transitions", {}),
        "key_events": {
            "transition_IDLE_to_REACH_EMPTY": int(events.get("transition_IDLE_to_REACH_EMPTY", 0)),
            "transition_REACH_EMPTY_to_HAS_ITEM": int(events.get("transition_REACH_EMPTY_to_HAS_ITEM", 0)),
            "chain_evidence_frames": int(events.get("chain_evidence_frames", 0)),
            "bag_conceal_evidence_frames": int(events.get("bag_conceal_evidence_frames", 0)),
            "pocket_conceal_evidence_frames": int(events.get("pocket_conceal_evidence_frames", 0)),
            "chain_and_conceal_frames": int(events.get("chain_and_conceal_frames", 0)),
            "alert_candidates_blocked": int(events.get("alert_candidates_blocked", 0)),
        },
    }

def _build_error_mining(per_video: list[dict[str, Any]], top_n: int) -> dict[str, Any]:
    fn_rows = [r for r in per_video if r["outcome"] == "FN"]
    fp_rows = [r for r in per_video if r["outcome"] == "FP"]

    fn_ranked = sorted(
        (
            _compact_error_row(r, _fn_near_miss_score(r), _fn_reason(r))
            for r in fn_rows
        ),
        key=lambda row: row["score"],
        reverse=True,
    )
    fp_ranked = sorted(
        (
            _compact_error_row(r, _fp_risk_score(r), _fp_reason(r))
            for r in fp_rows
        ),
        key=lambda row: row["score"],
        reverse=True,
    )

    aggregate_events: dict[str, int] = {}
    aggregate_state_frames: dict[str, int] = {}
    aggregate_transitions: dict[str, int] = {}
    for rec in per_video:
        debug = rec.get("debug", {})
        _add_counts(aggregate_events, debug.get("events", {}))
        _add_counts(aggregate_state_frames, debug.get("state_frame_counts", {}))
        _add_counts(aggregate_transitions, debug.get("state_transitions", {}))

    return {
        "top_n": top_n,
        "false_negatives": fn_ranked[:top_n],
        "false_positives": fp_ranked[:top_n],
        "aggregate_events": aggregate_events,
        "aggregate_state_frame_counts": aggregate_state_frames,
        "aggregate_state_transitions": aggregate_transitions,
    }

def _render_error_mining_markdown(error_mining: dict[str, Any]) -> str:
    lines = []
    lines.append("# Error Mining Report")
    lines.append("")
    lines.append("## Top False Negatives")
    if not error_mining["false_negatives"]:
        lines.append("- None")
    else:
        for row in error_mining["false_negatives"]:
            name = Path(row["video"]).name
            lines.append(
                f"- `{name}` | score={row['score']} | alerts={row['alerts']} | {row['reason']}"
            )
    lines.append("")
    lines.append("## Top False Positives")
    if not error_mining["false_positives"]:
        lines.append("- None")
    else:
        for row in error_mining["false_positives"]:
            name = Path(row["video"]).name
            lines.append(
                f"- `{name}` | score={row['score']} | alerts={row['alerts']} | {row['reason']}"
            )
    lines.append("")
    lines.append("## Aggregate Stage Counters")
    for key, value in sorted(error_mining["aggregate_events"].items()):
        lines.append(f"- `{key}`: {value}")
    lines.append("")
    lines.append("## Aggregate State Transitions")
    for key, value in sorted(error_mining["aggregate_state_transitions"].items()):
        lines.append(f"- `{key}`: {value}")
    return "\n".join(lines) + "\n"

def run_evaluation(model_size: str, confidence: float):
    shoplifting_all = sorted(glob.glob("dataset/shoplifting/*.mp4"))
    normal_all = sorted(glob.glob("dataset/normal/*.mp4"))

    pos_start = int(os.environ.get("EVAL_POS_START", "0"))
    pos_end = int(os.environ.get("EVAL_POS_END", "-1"))
    neg_start = int(os.environ.get("EVAL_NEG_START", "0"))
    neg_end = int(os.environ.get("EVAL_NEG_END", "-1"))

    shoplifting_vids = _slice_videos(shoplifting_all, pos_start, pos_end)
    normal_vids = _slice_videos(normal_all, neg_start, neg_end)
    
    # metrics
    TP = 0
    FN = 0
    FP = 0
    TN = 0
    per_video: list[dict[str, Any]] = []
    top_n = int(os.environ.get("EVAL_TOP_N", "10"))
    benchmark_debug = os.environ.get("EVAL_BENCHMARK_DEBUG", "1").strip() != "0"

    detector = Detector(
        alert_manager=AlertManager(),
        camera_id="EVAL",
        model_size=model_size,
        confidence=confidence,
        use_demo_mode=False,
        benchmark_debug=benchmark_debug,
    )
    
    print(f"Evaluating {len(shoplifting_vids)} shoplifting videos...")
    for i, vid in enumerate(shoplifting_vids):
        result = evaluate_video(vid, detector=detector)
        outcome = "TP" if result["alerted"] else "FN"
        if result["alerted"]:
            TP += 1
            print(f"  [+] {vid} -> ALERT (TP)")
        else:
            FN += 1
            print(f"  [-] {vid} -> CLEAR (FN)")
        per_video.append({
            "video": vid,
            "label": "shoplifting",
            "alerted": bool(result["alerted"]),
            "alerts": int(result["alerts"]),
            "runtime_s": float(result["runtime_s"]),
            "error": result["error"],
            "outcome": outcome,
            "debug": result["debug"],
        })

    print(f"\nEvaluating {len(normal_vids)} normal videos...")
    for i, vid in enumerate(normal_vids):
        result = evaluate_video(vid, detector=detector)
        outcome = "FP" if result["alerted"] else "TN"
        if result["alerted"]:
            FP += 1
            print(f"  [+] {vid} -> ALERT (FP)")
        else:
            TN += 1
            print(f"  [-] {vid} -> CLEAR (TN)")
        per_video.append({
            "video": vid,
            "label": "normal",
            "alerted": bool(result["alerted"]),
            "alerts": int(result["alerts"]),
            "runtime_s": float(result["runtime_s"]),
            "error": result["error"],
            "outcome": outcome,
            "debug": result["debug"],
        })

    print("\n==================================")
    print("      EVALUATION COMPLETE       ")
    print("==================================")
    print(f"True Positives (Correct Alert):    {TP}")
    print(f"False Negatives (Missed Theft):    {FN}")
    print(f"False Positives (False Alarm):     {FP}")
    print(f"True Negatives (Correctly Clear):  {TN}")
    
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    total = TP + FN + FP + TN
    accuracy = (TP + TN) / total if total > 0 else 0.0
    
    print("\n--- Final Metrics ---")
    print(f"Precision: {precision:.2f} (When it alerts, how often is it right?)")
    print(f"Recall:    {recall:.2f} (How much of the total theft did it catch?)")
    print(f"F1 Score:  {f1:.2f} (Harmonic Mean)")
    print(f"Accuracy:  {accuracy:.2f} (Overall correctness)")

    error_mining = _build_error_mining(per_video=per_video, top_n=top_n)
    print(f"\n--- Error Mining (Top {top_n}) ---")
    print(f"FN candidates: {len(error_mining['false_negatives'])} shown")
    for row in error_mining["false_negatives"]:
        print(f"  [FN] {Path(row['video']).name} | score={row['score']} | {row['reason']}")
    print(f"FP candidates: {len(error_mining['false_positives'])} shown")
    for row in error_mining["false_positives"]:
        print(f"  [FP] {Path(row['video']).name} | score={row['score']} | {row['reason']}")

    output_path = os.environ.get("EVAL_OUTPUT_JSON", "").strip()
    payload = {
        "model": model_size,
        "confidence": confidence,
        "pos_start": pos_start,
        "pos_end": pos_end if pos_end >= 0 else len(shoplifting_all),
        "neg_start": neg_start,
        "neg_end": neg_end if neg_end >= 0 else len(normal_all),
        "shoplifting_videos": len(shoplifting_vids),
        "normal_videos": len(normal_vids),
        "tp": TP,
        "fn": FN,
        "fp": FP,
        "tn": TN,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "error_mining": error_mining,
        "per_video": per_video,
    }
    if output_path:
        out = Path(output_path)
        out.write_text(json.dumps(payload, indent=2))
        print(f"Wrote summary JSON: {out}")

        default_mining_json = out.with_name(f"{out.stem}_error_mining.json")
        default_mining_md = out.with_name(f"{out.stem}_error_mining.md")
        default_mining_json.write_text(json.dumps(error_mining, indent=2))
        default_mining_md.write_text(_render_error_mining_markdown(error_mining))
        print(f"Wrote error-mining JSON: {default_mining_json}")
        print(f"Wrote error-mining markdown: {default_mining_md}")

    explicit_mining_json = os.environ.get("EVAL_ERROR_MINING_JSON", "").strip()
    if explicit_mining_json:
        out = Path(explicit_mining_json)
        out.write_text(json.dumps(error_mining, indent=2))
        print(f"Wrote explicit error-mining JSON: {out}")

    explicit_mining_md = os.environ.get("EVAL_ERROR_MINING_MD", "").strip()
    if explicit_mining_md:
        out = Path(explicit_mining_md)
        out.write_text(_render_error_mining_markdown(error_mining))
        print(f"Wrote explicit error-mining markdown: {out}")

if __name__ == "__main__":
    model_size = os.environ.get("EVAL_MODEL", "yolo11n")
    confidence = float(os.environ.get("EVAL_CONFIDENCE", "0.35"))
    print(f"Evaluation config: model={model_size} confidence={confidence}")
    t0 = time.time()
    run_evaluation(model_size=model_size, confidence=confidence)
    print(f"\nTotal Evaluation Time: {time.time() - t0:.1f}s")
