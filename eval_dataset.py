import os
import glob
import json
import time
from pathlib import Path

os.environ["YOLO_VERBOSE"] = "False"

from backend.alert_manager import AlertManager
from backend.detector import Detector
from backend.runtime_config import load_runtime_config

def evaluate_video(video_path: str, detector: Detector) -> bool:
    """Returns True if an alert was triggered, False otherwise."""
    manager = AlertManager(side_effects_enabled=not detector.benchmark_mode)
    detector.reset_for_new_source(alert_manager=manager, camera_id="EVAL")

    try:
        frame_gen = detector.process_source(video_path)
        for frame in frame_gen:
            pass  # Force generator to yield all frames
    except Exception as e:
        print(f"Error on {video_path}: {e}")
        
    return manager.total_count > 0

def _slice_videos(videos: list[str], start: int, end: int) -> list[str]:
    start = max(0, start)
    end = len(videos) if end < 0 else min(len(videos), end)
    return videos[start:end]

def run_evaluation():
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
    details = []

    raw_eval_mode = (os.environ.get("EVAL_MODE") or "kinematic_live").strip().lower()
    if raw_eval_mode == "kinematic":
        eval_mode = "kinematic_offline"
    else:
        eval_mode = raw_eval_mode
    if eval_mode not in {"kinematic_live", "kinematic_offline", "heuristic"}:
        raise ValueError(
            f"Unsupported EVAL_MODE={raw_eval_mode!r}. "
            "Expected one of: kinematic_live, kinematic_offline, heuristic."
        )

    eval_env = dict(os.environ)
    eval_env.setdefault("DETECTOR_MODEL", eval_env.get("EVAL_MODEL", "yolo11n"))
    eval_env.setdefault("DETECTOR_CONFIDENCE", eval_env.get("EVAL_CONFIDENCE", "0.35"))
    eval_env.setdefault("BENCHMARK_MODE", "true")
    if eval_mode == "kinematic_live":
        eval_env["DETECTOR_SCORING_MODE"] = "kinematic"
    elif eval_mode == "heuristic":
        eval_env["DETECTOR_SCORING_MODE"] = "heuristic"
    runtime = load_runtime_config(env=eval_env)

    kinematic_clf = None
    kinematic_thr = runtime.kinematic_threshold
    if eval_mode == "kinematic_offline":
        from backend.kinematic_classifier import KinematicShopliftingClassifier
        kinematic_clf = KinematicShopliftingClassifier(
            nn_checkpoint_path=os.environ.get("KINEMATIC_NN_CKPT", "models/kinematic_sequence_nn.pt"),
            tree_checkpoint_path=os.environ.get("KINEMATIC_TREE_CKPT", "models/kinematic_multiwindow_trees.joblib"),
            pose_weights=os.environ.get("KINEMATIC_POSE_WEIGHTS", "yolo11n-pose.pt"),
            nn_weight=float(os.environ.get("KINEMATIC_NN_WEIGHT", "0.50")),
        )
        detector = None
        requested_scoring_mode = "kinematic_offline"
        active_scoring_mode = "kinematic_offline"
        fallback_active = False
        fallback_reason = None
        print(f"Evaluation mode: kinematic_offline ensemble (threshold={kinematic_thr:.2f})")
    else:
        target_scoring_mode = "kinematic" if eval_mode == "kinematic_live" else "heuristic"
        detector = Detector(
            alert_manager=AlertManager(side_effects_enabled=not runtime.benchmark_mode),
            camera_id="EVAL",
            model_size=runtime.requested_model,
            confidence=runtime.confidence,
            use_demo_mode=False,
            detector_weights=runtime.detector_weights,
            pose_weights=runtime.pose_weights,
            tracker_config=runtime.tracker_config,
            detector_imgsz=runtime.detector_imgsz,
            pose_imgsz=runtime.pose_imgsz,
            benchmark_mode=runtime.benchmark_mode,
            scoring_mode=target_scoring_mode,
            kinematic_threshold=runtime.kinematic_threshold,
            kinematic_score_every_frames=runtime.kinematic_score_every_frames,
        )
        requested_scoring_mode = detector.runtime_config.get(
            "requested_scoring_mode", target_scoring_mode
        )
        active_scoring_mode = detector.runtime_config.get(
            "scoring_mode", detector.scoring_mode
        )
        fallback_active = bool(
            detector.runtime_config.get(
                "fallback_active", getattr(detector, "fallback_active", False)
            )
        )
        fallback_reason = detector.runtime_config.get(
            "fallback_reason", getattr(detector, "fallback_reason", None)
        )
        if eval_mode == "kinematic_live" and (active_scoring_mode != "kinematic" or fallback_active):
            reason = fallback_reason or "kinematic classifier unavailable"
            raise RuntimeError(
                f"EVAL_MODE=kinematic_live requested, but Detector fell back to "
                f"{active_scoring_mode!r} ({reason})"
            )
        print(f"Evaluation mode: {eval_mode} | runtime: {runtime.summary_line()}")

    def _predict(vid: str) -> bool:
        if kinematic_clf is not None:
            return bool(kinematic_clf.predict_video(vid, threshold=kinematic_thr)["is_shoplifting"])
        return evaluate_video(vid, detector=detector)

    print(f"Evaluating {len(shoplifting_vids)} shoplifting videos...")
    for i, vid in enumerate(shoplifting_vids):
        result = _predict(vid)
        if result:
            TP += 1
            print(f"  [+] {vid} -> ALERT (TP)")
            details.append(
                {
                    "video_path": vid,
                    "actual_label": "shoplifting",
                    "predicted_alert": True,
                    "outcome": "TP",
                }
            )
        else:
            FN += 1
            print(f"  [-] {vid} -> CLEAR (FN)")
            details.append(
                {
                    "video_path": vid,
                    "actual_label": "shoplifting",
                    "predicted_alert": False,
                    "outcome": "FN",
                }
            )

    print(f"\nEvaluating {len(normal_vids)} normal videos...")
    for i, vid in enumerate(normal_vids):
        result = _predict(vid)
        if result:
            FP += 1
            print(f"  [+] {vid} -> ALERT (FP)")
            details.append(
                {
                    "video_path": vid,
                    "actual_label": "normal",
                    "predicted_alert": True,
                    "outcome": "FP",
                }
            )
        else:
            TN += 1
            print(f"  [-] {vid} -> CLEAR (TN)")
            details.append(
                {
                    "video_path": vid,
                    "actual_label": "normal",
                    "predicted_alert": False,
                    "outcome": "TN",
                }
            )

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

    output_path = os.environ.get("EVAL_OUTPUT_JSON", "").strip()
    if output_path:
        payload = {
            "eval_mode": eval_mode,
            "requested_scoring_mode": requested_scoring_mode,
            "scoring_mode": active_scoring_mode,
            "fallback_active": fallback_active,
            "fallback_reason": fallback_reason,
            "model": runtime.requested_model,
            "detector_weights": runtime.detector_weights,
            "pose_weights": runtime.pose_weights,
            "tracker_config": runtime.tracker_config,
            "detector_imgsz": runtime.detector_imgsz,
            "pose_imgsz": runtime.pose_imgsz,
            "confidence": runtime.confidence,
            "benchmark_mode": runtime.benchmark_mode,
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
        }
        Path(output_path).write_text(json.dumps(payload, indent=2))

    details_path = os.environ.get("EVAL_OUTPUT_DETAILS_JSON", "").strip()
    if details_path:
        Path(details_path).write_text(json.dumps({"videos": details}, indent=2))

if __name__ == "__main__":
    print(
        "Evaluation config: "
        f"mode={(os.environ.get('EVAL_MODE') or 'kinematic_live').strip().lower()} "
        f"model={os.environ.get('EVAL_MODEL', os.environ.get('DETECTOR_MODEL', 'yolo11n'))} "
        f"confidence={os.environ.get('EVAL_CONFIDENCE', os.environ.get('DETECTOR_CONFIDENCE', '0.35'))}"
    )
    t0 = time.time()
    run_evaluation()
    print(f"\nTotal Evaluation Time: {time.time() - t0:.1f}s")
