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

    eval_mode = os.environ.get("EVAL_MODE", "heuristic").strip().lower()
    eval_env = dict(os.environ)
    eval_env.setdefault("DETECTOR_MODEL", eval_env.get("EVAL_MODEL", "yolo11n"))
    eval_env.setdefault("DETECTOR_CONFIDENCE", eval_env.get("EVAL_CONFIDENCE", "0.35"))
    eval_env.setdefault("BENCHMARK_MODE", "true")
    runtime = load_runtime_config(env=eval_env)

    kinematic_clf = None
    kinematic_thr = float(os.environ.get("KINEMATIC_THRESHOLD", "0.50"))
    if eval_mode == "kinematic":
        from backend.kinematic_classifier import KinematicShopliftingClassifier
        kinematic_clf = KinematicShopliftingClassifier(
            nn_checkpoint_path=os.environ.get("KINEMATIC_NN_CKPT", "models/kinematic_sequence_nn.pt"),
            tree_checkpoint_path=os.environ.get("KINEMATIC_TREE_CKPT", "models/kinematic_multiwindow_trees.joblib"),
            pose_weights=os.environ.get("KINEMATIC_POSE_WEIGHTS", "yolo11n-pose.pt"),
            nn_weight=float(os.environ.get("KINEMATIC_NN_WEIGHT", "0.50")),
        )
        detector = None
        print(f"Evaluation mode: kinematic ensemble (threshold={kinematic_thr:.2f})")
    elif eval_mode == "live_kinematic":
        live_pose_weights = (
            os.environ.get("DETECTOR_POSE_WEIGHTS")
            or os.environ.get("POSE_MODEL")
            or os.environ.get("KINEMATIC_POSE_WEIGHTS")
            or "yolo11n-pose.pt"
        )
        live_runtime = runtime.with_overrides(
            pose_weights=live_pose_weights,
            scoring_mode="kinematic",
            kinematic_threshold=kinematic_thr,
        )
        detector = Detector(
            alert_manager=AlertManager(side_effects_enabled=not live_runtime.benchmark_mode),
            camera_id="EVAL",
            model_size=live_runtime.requested_model,
            confidence=live_runtime.confidence,
            use_demo_mode=False,
            detector_weights=live_runtime.detector_weights,
            pose_weights=live_runtime.pose_weights,
            tracker_config=live_runtime.tracker_config,
            detector_imgsz=live_runtime.detector_imgsz,
            pose_imgsz=live_runtime.pose_imgsz,
            benchmark_mode=live_runtime.benchmark_mode,
            scoring_mode="kinematic",
            kinematic_threshold=live_runtime.kinematic_threshold,
            kinematic_score_every_frames=live_runtime.kinematic_score_every_frames,
            kinematic_window_seconds=live_runtime.kinematic_window_seconds,
            kinematic_min_frames=live_runtime.kinematic_min_frames,
        )
        runtime = live_runtime
        print(f"Evaluation mode: live_kinematic via Detector.process_source ({runtime.summary_line()})")
    else:
        # Explicitly heuristic: Detector's default scoring_mode is now
        # "kinematic", which would load the ensemble and suppress the FSM
        # this branch is measuring.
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
            scoring_mode="heuristic",
        )
        print(f"Evaluation runtime: {runtime.summary_line()}")

    latencies: list[float] = []

    def _predict(vid: str) -> tuple[bool, float]:
        t_start = time.perf_counter()
        if kinematic_clf is not None:
            pred = bool(kinematic_clf.predict_video(vid, threshold=kinematic_thr)["is_shoplifting"])
        else:
            pred = evaluate_video(vid, detector=detector)
        elapsed = time.perf_counter() - t_start
        latencies.append(elapsed)
        return pred, elapsed

    print(f"Evaluating {len(shoplifting_vids)} shoplifting videos...")
    for i, vid in enumerate(shoplifting_vids):
        result, elapsed = _predict(vid)
        if result:
            TP += 1
            print(f"  [+] {vid} -> ALERT (TP) [{elapsed:.2f}s]")
            details.append(
                {
                    "video_path": vid,
                    "actual_label": "shoplifting",
                    "predicted_alert": True,
                    "outcome": "TP",
                    "latency_seconds": round(elapsed, 4),
                }
            )
        else:
            FN += 1
            print(f"  [-] {vid} -> CLEAR (FN) [{elapsed:.2f}s]")
            details.append(
                {
                    "video_path": vid,
                    "actual_label": "shoplifting",
                    "predicted_alert": False,
                    "outcome": "FN",
                    "latency_seconds": round(elapsed, 4),
                }
            )

    print(f"\nEvaluating {len(normal_vids)} normal videos...")
    for i, vid in enumerate(normal_vids):
        result, elapsed = _predict(vid)
        if result:
            FP += 1
            print(f"  [+] {vid} -> ALERT (FP) [{elapsed:.2f}s]")
            details.append(
                {
                    "video_path": vid,
                    "actual_label": "normal",
                    "predicted_alert": True,
                    "outcome": "FP",
                    "latency_seconds": round(elapsed, 4),
                }
            )
        else:
            TN += 1
            print(f"  [-] {vid} -> CLEAR (TN) [{elapsed:.2f}s]")
            details.append(
                {
                    "video_path": vid,
                    "actual_label": "normal",
                    "predicted_alert": False,
                    "outcome": "TN",
                    "latency_seconds": round(elapsed, 4),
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

    sorted_lat = sorted(latencies)
    mean_latency = sum(latencies) / len(latencies) if latencies else 0.0
    p50_latency = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
    p95_latency = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0

    offline_benchmark = None
    benchmark_path = Path("models/kinematic_cv_metrics.json")
    if benchmark_path.exists():
        try:
            offline_benchmark = json.loads(benchmark_path.read_text()).get("ensemble_50_50")
        except Exception:
            offline_benchmark = None

    print("\n--- Final Metrics ---")
    print(f"Precision: {precision:.4f} (When it alerts, how often is it right?)")
    print(f"Recall:    {recall:.4f} (How much of the total theft did it catch?)")
    print(f"F1 Score:  {f1:.4f} (Harmonic Mean)")
    print(f"Accuracy:  {accuracy:.4f} (Overall correctness)")
    print(f"Latency:   mean={mean_latency:.2f}s  p50={p50_latency:.2f}s  p95={p95_latency:.2f}s")
    if offline_benchmark:
        print(
            "Offline CV Benchmark (ensemble_50_50): "
            f"F1={offline_benchmark['f1']:.4f} "
            f"Prec={offline_benchmark['precision']:.4f} "
            f"Rec={offline_benchmark['recall']:.4f} "
            f"Acc={offline_benchmark['accuracy']:.4f}"
        )

    output_path = os.environ.get("EVAL_OUTPUT_JSON", "").strip()
    if output_path:
        payload = {
            "eval_mode": eval_mode,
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
            "mean_latency_seconds": mean_latency,
            "p50_latency_seconds": p50_latency,
            "p95_latency_seconds": p95_latency,
            "offline_cv_benchmark": offline_benchmark,
        }
        Path(output_path).write_text(json.dumps(payload, indent=2))

    details_path = os.environ.get("EVAL_OUTPUT_DETAILS_JSON", "").strip()
    if details_path:
        Path(details_path).write_text(json.dumps({"videos": details}, indent=2))

if __name__ == "__main__":
    print(
        "Evaluation config: "
        f"mode={os.environ.get('EVAL_MODE', 'heuristic')} "
        f"model={os.environ.get('EVAL_MODEL', os.environ.get('DETECTOR_MODEL', 'yolo11n'))} "
        f"confidence={os.environ.get('EVAL_CONFIDENCE', os.environ.get('DETECTOR_CONFIDENCE', '0.35'))}"
    )
    t0 = time.time()
    run_evaluation()
    print(f"\nTotal Evaluation Time: {time.time() - t0:.1f}s")
