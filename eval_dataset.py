import os
import glob
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

os.environ["YOLO_VERBOSE"] = "False"

from backend.alert_manager import AlertManager
from backend.detector import Detector
from backend.runtime_config import DetectorRuntimeConfig, load_runtime_config


def evaluate_video(video_path: str, detector: Detector) -> bool:
    """Returns True if an alert was triggered, False otherwise."""
    manager = AlertManager(side_effects_enabled=not detector.benchmark_mode)
    detector.reset_for_new_source(alert_manager=manager, camera_id="EVAL")

    try:
        frame_gen = detector.process_source(video_path)
        for _frame in frame_gen:
            pass  # Force generator to yield all frames
    except Exception as e:
        print(f"Error on {video_path}: {e}")

    return manager.total_count > 0


def _slice_videos(videos: list[str], start: int, end: int) -> list[str]:
    start = max(0, start)
    end = len(videos) if end < 0 else min(len(videos), end)
    return videos[start:end]


def compute_classification_metrics(tp: int, fn: int, fp: int, tn: int) -> dict[str, Any]:
    """Compute precision, recall, false positive rate, F1, and accuracy."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    total = tp + fn + fp + tn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "f1": f1,
        "accuracy": accuracy,
    }


def evaluate_split(
    split_name: str,
    shoplifting_vids: list[str],
    normal_vids: list[str],
    predict_fn: Callable[[str], Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a labeled split and return (metrics_dict, per_video_details)."""
    tp = fn = fp = tn = 0
    details: list[dict[str, Any]] = []

    def _unpack(res: Any) -> tuple[bool, dict[str, Any]]:
        if isinstance(res, dict):
            return bool(res.get("is_shoplifting", False)), res
        return bool(res), {}

    print(f"\n[{split_name}] Evaluating {len(shoplifting_vids)} shoplifting videos...")
    for vid in shoplifting_vids:
        predicted, meta = _unpack(predict_fn(vid))
        if predicted:
            tp += 1
            outcome = "TP"
            print(f"  [+] {vid} -> ALERT (TP)")
        else:
            fn += 1
            outcome = "FN"
            print(f"  [-] {vid} -> CLEAR (FN)")
        entry = {
            "split": split_name,
            "video_path": vid,
            "actual_label": "shoplifting",
            "predicted_alert": predicted,
            "outcome": outcome,
        }
        if "probability" in meta:
            entry["probability"] = float(meta["probability"])
        if "raw_probability" in meta:
            entry["raw_probability"] = float(meta["raw_probability"])
        if "confirmed_track_ids" in meta:
            entry["confirmed_track_ids"] = list(meta["confirmed_track_ids"])
        details.append(entry)

    print(f"\n[{split_name}] Evaluating {len(normal_vids)} normal videos...")
    for vid in normal_vids:
        predicted, meta = _unpack(predict_fn(vid))
        if predicted:
            fp += 1
            outcome = "FP"
            print(f"  [+] {vid} -> ALERT (FP)")
        else:
            tn += 1
            outcome = "TN"
            print(f"  [-] {vid} -> CLEAR (TN)")
        entry = {
            "split": split_name,
            "video_path": vid,
            "actual_label": "normal",
            "predicted_alert": predicted,
            "outcome": outcome,
        }
        if "probability" in meta:
            entry["probability"] = float(meta["probability"])
        if "raw_probability" in meta:
            entry["raw_probability"] = float(meta["raw_probability"])
        if "confirmed_track_ids" in meta:
            entry["confirmed_track_ids"] = list(meta["confirmed_track_ids"])
        details.append(entry)

    metrics = compute_classification_metrics(tp=tp, fn=fn, fp=fp, tn=tn)
    metrics["shoplifting_videos"] = len(shoplifting_vids)
    metrics["normal_videos"] = len(normal_vids)

    print(f"\n==================================")
    print(f"  EVALUATION COMPLETE ({split_name})")
    print(f"==================================")
    print(f"True Positives (Correct Alert):    {metrics['tp']}")
    print(f"False Negatives (Missed Theft):    {metrics['fn']}")
    print(f"False Positives (False Alarm):     {metrics['fp']}")
    print(f"True Negatives (Correctly Clear):  {metrics['tn']}")
    print("\n--- Final Metrics ---")
    print(f"Precision: {metrics['precision']:.4f} (When it alerts, how often is it right?)")
    print(f"Recall:    {metrics['recall']:.4f} (How much of the total theft did it catch?)")
    print(f"FPR:       {metrics['fpr']:.4f} (False positive rate on normal clips)")
    print(f"F1 Score:  {metrics['f1']:.4f} (Harmonic Mean)")
    print(f"Accuracy:  {metrics['accuracy']:.4f} (Overall correctness)")

    return metrics, details


def _build_predictor(
    eval_mode: str,
    runtime: DetectorRuntimeConfig,
    env: Mapping[str, str],
) -> Callable[[str], Any]:
    if eval_mode == "kinematic":
        from backend.kinematic_classifier import KinematicShopliftingClassifier

        kinematic_clf = KinematicShopliftingClassifier(
            nn_checkpoint_path=env.get("KINEMATIC_NN_CKPT", "models/kinematic_sequence_nn.pt"),
            tree_checkpoint_path=env.get("KINEMATIC_TREE_CKPT", "models/kinematic_multiwindow_trees.joblib"),
            pose_weights=env.get("KINEMATIC_POSE_WEIGHTS", "yolo11n-pose.pt"),
            nn_weight=float(env.get("KINEMATIC_NN_WEIGHT", "0.50")),
            calibration_scale=runtime.kinematic_calibration_scale,
            calibration_bias=runtime.kinematic_calibration_bias,
        )
        print(
            "Evaluation mode: kinematic multitrack ensemble "
            f"(threshold={runtime.kinematic_threshold:.2f}, "
            f"confirm={runtime.kinematic_confirm_windows}/{runtime.kinematic_confirm_history}, "
            f"cal=({runtime.kinematic_calibration_scale:.2f},{runtime.kinematic_calibration_bias:+.2f}))"
        )
        min_obs = min(runtime.kinematic_min_frames, 4)

        def _predict_kinematic(vid: str) -> dict[str, Any]:
            return kinematic_clf.predict_video_multitrack(
                vid,
                threshold=runtime.kinematic_threshold,
                min_obs=min_obs,
                confirm_windows=runtime.kinematic_confirm_windows,
                confirm_history=runtime.kinematic_confirm_history,
            )

        return _predict_kinematic

    detector_scoring_mode = "kinematic" if eval_mode == "kinematic_live" else "heuristic"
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
        scoring_mode=detector_scoring_mode,
        kinematic_threshold=runtime.kinematic_threshold,
        kinematic_score_every_frames=runtime.kinematic_score_every_frames,
        kinematic_min_frames=runtime.kinematic_min_frames,
        kinematic_confirm_windows=runtime.kinematic_confirm_windows,
        kinematic_confirm_history=runtime.kinematic_confirm_history,
        kinematic_calibration_scale=runtime.kinematic_calibration_scale,
        kinematic_calibration_bias=runtime.kinematic_calibration_bias,
    )
    print(f"Evaluation runtime ({detector_scoring_mode}): {runtime.summary_line()}")
    return lambda vid: evaluate_video(vid, detector=detector)


def run_evaluation(
    env: Optional[Mapping[str, str]] = None,
    predict_fn: Optional[Callable[[str], Any]] = None,
) -> dict[str, Any]:
    source_env = os.environ if env is None else env
    dataset_dir = Path(source_env.get("EVAL_DATASET_DIR", "dataset"))
    shoplifting_all = sorted(glob.glob(str(dataset_dir / "shoplifting" / "*.mp4")))
    normal_all = sorted(glob.glob(str(dataset_dir / "normal" / "*.mp4")))

    pos_start = int(source_env.get("EVAL_POS_START", "0"))
    pos_end = int(source_env.get("EVAL_POS_END", "-1"))
    neg_start = int(source_env.get("EVAL_NEG_START", "0"))
    neg_end = int(source_env.get("EVAL_NEG_END", "-1"))

    shoplifting_vids = _slice_videos(shoplifting_all, pos_start, pos_end)
    normal_vids = _slice_videos(normal_all, neg_start, neg_end)

    eval_mode = source_env.get("EVAL_MODE", "heuristic").strip().lower()
    eval_env = dict(source_env)
    eval_env.setdefault("DETECTOR_MODEL", eval_env.get("EVAL_MODEL", "yolo11n"))
    eval_env.setdefault("DETECTOR_CONFIDENCE", eval_env.get("EVAL_CONFIDENCE", "0.35"))
    eval_env.setdefault("BENCHMARK_MODE", "true")
    runtime = load_runtime_config(env=eval_env)

    active_predict = predict_fn or _build_predictor(eval_mode, runtime, eval_env)

    primary_metrics, all_details = evaluate_split(
        "primary", shoplifting_vids, normal_vids, active_predict
    )

    # Optional multi-shopper validation split
    ms_dir_raw = source_env.get("EVAL_MULTISHOPPER_DIR", "").strip()
    ms_dir = Path(ms_dir_raw) if ms_dir_raw else (dataset_dir / "multi_shopper")
    multi_shopper_metrics = None
    if ms_dir.exists():
        ms_pos = sorted(glob.glob(str(ms_dir / "shoplifting" / "*.mp4")))
        ms_neg = sorted(glob.glob(str(ms_dir / "normal" / "*.mp4")))
        if ms_pos or ms_neg:
            multi_shopper_metrics, ms_details = evaluate_split(
                "multi_shopper", ms_pos, ms_neg, active_predict
            )
            all_details.extend(ms_details)

    payload: dict[str, Any] = {
        "eval_mode": eval_mode,
        "model": runtime.requested_model,
        "detector_weights": runtime.detector_weights,
        "pose_weights": runtime.pose_weights,
        "tracker_config": runtime.tracker_config,
        "detector_imgsz": runtime.detector_imgsz,
        "pose_imgsz": runtime.pose_imgsz,
        "confidence": runtime.confidence,
        "benchmark_mode": runtime.benchmark_mode,
        "kinematic_threshold": runtime.kinematic_threshold,
        "kinematic_score_every_frames": runtime.kinematic_score_every_frames,
        "kinematic_min_frames": runtime.kinematic_min_frames,
        "kinematic_confirm_windows": runtime.kinematic_confirm_windows,
        "kinematic_confirm_history": runtime.kinematic_confirm_history,
        "kinematic_calibration_scale": runtime.kinematic_calibration_scale,
        "kinematic_calibration_bias": runtime.kinematic_calibration_bias,
        "pos_start": pos_start,
        "pos_end": pos_end if pos_end >= 0 else len(shoplifting_all),
        "neg_start": neg_start,
        "neg_end": neg_end if neg_end >= 0 else len(normal_all),
        **primary_metrics,
    }
    if multi_shopper_metrics is not None:
        payload["multi_shopper"] = multi_shopper_metrics

    output_path = source_env.get("EVAL_OUTPUT_JSON", "").strip()
    if output_path:
        Path(output_path).write_text(json.dumps(payload, indent=2))

    details_path = source_env.get("EVAL_OUTPUT_DETAILS_JSON", "").strip()
    if details_path:
        Path(details_path).write_text(json.dumps({"videos": all_details}, indent=2))

    return payload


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
