import asyncio
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi import WebSocketDisconnect

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from backend.alert_manager import AlertManager
from backend.detector import Detector


class _FakeKinematicClassifier:
    def __init__(self, probability: float = 0.25, is_shoplifting: bool = False):
        self.calls: list[list[np.ndarray]] = []
        self.probability = probability
        self.is_shoplifting = is_shoplifting

    def predict_frames(self, frames: list, threshold: float = 0.50) -> dict:
        self.calls.append(list(frames))
        return {
            "probability": self.probability,
            "nn_probability": self.probability,
            "tree_probability": self.probability,
            "is_shoplifting": self.is_shoplifting,
        }


def _make_detector(classifier: _FakeKinematicClassifier) -> Detector:
    detector = Detector(
        alert_manager=AlertManager(),
        camera_id="BROWSER-CAM",
        use_demo_mode=True,
        benchmark_mode=True,
        scoring_mode="kinematic",
        kinematic_threshold=0.50,
        kinematic_score_every_frames=30,
    )
    detector._kinematic_classifier = classifier
    return detector


def _tagged_frame(value: int, width: int = 64, height: int = 48) -> np.ndarray:
    return np.full((height, width, 3), value % 256, dtype=np.uint8)


class _SynchronousThread:
    """Drop-in replacement for threading.Thread that executes synchronously."""

    def __init__(self, target=None, args=(), kwargs=None, daemon=None):
        self._target = target
        self._args = args
        self._kwargs = kwargs or {}

    def start(self):
        if self._target is not None:
            self._target(*self._args, **self._kwargs)


class WebcamTimeSamplingTests(unittest.TestCase):
    def test_time_based_sampling_at_5fps_resamples_and_scores_every_1_2s(self):
        classifier = _FakeKinematicClassifier()
        detector = _make_detector(classifier)
        trigger_times: list[float] = []

        orig_score_once = detector._score_kinematic_once

        def record_score(frames, snap, person_id):
            trigger_times.append(detector._kinematic_last_score_time)
            orig_score_once(frames, snap, person_id)

        detector._score_kinematic_once = record_score

        with patch("backend.detector.threading.Thread", _SynchronousThread):
            # 5 FPS (dt=0.20s) for 7.0 seconds (36 frames: t = 0.0, 0.2, ..., 7.0)
            for idx in range(36):
                t = idx * 0.20
                detector._process_frame(_tagged_frame(idx), frame_time=t)

        # At 5 FPS, every frame is >= 0.12s apart; rolling window stays bounded near 3.84s
        self.assertGreaterEqual(len(detector._kinematic_frames), 12)
        self.assertLess(len(detector._kinematic_frames), 32)
        window_span = detector._kinematic_frame_times[-1] - detector._kinematic_frame_times[0]
        self.assertGreaterEqual(window_span, 3.84 - 1e-6)
        self.assertLessEqual(window_span, 4.10)

        # First score at t=4.0s (21 frames spanning 4.0s), then every 1.2s (5.2s, 6.4s)
        self.assertEqual(len(trigger_times), 3)
        self.assertAlmostEqual(trigger_times[0], 4.0, places=5)
        self.assertAlmostEqual(trigger_times[1], 5.2, places=5)
        self.assertAlmostEqual(trigger_times[2], 6.4, places=5)

        # Fewer than 32 buffered frames are evenly resampled to 32 frames before scoring
        for call_frames in classifier.calls:
            self.assertEqual(len(call_frames), 32)
            # First and last frames in the resampled window should match window endpoints
            self.assertNotEqual(int(call_frames[0][0, 0, 0]), int(call_frames[-1][0, 0, 0]))

    def test_time_based_sampling_at_25fps_samples_at_8_33hz_and_scores_every_1_2s(self):
        classifier = _FakeKinematicClassifier()
        detector = _make_detector(classifier)
        trigger_times: list[float] = []

        orig_score_once = detector._score_kinematic_once

        def record_score(frames, snap, person_id):
            trigger_times.append(detector._kinematic_last_score_time)
            orig_score_once(frames, snap, person_id)

        detector._score_kinematic_once = record_score

        with patch("backend.detector.threading.Thread", _SynchronousThread):
            # 25 FPS (dt=0.04s) for 6.4 seconds (161 frames: t = 0.00 .. 6.40)
            for idx in range(161):
                t = idx * 0.04
                detector._process_frame(_tagged_frame(idx), frame_time=t)

        # At 25 FPS, 0.12s interval samples every 3rd frame (32 frames in buffer)
        self.assertEqual(len(detector._kinematic_frames), 32)
        deltas = [
            detector._kinematic_frame_times[i] - detector._kinematic_frame_times[i - 1]
            for i in range(1, len(detector._kinematic_frame_times))
        ]
        for delta in deltas:
            self.assertAlmostEqual(delta, 0.12, places=5)

        # 32nd sample arrives at t=3.72s (idx=93), then 4.92s (idx=123), 6.12s (idx=153)
        self.assertEqual(len(trigger_times), 3)
        self.assertAlmostEqual(trigger_times[0], 3.72, places=5)
        self.assertAlmostEqual(trigger_times[1], 4.92, places=5)
        self.assertAlmostEqual(trigger_times[2], 6.12, places=5)
        for call_frames in classifier.calls:
            self.assertEqual(len(call_frames), 32)

    def test_legacy_frame_count_sampling_preserved_when_frame_time_omitted(self):
        classifier = _FakeKinematicClassifier()
        detector = _make_detector(classifier)

        with patch("backend.detector.threading.Thread", _SynchronousThread):
            # 120 frames without frame_time: samples at 3, 6, ..., 96 (32 frames),
            # triggers at frame 120 (divisible by 30 once buffer has 32 frames).
            for idx in range(120):
                detector._process_frame(_tagged_frame(idx))

        self.assertEqual(len(detector._kinematic_frames), 32)
        self.assertEqual(len(detector._kinematic_frame_times), 0)
        self.assertIsNone(detector._kinematic_last_sample_time)
        self.assertIsNone(detector._kinematic_last_score_time)
        self.assertEqual(len(classifier.calls), 1)
        self.assertEqual(len(classifier.calls[0]), 32)

    def test_reset_for_new_source_clears_time_sampling_state(self):
        classifier = _FakeKinematicClassifier()
        detector = _make_detector(classifier)

        with patch("backend.detector.threading.Thread", _SynchronousThread):
            for idx in range(15):
                detector._process_frame(_tagged_frame(idx), frame_time=idx * 0.20)

        self.assertGreater(len(detector._kinematic_frame_times), 0)
        self.assertIsNotNone(detector._kinematic_last_sample_time)
        self.assertIsNotNone(detector._annotated_frame)

        detector.reset_for_new_source()

        self.assertEqual(len(detector._kinematic_frames), 0)
        self.assertEqual(len(detector._kinematic_frame_times), 0)
        self.assertIsNone(detector._kinematic_last_sample_time)
        self.assertIsNone(detector._kinematic_last_score_time)
        self.assertIsNone(detector._annotated_frame)

    def test_annotated_frame_snapshot_and_final_kinematic_score_edge_cases(self):
        classifier = _FakeKinematicClassifier(probability=0.82, is_shoplifting=True)
        detector = _make_detector(classifier)

        # Fewer than 12 frames: _annotated_frame is stored, _final_kinematic_score skips cleanly
        for idx in range(8):
            detector._process_frame(_tagged_frame(idx), frame_time=idx * 0.20)
        self.assertIsNotNone(detector._annotated_frame)
        detector._final_kinematic_score()
        self.assertEqual(len(classifier.calls), 0)

        # Reach 15 buffered frames (< 32, >= 12): active background score skips cleanly
        for idx in range(8, 15):
            detector._process_frame(_tagged_frame(idx), frame_time=idx * 0.20)
        detector._kinematic_scoring = True
        detector._final_kinematic_score()
        self.assertEqual(len(classifier.calls), 0)

        # Once idle, _final_kinematic_score runs using stored _annotated_frame and resamples to 32
        detector._kinematic_scoring = False
        detector._final_kinematic_score()
        self.assertEqual(len(classifier.calls), 1)
        self.assertEqual(len(classifier.calls[0]), 32)
        self.assertFalse(detector._kinematic_scoring)
        self.assertEqual(detector.alert_manager.total_count, 1)


class _FakeWebSocket:
    def __init__(self, payloads: list[bytes], session: dict):
        self._payloads = list(payloads)
        self.session = session
        self.accepted = False
        self.sent: list[bytes] = []

    async def accept(self):
        self.accepted = True

    async def close(self, code: int = 1000):
        self.closed_code = code

    async def receive_bytes(self) -> bytes:
        if not self._payloads:
            raise WebSocketDisconnect()
        return self._payloads.pop(0)

    async def send_bytes(self, data: bytes):
        self.sent.append(data)


class WsStreamAsyncOffloadTests(unittest.TestCase):
    def test_ws_stream_offloads_inference_and_runs_final_score_before_flush(self):
        import app as backend_app

        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", frame)
        self.assertTrue(ok)
        jpg_bytes = encoded.tobytes()

        events: list[str] = []
        process_thread_ids: list[int] = []
        final_thread_ids: list[int] = []
        received_frame_times: list[float] = []

        fake_detector = MagicMock()
        fake_detector._running = True

        def fake_process_frame(img, frame_time=None):
            events.append("process_frame")
            process_thread_ids.append(threading.get_ident())
            received_frame_times.append(frame_time)
            return img

        def fake_final_score():
            events.append("final_kinematic_score")
            final_thread_ids.append(threading.get_ident())

        def fake_flush():
            events.append("flush_pending_clips")

        fake_detector._process_frame.side_effect = fake_process_frame
        fake_detector._final_kinematic_score.side_effect = fake_final_score
        fake_detector.flush_pending_clips.side_effect = fake_flush

        ws = _FakeWebSocket([jpg_bytes, jpg_bytes], session={"user": {"email": "test@example.com"}})

        loop_thread_id: list[int] = []

        async def run_ws():
            loop_thread_id.append(threading.get_ident())
            with patch.object(backend_app, "detector", fake_detector):
                await backend_app.ws_stream(ws)

        asyncio.run(run_ws())

        self.assertTrue(ws.accepted)
        self.assertEqual(len(ws.sent), 2)
        self.assertEqual(len(received_frame_times), 2)
        self.assertTrue(all(isinstance(t, float) for t in received_frame_times))
        self.assertGreaterEqual(received_frame_times[1], received_frame_times[0])

        # Inference and final scoring ran off the event-loop thread
        self.assertTrue(all(tid != loop_thread_id[0] for tid in process_thread_ids))
        self.assertEqual(len(final_thread_ids), 1)
        self.assertNotEqual(final_thread_ids[0], loop_thread_id[0])

        # Cleanup order: _final_kinematic_score before flush_pending_clips, then _running = False
        self.assertEqual(
            events,
            ["process_frame", "process_frame", "final_kinematic_score", "flush_pending_clips"],
        )
        self.assertFalse(fake_detector._running)


if __name__ == "__main__":
    unittest.main()
