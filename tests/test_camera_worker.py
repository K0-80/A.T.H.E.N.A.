import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from mediapipe.tasks.python import vision

from friday_gestures.camera_worker import CameraWorker
from friday_gestures.classifier import CustomGestureClassifier
from friday_gestures.storage import GestureSettings


class CameraWorkerTests(unittest.TestCase):
    def test_inference_keeps_running_when_background_preview_is_disabled(self) -> None:
        worker = CameraWorker(
            0,
            Path("unused.task"),
            GestureSettings(performance_mode="efficiency"),
            CustomGestureClassifier([]),
            {},
        )
        worker.set_preview_enabled(False)
        capture = Mock()
        read_count = 0

        def read_frame():
            nonlocal read_count
            read_count += 1
            if read_count == 2:
                worker._stop_requested.set()
            return True, np.zeros((8, 8, 3), dtype=np.uint8)

        capture.read.side_effect = read_frame
        landmarker = Mock()
        landmarker.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=[],
            handedness=[],
        )

        with (
            patch.object(Path, "is_file", return_value=True),
            patch(
                "friday_gestures.camera_worker.open_camera",
                return_value=(
                    capture,
                    np.zeros((8, 8, 3), dtype=np.uint8),
                    "DirectShow",
                ),
            ) as open_device,
            patch("friday_gestures.camera_worker.mp.Image", return_value=object()),
            patch(
                "friday_gestures.camera_worker.mp_python.BaseOptions",
                return_value=object(),
            ),
            patch.object(vision, "HandLandmarkerOptions", return_value=object()),
            patch.object(
                vision.HandLandmarker,
                "create_from_options",
                return_value=landmarker,
            ),
        ):
            worker.run()

        self.assertEqual(3, worker.performance_snapshot().inference_count)
        self.assertIsNone(worker.latest_snapshot()[0])
        self.assertEqual("no hand", worker.latest_snapshot()[1].candidate)
        open_device.assert_called_once_with(0, 320, 240)
        landmarker.detect_for_video.assert_called()
        landmarker.close.assert_called_once()
        capture.release.assert_called_once()

    def test_worker_retries_selected_camera_after_initial_camera_is_unavailable(
        self,
    ) -> None:
        worker = CameraWorker(
            0,
            Path("unused.task"),
            GestureSettings(performance_mode="efficiency"),
            CustomGestureClassifier([]),
            {},
        )
        capture = Mock()
        capture.read.return_value = (True, np.zeros((8, 8, 3), dtype=np.uint8))
        landmarker = Mock()

        def detect_frame(*_args):
            worker._stop_requested.set()
            return SimpleNamespace(hand_landmarks=[], handedness=[])

        landmarker.detect_for_video.side_effect = detect_frame
        first_frame = np.zeros((8, 8, 3), dtype=np.uint8)

        def open_selected(index, _width, _height):
            if index == 0:
                worker.select_camera(1)
                return None
            return capture, first_frame, "Media Foundation"

        with (
            patch.object(Path, "is_file", return_value=True),
            patch(
                "friday_gestures.camera_worker.open_camera",
                side_effect=open_selected,
            ) as open_device,
            patch("friday_gestures.camera_worker.mp.Image", return_value=object()),
            patch(
                "friday_gestures.camera_worker.mp_python.BaseOptions",
                return_value=object(),
            ),
            patch.object(vision, "HandLandmarkerOptions", return_value=object()),
            patch.object(
                vision.HandLandmarker,
                "create_from_options",
                return_value=landmarker,
            ),
        ):
            worker.run()

        self.assertEqual([0, 1], [call.args[0] for call in open_device.call_args_list])
        self.assertEqual(1, worker.active_camera_index())
        self.assertEqual(1, worker.performance_snapshot().inference_count)
        capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
