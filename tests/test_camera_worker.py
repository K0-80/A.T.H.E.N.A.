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
        capture.isOpened.return_value = True
        read_count = 0

        def read_frame():
            nonlocal read_count
            read_count += 1
            if read_count == 3:
                worker._stop_requested.set()
            return True, np.zeros((8, 8, 3), dtype=np.uint8)

        capture.read.side_effect = read_frame
        landmarker = Mock()
        landmarker.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=[],
            handedness=[],
        )

        with (
            patch("friday_gestures.camera_worker.cv2.VideoCapture", return_value=capture),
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
        landmarker.detect_for_video.assert_called()
        landmarker.close.assert_called_once()
        capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
