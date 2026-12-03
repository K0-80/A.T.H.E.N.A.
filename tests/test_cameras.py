import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from friday_gestures.cameras import CAMERA_BACKENDS, discover_cameras, open_camera


class CameraDiscoveryTests(unittest.TestCase):
    def test_open_camera_falls_back_to_media_foundation(self) -> None:
        directshow = Mock()
        directshow.isOpened.return_value = False
        media_foundation = Mock()
        media_foundation.isOpened.return_value = True
        media_foundation.read.side_effect = [
            (False, None),
            (True, np.zeros((2, 2, 3), dtype=np.uint8)),
        ]

        with patch(
            "friday_gestures.cameras.cv2.VideoCapture",
            side_effect=[directshow, media_foundation],
        ) as video_capture:
            result = open_camera(2, 320, 240)

        self.assertIsNotNone(result)
        capture, frame, backend = result
        self.assertIs(capture, media_foundation)
        self.assertEqual((2, 2, 3), frame.shape)
        self.assertEqual("Media Foundation", backend)
        self.assertEqual(
            [
                (2, CAMERA_BACKENDS[0][1]),
                (2, CAMERA_BACKENDS[1][1]),
            ],
            [call.args for call in video_capture.call_args_list],
        )
        directshow.release.assert_called_once()
        media_foundation.set.assert_any_call(
            cv2.CAP_PROP_FRAME_WIDTH, 320
        )
        media_foundation.set.assert_any_call(
            cv2.CAP_PROP_FRAME_HEIGHT, 240
        )

    def test_discovery_preserves_active_camera_and_tests_other_indices(self) -> None:
        active = 1
        successful_capture = Mock()
        with patch(
            "friday_gestures.cameras.open_camera",
            side_effect=[
                (successful_capture, object(), "DirectShow"),
                None,
            ],
        ) as open_device:
            devices = discover_cameras(active_index=active, max_index=3)

        self.assertEqual(
            [(0, "DirectShow"), (1, "Active")],
            [(device.index, device.backend) for device in devices],
        )
        self.assertEqual([0, 2], [call.args[0] for call in open_device.call_args_list])
        successful_capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
