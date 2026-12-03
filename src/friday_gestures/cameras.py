from __future__ import annotations

import time
from dataclasses import dataclass

import cv2


CAMERA_BACKENDS = (
    ("DirectShow", cv2.CAP_DSHOW),
    ("Media Foundation", cv2.CAP_MSMF),
    ("Automatic", cv2.CAP_ANY),
)
MAX_CAMERA_INDEX = 10


@dataclass(frozen=True)
class CameraDevice:
    index: int
    backend: str

    @property
    def label(self) -> str:
        return f"Camera {self.index} ({self.backend})"


def open_camera(
    index: int,
    width: int = 640,
    height: int = 480,
) -> tuple[cv2.VideoCapture, object, str] | None:
    for backend_name, backend_id in CAMERA_BACKENDS:
        capture = None
        try:
            capture = cv2.VideoCapture(index, backend_id)
            if not capture.isOpened():
                capture.release()
                continue

            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(3):
                success, frame = capture.read()
                if success and frame is not None:
                    return capture, frame, backend_name
                time.sleep(0.05)
        except cv2.error:
            pass
        if capture is not None:
            capture.release()
    return None


def discover_cameras(
    *,
    active_index: int | None = None,
    max_index: int = MAX_CAMERA_INDEX,
) -> list[CameraDevice]:
    devices = []
    for index in range(max_index):
        if index == active_index:
            devices.append(CameraDevice(index, "Active"))
            continue
        opened = open_camera(index)
        if opened is None:
            continue
        capture, _frame, backend_name = opened
        capture.release()
        devices.append(CameraDevice(index, backend_name))
    return devices
