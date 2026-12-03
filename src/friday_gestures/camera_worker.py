from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from friday_gestures.audio import play_trigger_confirmation_sound
from friday_gestures.classifier import CustomGestureClassifier
from friday_gestures.features import FeatureVector, Landmark3D
from friday_gestures.performance import PERFORMANCE_PROFILES
from friday_gestures.recognition import RecognitionEngine, RecognitionFrame
from friday_gestures.storage import GestureSettings


@dataclass(frozen=True)
class PerformanceSnapshot:
    inference_count: int
    processing_ms: float
    camera_resolution: tuple[int, int] | None


class CameraWorker(QThread):
    actionRequested = Signal(str, str)
    statusMessage = Signal(str)
    errorOccurred = Signal(str)

    def __init__(
        self,
        camera_index: int,
        model_path: Path,
        settings: GestureSettings,
        classifier: CustomGestureClassifier,
        actions: dict[str, str],
        *,
        dataset_dirty: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.camera_index = camera_index
        self.model_path = model_path
        self.engine = RecognitionEngine(
            settings,
            classifier,
            actions,
            dataset_dirty=dataset_dirty,
        )
        self._stop_requested = threading.Event()
        self._lock = threading.Lock()
        self._preview_enabled = True
        self._latest_frame: QImage | None = None
        self._latest_state: RecognitionFrame | None = None
        self._camera_error: str | None = None
        self._inference_count = 0
        self._processing_ms = 0.0
        self._camera_resolution: tuple[int, int] | None = None

    def configure(
        self,
        settings: GestureSettings,
        classifier: CustomGestureClassifier,
        actions: dict[str, str],
        *,
        dataset_dirty: bool,
        armed: bool,
        reset_stabilizer: bool = False,
    ) -> None:
        self.engine.configure(
            settings,
            classifier,
            actions,
            dataset_dirty=dataset_dirty,
            armed=armed,
            reset_stabilizer=reset_stabilizer,
        )

    def set_preview_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._preview_enabled = enabled
            if not enabled:
                self._latest_frame = None

    def latest_features(self) -> FeatureVector | None:
        return self.engine.latest_features()

    def latest_snapshot(
        self,
    ) -> tuple[QImage | None, RecognitionFrame | None, str | None]:
        with self._lock:
            return self._latest_frame, self._latest_state, self._camera_error

    def performance_snapshot(self) -> PerformanceSnapshot:
        with self._lock:
            return PerformanceSnapshot(
                inference_count=self._inference_count,
                processing_ms=self._processing_ms,
                camera_resolution=self._camera_resolution,
            )

    def stop(self, timeout_ms: int = 5000) -> bool:
        self._stop_requested.set()
        if not self.isRunning():
            return True
        return self.wait(timeout_ms)

    def run(self) -> None:
        capture = cv2.VideoCapture(self.camera_index)
        landmarker = None
        if not capture.isOpened():
            capture.release()
            self.errorOccurred.emit(
                f"Could not open camera {self.camera_index}. Check that it is "
                "connected and not in use by another app."
            )
            return

        try:
            settings = self.engine.settings()
            profile = PERFORMANCE_PROFILES[settings.performance_mode]
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, profile.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, profile.height)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(self.model_path)
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.65,
                min_hand_presence_confidence=0.65,
                min_tracking_confidence=0.7,
            )
            landmarker = vision.HandLandmarker.create_from_options(options)

            applied_mode = settings.performance_mode
            next_frame_at = time.monotonic()
            next_preview_at = 0.0
            last_timestamp_ms = -1
            while not self._stop_requested.is_set():
                settings = self.engine.settings()
                profile = PERFORMANCE_PROFILES[settings.performance_mode]
                if settings.performance_mode != applied_mode:
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, profile.width)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, profile.height)
                    applied_mode = settings.performance_mode

                delay = next_frame_at - time.monotonic()
                if delay > 0 and self._stop_requested.wait(delay):
                    break
                frame_started_at = time.monotonic()
                next_frame_at = frame_started_at + 1.0 / profile.max_fps
                success, frame = capture.read()
                if not success:
                    with self._lock:
                        self._camera_error = "Camera read failed."
                    self._stop_requested.wait(0.03)
                    continue

                processing_started_at = time.perf_counter()
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )
                timestamp_ms = max(
                    time.monotonic_ns() // 1_000_000,
                    last_timestamp_ms + 1,
                )
                last_timestamp_ms = timestamp_ms
                result = landmarker.detect_for_video(image, timestamp_ms)
                landmarks = (
                    result.hand_landmarks[0]
                    if result.hand_landmarks
                    else None
                )
                handedness = None
                if result.handedness and result.handedness[0]:
                    handedness = result.handedness[0][0].category_name
                height, width = frame.shape[:2]
                state = self.engine.process(
                    landmarks,
                    width,
                    height,
                    handedness,
                )

                if state.trigger_confirmed:
                    try:
                        play_trigger_confirmation_sound()
                    except (OSError, RuntimeError) as error:
                        self.statusMessage.emit(
                            f"Could not play trigger confirmation sound: {error}"
                        )
                if state.message:
                    self.statusMessage.emit(state.message)
                if state.action_request is not None:
                    self.actionRequested.emit(*state.action_request)

                with self._lock:
                    preview_enabled = self._preview_enabled
                preview = None
                preview_time = time.monotonic()
                if preview_enabled and preview_time >= next_preview_at:
                    if landmarks:
                        self._draw_landmarks(frame, landmarks)
                    preview = self._to_qimage(frame)
                    next_preview_at = preview_time + 1.0 / 30.0
                processing_ms = (
                    time.perf_counter() - processing_started_at
                ) * 1000.0
                with self._lock:
                    self._latest_frame = preview
                    self._latest_state = state
                    self._camera_error = None
                    self._inference_count += 1
                    self._processing_ms = processing_ms
                    self._camera_resolution = (width, height)
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            self.errorOccurred.emit(f"Camera processing failed: {error}")
        finally:
            capture.release()
            if landmarker is not None:
                landmarker.close()

    @staticmethod
    def _to_qimage(frame) -> QImage:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb_frame.shape[:2]
        return QImage(
            rgb_frame.data,
            width,
            height,
            rgb_frame.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()

    @staticmethod
    def _draw_landmarks(
        frame,
        landmarks: Sequence[Landmark3D],
    ) -> None:
        height, width = frame.shape[:2]
        z_values = [point.z for point in landmarks]
        z_min = min(z_values)
        z_span = max(z_values) - z_min or 1.0
        points = [
            (round(point.x * width), round(point.y * height))
            for point in landmarks
        ]
        for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(
                frame,
                points[connection.start],
                points[connection.end],
                (100, 77, 73),
                2,
            )
        for point, position in zip(landmarks, points):
            depth = max(0.0, min(1.0, (point.z - z_min) / z_span))
            color = (
                round(244 * depth + 127 * (1.0 - depth)),
                round(173 * depth + 169 * (1.0 - depth)),
                round(138 * depth + 245 * (1.0 - depth)),
            )
            cv2.circle(frame, position, 4, color, -1)
