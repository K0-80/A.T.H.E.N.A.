from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from friday_gestures.classifier import Landmark, NO_HAND, classify_landmarks
from friday_gestures.models import ensure_model_path
from friday_gestures.stability import GestureStabilizer


def run(camera_index: int = 0, preview: bool = True) -> None:
    print("Preparing the hand model (first run downloads it)...", flush=True)
    model_path = ensure_model_path()
    capture = cv2.VideoCapture(camera_index)
    landmarker = None
    try:
        if not capture.isOpened():
            raise RuntimeError(
                f"Could not open camera {camera_index}. Check that it is connected "
                "and not in use by another app."
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.65,
            min_tracking_confidence=0.7,
        )
        landmarker = vision.HandLandmarker.create_from_options(options)
        stabilizer = GestureStabilizer(required_frames=5)

        print("Camera ready. Hold a gesture steady; press q or Esc to quit.")
        last_timestamp_ms = -1
        while True:
            success, frame = capture.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera.")

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = max(time.monotonic_ns() // 1_000_000, last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            results = landmarker.detect_for_video(image, timestamp_ms)
            detected_hands = results.hand_landmarks or []
            if detected_hands:
                candidate = classify_landmarks(detected_hands[0])
            else:
                candidate = NO_HAND

            confirmed = stabilizer.update(candidate)
            if confirmed is not None:
                print(f"Gesture: {confirmed}", flush=True)

            if preview:
                for hand_landmarks in detected_hands:
                    _draw_landmarks(frame, hand_landmarks)
                cv2.imshow("F.R.I.D.A.Y. gestures", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        if landmarker is not None:
            landmarker.close()
        capture.release()
        if preview:
            cv2.destroyAllWindows()


def _draw_landmarks(
    frame: cv2.typing.MatLike, landmarks: Sequence[Landmark]
) -> None:
    height, width = frame.shape[:2]
    points = [
        (round(point.x * width), round(point.y * height))
        for point in landmarks
    ]
    for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(frame, points[connection.start], points[connection.end], (0, 220, 0), 2)
    for point in points:
        cv2.circle(frame, point, 3, (0, 80, 255), -1)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Recognize a small set of hand gestures from a local webcam."
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="camera device index (default: 0)",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="disable the camera preview window",
    )
    args = parser.parse_args()

    try:
        run(camera_index=args.camera_index, preview=not args.no_preview)
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
