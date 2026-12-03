from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Sequence

from friday_gestures.classifier import (
    UNKNOWN,
    CustomGestureClassifier,
    GesturePrediction,
)
from friday_gestures.features import (
    FeatureVector,
    Landmark3D,
    normalize_landmarks,
)
from friday_gestures.stability import GestureStabilizer, GestureTriggerWindow
from friday_gestures.storage import GestureSample, GestureSettings


@dataclass(frozen=True)
class RecognitionFrame:
    candidate: str
    prediction: GesturePrediction | None
    status: str
    trigger_status: str
    features: FeatureVector | None
    trigger_confirmed: bool = False
    action_request: tuple[str, str] | None = None
    message: str | None = None


class RecognitionEngine:
    def __init__(
        self,
        settings: GestureSettings,
        classifier: CustomGestureClassifier,
        actions: dict[str, str],
        *,
        dataset_dirty: bool = False,
        armed: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self._settings = settings
        self._classifier = classifier
        self._actions = dict(actions)
        self._dataset_dirty = dataset_dirty
        self._armed = armed
        self._reset_stabilizer = False
        self._reset_trigger_window = False
        self._latest_features: FeatureVector | None = None
        self._stabilizer = GestureStabilizer(required_frames=5)
        self._trigger_window = GestureTriggerWindow(
            duration_seconds=settings.trigger_timeout_seconds
        )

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
        with self._lock:
            previous_settings = self._settings
            if (
                classifier is not self._classifier
                or dataset_dirty != self._dataset_dirty
                or settings.max_distance != previous_settings.max_distance
                or settings.min_class_margin != previous_settings.min_class_margin
                or settings.neighbors_per_class
                != previous_settings.neighbors_per_class
                or reset_stabilizer
            ):
                self._reset_stabilizer = True
            if (
                settings.trigger_label != previous_settings.trigger_label
                or settings.trigger_timeout_seconds
                != previous_settings.trigger_timeout_seconds
                or reset_stabilizer
            ):
                self._reset_trigger_window = True

            self._settings = settings
            self._classifier = classifier
            self._actions = dict(actions)
            self._dataset_dirty = dataset_dirty
            self._armed = armed

    def latest_features(self) -> FeatureVector | None:
        with self._lock:
            return self._latest_features

    def settings(self) -> GestureSettings:
        with self._lock:
            return self._settings

    def process(
        self,
        landmarks: Sequence[Landmark3D] | None,
        width: int,
        height: int,
        handedness: str | None = None,
        now: float | None = None,
    ) -> RecognitionFrame:
        with self._lock:
            settings = self._settings
            classifier = self._classifier
            actions = self._actions
            dataset_dirty = self._dataset_dirty
            armed = self._armed
            reset_stabilizer = self._reset_stabilizer
            reset_trigger_window = self._reset_trigger_window
            self._reset_stabilizer = False
            self._reset_trigger_window = False

        if reset_stabilizer:
            self._stabilizer = GestureStabilizer(required_frames=5)
        if reset_trigger_window:
            self._trigger_window = GestureTriggerWindow(
                duration_seconds=settings.trigger_timeout_seconds
            )

        prediction: GesturePrediction | None = None
        features: FeatureVector | None = None
        if landmarks:
            features = normalize_landmarks(
                landmarks,
                width,
                height,
                handedness,
            )
            if classifier.trained and not dataset_dirty:
                prediction = classifier.predict(features)
                candidate = prediction.label
            else:
                candidate = UNKNOWN
            if dataset_dirty:
                status = "Dataset changed; train to resume."
            elif prediction is not None:
                status = "Recognizing gestures."
            else:
                status = "Train at least two gesture classes."
        else:
            candidate = "no hand"
            status = "No hand landmarks detected."

        with self._lock:
            self._latest_features = features

        trigger_confirmed = False
        action_request = None
        message = None
        confirmed = self._stabilizer.update(candidate)
        if confirmed is not None and confirmed not in {UNKNOWN, "no hand"}:
            current_time = time.monotonic() if now is None else now
            if settings.trigger_label is None:
                action_label = confirmed
            elif confirmed == settings.trigger_label:
                self._trigger_window.activate(current_time)
                trigger_confirmed = settings.play_confirm_sound
                message = (
                    "Trigger recognized. Do an action gesture within "
                    f"{settings.trigger_timeout_seconds:g} seconds."
                )
                action_label = None
            elif self._trigger_window.consume(current_time):
                action_label = confirmed
            else:
                action_label = None

            if action_label is not None:
                command = actions.get(action_label)
                if dataset_dirty:
                    message = "Action skipped: train the changed dataset first."
                elif not command:
                    message = f"No PowerShell command mapped to {action_label!r}."
                elif not armed:
                    message = (
                        f"Action for {action_label!r} skipped: commands are disarmed."
                    )
                else:
                    action_request = (action_label, command)

        current_time = time.monotonic() if now is None else now
        if settings.trigger_label is None:
            trigger_status = "No trigger — action gestures run directly."
        else:
            remaining = self._trigger_window.remaining(current_time)
            if remaining > 0.0:
                trigger_status = f"Ready — {remaining:.1f}s"
            else:
                trigger_status = f"Waiting for {settings.trigger_label!r}"

        return RecognitionFrame(
            candidate=candidate,
            prediction=prediction,
            status=status,
            trigger_status=trigger_status,
            features=features,
            trigger_confirmed=trigger_confirmed,
            action_request=action_request,
            message=message,
        )
