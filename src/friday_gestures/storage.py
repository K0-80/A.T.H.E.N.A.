from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from friday_gestures.features import FEATURE_COUNT, FeatureVector
from friday_gestures.paths import user_data_dir
from friday_gestures.performance import (
    DEFAULT_PERFORMANCE_MODE,
    PERFORMANCE_PROFILES,
)


OTHER_GESTURE = "Other / unknown"
DEFAULT_MAX_DISTANCE = 0.25
DEFAULT_MIN_CLASS_MARGIN = 0.01
DEFAULT_NEIGHBORS_PER_CLASS = 5
DEFAULT_TRIGGER_TIMEOUT_SECONDS = 1.0
DEFAULT_PLAY_CONFIRM_SOUND = True
DEFAULT_PAUSE_BACKGROUND_UI_UPDATES = True


@dataclass(frozen=True)
class GestureSample:
    label: str
    features: FeatureVector


@dataclass
class GestureDataset:
    labels: list[str]
    samples: list[GestureSample]


@dataclass(frozen=True)
class GestureSettings:
    max_distance: float = DEFAULT_MAX_DISTANCE
    min_class_margin: float = DEFAULT_MIN_CLASS_MARGIN
    neighbors_per_class: int = DEFAULT_NEIGHBORS_PER_CLASS
    trigger_timeout_seconds: float = DEFAULT_TRIGGER_TIMEOUT_SECONDS
    play_confirm_sound: bool = DEFAULT_PLAY_CONFIRM_SOUND
    trigger_label: str | None = None
    performance_mode: str = DEFAULT_PERFORMANCE_MODE
    pause_background_ui_updates: bool = DEFAULT_PAUSE_BACKGROUND_UI_UPDATES
    camera_index: int = 0


class UserDataStore:
    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or user_data_dir()
        self.dataset_path = self.data_dir / "gesture-data.json"
        self.actions_path = self.data_dir / "actions.json"
        self.settings_path = self.data_dir / "settings.json"

    def load_dataset(self) -> GestureDataset:
        data = self._read_json(self.dataset_path)
        if data is None:
            return GestureDataset(labels=[OTHER_GESTURE], samples=[])
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError(f"Unsupported gesture dataset format: {self.dataset_path}")

        labels = data.get("labels")
        raw_samples = data.get("samples")
        if (
            not isinstance(labels, list)
            or not all(isinstance(label, str) and label.strip() for label in labels)
            or not isinstance(raw_samples, list)
            or len({label.casefold() for label in labels}) != len(labels)
        ):
            raise ValueError(f"Invalid gesture dataset: {self.dataset_path}")

        samples = []
        for raw_sample in raw_samples:
            if not isinstance(raw_sample, dict):
                raise ValueError(f"Invalid sample in {self.dataset_path}")
            label = raw_sample.get("label")
            raw_features = raw_sample.get("features")
            if (
                not isinstance(label, str)
                or label not in labels
                or not isinstance(raw_features, list)
                or len(raw_features) != FEATURE_COUNT
            ):
                raise ValueError(f"Invalid sample in {self.dataset_path}")
            features = tuple(float(value) for value in raw_features)
            if not all(math.isfinite(value) for value in features):
                raise ValueError(f"Non-finite feature in {self.dataset_path}")
            samples.append(GestureSample(label=label, features=features))

        if not any(label.casefold() == OTHER_GESTURE.casefold() for label in labels):
            labels.append(OTHER_GESTURE)
        return GestureDataset(labels=labels, samples=samples)

    def save_dataset(self, dataset: GestureDataset) -> None:
        labels = [label.strip() for label in dataset.labels]
        if (
            not labels
            or any(not label for label in labels)
            or len({label.casefold() for label in labels}) != len(labels)
        ):
            raise ValueError("Gesture labels must be non-empty and unique")
        if not any(label.casefold() == OTHER_GESTURE.casefold() for label in labels):
            labels.append(OTHER_GESTURE)
        for sample in dataset.samples:
            if sample.label not in labels or len(sample.features) != FEATURE_COUNT:
                raise ValueError(f"Invalid sample for gesture {sample.label!r}")
            if not all(math.isfinite(value) for value in sample.features):
                raise ValueError(f"Non-finite feature for gesture {sample.label!r}")
        payload = {
            "version": 1,
            "labels": labels,
            "samples": [
                {"label": sample.label, "features": list(sample.features)}
                for sample in dataset.samples
            ],
        }
        self._write_json(self.dataset_path, payload)

    def load_actions(self) -> dict[str, str]:
        data = self._read_json(self.actions_path)
        if data is None:
            return {}
        if (
            not isinstance(data, dict)
            or data.get("version") != 1
            or not isinstance(data.get("actions"), dict)
        ):
            raise ValueError(f"Invalid action mappings: {self.actions_path}")
        actions = data["actions"]
        if not all(
            isinstance(label, str)
            and isinstance(command, str)
            for label, command in actions.items()
        ):
            raise ValueError(f"Invalid action mappings: {self.actions_path}")
        return actions

    def save_actions(self, actions: dict[str, str]) -> None:
        self._write_json(
            self.actions_path,
            {"version": 1, "actions": actions},
        )

    def load_settings(self) -> GestureSettings:
        data = self._read_json(self.settings_path)
        if data is None:
            return GestureSettings()
        if (
            not isinstance(data, dict)
            or data.get("version") != 1
        ):
            raise ValueError(f"Invalid gesture settings: {self.settings_path}")

        trigger_label = data.get("trigger_label")
        if trigger_label is not None and (
            not isinstance(trigger_label, str) or not trigger_label.strip()
        ):
            raise ValueError(f"Invalid trigger gesture setting: {self.settings_path}")

        max_distance = self._positive_float(data, "max_distance", DEFAULT_MAX_DISTANCE)
        min_class_margin = self._bounded_float(
            data, "min_class_margin", DEFAULT_MIN_CLASS_MARGIN, 0.0, 1.0
        )
        neighbors_per_class = data.get(
            "neighbors_per_class", DEFAULT_NEIGHBORS_PER_CLASS
        )
        if (
            not isinstance(neighbors_per_class, int)
            or isinstance(neighbors_per_class, bool)
            or neighbors_per_class < 1
        ):
            raise ValueError(
                f"Invalid neighbors_per_class setting: {self.settings_path}"
            )
        trigger_timeout_seconds = self._positive_float(
            data, "trigger_timeout_seconds", DEFAULT_TRIGGER_TIMEOUT_SECONDS
        )
        play_confirm_sound = data.get(
            "play_confirm_sound", DEFAULT_PLAY_CONFIRM_SOUND
        )
        if not isinstance(play_confirm_sound, bool):
            raise ValueError(
                f"Invalid play_confirm_sound setting: {self.settings_path}"
            )
        performance_mode = data.get(
            "performance_mode", DEFAULT_PERFORMANCE_MODE
        )
        if (
            not isinstance(performance_mode, str)
            or performance_mode not in PERFORMANCE_PROFILES
        ):
            raise ValueError(
                f"Invalid performance_mode setting: {self.settings_path}"
            )
        pause_background_ui_updates = data.get(
            "pause_background_ui_updates",
            DEFAULT_PAUSE_BACKGROUND_UI_UPDATES,
        )
        if not isinstance(pause_background_ui_updates, bool):
            raise ValueError(
                "Invalid pause_background_ui_updates setting: "
                f"{self.settings_path}"
            )
        camera_index = data.get("camera_index", 0)
        if (
            not isinstance(camera_index, int)
            or isinstance(camera_index, bool)
            or camera_index < 0
        ):
            raise ValueError(f"Invalid camera_index setting: {self.settings_path}")

        return GestureSettings(
            max_distance=max_distance,
            min_class_margin=min_class_margin,
            neighbors_per_class=neighbors_per_class,
            trigger_timeout_seconds=trigger_timeout_seconds,
            play_confirm_sound=play_confirm_sound,
            trigger_label=trigger_label,
            performance_mode=performance_mode,
            pause_background_ui_updates=pause_background_ui_updates,
            camera_index=camera_index,
        )

    def save_settings(self, settings: GestureSettings) -> None:
        self._validate_settings(settings)
        self._write_json(
            self.settings_path,
            {
                "version": 1,
                "trigger_label": settings.trigger_label,
                "max_distance": settings.max_distance,
                "min_class_margin": settings.min_class_margin,
                "neighbors_per_class": settings.neighbors_per_class,
                "trigger_timeout_seconds": settings.trigger_timeout_seconds,
                "play_confirm_sound": settings.play_confirm_sound,
                "performance_mode": settings.performance_mode,
                "pause_background_ui_updates": settings.pause_background_ui_updates,
                "camera_index": settings.camera_index,
            },
        )

    def load_trigger_label(self) -> str | None:
        return self.load_settings().trigger_label

    def save_trigger_label(self, label: str | None) -> None:
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError("Trigger gesture label must be non-empty or None")
        settings = self.load_settings()
        self.save_settings(
            GestureSettings(
                max_distance=settings.max_distance,
                min_class_margin=settings.min_class_margin,
                neighbors_per_class=settings.neighbors_per_class,
                trigger_timeout_seconds=settings.trigger_timeout_seconds,
                play_confirm_sound=settings.play_confirm_sound,
                trigger_label=label,
                performance_mode=settings.performance_mode,
                pause_background_ui_updates=settings.pause_background_ui_updates,
                camera_index=settings.camera_index,
            )
        )

    def _validate_settings(self, settings: GestureSettings) -> None:
        if (
            not self._is_finite_number(settings.max_distance)
            or settings.max_distance <= 0.0
        ):
            raise ValueError("max_distance must be greater than zero")
        if (
            not self._is_finite_number(settings.min_class_margin)
            or not 0.0 <= settings.min_class_margin <= 1.0
        ):
            raise ValueError("min_class_margin must be between 0 and 1")
        if (
            not isinstance(settings.neighbors_per_class, int)
            or isinstance(settings.neighbors_per_class, bool)
            or settings.neighbors_per_class < 1
        ):
            raise ValueError("neighbors_per_class must be at least one")
        if (
            not self._is_finite_number(settings.trigger_timeout_seconds)
            or settings.trigger_timeout_seconds <= 0.0
        ):
            raise ValueError("trigger_timeout_seconds must be greater than zero")
        if not isinstance(settings.play_confirm_sound, bool):
            raise ValueError("play_confirm_sound must be a boolean")
        if (
            not isinstance(settings.performance_mode, str)
            or settings.performance_mode not in PERFORMANCE_PROFILES
        ):
            raise ValueError("performance_mode must be a supported profile")
        if not isinstance(settings.pause_background_ui_updates, bool):
            raise ValueError("pause_background_ui_updates must be a boolean")
        if (
            not isinstance(settings.camera_index, int)
            or isinstance(settings.camera_index, bool)
            or settings.camera_index < 0
        ):
            raise ValueError("camera_index must be a non-negative integer")
        if settings.trigger_label is not None and (
            not isinstance(settings.trigger_label, str)
            or not settings.trigger_label.strip()
        ):
            raise ValueError("trigger_label must be non-empty or None")

    def _positive_float(self, data: dict[str, Any], key: str, default: float) -> float:
        value = data.get(key, default)
        if (
            not self._is_finite_number(value)
            or value <= 0.0
        ):
            raise ValueError(f"Invalid {key} setting: {self.settings_path}")
        return float(value)

    def _bounded_float(
        self,
        data: dict[str, Any],
        key: str,
        default: float,
        minimum: float,
        maximum: float,
    ) -> float:
        value = data.get(key, default)
        if (
            not self._is_finite_number(value)
            or not minimum <= value <= maximum
        ):
            raise ValueError(f"Invalid {key} setting: {self.settings_path}")
        return float(value)

    @staticmethod
    def _is_finite_number(value: object) -> bool:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
        try:
            return math.isfinite(value)
        except OverflowError:
            return False

    @staticmethod
    def _read_json(path: Path) -> Any:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Could not parse local data file: {path}") from error

    def _write_json(self, path: Path, payload: Any) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.data_dir,
                prefix=f".{path.stem}-",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(payload, temporary_file, ensure_ascii=False, indent=2)
                temporary_file.write("\n")
            os.replace(temporary_path, path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
