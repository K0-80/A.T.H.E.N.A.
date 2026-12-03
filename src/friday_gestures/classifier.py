from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Sequence

from friday_gestures.features import FEATURE_COUNT, FeatureVector
from friday_gestures.storage import (
    DEFAULT_MAX_DISTANCE,
    DEFAULT_MIN_CLASS_MARGIN,
    DEFAULT_NEIGHBORS_PER_CLASS,
    GestureSample,
    OTHER_GESTURE,
)


UNKNOWN = "unknown"
MAX_DISTANCE = DEFAULT_MAX_DISTANCE
MIN_CLASS_MARGIN = DEFAULT_MIN_CLASS_MARGIN
NEIGHBORS_PER_CLASS = DEFAULT_NEIGHBORS_PER_CLASS


@dataclass(frozen=True)
class GesturePrediction:
    label: str
    similarity: float
    distance: float | None
    nearest_label: str | None
    runner_up_label: str | None
    class_margin: float
    rejection_reason: str | None


def _is_rejection_class(label: str) -> bool:
    return label.strip().casefold() in {
        "none",
        "other",
        OTHER_GESTURE.casefold(),
        "other/unknown",
        "unknown",
        "no gesture",
    }


def _distance(left: FeatureVector, right: FeatureVector) -> float:
    return sqrt(sum((a - b) ** 2 for a, b in zip(left, right)) / FEATURE_COUNT)


class CustomGestureClassifier:
    def __init__(
        self,
        samples: Sequence[GestureSample],
        *,
        max_distance: float = MAX_DISTANCE,
        min_class_margin: float = MIN_CLASS_MARGIN,
        neighbors_per_class: int = NEIGHBORS_PER_CLASS,
    ) -> None:
        if (
            not isinstance(max_distance, (int, float))
            or isinstance(max_distance, bool)
            or not isfinite(max_distance)
            or max_distance <= 0.0
        ):
            raise ValueError("max_distance must be greater than zero")
        if (
            not isinstance(min_class_margin, (int, float))
            or isinstance(min_class_margin, bool)
            or not isfinite(min_class_margin)
            or not 0.0 <= min_class_margin <= 1.0
        ):
            raise ValueError("min_class_margin must be between 0 and 1")
        if (
            not isinstance(neighbors_per_class, int)
            or isinstance(neighbors_per_class, bool)
            or neighbors_per_class < 1
        ):
            raise ValueError("neighbors_per_class must be at least one")
        self.max_distance = max_distance
        self.min_class_margin = min_class_margin
        self.neighbors_per_class = neighbors_per_class
        self._samples: dict[str, list[FeatureVector]] = {}
        for sample in samples:
            if not sample.label.strip():
                raise ValueError("Gesture sample labels cannot be empty")
            if len(sample.features) != FEATURE_COUNT or not all(
                isfinite(value) for value in sample.features
            ):
                raise ValueError(f"Invalid landmark features for gesture {sample.label!r}")
            self._samples.setdefault(sample.label, []).append(sample.features)
        self.trained = len(self._samples) >= 2

    @property
    def sample_counts(self) -> dict[str, int]:
        return {label: len(features) for label, features in self._samples.items()}

    def predict(self, features: FeatureVector | None) -> GesturePrediction:
        if features is None:
            return GesturePrediction(
                UNKNOWN, 0.0, None, None, None, 0.0, "hand landmarks unavailable"
            )
        if len(features) != FEATURE_COUNT or not all(isfinite(value) for value in features):
            raise ValueError(f"Expected {FEATURE_COUNT} finite landmark features")
        if not self.trained:
            return GesturePrediction(
                UNKNOWN, 0.0, None, None, None, 0.0, "train at least two gesture classes"
            )

        per_class: dict[str, list[float]] = {}
        for label, examples in self._samples.items():
            per_class[label] = sorted(_distance(features, example) for example in examples)

        class_votes = {}
        for label, distances in per_class.items():
            nearest = distances[:self.neighbors_per_class]
            class_votes[label] = sum(1.0 / (distance + 0.05) for distance in nearest)
        total_vote = sum(class_votes.values())
        class_scores = {
            label: score / total_vote for label, score in class_votes.items()
        }
        ranked = sorted(class_scores.items(), key=lambda item: item[1], reverse=True)
        nearest_label, nearest_score = ranked[0]
        runner_up_label, runner_up_score = ranked[1]
        nearest_distance = per_class[nearest_label][0]
        class_margin = nearest_score - runner_up_score
        similarity = max(0.0, 1.0 - nearest_distance / self.max_distance)

        rejection_reason = None
        if _is_rejection_class(nearest_label):
            rejection_reason = "closest match is the Other / unknown class"
        elif nearest_distance > self.max_distance:
            rejection_reason = f"nearest example is farther than {self.max_distance:.2f}"
        elif class_margin < self.min_class_margin:
            rejection_reason = (
                f"class margin below {self.min_class_margin:.0%} threshold"
            )

        return GesturePrediction(
            label=UNKNOWN if rejection_reason else nearest_label,
            similarity=similarity,
            distance=nearest_distance,
            nearest_label=nearest_label,
            runner_up_label=runner_up_label,
            class_margin=class_margin,
            rejection_reason=rejection_reason,
        )


def format_prediction(prediction: GesturePrediction) -> str:
    if prediction.distance is None:
        return f"Gesture: {UNKNOWN} | reason={prediction.rejection_reason}"

    details = [
        f"Gesture: {prediction.label}",
        f"match={prediction.similarity:.1%}",
        f"distance={prediction.distance:.3f}",
    ]
    if prediction.nearest_label is not None:
        details.append(f"nearest={prediction.nearest_label}")
    if prediction.runner_up_label is not None:
        details.append(f"runner-up={prediction.runner_up_label}")
        details.append(f"class-margin={prediction.class_margin:.1%}")
    if prediction.rejection_reason is not None:
        details.append(f"reason={prediction.rejection_reason}")
    return " | ".join(details)
