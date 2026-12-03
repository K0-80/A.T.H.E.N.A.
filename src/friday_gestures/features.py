from __future__ import annotations

from math import isfinite, sqrt
from typing import Protocol, Sequence


class Landmark3D(Protocol):
    x: float
    y: float
    z: float


FeatureVector = tuple[float, ...]
LANDMARK_COUNT = 21
FEATURE_COUNT = LANDMARK_COUNT * 3


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _subtract(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _scale(
    vector: tuple[float, float, float], factor: float
) -> tuple[float, float, float]:
    return vector[0] * factor, vector[1] * factor, vector[2] * factor


def _normalize(
    vector: tuple[float, float, float],
) -> tuple[float, float, float] | None:
    length = sqrt(_dot(vector, vector))
    if length < 1e-8:
        return None
    return _scale(vector, 1.0 / length)


def _cross(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def normalize_landmarks(
    landmarks: Sequence[Landmark3D],
    width: int,
    height: int,
    handedness: str | None = None,
) -> FeatureVector | None:
    """Convert 21 camera-space points into a scale/rotation-normalized hand pose."""
    if len(landmarks) != LANDMARK_COUNT:
        raise ValueError(f"Expected {LANDMARK_COUNT} landmarks, received {len(landmarks)}")
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive")

    points = []
    for landmark in landmarks:
        point = (
            float(landmark.x) * width,
            float(landmark.y) * height,
            float(landmark.z) * width,
        )
        if not all(isfinite(coordinate) for coordinate in point):
            return None
        points.append(point)

    origin = points[0]
    palm_vector = _subtract(points[9], origin)
    palm_scale = sqrt(_dot(palm_vector, palm_vector))
    if palm_scale < 1.0:
        return None

    axis_y = _normalize(palm_vector)
    if axis_y is None:
        return None

    across_palm = _subtract(points[17], points[5])
    across_palm = _subtract(
        across_palm, _scale(axis_y, _dot(across_palm, axis_y))
    )
    axis_x = _normalize(across_palm)
    if axis_x is None:
        return None

    axis_z = _normalize(_cross(axis_x, axis_y))
    if axis_z is None:
        return None
    if handedness and handedness.casefold() == "left":
        axis_z = _scale(axis_z, -1.0)

    features = []
    for point in points:
        relative = _scale(_subtract(point, origin), 1.0 / palm_scale)
        features.extend(
            (_dot(relative, axis_x), _dot(relative, axis_y), _dot(relative, axis_z))
        )
    return tuple(features)
