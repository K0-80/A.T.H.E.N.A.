from __future__ import annotations

from math import acos, degrees, hypot
from typing import Protocol, Sequence


class Landmark(Protocol):
    x: float
    y: float


Point = Landmark | tuple[float, float]

UNKNOWN = "unknown"
NO_HAND = "no hand"


def _xy(point: Point) -> tuple[float, float]:
    if isinstance(point, tuple):
        return float(point[0]), float(point[1])
    return float(point.x), float(point.y)


def _distance(a: Point, b: Point) -> float:
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return hypot(ax - bx, ay - by)


def _joint_angle(a: Point, joint: Point, c: Point) -> float:
    ax, ay = _xy(a)
    jx, jy = _xy(joint)
    cx, cy = _xy(c)
    first = (ax - jx, ay - jy)
    second = (cx - jx, cy - jy)
    lengths = hypot(*first) * hypot(*second)
    if lengths == 0:
        return 0.0
    cosine = (first[0] * second[0] + first[1] * second[1]) / lengths
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def _finger_state(angle: float, *, thumb: bool = False) -> str:
    if angle >= (145 if thumb else 155):
        return "extended"
    if angle <= (120 if thumb else 130):
        return "curled"
    return "ambiguous"


def classify_landmarks(landmarks: Sequence[Point]) -> str:
    """Classify a 21-point MediaPipe hand, conservatively returning unknown."""
    if len(landmarks) != 21:
        raise ValueError(f"Expected 21 hand landmarks, received {len(landmarks)}")

    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    palm_length = _distance(wrist, middle_mcp)
    if palm_length < 0.04:
        return UNKNOWN

    thumb_state = _finger_state(
        _joint_angle(landmarks[2], landmarks[3], landmarks[4]), thumb=True
    )
    finger_chains = ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19))
    finger_states = tuple(
        _finger_state(_joint_angle(landmarks[mcp], landmarks[pip], landmarks[dip]))
        for mcp, pip, dip in finger_chains
    )
    thumb_tip = landmarks[4]
    thumb_tucked = _distance(thumb_tip, middle_mcp) <= palm_length * 0.55

    if all(state == "curled" for state in finger_states) and thumb_state == "extended":
        thumb_base_x, thumb_base_y = _xy(landmarks[2])
        thumb_tip_x, thumb_tip_y = _xy(thumb_tip)
        dx = thumb_tip_x - thumb_base_x
        dy = thumb_tip_y - thumb_base_y
        thumb_length = hypot(dx, dy)
        if thumb_length >= palm_length * 0.35 and abs(dx) <= thumb_length * 0.4:
            if dy < -palm_length * 0.25:
                return "thumbs up"
            if dy > palm_length * 0.25:
                return "thumbs down"

    if (
        all(state == "extended" for state in finger_states)
        and thumb_state == "extended"
        and not thumb_tucked
    ):
        return "open palm"

    if all(state == "curled" for state in finger_states) and thumb_tucked:
        return "fist"

    index, middle, ring, pinky = finger_states
    if (
        index == "extended"
        and middle == "extended"
        and ring == "curled"
        and pinky == "curled"
        and thumb_tucked
    ):
        return "peace"

    if (
        index == "extended"
        and middle == "curled"
        and ring == "curled"
        and pinky == "curled"
        and thumb_tucked
    ):
        return "pointing"

    return UNKNOWN
