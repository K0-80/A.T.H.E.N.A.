import math
import unittest
from dataclasses import dataclass

from friday_gestures.features import FEATURE_COUNT, normalize_landmarks


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    z: float


def sample_hand() -> list[tuple[float, float, float]]:
    points = [(300 + index, 340 - index * 2, index * 0.5) for index in range(21)]
    points[0] = (320, 400, 0)
    points[5] = (260, 280, -5)
    points[9] = (320, 240, 0)
    points[17] = (390, 300, 5)
    return points


def as_landmarks(
    points: list[tuple[float, float, float]],
    width: int = 640,
    height: int = 480,
) -> list[Point]:
    return [
        Point(x / width, y / height, z / width)
        for x, y, z in points
    ]


class LandmarkFeatureTests(unittest.TestCase):
    def test_extracts_a_fixed_length_3d_pose(self) -> None:
        features = normalize_landmarks(as_landmarks(sample_hand()), 640, 480, "Right")
        self.assertIsNotNone(features)
        self.assertEqual(FEATURE_COUNT, len(features))

    def test_normalizes_hand_scale_and_camera_translation(self) -> None:
        original = sample_hand()
        moved_and_scaled = [
            (400 + (x - 320) * 1.4, 240 + (y - 240) * 1.4, 7 + z * 1.4)
            for x, y, z in original
        ]
        first = normalize_landmarks(as_landmarks(original), 640, 480, "Right")
        second = normalize_landmarks(
            as_landmarks(moved_and_scaled), 640, 480, "Right"
        )
        for left, right in zip(first, second):
            self.assertAlmostEqual(left, right, places=6)

    def test_normalizes_hand_rotation_in_3d(self) -> None:
        original = sample_hand()
        angle = math.radians(35)
        rotated = []
        for x, y, z in original:
            relative_y = y - 240
            relative_z = z
            rotated_y = math.cos(angle) * relative_y - math.sin(angle) * relative_z
            rotated_z = math.sin(angle) * relative_y + math.cos(angle) * relative_z
            rotated.append((x, 240 + rotated_y, rotated_z))

        first = normalize_landmarks(as_landmarks(original), 640, 480, "Right")
        second = normalize_landmarks(as_landmarks(rotated), 640, 480, "Right")
        for left, right in zip(first, second):
            self.assertAlmostEqual(left, right, places=6)

    def test_canonicalizes_mirrored_handedness(self) -> None:
        original = sample_hand()
        mirrored = [(640 - x, y, z) for x, y, z in original]
        first = normalize_landmarks(as_landmarks(original), 640, 480, "Right")
        second = normalize_landmarks(as_landmarks(mirrored), 640, 480, "Left")
        for left, right in zip(first, second):
            self.assertAlmostEqual(left, right, places=6)


if __name__ == "__main__":
    unittest.main()
