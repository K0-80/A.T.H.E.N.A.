import unittest
from typing import AbstractSet

from friday_gestures.classifier import UNKNOWN, classify_landmarks


def make_hand(
    extended: AbstractSet[str] = frozenset(),
    thumb: str = "tucked",
) -> list[tuple[float, float]]:
    points = [(0.5, 0.7)] * 21
    points[0] = (0.5, 0.8)
    points[1] = (0.4, 0.7)
    points[2] = (0.38, 0.63)
    points[3] = (0.42, 0.58)
    points[4] = (0.46, 0.56)

    chains = {
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }
    for offset, (name, (mcp, pip, dip, tip)) in enumerate(chains.items()):
        x = 0.36 + offset * 0.09
        points[mcp] = (x, 0.58)
        if name in extended:
            points[pip] = (x, 0.48)
            points[dip] = (x, 0.38)
            points[tip] = (x, 0.28)
        else:
            points[pip] = (x, 0.48)
            points[dip] = (x + 0.09, 0.48)
            points[tip] = (x + 0.09, 0.57)

    if thumb == "up":
        points[2], points[3], points[4] = (
            (0.39, 0.64),
            (0.39, 0.52),
            (0.39, 0.40),
        )
    elif thumb == "down":
        points[2], points[3], points[4] = (
            (0.39, 0.46),
            (0.39, 0.58),
            (0.39, 0.70),
        )
    elif thumb == "open":
        points[2], points[3], points[4] = (
            (0.39, 0.62),
            (0.29, 0.57),
            (0.19, 0.52),
        )
    return points


class ClassifierTests(unittest.TestCase):
    def test_recognizes_supported_static_gestures(self) -> None:
        cases = (
            ("open palm", {"index", "middle", "ring", "pinky"}, "open"),
            ("fist", set(), "tucked"),
            ("thumbs up", set(), "up"),
            ("thumbs down", set(), "down"),
            ("peace", {"index", "middle"}, "tucked"),
            ("pointing", {"index"}, "tucked"),
        )
        for expected, fingers, thumb in cases:
            with self.subTest(gesture=expected):
                self.assertEqual(expected, classify_landmarks(make_hand(fingers, thumb)))

    def test_rejects_ambiguous_partial_pose(self) -> None:
        hand = make_hand({"index", "middle", "ring"}, "open")
        self.assertEqual(UNKNOWN, classify_landmarks(hand))

    def test_rejects_landmarks_for_tiny_hand(self) -> None:
        hand = make_hand({"index", "middle", "ring", "pinky"}, "open")
        hand = [(x * 0.02, y * 0.02) for x, y in hand]
        self.assertEqual(UNKNOWN, classify_landmarks(hand))

    def test_requires_exactly_21_landmarks(self) -> None:
        with self.assertRaises(ValueError):
            classify_landmarks([(0.0, 0.0)] * 20)


if __name__ == "__main__":
    unittest.main()
