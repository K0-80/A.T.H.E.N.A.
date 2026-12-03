import unittest

from friday_gestures.stability import GestureStabilizer


class GestureStabilizerTests(unittest.TestCase):
    def test_emits_only_after_consecutive_confirmation(self) -> None:
        gate = GestureStabilizer(required_frames=3)
        self.assertIsNone(gate.update("thumbs up"))
        self.assertIsNone(gate.update("unknown"))
        self.assertIsNone(gate.update("thumbs up"))
        self.assertIsNone(gate.update("thumbs up"))
        self.assertEqual("thumbs up", gate.update("thumbs up"))

    def test_emits_a_gesture_only_when_confirmed_state_changes(self) -> None:
        gate = GestureStabilizer(required_frames=2)
        self.assertIsNone(gate.update("fist"))
        self.assertEqual("fist", gate.update("fist"))
        self.assertIsNone(gate.update("fist"))
        self.assertIsNone(gate.update("open palm"))
        self.assertEqual("open palm", gate.update("open palm"))
        self.assertIsNone(gate.update("fist"))
        self.assertEqual("fist", gate.update("fist"))

    def test_rejects_zero_confirmation_frames(self) -> None:
        with self.assertRaises(ValueError):
            GestureStabilizer(required_frames=0)


if __name__ == "__main__":
    unittest.main()
