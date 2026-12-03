import unittest

from friday_gestures.stability import GestureStabilizer, GestureTriggerWindow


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


class GestureTriggerWindowTests(unittest.TestCase):
    def test_expires_after_one_second(self) -> None:
        window = GestureTriggerWindow()
        window.activate(10.0)
        self.assertAlmostEqual(0.25, window.remaining(10.75))
        self.assertEqual(0.0, window.remaining(11.0))
        self.assertFalse(window.consume(11.0))

    def test_consumes_only_once_before_expiration(self) -> None:
        window = GestureTriggerWindow()
        window.activate(2.0)
        self.assertTrue(window.consume(2.5))
        self.assertFalse(window.consume(2.6))
        self.assertEqual(0.0, window.remaining(2.6))

    def test_retrigger_restarts_the_window_and_reset_clears_it(self) -> None:
        window = GestureTriggerWindow()
        window.activate(1.0)
        window.activate(1.5)
        self.assertAlmostEqual(0.5, window.remaining(2.0))
        window.reset()
        self.assertEqual(0.0, window.remaining(2.0))

    def test_rejects_non_positive_duration(self) -> None:
        with self.assertRaises(ValueError):
            GestureTriggerWindow(duration_seconds=0.0)


if __name__ == "__main__":
    unittest.main()
