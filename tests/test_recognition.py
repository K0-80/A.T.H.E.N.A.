import unittest
from unittest.mock import patch

from friday_gestures.classifier import CustomGestureClassifier
from friday_gestures.features import FEATURE_COUNT
from friday_gestures.recognition import RecognitionEngine
from friday_gestures.storage import GestureSample, GestureSettings


class RecognitionEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.peace_features = (0.0,) * FEATURE_COUNT
        self.fist_features = (1.0,) * FEATURE_COUNT
        self.classifier = CustomGestureClassifier(
            [
                GestureSample("peace", self.peace_features),
                GestureSample("fist", self.fist_features),
            ]
        )

    def _recognize_pose(self, label: str, now: float):
        features = (
            self.peace_features if label == "peace" else self.fist_features
        )
        with patch(
            "friday_gestures.recognition.normalize_landmarks",
            return_value=features,
        ):
            return self.engine.process([object()], 640, 480, now=now)

    def test_action_requires_trigger_and_runs_once_when_armed(self) -> None:
        self.engine = RecognitionEngine(
            GestureSettings(trigger_label="peace", play_confirm_sound=True),
            self.classifier,
            {"fist": "Write-Output 'fist'"},
            armed=True,
        )

        trigger_frame = None
        for index in range(5):
            trigger_frame = self._recognize_pose("peace", 10.0 + index * 0.01)
        self.assertIsNotNone(trigger_frame)
        self.assertTrue(trigger_frame.trigger_confirmed)
        self.assertIsNone(trigger_frame.action_request)

        action_frame = None
        for index in range(5):
            action_frame = self._recognize_pose("fist", 10.1 + index * 0.01)
        self.assertEqual(
            ("fist", "Write-Output 'fist'"),
            action_frame.action_request,
        )

        repeated_frame = self._recognize_pose("fist", 10.2)
        self.assertIsNone(repeated_frame.action_request)

    def test_expired_trigger_does_not_run_action(self) -> None:
        self.engine = RecognitionEngine(
            GestureSettings(trigger_label="peace", trigger_timeout_seconds=1.0),
            self.classifier,
            {"fist": "Write-Output 'fist'"},
            armed=True,
        )
        for index in range(5):
            self._recognize_pose("peace", 1.0 + index * 0.01)
        action_frame = None
        for index in range(5):
            action_frame = self._recognize_pose("fist", 3.0 + index * 0.01)

        self.assertIsNone(action_frame.action_request)
        self.assertIn("Waiting", action_frame.trigger_status)

    def test_confirm_sound_flag_gates_trigger_confirmation_signal(self) -> None:
        self.engine = RecognitionEngine(
            GestureSettings(trigger_label="peace", play_confirm_sound=False),
            self.classifier,
            {},
        )
        state = None
        for index in range(5):
            state = self._recognize_pose("peace", 5.0 + index * 0.01)

        self.assertIsNotNone(state)
        self.assertFalse(state.trigger_confirmed)
        self.assertIn("Trigger recognized", state.message)


if __name__ == "__main__":
    unittest.main()
