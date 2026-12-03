import unittest

from friday_gestures.classifier import CustomGestureClassifier, format_prediction
from friday_gestures.features import FEATURE_COUNT
from friday_gestures.storage import GestureSample, OTHER_GESTURE


class CustomGestureClassifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.samples = [
            GestureSample("thumbs up", (0.0,) * FEATURE_COUNT),
            GestureSample("thumbs up", (0.01,) * FEATURE_COUNT),
            GestureSample("peace", (0.5,) * FEATURE_COUNT),
            GestureSample("peace", (0.51,) * FEATURE_COUNT),
        ]
        self.classifier = CustomGestureClassifier(self.samples)

    def test_selects_the_nearest_user_trained_gesture(self) -> None:
        prediction = self.classifier.predict((0.02,) * FEATURE_COUNT)
        self.assertEqual("thumbs up", prediction.label)
        self.assertGreater(prediction.similarity, 0.8)
        self.assertEqual("peace", prediction.runner_up_label)

    def test_rejects_pose_too_far_from_any_saved_example(self) -> None:
        prediction = self.classifier.predict((2.0,) * FEATURE_COUNT)
        self.assertEqual("unknown", prediction.label)
        self.assertIn("farther", prediction.rejection_reason)

    def test_rejects_pose_equally_close_to_two_classes(self) -> None:
        classifier = CustomGestureClassifier(
            [
                GestureSample("thumbs up", (0.0,) * FEATURE_COUNT),
                GestureSample("peace", (0.2,) * FEATURE_COUNT),
            ]
        )
        prediction = classifier.predict((0.1,) * FEATURE_COUNT)
        self.assertEqual("unknown", prediction.label)
        self.assertIn("margin", prediction.rejection_reason)

    def test_other_class_never_becomes_an_actionable_label(self) -> None:
        classifier = CustomGestureClassifier(
            [
                GestureSample("thumbs up", (0.5,) * FEATURE_COUNT),
                GestureSample(OTHER_GESTURE, (0.0,) * FEATURE_COUNT),
            ]
        )
        prediction = classifier.predict((0.0,) * FEATURE_COUNT)
        self.assertEqual("unknown", prediction.label)
        self.assertIn("Other", prediction.rejection_reason)

    def test_other_unknown_without_spaces_is_also_reserved(self) -> None:
        classifier = CustomGestureClassifier(
            [
                GestureSample("thumbs up", (0.5,) * FEATURE_COUNT),
                GestureSample("Other/Unknown", (0.0,) * FEATURE_COUNT),
            ]
        )
        prediction = classifier.predict((0.0,) * FEATURE_COUNT)
        self.assertEqual("unknown", prediction.label)
        self.assertIn("Other", prediction.rejection_reason)

    def test_requires_two_sampled_classes_before_recognizing(self) -> None:
        classifier = CustomGestureClassifier(
            [GestureSample("thumbs up", (0.0,) * FEATURE_COUNT)]
        )
        prediction = classifier.predict((0.0,) * FEATURE_COUNT)
        self.assertEqual("unknown", prediction.label)
        self.assertFalse(classifier.trained)

    def test_accepts_configured_neighbor_count_and_rejects_non_positive_values(self) -> None:
        classifier = CustomGestureClassifier(self.samples, neighbors_per_class=1)
        self.assertEqual(1, classifier.neighbors_per_class)
        with self.assertRaises(ValueError):
            CustomGestureClassifier(self.samples, neighbors_per_class=0)

    def test_formats_similarity_and_rejection_details(self) -> None:
        prediction = self.classifier.predict((2.0,) * FEATURE_COUNT)
        log_line = format_prediction(prediction)
        self.assertIn("distance=", log_line)
        self.assertIn("nearest=peace", log_line)
        self.assertIn("runner-up=thumbs up", log_line)
        self.assertIn("reason=", log_line)


if __name__ == "__main__":
    unittest.main()
