import json
import tempfile
import unittest
from pathlib import Path

from friday_gestures.features import FEATURE_COUNT
from friday_gestures.storage import (
    GestureDataset,
    GestureSettings,
    GestureSample,
    OTHER_GESTURE,
    UserDataStore,
)


class UserDataStoreTests(unittest.TestCase):
    def test_round_trips_training_samples_and_action_mappings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = UserDataStore(Path(temporary_directory))
            dataset = GestureDataset(
                labels=[OTHER_GESTURE, "peace"],
                samples=[GestureSample("peace", (0.25,) * FEATURE_COUNT)],
            )
            store.save_dataset(dataset)
            store.save_actions({"peace": "Write-Output 'hello'"})
            store.save_trigger_label("peace")

            restored_dataset = store.load_dataset()
            self.assertEqual(dataset.labels, restored_dataset.labels)
            self.assertEqual(dataset.samples, restored_dataset.samples)
            self.assertEqual(
                {"peace": "Write-Output 'hello'"},
                store.load_actions(),
            )
            self.assertEqual("peace", store.load_trigger_label())

    def test_new_store_starts_with_unknown_class(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = UserDataStore(Path(temporary_directory))
            dataset = store.load_dataset()
            settings = store.load_settings()
        self.assertEqual([OTHER_GESTURE], dataset.labels)
        self.assertEqual([], dataset.samples)
        self.assertIsNone(store.load_trigger_label())
        self.assertEqual(GestureSettings(), settings)

    def test_round_trips_gesture_settings_and_trigger(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = UserDataStore(Path(temporary_directory))
            settings = GestureSettings(
                max_distance=0.31,
                min_class_margin=0.18,
                neighbors_per_class=7,
                trigger_timeout_seconds=1.5,
                play_confirm_sound=False,
                trigger_label="peace",
                performance_mode="efficiency",
                camera_index=2,
            )

            store.save_settings(settings)

            self.assertEqual(settings, store.load_settings())
            self.assertEqual("peace", store.load_trigger_label())

    def test_reads_legacy_trigger_only_settings_with_new_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = UserDataStore(Path(temporary_directory))
            store.settings_path.parent.mkdir(parents=True, exist_ok=True)
            store.settings_path.write_text(
                json.dumps({"version": 1, "trigger_label": "peace"}),
                encoding="utf-8",
            )

            settings = store.load_settings()

        self.assertEqual("peace", settings.trigger_label)
        self.assertEqual(0.25, settings.max_distance)
        self.assertEqual(0.01, settings.min_class_margin)
        self.assertEqual(5, settings.neighbors_per_class)
        self.assertEqual(1.0, settings.trigger_timeout_seconds)
        self.assertTrue(settings.play_confirm_sound)
        self.assertEqual("balanced", settings.performance_mode)
        self.assertTrue(settings.pause_background_ui_updates)
        self.assertEqual(0, settings.camera_index)

    def test_rejects_unknown_performance_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = UserDataStore(Path(temporary_directory))
            store.settings_path.parent.mkdir(parents=True, exist_ok=True)
            store.settings_path.write_text(
                json.dumps({"version": 1, "performance_mode": "turbo"}),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                store.load_settings()

    def test_rejects_negative_camera_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = UserDataStore(Path(temporary_directory))
            store.settings_path.parent.mkdir(parents=True, exist_ok=True)
            store.settings_path.write_text(
                json.dumps({"version": 1, "camera_index": -1}),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                store.load_settings()

    def test_rejects_invalid_persisted_settings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = UserDataStore(Path(temporary_directory))
            store.settings_path.parent.mkdir(parents=True, exist_ok=True)
            store.settings_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "trigger_label": None,
                        "min_class_margin": 1.1,
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                store.load_settings()

    def test_rejects_samples_without_a_known_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = UserDataStore(Path(temporary_directory))
            dataset = GestureDataset(
                labels=[OTHER_GESTURE],
                samples=[GestureSample("missing", (0.0,) * FEATURE_COUNT)],
            )
            with self.assertRaises(ValueError):
                store.save_dataset(dataset)


if __name__ == "__main__":
    unittest.main()
