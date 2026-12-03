import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from friday_gestures.features import FEATURE_COUNT
from friday_gestures.gui import GestureLab
from friday_gestures.storage import (
    GestureDataset,
    GestureSample,
    GestureSettings,
    OTHER_GESTURE,
    UserDataStore,
)


class GestureRemovalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(["friday-gestures-tests"])

    def test_reserved_unknown_is_hidden_and_cannot_be_captured(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = UserDataStore(Path(temporary_directory))
            store.save_dataset(
                GestureDataset(
                    labels=[OTHER_GESTURE, "peace"],
                    samples=[
                        GestureSample(OTHER_GESTURE, (0.0,) * FEATURE_COUNT),
                        GestureSample("peace", (0.5,) * FEATURE_COUNT),
                    ],
                )
            )
            lab = GestureLab(store=store, start_camera=False)
            self.addCleanup(lab.close)

            visible_labels = [
                lab.sample_table.item(row, 0).text()
                for row in range(lab.sample_table.rowCount())
            ]
            self.assertEqual(["peace"], visible_labels)

            lab.sample_label = OTHER_GESTURE
            with patch.object(lab, "_log") as log:
                lab._capture_sample()

            self.assertEqual(2, len(lab.dataset.samples))
            log.assert_called_once()

    def test_removal_deletes_samples_action_and_trigger_without_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = UserDataStore(Path(temporary_directory))
            store.save_dataset(
                GestureDataset(
                    labels=[OTHER_GESTURE, "peace", "fist"],
                    samples=[
                        GestureSample("peace", (0.1,) * FEATURE_COUNT),
                        GestureSample("fist", (0.5,) * FEATURE_COUNT),
                    ],
                )
            )
            store.save_actions(
                {
                    "peace": "Remove-Item file.txt",
                    "fist": "Write-Output 'fist'",
                }
            )
            store.save_settings(GestureSettings(trigger_label="peace"))
            lab = GestureLab(store=store, start_camera=False)
            self.addCleanup(lab.close)
            lab.sample_label = "peace"

            with patch(
                "friday_gestures.qt_gui.QMessageBox.critical"
            ) as show_error:
                lab._remove_selected_gesture()

            saved_dataset = store.load_dataset()
            self.assertEqual([OTHER_GESTURE, "fist"], saved_dataset.labels)
            self.assertEqual(
                ["fist"],
                [sample.label for sample in saved_dataset.samples],
            )
            self.assertEqual(
                {"fist": "Write-Output 'fist'"},
                store.load_actions(),
            )
            self.assertIsNone(store.load_settings().trigger_label)
            self.assertTrue(lab.dataset_dirty)
            self.assertIsNone(lab.camera_worker.engine.settings().trigger_label)
            show_error.assert_not_called()

    def test_required_unknown_class_cannot_be_removed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = UserDataStore(Path(temporary_directory))
            lab = GestureLab(store=store, start_camera=False)
            self.addCleanup(lab.close)
            lab.sample_label = OTHER_GESTURE

            with patch.object(lab, "_log") as log:
                lab._remove_selected_gesture()

            self.assertEqual([OTHER_GESTURE], lab.dataset.labels)
            log.assert_called_once()


if __name__ == "__main__":
    unittest.main()
