import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from friday_gestures.features import FEATURE_COUNT
from friday_gestures.gui import GestureLab
from friday_gestures.stability import GestureStabilizer, GestureTriggerWindow
from friday_gestures.storage import (
    GestureDataset,
    GestureSettings,
    GestureSample,
    OTHER_GESTURE,
    UserDataStore,
)


class GestureRemovalTests(unittest.TestCase):
    def test_reserved_class_is_hidden_from_capture_and_sample_lists(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.dataset = GestureDataset(
            labels=[OTHER_GESTURE, "peace"],
            samples=[
                GestureSample(OTHER_GESTURE, (0.0,) * FEATURE_COUNT),
                GestureSample("peace", (0.5,) * FEATURE_COUNT),
            ],
        )
        lab.sample_label = Mock()
        lab.sample_label.get.return_value = OTHER_GESTURE
        lab.trigger_label = Mock()
        lab.trigger_label.get.return_value = ""
        lab.action_label = Mock()
        lab.action_label.get.return_value = ""
        lab.trigger_combo = MagicMock()
        lab.action_combo = MagicMock()
        lab.sample_table = MagicMock()
        lab.sample_table.get_children.return_value = []
        lab._load_action_text = Mock()

        lab._refresh_gesture_choices()
        lab._refresh_sample_list()

        self.assertEqual(
            ("peace", 1),
            lab.sample_table.insert.call_args.kwargs["values"],
        )
        self.assertEqual(["peace"], lab.visible_sample_labels)
        self.assertEqual("peace", lab.sample_label.set.call_args.args[0])
        self.assertEqual(
            ["None", "peace"], lab.trigger_combo.__setitem__.call_args.args[1]
        )

    def test_selecting_none_clears_the_saved_trigger(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.trigger_label = Mock()
        lab.trigger_label.get.return_value = "None"
        lab.trigger_window = Mock()
        lab.store = Mock()
        lab.settings = GestureSettings(trigger_label="peace")
        lab.saved_trigger_label = "peace"
        lab._log = Mock()
        lab._refresh_gesture_choices = Mock()
        lab._update_trigger_status = Mock()

        lab._select_trigger()

        lab.store.save_settings.assert_called_once_with(
            replace(lab.settings, trigger_label=None)
        )
        self.assertIsNone(lab.settings.trigger_label)
        self.assertEqual("", lab.saved_trigger_label)
        lab._log.assert_called_once_with(
            "Trigger cleared. Action gestures run directly."
        )

    def test_none_trigger_runs_action_gesture_without_trigger_window(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.trigger_label = Mock()
        lab.trigger_label.get.return_value = "None"
        lab.trigger_window = Mock()
        lab._run_gesture_action = Mock()

        lab._handle_confirmed_gesture("peace")

        lab._run_gesture_action.assert_called_once_with("peace")
        lab.trigger_window.consume.assert_not_called()

    def test_reserved_unknown_class_cannot_be_captured(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.sample_label = Mock()
        lab.sample_label.get.return_value = OTHER_GESTURE
        lab.latest_features = (0.25,) * FEATURE_COUNT
        lab.dataset = GestureDataset(labels=[OTHER_GESTURE], samples=[])
        lab._log = Mock()

        lab._capture_sample()

        self.assertEqual([], lab.dataset.samples)
        lab._log.assert_called_once()

    def test_removing_custom_gesture_deletes_samples_action_and_trigger(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = UserDataStore(Path(temporary_directory))
            dataset = GestureDataset(
                labels=[OTHER_GESTURE, "peace", "fist"],
                samples=[
                    GestureSample("peace", (0.1,) * FEATURE_COUNT),
                    GestureSample("fist", (0.5,) * FEATURE_COUNT),
                ],
            )
            actions = {"peace": "Remove-Item file.txt", "fist": "Write-Output 'fist'"}
            store.save_dataset(dataset)
            store.save_actions(actions)
            store.save_trigger_label("peace")

            lab = GestureLab.__new__(GestureLab)
            lab.root = object()
            lab.store = store
            lab.dataset = dataset
            lab.actions = actions
            lab.settings = store.load_settings()
            lab.sample_label = Mock()
            lab.sample_label.get.return_value = "peace"
            lab.trigger_label = Mock()
            lab.trigger_label.get.return_value = "peace"
            lab.saved_trigger_label = "peace"
            lab.dataset_dirty = False
            lab.stabilizer = GestureStabilizer()
            lab.trigger_window = GestureTriggerWindow()
            lab._refresh_gesture_choices = Mock()
            lab._refresh_sample_list = Mock()
            lab._update_trigger_status = Mock()
            lab._log = Mock()
            lab._flush_action_save = Mock(return_value=True)

            with patch("friday_gestures.gui.messagebox.askyesno") as confirm:
                lab._remove_selected_gesture()

            saved_dataset = store.load_dataset()
            self.assertEqual([OTHER_GESTURE, "fist"], saved_dataset.labels)
            self.assertEqual(["fist"], [sample.label for sample in saved_dataset.samples])
            self.assertEqual({"fist": "Write-Output 'fist'"}, store.load_actions())
            self.assertIsNone(store.load_trigger_label())
            self.assertTrue(lab.dataset_dirty)
            lab._refresh_gesture_choices.assert_called_once()
            confirm.assert_not_called()

    def test_required_unknown_class_cannot_be_removed(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.dataset = GestureDataset(labels=[OTHER_GESTURE], samples=[])
        lab.sample_label = Mock()
        lab.sample_label.get.return_value = OTHER_GESTURE
        lab._log = Mock()
        with patch("friday_gestures.gui.messagebox.askyesno") as confirm:
            lab._remove_selected_gesture()
        confirm.assert_not_called()
        lab._log.assert_called_once()


if __name__ == "__main__":
    unittest.main()
