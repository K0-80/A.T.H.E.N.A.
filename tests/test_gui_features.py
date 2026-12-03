import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from friday_gestures.audio import CONFIRM_SOUND_PATH, play_trigger_confirmation_sound
from friday_gestures.gui import GestureLab
from friday_gestures.performance import PERFORMANCE_PROFILES
from friday_gestures.storage import (
    GestureDataset,
    GestureSettings,
    OTHER_GESTURE,
    UserDataStore,
)


class GestureLabFeatureTests(unittest.TestCase):
    def test_committing_distance_saves_and_applies_settings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            lab = GestureLab.__new__(GestureLab)
            lab.settings = GestureSettings()
            lab.store = UserDataStore(Path(temporary_directory))
            lab.dataset = GestureDataset(labels=[OTHER_GESTURE], samples=[])
            lab.setting_vars = {
                "max_distance": Mock(),
                "min_class_margin": Mock(),
                "trigger_timeout_seconds": Mock(),
                "neighbors_per_class": Mock(),
            }
            lab.performance_mode_var = Mock()
            lab.setting_vars["max_distance"].get.return_value = "0.31"
            lab._create_classifier = Mock(return_value=object())
            lab.stabilizer = object()
            lab.trigger_window = object()
            lab.confirm_sound_setting = Mock()
            lab.settings_status = Mock()
            lab.settings_status_label = Mock()
            lab._log = Mock()

            lab._apply_setting_field("max_distance")

            self.assertEqual(0.31, lab.settings.max_distance)
            self.assertEqual(lab.settings, lab.store.load_settings())
            lab._create_classifier.assert_called_once_with([])
            self.assertEqual("5", lab.setting_vars["neighbors_per_class"].set.call_args.args[0])

    def test_invalid_setting_is_rejected_without_changing_active_value(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            lab = GestureLab.__new__(GestureLab)
            lab.settings = GestureSettings()
            lab.store = UserDataStore(Path(temporary_directory))
            lab.setting_vars = {
                "max_distance": Mock(),
                "min_class_margin": Mock(),
                "trigger_timeout_seconds": Mock(),
                "neighbors_per_class": Mock(),
            }
            lab.performance_mode_var = Mock()
            lab.setting_vars["min_class_margin"].get.return_value = "1.1"
            lab.settings_status = Mock()
            lab.settings_status_label = Mock()
            lab._log = Mock()

            lab._apply_setting_field("min_class_margin")

            self.assertEqual(0.01, lab.settings.min_class_margin)
            self.assertEqual(
                "0.01",
                lab.setting_vars["min_class_margin"].set.call_args.args[0],
            )
            self.assertFalse(lab.store.settings_path.exists())
            lab.settings_status.set.assert_called_once_with("Error")

    def test_performance_profile_changes_are_persisted_without_retraining(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.settings = GestureSettings()
        lab.performance_mode_var = Mock()
        lab.performance_mode_var.get.return_value = "Efficiency"
        lab.store = Mock()
        lab.confirm_sound_setting = Mock()
        lab.settings_status = Mock()
        lab.settings_status_label = Mock()
        lab._log = Mock()
        lab.classifier = object()
        lab.dataset = Mock()

        lab._apply_performance_mode()

        self.assertEqual("efficiency", lab.settings.performance_mode)
        lab.store.save_settings.assert_called_once_with(lab.settings)
        self.assertEqual(320, PERFORMANCE_PROFILES[lab.settings.performance_mode].width)
        self.assertEqual(10, PERFORMANCE_PROFILES[lab.settings.performance_mode].max_fps)

    def test_resource_monitor_displays_app_cpu_memory_and_throughput(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.closed = False
        lab.resource_process = Mock()
        lab.resource_process.cpu_percent.return_value = 40.0
        lab.resource_process.memory_info.return_value = Mock(
            rss=100 * 1024 * 1024
        )
        lab.logical_cpu_count = 8
        lab.performance_lock = threading.Lock()
        lab.inference_count = 20
        lab.latest_processing_ms = 35.0
        lab.latest_camera_resolution = (640, 480)
        lab.performance_sampled_at = time.monotonic() - 1
        lab.performance_sampled_frames = 0
        lab.resource_usage_label = Mock()
        lab.root = Mock()

        with patch(
            "friday_gestures.gui.psutil.virtual_memory",
            return_value=Mock(total=8 * 1024 * 1024 * 1024),
        ):
            lab._update_performance_metrics()

        display_text = lab.resource_usage_label.configure.call_args.kwargs["text"]
        self.assertIn("App CPU 5.0% of total capacity", display_text)
        self.assertIn("RAM 100 MB", display_text)
        self.assertIn("35 ms", display_text)
        self.assertIn("Camera 640x480", display_text)
        self.assertIn("GPU off", display_text)
        lab.root.after.assert_called_once_with(1000, lab._update_performance_metrics)

    def test_confirmed_trigger_plays_sound_only_when_enabled(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.settings = GestureSettings(trigger_timeout_seconds=1.5)
        lab.trigger_label = Mock()
        lab.trigger_label.get.return_value = "peace"
        lab.trigger_window = Mock()
        lab._log = Mock()
        lab._play_confirm_sound = Mock()

        lab._handle_confirmed_gesture("peace")

        lab.trigger_window.activate.assert_called_once()
        lab._play_confirm_sound.assert_called_once()
        self.assertIn("1.5 seconds", lab._log.call_args.args[0])

    def test_confirm_sound_setting_gates_playback(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.settings = GestureSettings(play_confirm_sound=False)

        with patch("friday_gestures.gui.play_trigger_confirmation_sound") as play:
            lab._play_confirm_sound()

        play.assert_not_called()

    def test_audio_helper_uses_packaged_asset_asynchronously(self) -> None:
        self.assertTrue(CONFIRM_SOUND_PATH.is_file())
        with patch("friday_gestures.audio.winsound") as native_sound:
            native_sound.SND_FILENAME = 1
            native_sound.SND_ASYNC = 2
            sound = play_trigger_confirmation_sound()

        self.assertIsNone(sound)
        native_sound.PlaySound.assert_called_once_with(
            str(CONFIRM_SOUND_PATH),
            native_sound.SND_FILENAME | native_sound.SND_ASYNC,
        )

    def test_power_shell_text_autosave_persists_mapping(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.action_save_after_id = None
        lab.action_text_dirty = True
        lab.action_editing_label = "peace"
        lab.action_text = Mock()
        lab.action_text.get.return_value = "Write-Output 'hello'"
        lab.actions = {}
        lab.store = Mock()
        lab.action_save_status = Mock()
        lab.action_save_status_label = Mock()
        lab._log = Mock()

        self.assertTrue(lab._save_action())

        self.assertEqual(
            {"peace": "Write-Output 'hello'"},
            lab.actions,
        )
        lab.store.save_actions.assert_called_once_with(
            {"peace": "Write-Output 'hello'"}
        )
        self.assertEqual(
            ["Saving", "Saved"],
            [call.args[0] for call in lab.action_save_status.set.call_args_list],
        )

    def test_action_text_changes_schedule_debounced_save(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.action_text = Mock()
        lab.action_text.edit_modified.return_value = True
        lab.action_text_dirty = False
        lab.action_text_loading = False
        lab.action_editing_label = "peace"
        lab.action_save_after_id = None
        lab.root = Mock()
        lab.root.after.return_value = "after-id"
        lab._set_action_save_state = Mock()

        lab._on_action_text_modified()

        lab.action_text.edit_modified.assert_any_call(False)
        lab.root.after.assert_called_once_with(500, lab._save_action)
        self.assertEqual("after-id", lab.action_save_after_id)
        self.assertTrue(lab.action_text_dirty)
        lab._set_action_save_state.assert_called_once_with("Unsaved", "#f5a97f")

    def test_switching_action_flushes_pending_text_before_loading_next(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.action_label = Mock()
        lab.action_label.get.return_value = "fist"
        lab.action_editing_label = "peace"
        lab.action_text = Mock()
        lab.actions = {"fist": "Write-Output 'fist'"}
        lab._flush_action_save = Mock(return_value=True)
        lab._set_action_save_state = Mock()

        lab._load_action_text()

        lab._flush_action_save.assert_called_once()
        lab.action_text.insert.assert_called_once_with(
            "1.0", "Write-Output 'fist'"
        )
        self.assertEqual("fist", lab.action_editing_label)

    def test_power_shell_save_failure_is_visible_and_keeps_text_dirty(self) -> None:
        lab = GestureLab.__new__(GestureLab)
        lab.action_save_after_id = None
        lab.action_text_dirty = True
        lab.action_editing_label = "peace"
        lab.action_text = Mock()
        lab.action_text.get.return_value = "Write-Output 'hello'"
        lab.actions = {}
        lab.store = Mock()
        lab.store.save_actions.side_effect = OSError("disk unavailable")
        lab.action_save_status = Mock()
        lab.action_save_status_label = Mock()
        lab._log = Mock()

        self.assertFalse(lab._save_action())

        self.assertTrue(lab.action_text_dirty)
        self.assertEqual(
            ["Saving", "Error"],
            [call.args[0] for call in lab.action_save_status.set.call_args_list],
        )
        lab._log.assert_called_once()


if __name__ == "__main__":
    unittest.main()
