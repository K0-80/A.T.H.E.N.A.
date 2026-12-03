import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from friday_gestures.audio import CONFIRM_SOUND_PATH, play_trigger_confirmation_sound
from friday_gestures.camera_worker import PerformanceSnapshot
from friday_gestures.cameras import CameraDevice
from friday_gestures.gui import GestureLab
from friday_gestures.performance import PERFORMANCE_PROFILES
from friday_gestures.storage import (
    GestureDataset,
    GestureSettings,
    OTHER_GESTURE,
    UserDataStore,
)


class GestureLabFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication(["friday-gestures-tests"])

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.store = UserDataStore(Path(self.temporary_directory.name))
        self.store.save_dataset(
            GestureDataset(
                labels=[OTHER_GESTURE, "peace", "fist"],
                samples=[],
            )
        )
        self.lab = GestureLab(store=self.store, start_camera=False)
        self.addCleanup(self.lab.close)
        self.app.processEvents()

    def test_simple_layout_has_three_tabs_camera_on_right_and_native_title_bar(
        self,
    ) -> None:
        self.assertEqual(
            ["Training", "PowerShell", "Settings"],
            [
                self.lab.tabs.tabText(index)
                for index in range(self.lab.tabs.count())
            ],
        )
        self.assertFalse(self.lab.diagnostics.isVisible())
        self.assertLess(
            self.lab.main_content.layout().indexOf(self.lab.left_panel),
            self.lab.main_content.layout().indexOf(self.lab.camera_panel),
        )
        self.assertTrue(self.lab.left_panel.isAncestorOf(self.lab.arm_button))
        self.assertTrue(self.lab.settings_tab.isAncestorOf(self.lab.trigger_combo))
        self.assertFalse(
            self.lab.windowFlags() & Qt.WindowType.FramelessWindowHint
        )
        self.assertEqual(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
            self.lab.action_editor.verticalScrollBarPolicy(),
        )
        self.assertEqual(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
            self.lab.sample_table.verticalScrollBarPolicy(),
        )

    def test_selecting_none_clears_the_saved_trigger(self) -> None:
        self.lab.close()
        self.store.save_settings(GestureSettings(trigger_label="peace"))
        self.lab = GestureLab(store=self.store, start_camera=False)
        self.addCleanup(self.lab.close)

        self.assertEqual("peace", self.lab.settings.trigger_label)
        self.lab.trigger_combo.setCurrentIndex(0)

        self.assertIsNone(self.lab.settings.trigger_label)
        self.assertIsNone(self.store.load_settings().trigger_label)
        self.assertIn("Trigger cleared", self.lab.status_label.text())

    def test_performance_profile_updates_settings_without_retraining(self) -> None:
        classifier = self.lab.classifier
        index = self.lab.performance_combo.findData("efficiency")
        self.lab.performance_combo.setCurrentIndex(index)

        self.assertEqual("efficiency", self.lab.settings.performance_mode)
        self.assertEqual(self.lab.settings, self.store.load_settings())
        self.assertIs(classifier, self.lab.classifier)
        self.assertEqual(320, PERFORMANCE_PROFILES["efficiency"].width)
        self.assertEqual(10, PERFORMANCE_PROFILES["efficiency"].max_fps)

    def test_minimized_background_mode_pauses_only_preview_and_ui_timers(self) -> None:
        self.lab._apply_background_mode(minimized=True)

        self.assertFalse(self.lab.ui_timer.isActive())
        self.assertFalse(self.lab.performance_timer.isActive())
        self.assertFalse(self.lab.camera_worker._preview_enabled)
        self.assertFalse(self.lab.camera_worker._stop_requested.is_set())

        self.lab._apply_background_mode(minimized=False)
        self.assertTrue(self.lab.ui_timer.isActive())
        self.assertTrue(self.lab.performance_timer.isActive())
        self.assertTrue(self.lab.camera_worker._preview_enabled)

    def test_resource_monitor_displays_app_cpu_memory_and_throughput(self) -> None:
        self.lab._resource_process = Mock()
        self.lab._resource_process.cpu_percent.return_value = 40.0
        self.lab._resource_process.memory_info.return_value = Mock(
            rss=100 * 1024 * 1024
        )
        self.lab._logical_cpu_count = 8
        self.lab.camera_worker.performance_snapshot = Mock(
            return_value=PerformanceSnapshot(20, 35.0, (640, 480))
        )
        self.lab._performance_sampled_at = time.monotonic() - 1
        self.lab._performance_sampled_frames = 0

        with patch(
            "friday_gestures.qt_gui.psutil.virtual_memory",
            return_value=Mock(total=8 * 1024 * 1024 * 1024),
        ):
            self.lab._update_performance_metrics()

        display_text = self.lab.resource_usage_label.text()
        self.assertIn("App CPU 5.0% of total capacity", display_text)
        self.assertIn("RAM 100 MB", display_text)
        self.assertIn("35 ms", display_text)
        self.assertIn("Camera 640x480", display_text)
        self.assertIn("GPU off", display_text)

    def test_power_shell_text_autosave_persists_mapping(self) -> None:
        self.lab.action_combo.setCurrentIndex(
            self.lab.action_combo.findData("peace")
        )
        self.lab.action_editor.setPlainText("Write-Output 'hello'")

        self.assertTrue(self.lab._action_dirty)
        self.assertTrue(self.lab._save_action())

        self.assertEqual(
            {"peace": "Write-Output 'hello'"},
            self.store.load_actions(),
        )
        self.assertEqual("Saved", self.lab.action_save_status.text())

    def test_trigger_change_does_not_discard_action_text_if_save_fails(self) -> None:
        self.lab.action_combo.setCurrentIndex(
            self.lab.action_combo.findData("peace")
        )
        self.lab.action_editor.setPlainText("Write-Output 'unsaved'")
        self.store.save_actions = Mock(side_effect=OSError("disk unavailable"))

        self.lab.trigger_combo.setCurrentIndex(
            self.lab.trigger_combo.findData("fist")
        )

        self.assertIsNone(self.lab.settings.trigger_label)
        self.assertIsNone(self.store.load_settings().trigger_label)
        self.assertEqual("None", self.lab.trigger_combo.currentText())
        self.assertEqual("Write-Output 'unsaved'", self.lab.action_editor.toPlainText())
        self.assertTrue(self.lab._action_dirty)

    def test_settings_background_update_preference_is_persisted(self) -> None:
        self.lab.pause_background_checkbox.setChecked(False)

        self.assertFalse(self.lab.settings.pause_background_ui_updates)
        self.assertFalse(
            self.store.load_settings().pause_background_ui_updates
        )

    def test_camera_selection_is_persisted_and_sent_to_worker(self) -> None:
        self.lab.camera_combo.setCurrentIndex(
            self.lab.camera_combo.findData(2)
        )

        self.assertEqual(2, self.lab.settings.camera_index)
        self.assertEqual(2, self.store.load_settings().camera_index)
        self.assertEqual(2, self.lab.camera_worker._requested_camera_index)

    def test_camera_discovery_updates_choices_without_overriding_saved_selection(
        self,
    ) -> None:
        self.lab._set_camera_choices([CameraDevice(1, "DirectShow")])

        self.assertEqual(
            self.lab.settings.camera_index,
            self.lab.camera_combo.currentData(),
        )
        self.assertEqual("Camera 1 (DirectShow)", self.lab.camera_combo.itemText(1))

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


if __name__ == "__main__":
    unittest.main()
