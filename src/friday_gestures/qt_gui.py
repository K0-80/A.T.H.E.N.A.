from __future__ import annotations

import argparse
import html
import queue
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import psutil
from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtGui import QCloseEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from friday_gestures.actions import launch_powershell
from friday_gestures.camera_worker import CameraDiscoveryWorker, CameraWorker
from friday_gestures.cameras import CameraDevice, MAX_CAMERA_INDEX
from friday_gestures.classifier import UNKNOWN, CustomGestureClassifier
from friday_gestures.models import ensure_model_path
from friday_gestures.performance import PERFORMANCE_PROFILES
from friday_gestures.recognition import RecognitionFrame
from friday_gestures.storage import (
    GestureDataset,
    GestureSample,
    GestureSettings,
    OTHER_GESTURE,
    UserDataStore,
)


BACKGROUND = "#ffffff"
PANEL = "#ffffff"
PANEL_ALT = "#f2f2f2"
TEXT = "#000000"
MUTED = "#505050"
BORDER = "#a0a0a0"
BLACK = "#000000"
GRAY = "#bdbdbd"
NO_TRIGGER_LABEL = "None"
RESERVED_GESTURE_LABELS = frozenset(
    {"none", "other", "other / unknown", "other/unknown", "unknown", "no gesture"}
)


def _is_reserved_gesture_label(label: str) -> bool:
    return label.strip().casefold() in RESERVED_GESTURE_LABELS


class GestureLab(QMainWindow):
    def __init__(
        self,
        camera_index: int | None = None,
        *,
        store: UserDataStore | None = None,
        start_camera: bool = True,
    ) -> None:
        super().__init__()
        self.setWindowTitle("F.R.I.D.A.Y. Gesture Lab")
        self.setMinimumSize(980, 620)
        self.resize(1100, 720)
        self.setStyleSheet(_APP_STYLESHEET)

        self.store = store or UserDataStore()
        self.dataset: GestureDataset = self.store.load_dataset()
        self.actions = self.store.load_actions()
        self.settings = self.store.load_settings()
        if camera_index is not None:
            if camera_index < 0:
                raise ValueError("Camera index must be non-negative.")
            self.settings = replace(self.settings, camera_index=camera_index)
        valid_trigger = self.settings.trigger_label
        if (
            valid_trigger not in self.dataset.labels
            or _is_reserved_gesture_label(valid_trigger or "")
        ):
            valid_trigger = None
        self.settings = replace(self.settings, trigger_label=valid_trigger)
        self.classifier = self._create_classifier(self.dataset.samples)
        self.dataset_dirty = False
        self.armed = False
        self.sample_label = ""
        self._editing_action_label: str | None = None
        self._action_loading = False
        self._action_dirty = False
        self._pending_status: str | None = None
        self._last_camera_error: str | None = None
        self._last_rendered_state: RecognitionFrame | None = None
        self._closed = False
        self._action_output: queue.Queue[str] = queue.Queue()
        self._resource_process = psutil.Process()
        self._resource_process.cpu_percent(interval=None)
        self._logical_cpu_count = max(1, psutil.cpu_count(logical=True) or 1)
        self._performance_sampled_at = time.monotonic()
        self._performance_sampled_frames = 0
        self._camera_discovery_worker: CameraDiscoveryWorker | None = None

        self._build_ui()
        self._connect_ui()
        self._refresh_gesture_choices()
        self._refresh_sample_table()
        self._set_arm_state()

        model_path = ensure_model_path() if start_camera else Path()
        self.camera_worker = CameraWorker(
            self.settings.camera_index,
            model_path,
            self.settings,
            self.classifier,
            self.actions,
            parent=self,
        )
        self.camera_worker.actionRequested.connect(self._run_gesture_action)
        self.camera_worker.statusMessage.connect(self._log)
        self.camera_worker.errorOccurred.connect(self._handle_camera_error)

        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(33)
        self.ui_timer.timeout.connect(self._refresh_visuals)
        self.performance_timer = QTimer(self)
        self.performance_timer.setInterval(1000)
        self.performance_timer.timeout.connect(self._update_performance_metrics)
        self.action_output_timer = QTimer(self)
        self.action_output_timer.setInterval(100)
        self.action_output_timer.timeout.connect(self._poll_action_output)
        self.action_save_timer = QTimer(self)
        self.action_save_timer.setSingleShot(True)
        self.action_save_timer.setInterval(500)
        self.action_save_timer.timeout.connect(self._save_action)
        self.settings_save_timer = QTimer(self)
        self.settings_save_timer.setSingleShot(True)
        self.settings_save_timer.setInterval(250)
        self.settings_save_timer.timeout.connect(self._apply_numeric_settings)

        if start_camera:
            self.camera_worker.start()
        self.ui_timer.start()
        self.performance_timer.start()
        self.action_output_timer.start()

    def _build_ui(self) -> None:
        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 12, 12, 10)
        root_layout.setSpacing(10)

        self.main_content = QWidget()
        main_layout = QHBoxLayout(self.main_content)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(14)

        self.left_panel = QWidget()
        left_layout = QVBoxLayout(self.left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setUsesScrollButtons(False)
        self.training_tab = self._build_training_tab()
        self.actions_tab = self._build_actions_tab()
        self.settings_tab = self._build_settings_tab()
        self.tabs.addTab(self.training_tab, "Training")
        self.tabs.addTab(self.actions_tab, "PowerShell")
        self.tabs.addTab(self.settings_tab, "Settings")
        left_layout.addWidget(self.tabs, 1)

        self.arm_button = QPushButton("Enable actions")
        self.arm_button.setObjectName("armButton")
        self.arm_button.setCheckable(True)
        self.arm_button.setMinimumHeight(40)
        left_layout.addWidget(self.arm_button)

        self.camera_panel = self._build_camera_panel()
        main_layout.addWidget(self.left_panel, 4)
        main_layout.addWidget(self.camera_panel, 6)
        root_layout.addWidget(self.main_content, 1)

        footer = QWidget()
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        self.status_label = QLabel("Starting camera...")
        self.status_label.setObjectName("mutedLabel")
        self.status_label.setMinimumWidth(0)
        footer_layout.addWidget(self.status_label, 1)
        root_layout.addWidget(footer)
        self.setCentralWidget(central)

    def _build_camera_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.live_status_label = QLabel("Waiting for camera...")
        self.live_status_label.setObjectName("liveStatus")
        self.live_status_label.setMinimumHeight(34)
        layout.addWidget(self.live_status_label)

        self.camera_label = QLabel("Starting camera...")
        self.camera_label.setObjectName("cameraPreview")
        self.camera_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_label.setMinimumSize(420, 315)
        self.camera_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Ignored,
        )
        layout.addWidget(self.camera_label, 1)

        self.trigger_status_label = QLabel("No trigger selected.")
        self.trigger_status_label.setObjectName("mutedLabel")
        layout.addWidget(self.trigger_status_label)

        self.diagnostics_toggle = QPushButton("Show recognition diagnostics")
        self.diagnostics_toggle.setObjectName("plainButton")
        self.diagnostics_toggle.setCheckable(True)
        layout.addWidget(self.diagnostics_toggle, 0, Qt.AlignmentFlag.AlignLeft)
        self.diagnostics = QTextBrowser()
        self.diagnostics.setObjectName("diagnostics")
        self.diagnostics.setMaximumHeight(130)
        self.diagnostics.setOpenExternalLinks(False)
        self.diagnostics.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.diagnostics.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.diagnostics.hide()
        layout.addWidget(self.diagnostics)
        return panel

    def _build_training_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        layout.addWidget(self._section_heading("Train custom gestures"))

        form_row = QHBoxLayout()
        self.new_label_edit = QLineEdit()
        self.new_label_edit.setPlaceholderText("Gesture name")
        self.new_label_edit.setMaxLength(48)
        self.add_label_button = QPushButton("Add gesture")
        form_row.addWidget(self.new_label_edit, 1)
        form_row.addWidget(self.add_label_button)
        layout.addLayout(form_row)

        self.sample_table = QTableWidget(0, 2)
        self.sample_table.setHorizontalHeaderLabels(["Gesture", "Samples"])
        self.sample_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.sample_table.setSelectionMode(
            QTableWidget.SelectionMode.SingleSelection
        )
        self.sample_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.sample_table.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.sample_table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.sample_table.horizontalHeader().setStretchLastSection(False)
        self.sample_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        self.sample_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        self.sample_table.verticalHeader().hide()
        layout.addWidget(self.sample_table, 1)

        hint = QLabel(
            "Capture varied distances and rotations, then train after adding "
            "examples to at least two gesture classes."
        )
        hint.setObjectName("mutedLabel")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        buttons = QHBoxLayout()
        self.capture_button = QPushButton("Capture sample")
        self.remove_button = QPushButton("Remove gesture")
        self.train_button = QPushButton("Train model")
        self.remove_button.setObjectName("dangerButton")
        self.train_button.setObjectName("accentButton")
        buttons.addWidget(self.capture_button)
        buttons.addWidget(self.remove_button)
        buttons.addWidget(self.train_button)
        layout.addLayout(buttons)
        return page

    def _build_actions_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        header = QHBoxLayout()
        header.addWidget(self._section_heading("PowerShell action"))
        header.addStretch(1)
        self.action_save_status = QLabel("Saved")
        self.action_save_status.setObjectName("successLabel")
        header.addWidget(self.action_save_status)
        layout.addLayout(header)

        self.action_combo = QComboBox()
        self.action_combo.view().setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.action_combo.setPlaceholderText("Choose a gesture")
        layout.addWidget(self.action_combo)
        self.action_editor = QPlainTextEdit()
        self.action_editor.setPlaceholderText(
            "Enter a PowerShell command or script for the selected gesture."
        )
        self.action_editor.setMinimumHeight(220)
        self.action_editor.setObjectName("actionEditor")
        self.action_editor.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.action_editor.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        layout.addWidget(self.action_editor, 1)
        action_hint = QLabel(
            "Edits save automatically. Commands require the "
            "Enable actions switch. Review scripts before enabling them."
        )
        action_hint.setObjectName("mutedLabel")
        action_hint.setWordWrap(True)
        layout.addWidget(action_hint)
        return page

    def _build_settings_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        layout.addWidget(self._section_heading("Recognition and performance"))

        self.resource_usage_label = QLabel("Measuring app resource use...")
        self.resource_usage_label.setObjectName("mutedLabel")
        self.resource_usage_label.setWordWrap(True)
        layout.addWidget(self.resource_usage_label)

        form = QFormLayout()
        self.trigger_combo = QComboBox()
        self.trigger_combo.view().setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        form.addRow("Trigger gesture", self.trigger_combo)
        self.max_distance_spin = self._double_spin(
            self.settings.max_distance, 0.000001, 1_000_000.0, 0.01, 6
        )
        self.margin_spin = self._double_spin(
            self.settings.min_class_margin, 0.0, 1.0, 0.01, 6
        )
        self.timeout_spin = self._double_spin(
            self.settings.trigger_timeout_seconds, 0.001, 86400.0, 0.1, 3
        )
        self.neighbors_spin = QSpinBox()
        self.neighbors_spin.setRange(1, 1_000_000)
        self.neighbors_spin.setValue(self.settings.neighbors_per_class)
        form.addRow("Maximum landmark distance", self.max_distance_spin)
        form.addRow("Minimum class margin", self.margin_spin)
        form.addRow("Trigger window (seconds)", self.timeout_spin)
        form.addRow("Nearest examples per class", self.neighbors_spin)
        self.max_distance_spin.setToolTip(
            "Maximum normalized 3D feature distance accepted as a gesture. "
            "Lower values reject more uncertain poses."
        )
        self.margin_spin.setToolTip(
            "Minimum score gap between the best and runner-up gesture classes. "
            "Higher values reduce ambiguous matches."
        )

        self.performance_combo = QComboBox()
        self.performance_combo.view().setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        for label, key in (
            ("Efficiency", "efficiency"),
            ("Balanced", "balanced"),
            ("Performance", "performance"),
        ):
            self.performance_combo.addItem(label, key)
        self._set_combo_data(self.performance_combo, self.settings.performance_mode)
        form.addRow("Resource profile", self.performance_combo)

        camera_row = QWidget()
        camera_row_layout = QHBoxLayout(camera_row)
        camera_row_layout.setContentsMargins(0, 0, 0, 0)
        camera_row_layout.setSpacing(6)
        self.camera_combo = QComboBox()
        self.camera_combo.view().setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.camera_combo.setMinimumContentsLength(22)
        self.camera_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.refresh_cameras_button = QPushButton("Find cameras")
        camera_row_layout.addWidget(self.camera_combo, 1)
        camera_row_layout.addWidget(self.refresh_cameras_button)
        for index in range(MAX_CAMERA_INDEX):
            self.camera_combo.addItem(f"Camera {index}", index)
        self._set_combo_data(self.camera_combo, self.settings.camera_index)
        form.addRow("Camera", camera_row)

        layout.addLayout(form)

        profile_hint = QLabel(
            "Efficiency: 320x240 / 10 FPS. Balanced: 640x480 / 30 FPS. "
            "Performance: 1280x720 / 60 FPS. Higher profiles use more CPU "
            "and memory."
        )
        profile_hint.setObjectName("mutedLabel")
        profile_hint.setWordWrap(True)
        layout.addWidget(profile_hint)

        self.sound_checkbox = QCheckBox("Play sound when trigger is recognized")
        self.sound_checkbox.setChecked(self.settings.play_confirm_sound)
        layout.addWidget(self.sound_checkbox)
        self.pause_background_checkbox = QCheckBox(
            "Pause preview and visual updates when minimized"
        )
        self.pause_background_checkbox.setChecked(
            self.settings.pause_background_ui_updates
        )
        layout.addWidget(self.pause_background_checkbox)
        background_hint = QLabel(
            "Gesture recognition and mapped actions keep running at the selected "
            "frame rate while minimized; only preview and visual refreshes pause."
        )
        background_hint.setObjectName("mutedLabel")
        background_hint.setWordWrap(True)
        layout.addWidget(background_hint)

        self.settings_status_label = QLabel("Saved")
        self.settings_status_label.setObjectName("successLabel")
        layout.addWidget(self.settings_status_label)
        layout.addStretch(1)
        return page

    @staticmethod
    def _section_heading(text: str) -> QLabel:
        heading = QLabel(text)
        heading.setObjectName("sectionHeading")
        return heading

    @staticmethod
    def _double_spin(
        value: float,
        minimum: float,
        maximum: float,
        step: float,
        decimals: int,
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setValue(value)
        return spin

    def _connect_ui(self) -> None:
        self.trigger_combo.currentIndexChanged.connect(self._select_trigger)
        self.arm_button.toggled.connect(self._toggle_arm)
        self.diagnostics_toggle.toggled.connect(self._toggle_diagnostics)
        self.add_label_button.clicked.connect(self._add_label)
        self.new_label_edit.returnPressed.connect(self._add_label)
        self.sample_table.currentCellChanged.connect(self._select_sample_row)
        self.capture_button.clicked.connect(self._capture_sample)
        self.remove_button.clicked.connect(self._remove_selected_gesture)
        self.train_button.clicked.connect(self._train)
        self.action_combo.currentIndexChanged.connect(
            self._on_action_selection_changed
        )
        self.action_editor.textChanged.connect(self._on_action_text_modified)
        self.performance_combo.currentIndexChanged.connect(
            self._apply_performance_mode
        )
        self.camera_combo.currentIndexChanged.connect(self._apply_camera_selection)
        self.refresh_cameras_button.clicked.connect(self._refresh_camera_devices)
        self.sound_checkbox.toggled.connect(self._apply_sound_setting)
        self.pause_background_checkbox.toggled.connect(
            self._apply_background_setting
        )
        for spin in (
            self.max_distance_spin,
            self.margin_spin,
            self.timeout_spin,
            self.neighbors_spin,
        ):
            spin.valueChanged.connect(self._schedule_settings_save)
            spin.editingFinished.connect(self._apply_numeric_settings)

    def _create_classifier(
        self, samples: list[GestureSample]
    ) -> CustomGestureClassifier:
        return CustomGestureClassifier(
            samples,
            max_distance=self.settings.max_distance,
            min_class_margin=self.settings.min_class_margin,
            neighbors_per_class=self.settings.neighbors_per_class,
        )

    def _refresh_gesture_choices(self) -> None:
        labels = [
            label
            for label in self.dataset.labels
            if not _is_reserved_gesture_label(label)
        ]
        current_trigger = self.settings.trigger_label
        self.trigger_combo.blockSignals(True)
        self.trigger_combo.clear()
        self.trigger_combo.addItem(NO_TRIGGER_LABEL, None)
        for label in labels:
            self.trigger_combo.addItem(label, label)
        self._set_combo_data(
            self.trigger_combo,
            current_trigger,
        )
        self.trigger_combo.blockSignals(False)

        action_labels = [
            label for label in labels if label != current_trigger
        ]
        previous_action = self._editing_action_label
        selected_action = (
            previous_action
            if previous_action in action_labels
            else (action_labels[0] if action_labels else None)
        )
        self.action_combo.blockSignals(True)
        self.action_combo.clear()
        for label in action_labels:
            self.action_combo.addItem(label, label)
        self._set_combo_data(self.action_combo, selected_action)
        self.action_combo.blockSignals(False)
        if selected_action != previous_action:
            if not self._load_action_text(selected_action):
                self.action_combo.blockSignals(True)
                self._set_combo_data(self.action_combo, previous_action)
                self.action_combo.blockSignals(False)

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: str | None) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _refresh_sample_table(self) -> None:
        counts: dict[str, int] = {}
        for sample in self.dataset.samples:
            counts[sample.label] = counts.get(sample.label, 0) + 1
        labels = [
            label
            for label in self.dataset.labels
            if not _is_reserved_gesture_label(label)
        ]
        self.sample_table.setRowCount(len(labels))
        for row, label in enumerate(labels):
            gesture_item = QTableWidgetItem(label)
            count_item = QTableWidgetItem(str(counts.get(label, 0)))
            count_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            self.sample_table.setItem(row, 0, gesture_item)
            self.sample_table.setItem(row, 1, count_item)
            if label == self.sample_label:
                self.sample_table.selectRow(row)
        if not self.sample_label and labels:
            self.sample_label = labels[0]
            self.sample_table.selectRow(0)

    def _select_sample_row(
        self, current_row: int, _current_column: int, _previous_row: int, _previous_column: int
    ) -> None:
        item = self.sample_table.item(current_row, 0) if current_row >= 0 else None
        self.sample_label = item.text() if item is not None else ""

    def _add_label(self) -> None:
        label = self.new_label_edit.text().strip()
        existing = {item.casefold() for item in self.dataset.labels}
        if not label:
            self._log("Enter a label name first.")
            return
        if len(label) > 48:
            self._log("Gesture labels must be 48 characters or shorter.")
            return
        if _is_reserved_gesture_label(label):
            self._log("That name is reserved for internal use.")
            return
        if label.casefold() in existing:
            self._log(f"Gesture label already exists: {label}")
            return
        self.dataset.labels.append(label)
        if not self._save_dataset():
            self.dataset.labels.pop()
            return
        self.sample_label = label
        self._refresh_gesture_choices()
        self._refresh_sample_table()
        self._log(f"Added custom gesture label: {label}")

    def _select_trigger(self, _index: int = -1) -> None:
        selected_label = self.trigger_combo.currentData()
        if selected_label == self.settings.trigger_label:
            return
        if not self._flush_action_save():
            self._set_combo_data(self.trigger_combo, self.settings.trigger_label)
            return
        updated_settings = replace(
            self.settings,
            trigger_label=selected_label,
        )
        if not self._save_and_apply_settings(updated_settings):
            self._set_combo_data(self.trigger_combo, self.settings.trigger_label)
            return
        self._refresh_gesture_choices()
        if selected_label is None:
            self._log("Trigger cleared. Action gestures run directly.")
        else:
            self._log(f"Trigger gesture set to {selected_label!r}.")

    def _remove_selected_gesture(self) -> None:
        label = self.sample_label
        if not label or label not in self.dataset.labels:
            self._log("Select a gesture to remove.")
            return
        if _is_reserved_gesture_label(label):
            self._log("The Other / unknown class is required and cannot be removed.")
            return
        if not self._flush_action_save():
            return

        sample_count = sum(sample.label == label for sample in self.dataset.samples)
        previous_dataset = GestureDataset(
            labels=self.dataset.labels.copy(),
            samples=self.dataset.samples.copy(),
        )
        previous_actions = self.actions.copy()
        previous_settings = self.settings
        updated_dataset = GestureDataset(
            labels=[item for item in self.dataset.labels if item != label],
            samples=[sample for sample in self.dataset.samples if sample.label != label],
        )
        updated_actions = self.actions.copy()
        updated_actions.pop(label, None)
        updated_trigger = (
            None if previous_settings.trigger_label == label
            else previous_settings.trigger_label
        )
        updated_settings = replace(
            previous_settings,
            trigger_label=updated_trigger,
        )
        try:
            self.store.save_dataset(updated_dataset)
            self.store.save_actions(updated_actions)
            if updated_trigger != previous_settings.trigger_label:
                self.store.save_settings(updated_settings)
        except (OSError, ValueError) as error:
            rollback_error = None
            try:
                self.store.save_dataset(previous_dataset)
                self.store.save_actions(previous_actions)
                self.store.save_settings(previous_settings)
            except (OSError, ValueError) as restore_error:
                rollback_error = restore_error
            message = f"Could not remove gesture: {error}"
            if rollback_error is not None:
                message += f" Data rollback also failed: {rollback_error}"
            QMessageBox.critical(self, "Could not remove gesture", message)
            self._log(message)
            return

        self.dataset = updated_dataset
        self.actions = updated_actions
        self.settings = updated_settings
        self.dataset_dirty = True
        self.sample_label = ""
        self.classifier = self._create_classifier(self.dataset.samples)
        self._configure_worker(reset_stabilizer=True)
        self._refresh_gesture_choices()
        self._refresh_sample_table()
        self._log(f"Removed {label!r} and {sample_count} saved sample(s).")

    def _capture_sample(self) -> None:
        label = self.sample_label
        if not label:
            self._log("Create or select a custom gesture before capturing.")
            return
        if _is_reserved_gesture_label(label):
            self._log("Other / unknown is reserved and cannot be captured.")
            return
        features = self.camera_worker.latest_features()
        if features is None:
            self._log("No valid 3D hand landmarks in the current camera frame.")
            return
        was_dirty = self.dataset_dirty
        self.dataset.samples.append(GestureSample(label, features))
        self.dataset_dirty = True
        if not self._save_dataset():
            self.dataset.samples.pop()
            self.dataset_dirty = was_dirty
            self._configure_worker()
            return
        self._configure_worker(reset_stabilizer=True)
        self._refresh_sample_table()
        count = sum(sample.label == label for sample in self.dataset.samples)
        self._log(
            f"Captured sample {count} for {label!r}. Capture more varied "
            "examples, then train."
        )

    def _train(self) -> None:
        classifier = self._create_classifier(self.dataset.samples)
        if not classifier.trained:
            self._log("Training needs samples from at least two gesture classes.")
            return
        self.classifier = classifier
        self.dataset_dirty = False
        self._configure_worker(reset_stabilizer=True)
        counts = ", ".join(
            f"{label}: {count}"
            for label, count in sorted(classifier.sample_counts.items())
        )
        self._log(f"Applied local nearest-neighbor model. Samples: {counts}")

    def _save_dataset(self) -> bool:
        try:
            self.store.save_dataset(self.dataset)
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, "Could not save gestures", str(error))
            self._log(f"DATA ERROR: {error}")
            return False
        return True

    def _on_action_selection_changed(self, _index: int = -1) -> None:
        label = self.action_combo.currentData()
        if label == self._editing_action_label:
            return
        if not self._flush_action_save():
            self.action_combo.blockSignals(True)
            self._set_combo_data(self.action_combo, self._editing_action_label)
            self.action_combo.blockSignals(False)
            return
        self._load_action_text(label)

    def _load_action_text(self, label: str | None) -> bool:
        if self._editing_action_label != label and not self._flush_action_save():
            return False
        self._editing_action_label = label
        self._action_loading = True
        self.action_editor.setPlainText(self.actions.get(label or "", ""))
        self._action_loading = False
        self._action_dirty = False
        self._set_action_save_state("Saved")
        return True

    def _on_action_text_modified(self) -> None:
        if self._action_loading or not self._editing_action_label:
            return
        self._action_dirty = True
        self._set_action_save_state("Unsaved", BLACK)
        self.action_save_timer.start()

    def _flush_action_save(self) -> bool:
        if hasattr(self, "action_save_timer"):
            self.action_save_timer.stop()
        if not self._action_dirty:
            return True
        return self._save_action()

    def _save_action(self) -> bool:
        if not self._action_dirty:
            return True
        label = self._editing_action_label
        if not label:
            self._action_dirty = False
            self._set_action_save_state("Saved")
            return True
        command = self.action_editor.toPlainText().strip()
        previous_command = self.actions.get(label)
        updated_actions = self.actions.copy()
        if command:
            updated_actions[label] = command
        else:
            updated_actions.pop(label, None)
        if updated_actions == self.actions:
            self._action_dirty = False
            self._set_action_save_state("Saved")
            return True

        self._set_action_save_state("Saving", MUTED)
        try:
            self.store.save_actions(updated_actions)
        except (OSError, ValueError) as error:
            self._set_action_save_state("Error", BLACK)
            self._log(f"ACTION DATA ERROR: {error}")
            return False
        self.actions = updated_actions
        self._action_dirty = False
        self._configure_worker()
        self._set_action_save_state("Saved", BLACK)
        if previous_command is not None and not command:
            self._log(f"Removed the PowerShell command for {label!r}.")
        return True

    def _set_action_save_state(self, text: str, color: str | None = None) -> None:
        self.action_save_status.setText(text)
        self.action_save_status.setStyleSheet(
            f"color: {color or MUTED}; background: transparent;"
        )

    def _toggle_arm(self, armed: bool) -> None:
        self.armed = armed
        self._set_arm_state()
        self._configure_worker()

    def _set_arm_state(self) -> None:
        if self.armed:
            self.arm_button.setText("Disable actions")
            self.arm_button.setProperty("armed", True)
            self._log("Command execution armed.")
        else:
            self.arm_button.setText("Enable actions")
            self.arm_button.setProperty("armed", False)
            self._log("Command execution disarmed.")
        self._repolish(self.arm_button)

    def _run_gesture_action(self, label: str, command: str) -> None:
        if self.dataset_dirty:
            self._log("Action skipped: train the changed dataset first.")
            return
        if not self.armed:
            self._log(f"Action for {label!r} skipped: commands are disarmed.")
            return
        if self.actions.get(label) != command:
            return
        try:
            process = launch_powershell(command, armed=True)
        except OSError as error:
            self._log(f"Could not start PowerShell for {label!r}: {error}")
            return
        if process is None:
            return
        self._log(f"Started PowerShell action for {label!r} (PID {process.pid}).")
        threading.Thread(
            target=self._collect_action_output,
            args=(label, process),
            daemon=True,
        ).start()

    def _collect_action_output(
        self,
        label: str,
        process: subprocess.Popen[str],
    ) -> None:
        if process.stdout is not None:
            for line in process.stdout:
                self._action_output.put(f"PS [{label}]: {line.rstrip()}")
        return_code = process.wait()
        self._action_output.put(f"Action [{label}] exited with code {return_code}.")

    def _poll_action_output(self) -> None:
        while True:
            try:
                message = self._action_output.get_nowait()
            except queue.Empty:
                break
            self._log(message)

    def _schedule_settings_save(self, _value=None) -> None:
        self.settings_save_timer.start()

    def _apply_numeric_settings(self) -> None:
        updated = replace(
            self.settings,
            max_distance=self.max_distance_spin.value(),
            min_class_margin=self.margin_spin.value(),
            trigger_timeout_seconds=self.timeout_spin.value(),
            neighbors_per_class=self.neighbors_spin.value(),
        )
        if not self._save_and_apply_settings(updated):
            self._restore_settings_controls()

    def _apply_performance_mode(self, _index: int = -1) -> None:
        performance_mode = self.performance_combo.currentData()
        if performance_mode not in PERFORMANCE_PROFILES:
            self._set_combo_data(self.performance_combo, self.settings.performance_mode)
            return
        updated = replace(self.settings, performance_mode=performance_mode)
        if not self._save_and_apply_settings(updated):
            self._set_combo_data(self.performance_combo, self.settings.performance_mode)

    def _apply_camera_selection(self, _index: int = -1) -> None:
        camera_index = self.camera_combo.currentData()
        if (
            not isinstance(camera_index, int)
            or camera_index == self.settings.camera_index
        ):
            return
        updated = replace(self.settings, camera_index=camera_index)
        if not self._save_and_apply_settings(updated):
            self._set_combo_data(self.camera_combo, self.settings.camera_index)
            return
        self._log(f"Switching to camera {camera_index}...")

    def _refresh_camera_devices(self) -> None:
        if (
            self._camera_discovery_worker is not None
            and self._camera_discovery_worker.isRunning()
        ):
            return
        self.refresh_cameras_button.setEnabled(False)
        self.refresh_cameras_button.setText("Finding...")
        self._camera_discovery_worker = CameraDiscoveryWorker(
            self.camera_worker.active_camera_index(),
            parent=self,
        )
        self._camera_discovery_worker.camerasFound.connect(
            self._set_camera_choices
        )
        self._camera_discovery_worker.errorOccurred.connect(
            self._handle_camera_discovery_error
        )
        self._camera_discovery_worker.finished.connect(
            self._camera_discovery_finished
        )
        self._camera_discovery_worker.start()

    def _set_camera_choices(self, devices: list[CameraDevice]) -> None:
        detected = {device.index: device for device in devices}
        current_index = self.settings.camera_index
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        camera_count = max(MAX_CAMERA_INDEX, current_index + 1)
        for index in range(camera_count):
            device = detected.get(index)
            label = device.label if device is not None else f"Camera {index} (try)"
            self.camera_combo.addItem(label, index)
        self._set_combo_data(self.camera_combo, current_index)
        self.camera_combo.blockSignals(False)
        if devices:
            self._log(
                "Detected cameras: "
                + ", ".join(device.label for device in devices)
            )
        else:
            self._log(
                "No cameras detected. Select a camera index to try and check "
                "Windows Settings > Privacy & security > Camera."
            )

    def _handle_camera_discovery_error(self, message: str) -> None:
        self._log(message)

    def _camera_discovery_finished(self) -> None:
        self.refresh_cameras_button.setEnabled(True)
        self.refresh_cameras_button.setText("Find cameras")
        self._camera_discovery_worker = None

    def _apply_sound_setting(self, enabled: bool) -> None:
        updated = replace(self.settings, play_confirm_sound=enabled)
        if not self._save_and_apply_settings(updated):
            self.sound_checkbox.setChecked(self.settings.play_confirm_sound)

    def _apply_background_setting(self, enabled: bool) -> None:
        updated = replace(
            self.settings,
            pause_background_ui_updates=enabled,
        )
        if not self._save_and_apply_settings(updated):
            self.pause_background_checkbox.setChecked(
                self.settings.pause_background_ui_updates
            )
        self._apply_background_mode()

    def _save_and_apply_settings(self, updated: GestureSettings) -> bool:
        if updated == self.settings:
            self.settings_status_label.setText("Saved")
            self.settings_status_label.setStyleSheet(f"color: {BLACK};")
            return True
        try:
            self.store.save_settings(updated)
        except (OSError, ValueError) as error:
            self.settings_status_label.setText("Error")
            self.settings_status_label.setStyleSheet(f"color: {BLACK};")
            self._log(f"SETTINGS ERROR: {error}")
            return False

        classifier_changed = any(
            getattr(updated, key) != getattr(self.settings, key)
            for key in ("max_distance", "min_class_margin", "neighbors_per_class")
        )
        camera_changed = updated.camera_index != self.settings.camera_index
        self.settings = updated
        if classifier_changed:
            self.classifier = self._create_classifier(self.dataset.samples)
        self._configure_worker(reset_stabilizer=classifier_changed)
        if camera_changed and hasattr(self, "camera_worker"):
            self.camera_worker.select_camera(updated.camera_index)
        self._restore_settings_controls()
        self.settings_status_label.setText("Saved")
        self.settings_status_label.setStyleSheet(f"color: {BLACK};")
        self._apply_background_mode()
        return True

    def _configure_worker(self, reset_stabilizer: bool = False) -> None:
        if not hasattr(self, "camera_worker"):
            return
        self.camera_worker.configure(
            self.settings,
            self.classifier,
            self.actions,
            dataset_dirty=self.dataset_dirty,
            armed=self.armed,
            reset_stabilizer=reset_stabilizer,
        )

    def _restore_settings_controls(self) -> None:
        for widget, value in (
            (self.max_distance_spin, self.settings.max_distance),
            (self.margin_spin, self.settings.min_class_margin),
            (self.timeout_spin, self.settings.trigger_timeout_seconds),
            (self.neighbors_spin, self.settings.neighbors_per_class),
        ):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        self._set_combo_data(self.performance_combo, self.settings.performance_mode)
        self._set_combo_data(self.camera_combo, self.settings.camera_index)
        self.sound_checkbox.setChecked(self.settings.play_confirm_sound)
        self.pause_background_checkbox.setChecked(
            self.settings.pause_background_ui_updates
        )

    def _update_performance_metrics(self) -> None:
        if self._is_visual_updates_paused():
            return
        try:
            cpu_percent = (
                self._resource_process.cpu_percent(interval=None)
                / self._logical_cpu_count
            )
            memory_bytes = self._resource_process.memory_info().rss
            total_memory_bytes = psutil.virtual_memory().total
            snapshot = self.camera_worker.performance_snapshot()
            now = time.monotonic()
            elapsed = max(now - self._performance_sampled_at, 0.001)
            measured_fps = (
                snapshot.inference_count - self._performance_sampled_frames
            ) / elapsed
            self._performance_sampled_at = now
            self._performance_sampled_frames = snapshot.inference_count
            memory_percent = memory_bytes * 100.0 / total_memory_bytes
            resolution = snapshot.camera_resolution
            resolution_text = (
                f"{resolution[0]}x{resolution[1]}"
                if resolution is not None
                else "starting"
            )
            self.resource_usage_label.setText(
                f"App CPU {cpu_percent:.1f}% of total capacity · RAM "
                f"{memory_bytes / (1024 * 1024):.0f} MB ({memory_percent:.2f}%) · "
                f"Infer {measured_fps:.1f} FPS · "
                f"Proc {snapshot.processing_ms:.0f} ms/frame · "
                f"Camera {resolution_text} · GPU off"
            )
        except (psutil.Error, OSError) as error:
            self.resource_usage_label.setText(
                f"App resource usage unavailable: {error}"
            )

    def _refresh_visuals(self) -> None:
        frame, state, camera_error = self.camera_worker.latest_snapshot()
        if camera_error and camera_error != self._last_camera_error:
            self._last_camera_error = camera_error
            self._log(camera_error)
        elif not camera_error:
            self._last_camera_error = None

        if frame is not None:
            pixmap = QPixmap.fromImage(frame).scaled(
                self.camera_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.camera_label.setPixmap(pixmap)
        if state is None or state is self._last_rendered_state:
            return

        self._last_rendered_state = state
        if state.candidate == "no hand":
            self.live_status_label.setText("No hand detected")
            self.live_status_label.setStyleSheet(f"color: {MUTED};")
        elif state.candidate == UNKNOWN:
            self.live_status_label.setText("Unknown gesture")
            self.live_status_label.setStyleSheet(f"color: {BLACK};")
        else:
            self.live_status_label.setText(f"Gesture detected: {state.candidate}")
            self.live_status_label.setStyleSheet(f"color: {BLACK};")
        self.trigger_status_label.setText(state.trigger_status)
        self.latest_features = state.features
        if self.diagnostics.isVisible():
            self._render_diagnostics(state)

    def _render_diagnostics(self, state: RecognitionFrame) -> None:
        prediction = state.prediction
        if prediction is None:
            self.diagnostics.setHtml(
                "<p><b>Recognition</b>: "
                f"{html.escape(state.status)}</p>"
                "<p>Match: — &nbsp; Distance: — &nbsp; Margin: —</p>"
                "<p>Nearest: — &nbsp; Runner-up: —</p>"
            )
            return
        self.diagnostics.setHtml(
            "<p>"
            f"<b>Match</b>: {prediction.similarity:.1%} &nbsp; "
            f"<b>Distance</b>: "
            f"{prediction.distance if prediction.distance is not None else '—'} "
            "&nbsp; <b>Margin</b>: "
            f"{prediction.class_margin:.1%}"
            "</p>"
            f"<p><b>Nearest</b>: {html.escape(prediction.nearest_label or '—')} "
            "&nbsp; <b>Runner-up</b>: "
            f"{html.escape(prediction.runner_up_label or '—')}</p>"
            f"<p><b>Status</b>: {html.escape(state.status)}"
            + (
                f" — {html.escape(prediction.rejection_reason)}"
                if prediction.rejection_reason
                else ""
            )
            + "</p>"
        )

    def _toggle_diagnostics(self, expanded: bool) -> None:
        self.diagnostics.setVisible(expanded)
        self.diagnostics_toggle.setText(
            "Hide recognition diagnostics"
            if expanded
            else "Show recognition diagnostics"
        )
        if expanded:
            _frame, state, _error = self.camera_worker.latest_snapshot()
            if state is not None:
                self._render_diagnostics(state)

    def _apply_background_mode(self, minimized: bool | None = None) -> None:
        if minimized is None:
            minimized = self.isMinimized()
        paused = minimized and self.settings.pause_background_ui_updates
        self.camera_worker.set_preview_enabled(not paused)
        if paused:
            self.ui_timer.stop()
            self.performance_timer.stop()
        else:
            self.ui_timer.start()
            self.performance_timer.start()
            self._refresh_visuals()
            if self._pending_status is not None:
                pending_status = self._pending_status
                self._pending_status = None
                self.status_label.setText(pending_status)

    def _is_visual_updates_paused(self) -> bool:
        return self.isMinimized() and self.settings.pause_background_ui_updates

    def _handle_camera_error(self, message: str) -> None:
        self.live_status_label.setText("Camera unavailable")
        self.live_status_label.setStyleSheet(f"color: {BLACK};")
        self.camera_label.setText(message)
        self._log(message)

    def _log(self, message: str) -> None:
        if self._is_visual_updates_paused():
            self._pending_status = message
            return
        self.status_label.setText(message)

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and hasattr(
            self, "camera_worker"
        ):
            self._apply_background_mode()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._flush_action_save():
            event.ignore()
            return
        self._closed = True
        for timer in (
            self.ui_timer,
            self.performance_timer,
            self.action_output_timer,
            self.action_save_timer,
            self.settings_save_timer,
        ):
            timer.stop()
        if hasattr(self, "camera_worker") and not self.camera_worker.stop():
            self._log("Waiting for camera worker to stop.")
            event.ignore()
            return
        event.accept()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record and train custom webcam hand gestures."
    )
    parser.add_argument("--camera-index", type=int, default=0)
    args = parser.parse_args()

    app = QApplication([sys.argv[0]])
    app.setStyle("Fusion")
    window = None
    try:
        print("Preparing the local hand-landmark model (first run downloads it)...")
        window = GestureLab(camera_index=args.camera_index)
        window.show()
    except (OSError, RuntimeError, ValueError, psutil.Error) as error:
        if window is not None:
            window.close()
        QMessageBox.critical(None, "Could not start F.R.I.D.A.Y.", str(error))
        return 1
    return app.exec()


_APP_STYLESHEET = f"""
QMainWindow, QWidget {{
    background: {BACKGROUND};
    color: {TEXT};
    font-family: "Segoe UI";
    font-size: 9pt;
}}
#mutedLabel {{
    color: {MUTED};
}}
#sectionHeading {{
    color: {BLACK};
    font-weight: 700;
}}
#cameraPreview {{
    background: {PANEL};
    border: 1px solid {BLACK};
}}
#liveStatus {{
    color: {BLACK};
    font-size: 14pt;
    font-weight: 700;
}}
QTabWidget::pane {{
    border: 1px solid {BORDER};
    background: {BACKGROUND};
}}
QTabBar::tab {{
    background: {BACKGROUND};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 7px 12px;
}}
QTabBar::tab:selected {{
    color: {BACKGROUND};
    background: {BLACK};
    border-color: {BLACK};
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit,
QTableWidget, QTextBrowser {{
    background: {BACKGROUND};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 5px;
    selection-background-color: {BLACK};
    selection-color: {BACKGROUND};
}}
QComboBox QAbstractItemView {{
    background: {BACKGROUND};
    color: {TEXT};
    selection-background-color: {BLACK};
    selection-color: {BACKGROUND};
}}
QHeaderView::section {{
    background: {PANEL_ALT};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 5px;
}}
QPushButton {{
    background: {BACKGROUND};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 6px 10px;
}}
QPushButton:hover {{
    background: {PANEL_ALT};
}}
QPushButton:pressed {{
    background: {GRAY};
}}
QPushButton#armButton {{
    background: {BACKGROUND};
    color: {BLACK};
    font-weight: 700;
}}
QPushButton#armButton[armed="true"] {{
    background: {BLACK};
    color: {BACKGROUND};
}}
QCheckBox {{
    spacing: 6px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
}}
QCheckBox::indicator:unchecked {{
    background: {BACKGROUND};
    border: 1px solid {BLACK};
}}
QCheckBox::indicator:checked {{
    background: {BLACK};
    border: 1px solid {BLACK};
}}
"""
