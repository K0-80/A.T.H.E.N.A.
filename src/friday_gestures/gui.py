from __future__ import annotations

import argparse
import queue
import subprocess
import threading
import time
import tkinter as tk
from dataclasses import replace
from tkinter import messagebox, ttk
from typing import Callable, Protocol, Sequence

import cv2
import mediapipe as mp
import psutil
from PIL import Image, ImageTk
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from friday_gestures.actions import launch_powershell
from friday_gestures.audio import play_trigger_confirmation_sound
from friday_gestures.classifier import (
    UNKNOWN,
    CustomGestureClassifier,
    GesturePrediction,
)
from friday_gestures.features import FeatureVector, normalize_landmarks
from friday_gestures.models import ensure_model_path
from friday_gestures.performance import PERFORMANCE_PROFILES
from friday_gestures.stability import GestureStabilizer, GestureTriggerWindow
from friday_gestures.storage import (
    GestureDataset,
    GestureSettings,
    GestureSample,
    UserDataStore,
)


class NormalizedLandmark(Protocol):
    x: float
    y: float
    z: float


BACKGROUND = "#24273a"
PANEL = "#1e2030"
PANEL_ALT = "#363a4f"
BLUE = "#8aadf4"
TEAL = "#8bd5ca"
PEACH = "#f5a97f"
TEXT = "#cad3f5"
MUTED = "#a5adcb"
BORDER = "#494d64"
RED = "#ed8796"
GREEN = "#a6da95"
LAVENDER = "#b7bdf8"
NO_TRIGGER_LABEL = "None"
RESERVED_GESTURE_LABELS = frozenset(
    {"none", "other", "other / unknown", "other/unknown", "unknown", "no gesture"}
)


def _is_reserved_gesture_label(label: str) -> bool:
    return label.strip().casefold() in RESERVED_GESTURE_LABELS


def _rounded_rectangle_points(
    width: int,
    height: int,
    radius: int,
) -> tuple[int, ...]:
    return (
        radius,
        1,
        width - radius,
        1,
        width - 1,
        1,
        width - 1,
        radius,
        width - 1,
        height - radius,
        width - 1,
        height - 1,
        width - radius,
        height - 1,
        radius,
        height - 1,
        1,
        height - 1,
        1,
        height - radius,
        1,
        radius,
        1,
        1,
    )


class RoundedButton(tk.Canvas):
    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        command: Callable[[], None],
        *,
        fill: str,
        foreground: str,
        hover_fill: str,
        width: int = 120,
        height: int = 36,
    ) -> None:
        self._text = text
        self._command = command
        self._fill = fill
        self._foreground = foreground
        self._hover_fill = hover_fill
        self._hovered = False
        super().__init__(
            parent,
            width=width,
            height=height,
            bg=parent.cget("bg"),
            highlightthickness=0,
            bd=0,
            relief=tk.FLAT,
            cursor="hand2",
            takefocus=True,
        )
        self.bind("<Configure>", self._redraw)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._invoke)
        self.bind("<Return>", self._invoke)
        self.bind("<space>", self._invoke)
        self._redraw()

    def set_appearance(
        self,
        text: str,
        fill: str,
        foreground: str,
        hover_fill: str | None = None,
    ) -> None:
        self._text = text
        self._fill = fill
        self._foreground = foreground
        self._hover_fill = hover_fill or fill
        self._redraw()

    def _on_enter(self, _event=None) -> None:
        self._hovered = True
        self._redraw()

    def _on_leave(self, _event=None) -> None:
        self._hovered = False
        self._redraw()

    def _invoke(self, _event=None) -> str:
        self._command()
        return "break"

    def _redraw(self, _event=None) -> None:
        self.delete("all")
        width = max(self.winfo_width(), int(self.cget("width")))
        height = max(self.winfo_height(), int(self.cget("height")))
        radius = min(12, height // 2, width // 2)
        self.create_polygon(
            _rounded_rectangle_points(width, height, radius),
            smooth=True,
            splinesteps=12,
            fill=self._hover_fill if self._hovered else self._fill,
            outline="",
        )
        self.create_text(
            width // 2,
            height // 2,
            text=self._text,
            fill=self._foreground,
            font=("Segoe UI", 10, "bold"),
        )


class RoundedPanel(tk.Frame):
    def __init__(self, parent: tk.Widget, title: str) -> None:
        parent_background = parent.cget("bg")
        super().__init__(
            parent,
            bg=parent_background,
            highlightthickness=0,
            bd=0,
        )
        self.canvas = tk.Canvas(
            self,
            bg=parent_background,
            highlightthickness=0,
            bd=0,
        )
        self.canvas.place(relwidth=1, relheight=1)
        self.content = tk.Frame(self, bg=PANEL, padx=14, pady=12)
        self.content.place(
            x=10,
            y=10,
            relwidth=1,
            relheight=1,
            width=-20,
            height=-20,
        )
        self.bind("<Configure>", self._draw_background)
        tk.Label(
            self.content,
            text=title,
            bg=PANEL,
            fg=TEXT,
            anchor="w",
            font=("Segoe UI", 11, "bold"),
        ).pack(fill="x", pady=(0, 8))

    def _draw_background(self, _event=None) -> None:
        width = self.winfo_width()
        height = self.winfo_height()
        if width < 2 or height < 2:
            return
        self.canvas.delete("all")
        radius = min(16, height // 2, width // 2)
        self.canvas.create_polygon(
            _rounded_rectangle_points(width, height, radius),
            smooth=True,
            splinesteps=12,
            fill=PANEL,
            outline=BORDER,
        )


class GestureLab:
    def __init__(self, root: tk.Tk, camera_index: int = 0) -> None:
        self.root = root
        self.root.title("F.R.I.D.A.Y. Gestures")
        self.root.geometry("1180x820")
        self.root.minsize(980, 700)
        self.root.configure(bg=BACKGROUND)

        self.store = UserDataStore()
        self.dataset: GestureDataset = self.store.load_dataset()
        self.actions = self.store.load_actions()
        self.settings = self.store.load_settings()
        self.classifier = self._create_classifier(self.dataset.samples)
        self.dataset_dirty = False
        self.latest_features: FeatureVector | None = None
        self.last_timestamp_ms = -1
        self.closed = False
        self.armed = tk.BooleanVar(value=False)
        saved_trigger = self.settings.trigger_label
        valid_trigger = (
            saved_trigger
            if saved_trigger in self.dataset.labels
            and not _is_reserved_gesture_label(saved_trigger)
            else ""
        )
        self.settings = replace(self.settings, trigger_label=valid_trigger or None)
        self.trigger_label = tk.StringVar(value=valid_trigger or NO_TRIGGER_LABEL)
        self.saved_trigger_label = valid_trigger
        self.trigger_window = GestureTriggerWindow(
            duration_seconds=self.settings.trigger_timeout_seconds
        )
        self.action_output: queue.Queue[str] = queue.Queue()
        self.action_save_after_id: str | None = None
        self.action_editing_label: str | None = None
        self.action_text_loading = False
        self.action_text_dirty = False

        self.frame_lock = threading.Lock()
        self.stop_camera = threading.Event()
        self.latest_frame: cv2.typing.MatLike | None = None
        self.latest_result = None
        self.latest_frame_id = 0
        self.processed_frame_id = 0
        self.camera_error: str | None = None
        self.display_frame: cv2.typing.MatLike | None = None
        self.camera_image_item: int | None = None
        self.resize_callback: str | None = None
        self.performance_lock = threading.Lock()
        self.inference_count = 0
        self.latest_processing_ms = 0.0
        self.latest_camera_resolution: tuple[int, int] | None = None
        self.performance_sampled_at = time.monotonic()
        self.performance_sampled_frames = 0
        self.resource_process = psutil.Process()
        self.resource_process.cpu_percent(interval=None)
        self.logical_cpu_count = max(1, psutil.cpu_count(logical=True) or 1)

        model_path = ensure_model_path()
        self.capture = cv2.VideoCapture(camera_index)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(
                f"Could not open camera {camera_index}. Check that it is connected "
                "and not in use by another app."
            )
        initial_profile = PERFORMANCE_PROFILES[self.settings.performance_mode]
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, initial_profile.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, initial_profile.height)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.65,
            min_tracking_confidence=0.7,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.stabilizer = GestureStabilizer(required_frames=5)

        self._build_interface()
        self._refresh_gesture_choices()
        self._refresh_sample_list()
        self._set_arm_state()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.camera_thread = threading.Thread(
            target=self._camera_loop,
            name="friday-camera",
            daemon=True,
        )
        self.camera_thread.start()
        self._update_frame()
        self._poll_action_output()
        self.root.after(1000, self._update_performance_metrics)

    def _create_classifier(
        self, samples: Sequence[GestureSample]
    ) -> CustomGestureClassifier:
        return CustomGestureClassifier(
            samples,
            max_distance=self.settings.max_distance,
            min_class_margin=self.settings.min_class_margin,
            neighbors_per_class=self.settings.neighbors_per_class,
        )

    def _build_interface(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Latte.TCombobox",
            fieldbackground=BACKGROUND,
            background=PANEL_ALT,
            foreground=TEXT,
            arrowcolor=BLUE,
            bordercolor=BORDER,
            padding=5,
        )
        style.map(
            "Latte.TCombobox",
            fieldbackground=[("readonly", BACKGROUND)],
            foreground=[("readonly", TEXT)],
        )
        style.configure(
            "Latte.Treeview",
            background=BACKGROUND,
            fieldbackground=BACKGROUND,
            foreground=TEXT,
            rowheight=25,
            borderwidth=0,
        )
        style.map(
            "Latte.Treeview",
            background=[("selected", LAVENDER)],
            foreground=[("selected", BACKGROUND)],
        )
        style.configure(
            "Latte.Treeview.Heading",
            background=PANEL_ALT,
            foreground=TEXT,
            relief="flat",
        )

        header = tk.Frame(self.root, bg=BACKGROUND, padx=20, pady=12)
        header.pack(fill="x")
        tk.Label(
            header,
            text="F.R.I.D.A.Y.",
            bg=BACKGROUND,
            fg=BLUE,
            font=("Segoe UI", 20, "bold"),
        ).pack(side="left")
        tk.Label(
            header,
            text="Custom gesture training",
            bg=BACKGROUND,
            fg=MUTED,
            font=("Segoe UI", 10),
        ).pack(side="left", padx=14, pady=(5, 0))
        tk.Frame(self.root, bg=BORDER, height=1).pack(fill="x", padx=20)

        body = tk.Frame(self.root, bg=BACKGROUND, padx=20, pady=14)
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        camera_shell = self._panel(body, "Camera")
        camera_shell.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        controls_shell = self._panel(body, "Training and actions")
        controls_shell.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        camera_panel = camera_shell.content
        controls_panel = controls_shell.content

        self.camera_canvas = tk.Canvas(
            camera_panel,
            width=640,
            height=320,
            bg=BACKGROUND,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        self.camera_canvas.pack(fill="both", expand=True, padx=4, pady=(2, 8))
        self.live_status = tk.Label(
            camera_panel,
            text="Waiting for camera...",
            bg=PANEL,
            fg=BLUE,
            anchor="w",
            font=("Segoe UI", 10, "bold"),
            padx=4,
            pady=5,
        )
        self.live_status.pack(fill="x", padx=4, pady=(0, 4))
        tk.Label(
            camera_panel,
            text="Landmark depth is relative: peach is closer, blue is farther.",
            bg=PANEL,
            fg=MUTED,
            anchor="w",
            font=("Segoe UI", 9),
            padx=4,
            pady=3,
        ).pack(fill="x", padx=4, pady=(0, 6))
        self._build_diagnostics(camera_panel)
        self.camera_canvas.bind("<Configure>", self._on_camera_canvas_resize)

        self._build_scrollable_controls(controls_panel)
        self._build_training_controls(self.controls_content)
        self._build_trigger_controls(self.controls_content)
        self._build_action_controls(self.controls_content)
        self._build_settings_controls(self.controls_content)
        self._build_status_bar()

    def _build_scrollable_controls(self, parent: tk.Frame) -> None:
        self.controls_canvas = tk.Canvas(
            parent,
            bg=PANEL,
            highlightthickness=0,
            bd=0,
        )
        self.controls_scrollbar = ttk.Scrollbar(
            parent,
            orient="vertical",
            command=self.controls_canvas.yview,
        )
        self.controls_canvas.configure(yscrollcommand=self.controls_scrollbar.set)
        self.controls_scrollbar.pack(side="right", fill="y")
        self.controls_canvas.pack(side="left", fill="both", expand=True)
        self.controls_content = tk.Frame(self.controls_canvas, bg=PANEL)
        self.controls_window = self.controls_canvas.create_window(
            (0, 0), window=self.controls_content, anchor="nw"
        )
        self.controls_content.bind("<Configure>", self._update_controls_scrollregion)
        self.controls_canvas.bind("<Configure>", self._resize_controls_content)

    def _update_controls_scrollregion(self, _event=None) -> None:
        self.controls_canvas.configure(
            scrollregion=self.controls_canvas.bbox("all")
        )

    def _resize_controls_content(self, event) -> None:
        self.controls_canvas.itemconfigure(
            self.controls_window,
            width=event.width,
        )

    def _build_diagnostics(self, parent: tk.Frame) -> None:
        tk.Label(
            parent,
            text="Recognition diagnostics",
            bg=PANEL,
            fg=TEXT,
            anchor="w",
            font=("Segoe UI", 9, "bold"),
            padx=4,
            pady=2,
        ).pack(fill="x", padx=4)
        self.diagnostic_text = tk.Text(
            parent,
            width=82,
            height=4,
            bg=PANEL_ALT,
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            font=("Consolas", 9),
            padx=8,
            pady=6,
            wrap="word",
            state="disabled",
            highlightthickness=0,
        )
        self.diagnostic_text.pack(fill="x", padx=4, pady=(0, 4))
        for tag, color in (
            ("label", MUTED),
            ("good", GREEN),
            ("warning", PEACH),
            ("bad", RED),
            ("nearest", BLUE),
            ("runner-up", TEAL),
        ):
            self.diagnostic_text.tag_configure(tag, foreground=color)
        self._set_diagnostics(None, "Waiting for a hand.")

    @staticmethod
    def _panel(parent: tk.Widget, title: str) -> RoundedPanel:
        return RoundedPanel(parent, title)

    def _build_training_controls(self, parent: tk.Frame) -> None:
        section = tk.Frame(parent, bg=PANEL)
        section.pack(fill="x")
        tk.Label(
            section,
            text="Create a gesture",
            bg=PANEL,
            fg=BLUE,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        self.new_label = tk.StringVar()
        label_row = tk.Frame(section, bg=PANEL)
        label_row.pack(fill="x")
        tk.Entry(
            label_row,
            textvariable=self.new_label,
            bg=PANEL_ALT,
            fg=TEXT,
            insertbackground=BLUE,
            relief="flat",
            font=("Segoe UI", 10),
        ).pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))
        self._button(label_row, "Add label", self._add_label).pack(side="left")

        self.sample_label = tk.StringVar()
        tk.Label(
            section,
            text="Capture one example per click. Vary distance, rotation, and hand orientation.",
            bg=PANEL,
            fg=MUTED,
            wraplength=480,
            justify="left",
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(10, 5))
        self.sample_table = ttk.Treeview(
            section,
            columns=("gesture", "samples"),
            show="headings",
            selectmode="browse",
            height=4,
            style="Latte.Treeview",
        )
        self.sample_table.heading("gesture", text="Gesture")
        self.sample_table.heading("samples", text="Samples")
        self.sample_table.column("gesture", anchor="w", stretch=True, width=160)
        self.sample_table.column("samples", anchor="e", stretch=False, width=85)
        self.sample_table.pack(fill="x", pady=(7, 6))
        self.sample_table.bind("<<TreeviewSelect>>", self._select_gesture_row)

        button_row = tk.Frame(section, bg=PANEL)
        button_row.pack(fill="x")
        self._button(button_row, "Capture sample", self._capture_sample).pack(
            side="left", fill="x", expand=True, padx=(0, 5)
        )
        self._button(
            button_row,
            "Remove gesture",
            self._remove_selected_gesture,
            accent=RED,
        ).pack(
            side="left", fill="x", expand=True, padx=(5, 0)
        )
        self._button(section, "Train model", self._train, accent=TEAL).pack(
            fill="x", pady=(6, 0)
        )

    def _build_trigger_controls(self, parent: tk.Frame) -> None:
        section = tk.Frame(parent, bg=PANEL)
        section.pack(fill="x", pady=(14, 0))
        tk.Label(
            section,
            text="Trigger gesture",
            bg=PANEL,
            fg=BLUE,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 3))
        tk.Label(
            section,
            text="Optional: choose None to run actions without a trigger.",
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(0, 5))
        self.trigger_combo = ttk.Combobox(
            section,
            textvariable=self.trigger_label,
            state="readonly",
            style="Latte.TCombobox",
        )
        self.trigger_combo.pack(fill="x")
        self.trigger_combo.bind("<<ComboboxSelected>>", self._select_trigger)
        self.trigger_status = tk.Label(
            section,
            text="Choose a trigger gesture to enable actions.",
            bg=PANEL,
            fg=MUTED,
            anchor="w",
            font=("Segoe UI", 9),
            pady=4,
        )
        self.trigger_status.pack(fill="x")

    def _build_action_controls(self, parent: tk.Frame) -> None:
        separator = tk.Frame(parent, bg=BORDER, height=1)
        separator.pack(fill="x", pady=(10, 12))
        heading = tk.Frame(parent, bg=PANEL)
        heading.pack(fill="x", pady=(0, 6))
        tk.Label(
            heading,
            text="PowerShell action",
            bg=PANEL,
            fg=BLUE,
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left")
        self.action_save_status = tk.StringVar(value="Saved")
        self.action_save_status_label = tk.Label(
            heading,
            textvariable=self.action_save_status,
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 8),
        )
        self.action_save_status_label.pack(side="right")

        self.action_label = tk.StringVar()
        self.action_combo = ttk.Combobox(
            parent,
            textvariable=self.action_label,
            state="readonly",
            style="Latte.TCombobox",
        )
        self.action_combo.pack(fill="x")
        self.action_combo.bind(
            "<<ComboboxSelected>>", self._on_action_selection_changed
        )

        self.action_text = tk.Text(
            parent,
            height=4,
            bg=BACKGROUND,
            fg=GREEN,
            insertbackground=BLUE,
            relief="flat",
            font=("Consolas", 9),
            wrap="word",
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        self.action_text.pack(fill="x", pady=(6, 6))
        self.action_text.edit_modified(False)
        self.action_text.bind("<<Modified>>", self._on_action_text_modified)

        tk.Label(
            parent,
            text="Actions require explicit enablement. Edits save automatically.",
            bg=PANEL,
            fg=MUTED,
            wraplength=480,
            justify="left",
            font=("Segoe UI", 9),
        ).pack(anchor="w")

    def _build_settings_controls(self, parent: tk.Frame) -> None:
        separator = tk.Frame(parent, bg=BORDER, height=1)
        separator.pack(fill="x", pady=(14, 12))
        heading = tk.Frame(parent, bg=PANEL)
        heading.pack(fill="x", pady=(0, 7))
        tk.Label(
            heading,
            text="Settings",
            bg=PANEL,
            fg=BLUE,
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left")
        self.settings_status = tk.StringVar(value="Saved")
        self.settings_status_label = tk.Label(
            heading,
            textvariable=self.settings_status,
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 8),
        )
        self.settings_status_label.pack(side="right")

        self.resource_usage_label = tk.Label(
            parent,
            text="Measuring app resource use...",
            bg=PANEL,
            fg=MUTED,
            anchor="w",
            justify="left",
            font=("Segoe UI", 8),
        )
        self.resource_usage_label.pack(fill="x", pady=(0, 7))

        self.performance_mode_var = tk.StringVar(
            value=self.settings.performance_mode.title()
        )
        performance_row = tk.Frame(parent, bg=PANEL)
        performance_row.pack(fill="x", pady=(0, 5))
        tk.Label(
            performance_row,
            text="Resource profile",
            bg=PANEL,
            fg=TEXT,
            anchor="w",
            font=("Segoe UI", 9),
        ).pack(side="left", fill="x", expand=True)
        performance_selector = ttk.Combobox(
            performance_row,
            textvariable=self.performance_mode_var,
            values=("Efficiency", "Balanced", "Performance"),
            state="readonly",
            style="Latte.TCombobox",
            width=14,
        )
        performance_selector.pack(side="right")
        performance_selector.bind(
            "<<ComboboxSelected>>", self._apply_performance_mode
        )
        tk.Label(
            parent,
            text=(
                "Efficiency: 320x240 at 10 FPS; Balanced: 640x480 at 30 FPS; "
                "Performance: 1280x720 at 60 FPS. Higher profiles use more CPU "
                "and memory."
            ),
            bg=PANEL,
            fg=MUTED,
            wraplength=360,
            justify="left",
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(0, 5))

        self.setting_vars = {
            "max_distance": tk.StringVar(value=f"{self.settings.max_distance:g}"),
            "min_class_margin": tk.StringVar(
                value=f"{self.settings.min_class_margin:g}"
            ),
            "trigger_timeout_seconds": tk.StringVar(
                value=f"{self.settings.trigger_timeout_seconds:g}"
            ),
            "neighbors_per_class": tk.StringVar(
                value=str(self.settings.neighbors_per_class)
            ),
        }
        self.setting_entries: dict[str, tk.Entry] = {}
        setting_rows = (
            ("Maximum distance", "max_distance"),
            ("Minimum margin", "min_class_margin"),
            ("Trigger window (seconds)", "trigger_timeout_seconds"),
            ("Neighbors per class", "neighbors_per_class"),
        )
        for label, setting_key in setting_rows:
            row = tk.Frame(parent, bg=PANEL)
            row.pack(fill="x", pady=2)
            tk.Label(
                row,
                text=label,
                bg=PANEL,
                fg=TEXT,
                anchor="w",
                font=("Segoe UI", 9),
            ).pack(side="left", fill="x", expand=True)
            entry = tk.Entry(
                row,
                textvariable=self.setting_vars[setting_key],
                bg=PANEL_ALT,
                fg=TEXT,
                insertbackground=BLUE,
                relief="flat",
                width=10,
                justify="right",
                font=("Segoe UI", 9),
            )
            entry.pack(side="right", ipady=3)
            entry.bind(
                "<FocusOut>",
                lambda _event, key=setting_key: self._apply_setting_field(key),
            )
            entry.bind(
                "<Return>",
                lambda _event, key=setting_key: self._apply_setting_field(key),
            )
            self.setting_entries[setting_key] = entry

        self.confirm_sound_setting = tk.BooleanVar(
            value=self.settings.play_confirm_sound
        )
        tk.Checkbutton(
            parent,
            text="Play sound when trigger is recognized",
            variable=self.confirm_sound_setting,
            command=self._apply_confirm_sound_setting,
            bg=PANEL,
            fg=TEXT,
            activebackground=PANEL,
            activeforeground=TEXT,
            selectcolor=BACKGROUND,
            font=("Segoe UI", 9),
            anchor="w",
        ).pack(fill="x", pady=(7, 2))
        tk.Label(
            parent,
            text=(
                "Lower Distance rejects more poses; higher Margin requires a clearer "
                "winner. Match is derived from Distance."
            ),
            bg=PANEL,
            fg=MUTED,
            wraplength=360,
            justify="left",
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(2, 4))

    def _apply_setting_field(self, setting_key: str):
        raw_value = self.setting_vars[setting_key].get().strip()
        try:
            if setting_key == "neighbors_per_class":
                value = int(raw_value)
            else:
                value = float(raw_value)
            updated_settings = replace(self.settings, **{setting_key: value})
        except (ValueError, OverflowError) as error:
            self._restore_setting_fields()
            self._set_settings_status("Invalid", RED)
            self._log(f"SETTINGS ERROR: Invalid {setting_key}: {error}")
            return "break"

        self._save_and_apply_settings(updated_settings)
        self._restore_setting_fields()
        return "break"

    def _apply_confirm_sound_setting(self) -> None:
        updated_settings = replace(
            self.settings,
            play_confirm_sound=self.confirm_sound_setting.get(),
        )
        if not self._save_and_apply_settings(updated_settings):
            self.confirm_sound_setting.set(self.settings.play_confirm_sound)

    def _apply_performance_mode(self, _event=None):
        performance_mode = self.performance_mode_var.get().casefold()
        if performance_mode not in PERFORMANCE_PROFILES:
            self.performance_mode_var.set(self.settings.performance_mode.title())
            self._set_settings_status("Invalid", RED)
            self._log(
                f"SETTINGS ERROR: Unsupported performance profile: {performance_mode}"
            )
            return "break"
        updated_settings = replace(
            self.settings,
            performance_mode=performance_mode,
        )
        if not self._save_and_apply_settings(updated_settings):
            self.performance_mode_var.set(self.settings.performance_mode.title())
        return "break"

    def _save_and_apply_settings(self, updated_settings: GestureSettings) -> bool:
        if updated_settings == self.settings:
            self._set_settings_status("Saved", GREEN)
            return True
        try:
            self.store.save_settings(updated_settings)
        except (OSError, ValueError) as error:
            self._set_settings_status("Error", RED)
            self._log(f"SETTINGS ERROR: {error}")
            return False

        classifier_changed = any(
            getattr(updated_settings, key) != getattr(self.settings, key)
            for key in (
                "max_distance",
                "min_class_margin",
                "neighbors_per_class",
            )
        )
        timeout_changed = (
            updated_settings.trigger_timeout_seconds
            != self.settings.trigger_timeout_seconds
        )
        self.settings = updated_settings
        if classifier_changed:
            self.classifier = self._create_classifier(self.dataset.samples)
            self.stabilizer = GestureStabilizer(required_frames=5)
        if timeout_changed:
            self.trigger_window = GestureTriggerWindow(
                duration_seconds=self.settings.trigger_timeout_seconds
            )
        self.confirm_sound_setting.set(self.settings.play_confirm_sound)
        self._set_settings_status("Saved", GREEN)
        self._log("Gesture settings saved and applied.")
        return True

    def _restore_setting_fields(self) -> None:
        self.performance_mode_var.set(self.settings.performance_mode.title())
        self.setting_vars["max_distance"].set(f"{self.settings.max_distance:g}")
        self.setting_vars["min_class_margin"].set(
            f"{self.settings.min_class_margin:g}"
        )
        self.setting_vars["trigger_timeout_seconds"].set(
            f"{self.settings.trigger_timeout_seconds:g}"
        )
        self.setting_vars["neighbors_per_class"].set(
            str(self.settings.neighbors_per_class)
        )

    def _set_settings_status(self, text: str, color: str) -> None:
        self.settings_status.set(text)
        self.settings_status_label.configure(fg=color)

    def _update_performance_metrics(self) -> None:
        if self.closed:
            return
        try:
            cpu_percent = (
                self.resource_process.cpu_percent(interval=None)
                / self.logical_cpu_count
            )
            memory_bytes = self.resource_process.memory_info().rss
            total_memory_bytes = psutil.virtual_memory().total
            now = time.monotonic()
            with self.performance_lock:
                inference_count = self.inference_count
                processing_ms = self.latest_processing_ms
                resolution = self.latest_camera_resolution
            elapsed = max(now - self.performance_sampled_at, 0.001)
            measured_fps = (
                inference_count - self.performance_sampled_frames
            ) / elapsed
            self.performance_sampled_at = now
            self.performance_sampled_frames = inference_count
            memory_percent = memory_bytes * 100.0 / total_memory_bytes
            resolution_text = (
                f"{resolution[0]}x{resolution[1]}"
                if resolution is not None
                else "starting"
            )
            self.resource_usage_label.configure(
                text=(
                    f"App CPU {cpu_percent:.1f}% of total capacity · RAM "
                    f"{memory_bytes / (1024 * 1024):.0f} MB "
                    f"({memory_percent:.2f}%) · Infer {measured_fps:.1f} FPS · "
                    f"Proc {processing_ms:.0f} ms/frame · Camera {resolution_text} "
                    "· GPU off"
                ),
                fg=MUTED,
            )
        except (psutil.Error, OSError) as error:
            self.resource_usage_label.configure(
                text=f"App resource usage unavailable: {error}",
                fg=RED,
            )
        self.root.after(1000, self._update_performance_metrics)

    def _build_status_bar(self) -> None:
        status_bar = tk.Frame(self.root, bg=BACKGROUND, padx=20, pady=10)
        status_bar.pack(fill="x", side="bottom")
        self.status_label = tk.Label(
            status_bar,
            text="Ready",
            bg=BACKGROUND,
            fg=MUTED,
            anchor="w",
            font=("Segoe UI", 9),
        )
        self.status_label.pack(side="left", fill="x", expand=True, padx=(0, 16))
        self.arm_button = RoundedButton(
            status_bar,
            "Enable actions",
            self._toggle_arm,
            fill=GREEN,
            foreground=BACKGROUND,
            hover_fill=TEAL,
            width=220,
            height=48,
        )
        self.arm_button.pack(side="right")

    @staticmethod
    def _button(
        parent: tk.Widget,
        text: str,
        command,
        accent: str = BLUE,
    ) -> RoundedButton:
        return RoundedButton(
            parent,
            text,
            command,
            fill=PANEL_ALT,
            foreground=accent,
            hover_fill=BORDER,
            width=130,
            height=36,
        )

    def _refresh_gesture_choices(self) -> None:
        gesture_labels = [
            label
            for label in self.dataset.labels
            if not _is_reserved_gesture_label(label)
        ]
        if self.sample_label.get() not in gesture_labels:
            self.sample_label.set(gesture_labels[0] if gesture_labels else "")
        trigger_labels = gesture_labels
        trigger_options = [NO_TRIGGER_LABEL] + trigger_labels
        self.trigger_combo["values"] = trigger_options
        if self.trigger_label.get() not in trigger_options:
            self.trigger_label.set(NO_TRIGGER_LABEL)
        action_labels = [
            label
            for label in gesture_labels
            if label != self.trigger_label.get()
        ]
        self.action_combo["values"] = action_labels
        if self.action_label.get() not in action_labels:
            self.action_label.set(action_labels[0] if action_labels else "")
        self._load_action_text()

    def _select_trigger(self, _event=None) -> None:
        selected_label = self.trigger_label.get()
        selected_label = (
            None if selected_label == NO_TRIGGER_LABEL else selected_label
        )
        self.trigger_window.reset()
        updated_settings = replace(
            self.settings,
            trigger_label=selected_label,
        )
        try:
            self.store.save_settings(updated_settings)
        except (OSError, ValueError) as error:
            self.trigger_label.set(self.saved_trigger_label or NO_TRIGGER_LABEL)
            self._log(f"Could not save trigger gesture: {error}")
            self._refresh_gesture_choices()
            return
        self.settings = updated_settings
        self.saved_trigger_label = selected_label or ""
        self._refresh_gesture_choices()
        if selected_label is None:
            self._log("Trigger cleared. Action gestures run directly.")
        else:
            self._log(f"Trigger gesture set to {selected_label!r}.")
        self._update_trigger_status(time.monotonic())

    def _refresh_sample_list(self) -> None:
        counts = {}
        for sample in self.dataset.samples:
            counts[sample.label] = counts.get(sample.label, 0) + 1
        self.visible_sample_labels = [
            label
            for label in self.dataset.labels
            if not _is_reserved_gesture_label(label)
        ]
        selected_label = self.sample_label.get()
        for item in self.sample_table.get_children():
            self.sample_table.delete(item)
        for index, label in enumerate(self.visible_sample_labels):
            item_id = f"gesture-{index}"
            self.sample_table.insert(
                "",
                "end",
                iid=item_id,
                values=(label, counts.get(label, 0)),
            )
            if label == selected_label:
                self.sample_table.selection_set(item_id)

    def _select_gesture_row(self, _event=None) -> None:
        selection = self.sample_table.selection()
        if selection:
            row = self.sample_table.item(selection[0], "values")
            if row:
                self.sample_label.set(row[0])

    def _add_label(self) -> None:
        label = self.new_label.get().strip()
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
        self.new_label.set("")
        self.sample_label.set(label)
        self.action_label.set(label)
        self._refresh_gesture_choices()
        self._refresh_sample_list()
        self._log(f"Added custom gesture label: {label}")

    def _remove_selected_gesture(self) -> None:
        label = self.sample_label.get()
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
        previous_trigger = previous_settings.trigger_label
        updated_dataset = GestureDataset(
            labels=[item for item in self.dataset.labels if item != label],
            samples=[sample for sample in self.dataset.samples if sample.label != label],
        )
        updated_actions = self.actions.copy()
        updated_actions.pop(label, None)
        updated_trigger = None if previous_trigger == label else previous_trigger
        updated_settings = replace(previous_settings, trigger_label=updated_trigger)
        try:
            self.store.save_dataset(updated_dataset)
            self.store.save_actions(updated_actions)
            if updated_trigger != previous_trigger:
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
            messagebox.showerror("Could not remove gesture", message, parent=self.root)
            self._log(message)
            return

        self.dataset = updated_dataset
        self.actions = updated_actions
        self.settings = updated_settings
        if updated_trigger != previous_trigger:
            self.trigger_label.set(NO_TRIGGER_LABEL)
            self.saved_trigger_label = ""
        self.dataset_dirty = True
        self.stabilizer = GestureStabilizer(required_frames=5)
        self.trigger_window.reset()
        remaining_labels = [
            item
            for item in self.dataset.labels
            if not _is_reserved_gesture_label(item)
        ]
        self.sample_label.set(remaining_labels[0] if remaining_labels else "")
        self._refresh_gesture_choices()
        self._refresh_sample_list()
        self._update_trigger_status(time.monotonic())
        self._log(f"Removed {label!r} and {sample_count} saved sample(s).")

    def _capture_sample(self) -> None:
        label = self.sample_label.get()
        if not label:
            self._log("Create or select a custom gesture before capturing.")
            return
        if _is_reserved_gesture_label(label):
            self._log("Other / unknown is reserved and cannot be captured.")
            return
        if self.latest_features is None:
            self._log("No valid 3D hand landmarks in the current camera frame.")
            return
        was_dirty = self.dataset_dirty
        self.trigger_window.reset()
        self.dataset.samples.append(GestureSample(label, self.latest_features))
        self.dataset_dirty = True
        if not self._save_dataset():
            self.dataset.samples.pop()
            self.dataset_dirty = was_dirty
            return
        self._refresh_sample_list()
        self._log(
            f"Captured sample {sum(s.label == label for s in self.dataset.samples)} "
            f"for {label!r}. Capture more varied examples, then train."
        )

    def _train(self) -> None:
        classifier = self._create_classifier(self.dataset.samples)
        if not classifier.trained:
            self._log("Training needs samples from at least two gesture classes.")
            return
        self.classifier = classifier
        self.dataset_dirty = False
        self.stabilizer = GestureStabilizer(required_frames=5)
        self.trigger_window.reset()
        counts = ", ".join(
            f"{label}: {count}"
            for label, count in sorted(classifier.sample_counts.items())
        )
        self._log(f"Applied local nearest-neighbor model. Samples: {counts}")

    def _save_dataset(self) -> bool:
        try:
            self.store.save_dataset(self.dataset)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not save gestures", str(error), parent=self.root)
            self._log(f"DATA ERROR: {error}")
            return False
        self._refresh_gesture_choices()
        return True

    def _on_action_selection_changed(self, _event=None) -> None:
        self._load_action_text()

    def _load_action_text(self, _event=None) -> None:
        label = self.action_label.get()
        previous_label = self.action_editing_label
        if not self._flush_action_save():
            self.action_label.set(previous_label or "")
            return
        self.action_editing_label = label or None

        self.action_text_loading = True
        try:
            self.action_text.delete("1.0", tk.END)
            if label in self.actions:
                self.action_text.insert("1.0", self.actions[label])
            self.action_text.edit_modified(False)
        finally:
            self.action_text_loading = False
        self.action_text_dirty = False
        self._set_action_save_state("Saved", GREEN)

    def _on_action_text_modified(self, _event=None) -> None:
        if not self.action_text.edit_modified():
            return
        self.action_text.edit_modified(False)
        if self.action_text_loading:
            return
        if not self.action_editing_label:
            return

        self.action_text_dirty = True
        self._set_action_save_state("Unsaved", PEACH)
        if self.action_save_after_id is not None:
            self.root.after_cancel(self.action_save_after_id)
        self.action_save_after_id = self.root.after(500, self._save_action)

    def _flush_action_save(self) -> bool:
        if self.action_save_after_id is not None:
            self.root.after_cancel(self.action_save_after_id)
            self.action_save_after_id = None
        if not self.action_text_dirty:
            return True
        return self._save_action()

    def _save_action(self) -> bool:
        self.action_save_after_id = None
        if not self.action_text_dirty:
            return True
        label = self.action_editing_label
        if not label:
            self.action_text_dirty = False
            self._set_action_save_state("Saved", GREEN)
            return True

        command = self.action_text.get("1.0", "end-1c").strip()
        previous_command = self.actions.get(label)
        updated_actions = self.actions.copy()
        if command:
            updated_actions[label] = command
        else:
            updated_actions.pop(label, None)
        if updated_actions == self.actions:
            self.action_text_dirty = False
            self._set_action_save_state("Saved", GREEN)
            return True
        self._set_action_save_state("Saving", BLUE)
        try:
            self.store.save_actions(updated_actions)
        except (OSError, ValueError) as error:
            self._set_action_save_state("Error", RED)
            self._log(f"ACTION DATA ERROR: {error}")
            return False
        self.actions = updated_actions
        self.action_text_dirty = False
        self._set_action_save_state("Saved", GREEN)
        if previous_command is not None and not command:
            self._log(f"Removed the PowerShell command for {label!r}.")
        return True

    def _set_action_save_state(self, text: str, color: str) -> None:
        self.action_save_status.set(text)
        self.action_save_status_label.configure(fg=color)

    def _set_arm_state(self) -> None:
        if self.armed.get():
            self.arm_button.set_appearance(
                "Disable actions", RED, BACKGROUND, hover_fill=PEACH
            )
            self._log("Command execution armed.")
        else:
            self.arm_button.set_appearance(
                "Enable actions", GREEN, BACKGROUND, hover_fill=TEAL
            )
            self._log("Command execution disarmed.")

    def _toggle_arm(self) -> None:
        self.armed.set(not self.armed.get())
        self._set_arm_state()

    def _camera_loop(self) -> None:
        try:
            applied_mode = self.settings.performance_mode
            next_frame_at = time.monotonic()
            while not self.stop_camera.is_set():
                performance_mode = self.settings.performance_mode
                profile = PERFORMANCE_PROFILES[performance_mode]
                if performance_mode != applied_mode:
                    self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, profile.width)
                    self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, profile.height)
                    applied_mode = performance_mode

                delay = next_frame_at - time.monotonic()
                if delay > 0 and self.stop_camera.wait(delay):
                    break
                frame_started_at = time.monotonic()
                next_frame_at = frame_started_at + 1.0 / profile.max_fps
                success, frame = self.capture.read()
                if not success:
                    with self.frame_lock:
                        self.camera_error = "Camera read failed."
                    self.stop_camera.wait(0.03)
                    continue

                processing_started_at = time.perf_counter()
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = max(
                    time.monotonic_ns() // 1_000_000,
                    self.last_timestamp_ms + 1,
                )
                self.last_timestamp_ms = timestamp_ms
                result = self.landmarker.detect_for_video(image, timestamp_ms)
                height, width = frame.shape[:2]
                with self.frame_lock:
                    self.latest_frame = frame
                    self.latest_result = result
                    self.latest_frame_id += 1
                    self.camera_error = None
                with self.performance_lock:
                    self.inference_count += 1
                    self.latest_processing_ms = (
                        time.perf_counter() - processing_started_at
                    ) * 1000.0
                    self.latest_camera_resolution = (width, height)
        except (RuntimeError, cv2.error) as error:
            with self.frame_lock:
                self.camera_error = f"Camera processing failed: {error}"

    def _update_frame(self) -> None:
        if self.closed:
            return
        with self.frame_lock:
            frame_id = self.latest_frame_id
            frame_is_new = (
                frame_id != self.processed_frame_id and self.latest_frame is not None
            )
            frame = self.latest_frame.copy() if frame_is_new else None
            result = self.latest_result
            camera_error = self.camera_error
        if frame_id != self.processed_frame_id and frame is not None:
            self.processed_frame_id = frame_id
            self._process_frame(frame, result)
        elif camera_error:
            self.live_status.configure(text=camera_error, fg=RED)
        self._update_trigger_status(time.monotonic())
        self.root.after(16, self._update_frame)

    def _process_frame(self, frame: cv2.typing.MatLike, result) -> None:
        height, width = frame.shape[:2]
        hands = result.hand_landmarks or []
        prediction: GesturePrediction | None = None

        if hands:
            handedness = None
            if result.handedness and result.handedness[0]:
                handedness = result.handedness[0][0].category_name
            self.latest_features = normalize_landmarks(
                hands[0], width, height, handedness
            )
            if self.classifier.trained and not self.dataset_dirty:
                prediction = self.classifier.predict(self.latest_features)
                candidate = prediction.label
            else:
                candidate = UNKNOWN
            self.live_status.configure(
                text=f"Gesture: {candidate}",
                fg=PEACH if candidate == UNKNOWN else GREEN,
            )
            if self.dataset_dirty:
                self._set_diagnostics(None, "Dataset changed; train to resume.")
            elif prediction is not None:
                self._set_diagnostics(prediction)
            else:
                self._set_diagnostics(None, "Train at least two gesture classes.")
            self._draw_landmarks(frame, hands[0])
        else:
            self.latest_features = None
            candidate = "no hand"
            self.live_status.configure(text="No hand detected", fg=MUTED)
            self._set_diagnostics(None, "No hand landmarks detected.")

        confirmed = self.stabilizer.update(candidate)
        if confirmed is not None:
            self._handle_confirmed_gesture(confirmed)

        self._show_frame(frame)

    def _set_diagnostics(
        self,
        prediction: GesturePrediction | None,
        status: str | None = None,
    ) -> None:
        self.diagnostic_text.configure(state="normal")
        self.diagnostic_text.delete("1.0", tk.END)

        if prediction is None:
            self.diagnostic_text.insert("end", "MATCH      ", "label")
            self.diagnostic_text.insert("end", "—       ", "warning")
            self.diagnostic_text.insert("end", "DISTANCE  ", "label")
            self.diagnostic_text.insert("end", "—       ", "warning")
            self.diagnostic_text.insert("end", "MARGIN  ", "label")
            self.diagnostic_text.insert("end", "—\n", "warning")
            self.diagnostic_text.insert("end", "NEAREST    ", "label")
            self.diagnostic_text.insert("end", "—\n", "nearest")
            self.diagnostic_text.insert("end", "RUNNER-UP  ", "label")
            self.diagnostic_text.insert("end", "—\n", "runner-up")
            self.diagnostic_text.insert("end", "STATUS     ", "label")
            self.diagnostic_text.insert("end", status or "Waiting.", "warning")
        else:
            accepted = prediction.label != UNKNOWN
            match_color = "good" if accepted else "bad"
            distance_color = (
                "good"
                if prediction.distance is not None
                and prediction.distance <= self.classifier.max_distance
                else "bad"
            )
            margin_color = (
                "good"
                if prediction.class_margin >= self.classifier.min_class_margin
                else "warning"
            )
            self.diagnostic_text.insert("end", "MATCH      ", "label")
            self.diagnostic_text.insert(
                "end", f"{prediction.similarity:5.1%}   ", match_color
            )
            self.diagnostic_text.insert("end", "DISTANCE  ", "label")
            distance = (
                f"{prediction.distance:.3f}"
                if prediction.distance is not None
                else "—"
            )
            self.diagnostic_text.insert("end", f"{distance:<8}", distance_color)
            self.diagnostic_text.insert("end", "MARGIN  ", "label")
            self.diagnostic_text.insert(
                "end", f"{prediction.class_margin:.1%}\n", margin_color
            )
            self.diagnostic_text.insert("end", "NEAREST    ", "label")
            self.diagnostic_text.insert(
                "end", f"{prediction.nearest_label or '—'}\n", "nearest"
            )
            self.diagnostic_text.insert("end", "RUNNER-UP  ", "label")
            self.diagnostic_text.insert(
                "end", f"{prediction.runner_up_label or '—'}\n", "runner-up"
            )
            self.diagnostic_text.insert("end", "STATUS     ", "label")
            result = (
                "Accepted"
                if accepted
                else f"Rejected — {prediction.rejection_reason or 'low confidence'}"
            )
            self.diagnostic_text.insert(
                "end", result, "good" if accepted else "bad"
            )

        self.diagnostic_text.configure(state="disabled")

    def _handle_confirmed_gesture(self, label: str) -> None:
        now = time.monotonic()
        trigger_label = self.trigger_label.get()
        if label in {UNKNOWN, "no hand"}:
            return
        if trigger_label == NO_TRIGGER_LABEL:
            self._run_gesture_action(label)
        elif label == trigger_label:
            self.trigger_window.activate(now)
            self._log(
                "Trigger recognized. Do an action gesture within "
                f"{self.settings.trigger_timeout_seconds:g} seconds."
            )
            self._play_confirm_sound()
        elif self.trigger_window.consume(now):
            self._run_gesture_action(label)

    def _update_trigger_status(self, now: float) -> None:
        trigger_label = self.trigger_label.get()
        if trigger_label == NO_TRIGGER_LABEL:
            text = "No trigger — action gestures run directly."
            color = MUTED
        else:
            remaining = self.trigger_window.remaining(now)
            if remaining > 0.0:
                text = f"Ready — {remaining:.1f}s"
                color = GREEN
            else:
                text = f"Waiting for {trigger_label!r}"
                color = MUTED
        self.trigger_status.configure(text=text, fg=color)

    def _play_confirm_sound(self) -> None:
        if not self.settings.play_confirm_sound:
            return
        try:
            play_trigger_confirmation_sound()
        except (OSError, RuntimeError) as error:
            self._log(f"Could not play trigger confirmation sound: {error}")

    def _draw_landmarks(
        self, frame: cv2.typing.MatLike, landmarks: Sequence[NormalizedLandmark]
    ) -> None:
        height, width = frame.shape[:2]
        z_values = [point.z for point in landmarks]
        z_min = min(z_values)
        z_span = max(z_values) - z_min or 1.0
        points = [
            (round(point.x * width), round(point.y * height))
            for point in landmarks
        ]
        for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(
                frame,
                points[connection.start],
                points[connection.end],
                (100, 77, 73),
                2,
            )
        for point, position in zip(landmarks, points):
            depth = max(0.0, min(1.0, (point.z - z_min) / z_span))
            color = (
                round(244 * depth + 127 * (1.0 - depth)),
                round(173 * depth + 169 * (1.0 - depth)),
                round(138 * depth + 245 * (1.0 - depth)),
            )
            cv2.circle(frame, position, 4, color, -1)

    def _show_frame(self, frame: cv2.typing.MatLike) -> None:
        self.display_frame = frame
        self._render_camera_frame()

    def _on_camera_canvas_resize(self, _event=None) -> None:
        if self.closed or self.display_frame is None:
            return
        if self.resize_callback is not None:
            self.root.after_cancel(self.resize_callback)
        self.resize_callback = self.root.after_idle(self._render_camera_frame)

    def _render_camera_frame(self) -> None:
        self.resize_callback = None
        if self.display_frame is None:
            return
        canvas_width = self.camera_canvas.winfo_width() - 2
        canvas_height = self.camera_canvas.winfo_height() - 2
        if canvas_width < 1 or canvas_height < 1:
            return

        frame_height, frame_width = self.display_frame.shape[:2]
        scale = min(canvas_width / frame_width, canvas_height / frame_height)
        display_width = max(1, round(frame_width * scale))
        display_height = max(1, round(frame_height * scale))
        resized = (
            self.display_frame
            if (display_width, display_height) == (frame_width, frame_height)
            else cv2.resize(self.display_frame, (display_width, display_height))
        )
        rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb_frame))
        x = (canvas_width - display_width) // 2
        y = (canvas_height - display_height) // 2
        if self.camera_image_item is None:
            self.camera_image_item = self.camera_canvas.create_image(
                x, y, image=photo, anchor="nw"
            )
        else:
            self.camera_canvas.coords(self.camera_image_item, x, y)
            self.camera_canvas.itemconfigure(self.camera_image_item, image=photo)
        self.camera_canvas.image = photo

    def _run_gesture_action(self, label: str) -> None:
        if self.dataset_dirty:
            self._log("Action skipped: train the changed dataset first.")
            return
        command = self.actions.get(label)
        if not command:
            self._log(f"No PowerShell command mapped to {label!r}.")
            return
        if not self.armed.get():
            self._log(f"Action for {label!r} skipped: commands are disarmed.")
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

    def _collect_action_output(self, label: str, process: subprocess.Popen[str]) -> None:
        if process.stdout is not None:
            for line in process.stdout:
                self.action_output.put(f"PS [{label}]: {line.rstrip()}")
        return_code = process.wait()
        self.action_output.put(f"Action [{label}] exited with code {return_code}.")

    def _poll_action_output(self) -> None:
        if self.closed:
            return
        while True:
            try:
                line = self.action_output.get_nowait()
            except queue.Empty:
                break
            self._log(line)
        self.root.after(100, self._poll_action_output)

    def _log(self, message: str) -> None:
        if not hasattr(self, "status_label"):
            return
        self.status_label.configure(text=message)

    def close(self) -> None:
        if not self._flush_action_save():
            return
        self.closed = True
        self.stop_camera.set()
        self.capture.release()
        self.camera_thread.join()
        self.landmarker.close()
        self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record and train custom webcam hand gestures."
    )
    parser.add_argument("--camera-index", type=int, default=0)
    args = parser.parse_args()

    root = None
    try:
        print("Preparing the local hand-landmark model (first run downloads it)...")
        root = tk.Tk()
        GestureLab(root, camera_index=args.camera_index)
    except (OSError, RuntimeError, ValueError, tk.TclError) as error:
        if root is not None:
            root.destroy()
        print(f"Error: {error}")
        return 1
    root.mainloop()
    return 0
