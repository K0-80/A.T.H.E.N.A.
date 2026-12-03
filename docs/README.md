# Using F.R.I.D.A.Y. Gesture Recognition

This app reads one hand from a local webcam, confirms a pose across several frames, and prints changes to the console. It currently recognizes open palm, fist, thumbs up, thumbs down, peace/V sign, and pointing. Unclear poses are reported as `unknown`; a missing hand is reported as `no hand`.

## Requirements

- Python 3.10, 3.11, 3.12, or 3.13
- A webcam
- Windows, macOS, or Linux with a working OpenCV camera backend

MediaPipe performs hand-landmark inference locally. The app does not upload camera frames.
On first run, it downloads the official MediaPipe hand-landmarker model to the local user cache and verifies its SHA-256 before use. Later runs use the cached model.
The model file is served from [Google's MediaPipe model storage](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task).

## Setup

From the repository root, create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, activate it with:

```sh
source .venv/bin/activate
```

Install the project in editable mode. This installs the runtime dependencies but does not build an installer; source changes are available immediately:

```sh
python -m pip install -e .
```

## Run

Start the app from the repository root:

```sh
python -m friday_gestures
```

Hold a gesture steadily in view. The camera preview shows the detected hand landmarks, and the console prints a gesture after it has remained stable for five consecutive frames. Press `q` or `Esc` in the preview window to stop.

Choose another camera by device index:

```sh
python -m friday_gestures --camera-index 1
```

Disable the preview window (for example, when running headless):

```sh
python -m friday_gestures --no-preview
```

When running without a preview, press `Ctrl+C` in the console to stop.

## Development

Run the classifier and stability tests without a camera:

```sh
python -m unittest discover -s tests -v
```

The geometric rules are in `src/friday_gestures/classifier.py`; ambiguous or partially formed poses return `unknown`. Add new static gesture rules there and add regression cases to `tests/test_classifier.py`. The frame-confirmation threshold is in `src/friday_gestures/app.py`.

This first version intentionally recognizes static poses only. It does not execute PC actions, save video, or include an installer.
