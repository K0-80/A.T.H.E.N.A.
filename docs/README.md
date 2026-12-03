# F.R.I.D.A.Y. Custom Gesture Lab

This Windows desktop app lets you record your own static hand gestures, train a lightweight local landmark classifier, and optionally map each gesture to a PowerShell command. It uses MediaPipe for hand detection and 3D landmarks only; the pretrained canned gesture recognizer is not used.

## Requirements and setup

- Windows 10/11
- Python 3.10, 3.11, 3.12, or 3.13
- A webcam

Create a virtual environment and install the app from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Run the GUI:

```powershell
python -m friday_gestures
```

If needed, choose a different camera:

```powershell
python -m friday_gestures --camera-index 1
```

The first launch downloads MediaPipe's hand-landmark model to your local app-data folder and verifies its SHA-256. The gesture classifier itself is trained only from your saved examples.

MediaPipe may print an internal Clearcut telemetry warning (including `FAILED_PRECONDITION`) to the console. It is separate from landmark inference; if the preview and live status keep updating, gesture recognition is still running.

## Record and train gestures

1. Type a gesture name, such as `peace`, and click **Add gesture** in the Training tab.
2. Select its row in the gesture table and hold the pose clearly in the preview.
3. Click **Capture sample** once per example. Move your hand closer and farther away, rotate it, and capture both palm-facing and back-of-hand-facing views when those should mean the same gesture.
4. Capture examples for at least two of your custom gesture classes. **Other / unknown** is reserved for the app and is not available for sample capture.
5. Click **Train model**. New captures are saved locally and do not affect live recognition until you train the model.

To remove a custom gesture, select its table row and click **Remove gesture**. It is removed immediately along with its samples and PowerShell action; the required **Other / unknown** class cannot be removed. Negative samples already saved under that class are preserved and continue to help reject false matches.

The features use all 21 MediaPipe landmarks, including estimated relative depth (`z`), normalized for hand position, scale, and 3D rotation. The preview colors landmarks by relative depth (peach closer, blue farther). It does not save camera images. Collect multiple examples for each label and keep the whole hand visible with even lighting.

Expand **Recognition diagnostics** below the preview to see the nearest-example match score, distance, runner-up class, and class margin. These are classifier diagnostics, **not measured accuracy percentages**. A pose is rejected as `unknown` when it is too far from saved examples or too close to another class. Capture varied examples of each custom gesture, including different distances and rotations, to reduce unwanted matches.

The classifier recognizes still poses, not movement sequences.

## Set the trigger gesture

Choose **None** as the **Trigger gesture** in Settings to run action gestures directly, or select a trained custom gesture to require that pose first. With a trigger selected, perform an action gesture within the configured trigger window after it is recognized; the window then expires and must be opened again by repeating the trigger gesture. The confirmation sound is played when the trigger pose is confirmed if that setting is enabled. Trigger selection and timeout are saved for the next launch.

## Assign PowerShell actions

1. Select a non-trigger custom gesture in the **PowerShell** tab.
2. Enter a PowerShell script. Changes save automatically after a short pause; the indicator beside the heading reports the save state. Clearing the editor removes that gesture's command.
3. Leave command execution disarmed while collecting samples and testing.
4. Click **Enable actions** below the left-side tabs when you are ready. It changes to **Disable actions** while enabled and always starts disabled after relaunch.

Commands run without a per-trigger confirmation while the global arm switch is on. A command launches once for a stable action gesture after the selected trigger, or directly when **None** is selected—not on every camera frame. Scripts run under your current Windows account in a non-interactive `powershell.exe` process; they are not elevated. The status line shows the latest command output and exit code. Disarm before editing or testing mappings. Review scripts carefully: PowerShell can modify files, settings, and other parts of your system.

## Recognition settings

The **Settings** tab reports F.R.I.D.A.Y.'s process CPU share, resident RAM, measured inference FPS and processing time, and the camera's actual frame size. CPU is shown as a share of total logical CPU capacity; RAM includes the share of installed physical memory. This is app usage, not overall system usage. The current MediaPipe configuration uses CPU inference; GPU usage is off.

Choose a resource profile to change camera resolution and cap inference rate. **Efficiency** requests 320x240 at 10 FPS, **Balanced** requests 640x480 at 30 FPS, and **Performance** requests 1280x720 at 60 FPS. Higher profiles can improve hand detail and responsiveness but use more CPU and memory. Efficiency may reduce reliability for small or distant hands. Settings save immediately. Camera backends may not support every requested resolution; the displayed actual frame size lets you verify what the camera applied.

The other recognition controls adjust maximum landmark distance, minimum class margin, trigger-window duration, and nearest examples per gesture class. Valid changes save and apply when you leave a field or press Enter. **Match** remains a diagnostic derived from distance, not a separate threshold. The confirmation-sound toggle is enabled by default; playback uses Windows' built-in sound player. By default, minimizing the window pauses preview rendering and UI refreshes while recognition and actions continue at the selected frame rate; this can be disabled in Settings.

## Local data and development

Gesture samples and PowerShell mappings are stored outside the repository in:

```text
%LOCALAPPDATA%\F.R.I.D.A.Y.\
```

The dataset is `gesture-data.json`, action mappings are `actions.json`, and the trigger and recognition settings are stored in `settings.json`. Back these up before editing them manually.

Run tests without opening the GUI or executing any PowerShell commands:

```powershell
python -m unittest discover -s tests -v
```

The GUI is a plain black-and-white layout with Training, PowerShell, and Settings tabs on the left and the full camera preview on the right. It uses the native Windows title bar. The camera frame fits inside the preview without cropping. Installer packaging and dynamic gestures are not included yet.
