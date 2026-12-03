<div align="center">
  <h1>A.T.H.E.N.A.</h1>
  <p><strong>Adaptive Tracking &amp; Hand-Event Navigation Assistant</strong></p>
  <p>A Windows desktop app for training custom webcam hand poses and mapping a trigger-then-action gesture sequence to optional PowerShell commands.</p>

  <p>
    <a href="https://github.com/K0-80/A.T.H.E.N.A./releases">
      <img alt="Latest release" src="https://img.shields.io/github/v/release/K0-80/A.T.H.E.N.A.?style=flat-square&amp;label=latest%20release">
    </a>
    <a href="https://github.com/K0-80/A.T.H.E.N.A./releases">
      <img alt="Total release downloads" src="https://img.shields.io/github/downloads/K0-80/A.T.H.E.N.A./total?style=flat-square&amp;label=downloads">
    </a>
    <a href="https://github.com/K0-80/A.T.H.E.N.A.">
      <img alt="GitHub stars" src="https://img.shields.io/github/stars/K0-80/A.T.H.E.N.A.?style=flat-square&amp;label=stars">
    </a>
    <a href="https://github.com/K0-80/A.T.H.E.N.A./network/members">
      <img alt="GitHub forks" src="https://img.shields.io/github/forks/K0-80/A.T.H.E.N.A.?style=flat-square&amp;label=forks">
    </a>
    <a href="https://github.com/K0-80/A.T.H.E.N.A./issues">
      <img alt="Open issues" src="https://img.shields.io/github/issues/K0-80/A.T.H.E.N.A.?style=flat-square&amp;label=issues">
    </a>
  </p>

  <img
    width="900"
    alt="A.T.H.E.N.A. gesture app interface"
    src="https://github.com/user-attachments/assets/0ff5039b-88b7-4aa6-a865-1c3d37572983"
  >
</div>

## Downloads

<p>
  <a href="https://github.com/K0-80/A.T.H.E.N.A./releases">Browse releases and downloads</a>.
  There are no published releases yet (0 release downloads); the badge will update when release assets are available.
</p>

## Technology and design

<table>
  <thead>
    <tr>
      <th>Technology</th>
      <th>Role in the project</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Python 3.10–3.13</td>
      <td>Application and gesture-processing logic</td>
    </tr>
    <tr>
      <td>PySide6-Essentials</td>
      <td>Native desktop widgets and tabbed interface</td>
    </tr>
    <tr>
      <td>OpenCV</td>
      <td>Webcam capture and frame preparation</td>
    </tr>
    <tr>
      <td>MediaPipe Tasks</td>
      <td>Local hand detection and 21 three-dimensional landmarks</td>
    </tr>
    <tr>
      <td>Custom Python classifier</td>
      <td>Local nearest-neighbor matching against user-recorded samples</td>
    </tr>
    <tr>
      <td>PowerShell</td>
      <td>Optional user-defined actions, started only when explicitly enabled</td>
    </tr>
  </tbody>
</table>

The camera and recognition pipeline run in a worker thread. The app normalizes each hand's 3D landmarks and compares them with the user's saved examples; it does not ship with a set of pretrained gestures. Gesture samples, settings, and action mappings are stored locally as JSON. The project uses a `src/` package layout and `pyproject.toml`, so it can be installed in editable mode for development without rebuilding after each code change.

## Quick setup

**Requirements:** Windows 10/11, Python 3.10–3.13, and a webcam.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m friday_gestures
```

The first launch downloads and verifies the MediaPipe hand-landmark model. To choose another camera, run `python -m friday_gestures --camera-index 1`.

## Build from source

Clone the repository, then create the virtual environment and install the project as above. Run the tests with:

```powershell
python -m unittest discover -s tests -v
```

To build Python distribution files locally:

```powershell
python -m pip install --upgrade build
python -m build
```

The wheel and source archive are written to `dist/`. This builds Python packages, not a Windows installer.
