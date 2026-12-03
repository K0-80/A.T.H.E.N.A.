from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
MODEL_FILENAME = "hand_landmarker.task"


def _default_cache_dir() -> Path:
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "F.R.I.D.A.Y." / "models"
    return Path.home() / ".cache" / "friday-gestures" / "models"


def _has_expected_hash(path: Path) -> bool:
    if not path.is_file():
        return False
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest == MODEL_SHA256


def ensure_model_path(cache_dir: Path | None = None) -> Path:
    """Return the verified local model, downloading it on first use."""
    model_path = (cache_dir or _default_cache_dir()) / MODEL_FILENAME
    temporary_path: Path | None = None
    try:
        if _has_expected_hash(model_path):
            return model_path
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(MODEL_URL, timeout=30) as response:
            model_data = response.read()
        if hashlib.sha256(model_data).hexdigest() != MODEL_SHA256:
            raise RuntimeError("Downloaded hand model did not match its expected SHA-256.")

        with tempfile.NamedTemporaryFile(
            dir=model_path.parent,
            prefix=".hand_landmarker-",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(model_data)
        os.replace(temporary_path, model_path)
        temporary_path = None
    except OSError as error:
        raise RuntimeError(
            "Could not download or save the hand model. Check your internet "
            "connection and permissions for the local model cache."
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return model_path
