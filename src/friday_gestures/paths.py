from __future__ import annotations

import os
from pathlib import Path


def user_data_dir() -> Path:
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "F.R.I.D.A.Y."
        return Path.home() / "AppData" / "Local" / "F.R.I.D.A.Y."
    return Path.home() / ".local" / "share" / "friday-gestures"
