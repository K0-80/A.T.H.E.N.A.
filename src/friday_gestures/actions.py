from __future__ import annotations

import subprocess
from collections.abc import Callable, Sequence


PopenFactory = Callable[..., subprocess.Popen[str]]


def powershell_arguments(script: str) -> list[str]:
    if not script.strip():
        raise ValueError("PowerShell command cannot be empty")
    return [
        "powershell.exe",
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        script,
    ]


def launch_powershell(
    script: str,
    *,
    armed: bool,
    popen: PopenFactory = subprocess.Popen,
) -> subprocess.Popen[str] | None:
    if not armed:
        return None
    arguments: Sequence[str] = powershell_arguments(script)
    return popen(
        arguments,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
