from pathlib import Path

try:
    import winsound
except ImportError:
    winsound = None


CONFIRM_SOUND_PATH = (
    Path(__file__).parent / "assets" / "sounds" / "confirmSound.wav"
)


def play_trigger_confirmation_sound() -> None:
    if winsound is None:
        raise OSError("Native confirmation sound playback is only available on Windows.")
    winsound.PlaySound(
        str(CONFIRM_SOUND_PATH),
        winsound.SND_FILENAME | winsound.SND_ASYNC,
    )
