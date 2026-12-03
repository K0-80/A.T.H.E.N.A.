from math import isfinite


class GestureStabilizer:
    """Require consecutive matching frames and emit only state changes."""

    def __init__(self, required_frames: int = 5) -> None:
        if required_frames < 1:
            raise ValueError("required_frames must be at least 1")
        self.required_frames = required_frames
        self._candidate: str | None = None
        self._candidate_frames = 0
        self._last_emitted: str | None = None

    def update(self, label: str) -> str | None:
        if label == self._candidate:
            self._candidate_frames += 1
        else:
            self._candidate = label
            self._candidate_frames = 1

        if (
            self._candidate_frames >= self.required_frames
            and label != self._last_emitted
        ):
            self._last_emitted = label
            return label
        return None


class GestureTriggerWindow:
    """Keep a one-shot gesture trigger active for a bounded time."""

    def __init__(self, duration_seconds: float = 1.0) -> None:
        if not isfinite(duration_seconds) or duration_seconds <= 0.0:
            raise ValueError("duration_seconds must be greater than zero")
        self.duration_seconds = duration_seconds
        self._expires_at: float | None = None

    def activate(self, now: float) -> None:
        if not isfinite(now):
            raise ValueError("now must be finite")
        self._expires_at = now + self.duration_seconds

    def remaining(self, now: float) -> float:
        if not isfinite(now):
            raise ValueError("now must be finite")
        if self._expires_at is None:
            return 0.0
        remaining = self._expires_at - now
        if remaining <= 0.0:
            self._expires_at = None
            return 0.0
        return remaining

    def consume(self, now: float) -> bool:
        if self.remaining(now) <= 0.0:
            return False
        self._expires_at = None
        return True

    def reset(self) -> None:
        self._expires_at = None
