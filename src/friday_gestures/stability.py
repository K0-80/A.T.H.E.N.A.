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
