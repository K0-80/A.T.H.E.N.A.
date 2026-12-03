from dataclasses import dataclass


@dataclass(frozen=True)
class PerformanceProfile:
    width: int
    height: int
    max_fps: int


DEFAULT_PERFORMANCE_MODE = "balanced"
PERFORMANCE_PROFILES = {
    "efficiency": PerformanceProfile(width=320, height=240, max_fps=10),
    "balanced": PerformanceProfile(width=640, height=480, max_fps=30),
    "performance": PerformanceProfile(width=1280, height=720, max_fps=60),
}
