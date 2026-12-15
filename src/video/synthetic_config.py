
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class SyntheticVideoConfig:

    # Output video
    width: int = 640
    height: int = 480
    fps: int = 30
    duration_sec: float = 6.0
    codec: str = "mp4v"

    # Visible painting area
    initial_area_ratio: float = 0.25
    min_area_ratio: float = 0.10
    max_area_ratio: float = 0.40

    # Geometric transformations
    max_rotation_deg: float = 15.0
    perspective_strength: float = 0.08
    shake_amplitude: float = 0.025

    # Photometric transformations
    min_gamma: float = 0.6
    max_gamma: float = 1.6
    max_blur_kernel: int = 15

    # Reproducibility
    seed: int = 42

    scenarios: Tuple[str, ...] = (
        "static",
        "zoom_in",
        "zoom_out",
        "pan_horizontal",
        "pan_vertical",
        "rotation",
        "perspective",
        "illumination",
        "motion_blur",
        "camera_shake",
        "combined"
    )

    @property
    def n_frames(self):
        return round(self.fps * self.duration_sec)
