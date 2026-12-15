
from dataclasses import dataclass
from typing import Tuple


@dataclass
class VideoConfig:

    # Frame processing
    max_frame_width: int = 640
    target_fps: int = 30

    # Recognition
    recognition_interval_sec: float = 1.0
    candidate_levels: Tuple[int, ...] = (5, 10, 20)
    top_k: int = 5

    # Asynchronous processing
    queue_size: int = 1

    # Frame quality
    min_blur_score: float = 80.0
    min_brightness: float = 25.0
    max_brightness: float = 230.0

    # Temporal fusion
    temporal_alpha: float = 0.4
    history_size: int = 10
    min_stable_predictions: int = 3

    # Optical Flow
    max_corners: int = 200
    quality_level: float = 0.01
    min_distance: int = 7

    lk_window_size: int = 21
    lk_max_level: int = 3
    lk_max_iterations: int = 30
    lk_epsilon: float = 0.01

    forward_backward_threshold: float = 1.5

    # Geometric verification
    ransac_threshold: float = 3.0
    min_tracking_points: int = 12
    min_tracking_inlier_ratio: float = 0.5

    # Tracking recovery
    max_tracking_age_sec: float = 5.0
    max_lost_frames: int = 5

    # Scene change
    scene_change_threshold: float = 0.5

    # Reproducibility
    random_seed: int = 42
