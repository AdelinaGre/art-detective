
from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class SamplingConfig:

    min_interval_sec: float = 1.0

    max_interval_sec: float = 3.0

    visual_change_threshold: float = 0.06

    recovery_interval_sec: float = 0.5

    min_quality_score: float = 0.35

    comparison_size: int = 64


@dataclass
class SamplingDecision:

    selected: bool

    reason: str

    visual_change: float

    time_since_last: float

    quality_score: float

    def to_dict(self):

        return asdict(self)


class AdaptiveFrameSampler:

    def __init__(self, config=None):

        self.cfg = config or SamplingConfig()

        self.reset()

    def reset(self):

        self.last_selected_timestamp = None

        self.last_selected_preview = None

        self.selected_count = 0

        self.skipped_count = 0

    def preview(self, image):

        if image.ndim == 3:

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

        else:

            gray = image

        return cv2.resize(
            gray,
            (
                self.cfg.comparison_size,
                self.cfg.comparison_size
            ),
            interpolation=cv2.INTER_AREA
        ).astype(np.float32)

    def visual_difference(self, preview):

        if self.last_selected_preview is None:

            return 1.0

        return float(
            np.mean(
                np.abs(
                    preview
                    - self.last_selected_preview
                )
            ) / 255.0
        )

    def decide(
        self,
        packet,
        quality,
        tracking_lost=False,
        inference_busy=False
    ):

        cfg = self.cfg

        preview = self.preview(
            packet.image
        )

        difference = self.visual_difference(
            preview
        )

        if self.last_selected_timestamp is None:

            elapsed = float("inf")

        else:

            elapsed = (
                packet.timestamp
                - self.last_selected_timestamp
            )

        selected = False

        if inference_busy:

            reason = "inference_busy"

        elif (
            not quality.accepted
            or quality.quality_score < cfg.min_quality_score
        ):

            reason = "low_quality"

        elif self.last_selected_timestamp is None:

            selected = True
            reason = "initial_recognition"

        elif (
            tracking_lost
            and elapsed >= cfg.recovery_interval_sec
        ):

            selected = True
            reason = "tracking_recovery"

        elif elapsed < cfg.min_interval_sec:

            reason = "minimum_interval"

        elif elapsed >= cfg.max_interval_sec:

            selected = True
            reason = "periodic_refresh"

        elif difference >= cfg.visual_change_threshold:

            selected = True
            reason = "visual_change"

        else:

            reason = "redundant_frame"

        if selected:

            self.last_selected_timestamp = (
                packet.timestamp
            )

            self.last_selected_preview = (
                preview.copy()
            )

            self.selected_count += 1

        else:

            self.skipped_count += 1

        return SamplingDecision(
            selected=selected,
            reason=reason,
            visual_change=difference,
            time_since_last=elapsed,
            quality_score=quality.quality_score
        )

    def statistics(self):

        total = (
            self.selected_count
            + self.skipped_count
        )

        return {
            "total_frames": total,

            "selected_frames":
                self.selected_count,

            "skipped_frames":
                self.skipped_count,

            "selection_rate": (
                self.selected_count / total
                if total else 0.0
            ),

            "reduction_rate": (
                self.skipped_count / total
                if total else 0.0
            )
        }
