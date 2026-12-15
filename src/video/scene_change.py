
from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class SceneChangeConfig:

    analysis_size: int = 128

    histogram_bins_h: int = 24

    histogram_bins_s: int = 16

    histogram_weight: float = 0.50

    intensity_weight: float = 0.35

    edge_weight: float = 0.15

    change_threshold: float = 0.32

    strong_change_threshold: float = 0.48

    confirmation_frames: int = 2

    cooldown_sec: float = 0.5


@dataclass
class SceneChangeResult:

    changed: bool

    histogram_distance: float

    intensity_difference: float

    edge_difference: float

    scene_score: float

    pending_count: int

    reason: str

    def to_dict(self):

        return asdict(self)


class SceneChangeDetector:

    def __init__(self, config=None):

        self.cfg = config or SceneChangeConfig()

        self.reset()

    def reset(self):

        self.reference = None

        self.pending_count = 0

        self.last_change_timestamp = -float("inf")

    # ====================================================
    # FEATURE EXTRACTION
    # ====================================================

    def extract_features(self, image):

        cfg = self.cfg

        resized = cv2.resize(

            image,

            (cfg.analysis_size, cfg.analysis_size),

            interpolation=cv2.INTER_AREA
        )

        hsv = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2HSV
        )

        histogram = cv2.calcHist(

            [hsv],

            [0, 1],

            None,

            [
                cfg.histogram_bins_h,
                cfg.histogram_bins_s
            ],

            [0, 180, 0, 256]
        )

        histogram = cv2.normalize(

            histogram,

            None,

            alpha=1,

            norm_type=cv2.NORM_L1
        )

        gray = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2GRAY
        )

        edges = cv2.Canny(
            gray,
            50,
            150
        )

        return {

            "histogram": histogram,

            "gray": gray.astype(np.float32),

            "edges": edges.astype(np.float32) / 255.0
        }

    # ====================================================
    # SCENE COMPARISON
    # ====================================================

    def compare(self, previous, current):

        histogram_distance = float(

            cv2.compareHist(

                previous["histogram"],

                current["histogram"],

                cv2.HISTCMP_BHATTACHARYYA
            )
        )

        intensity_difference = float(

            np.mean(

                np.abs(

                    previous["gray"]
                    - current["gray"]
                )
            ) / 255.0
        )

        edge_difference = float(

            np.mean(

                np.abs(

                    previous["edges"]
                    - current["edges"]
                )
            )
        )

        score = (

            self.cfg.histogram_weight
            * histogram_distance

            + self.cfg.intensity_weight
            * intensity_difference

            + self.cfg.edge_weight
            * edge_difference
        )

        return (

            histogram_distance,

            intensity_difference,

            edge_difference,

            float(score)
        )

    # ====================================================
    # SCENE CHANGE DETECTION
    # ====================================================

    def update(self, image, timestamp):

        cfg = self.cfg

        current = self.extract_features(image)

        if self.reference is None:

            self.reference = current

            return SceneChangeResult(

                changed=False,

                histogram_distance=0.0,

                intensity_difference=0.0,

                edge_difference=0.0,

                scene_score=0.0,

                pending_count=0,

                reason="initialization"
            )

        hist, intensity, edge, score = self.compare(

            self.reference,

            current
        )

        changed = False

        elapsed = (

            timestamp
            - self.last_change_timestamp
        )

        if elapsed < cfg.cooldown_sec:

            self.pending_count = 0

            self.reference = current

            reason = "cooldown"

        elif score >= cfg.strong_change_threshold:

            changed = True

            reason = "strong_scene_change"

        elif score >= cfg.change_threshold:

            self.pending_count += 1

            if (
                self.pending_count
                >= cfg.confirmation_frames
            ):

                changed = True

                reason = "confirmed_scene_change"

            else:

                reason = "pending_confirmation"

                # Keep the old reference until confirmation.

        else:

            self.pending_count = 0

            self.reference = current

            reason = "same_scene"

        if changed:

            self.last_change_timestamp = timestamp

            self.pending_count = 0

            self.reference = current

        return SceneChangeResult(

            changed=changed,

            histogram_distance=hist,

            intensity_difference=intensity,

            edge_difference=edge,

            scene_score=score,

            pending_count=self.pending_count,

            reason=reason
        )
