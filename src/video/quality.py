
from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class QualityConfig:

    analysis_max_side: int = 480

    min_blur_score: float = 80.0
    reference_blur_score: float = 300.0

    min_brightness: float = 25.0
    max_brightness: float = 230.0

    min_contrast: float = 15.0
    reference_contrast: float = 60.0

    min_entropy: float = 3.0

    max_dark_ratio: float = 0.80
    max_bright_ratio: float = 0.80

    min_quality_score: float = 0.35


@dataclass
class FrameQuality:

    blur_score: float
    brightness: float
    contrast: float
    entropy: float

    dark_ratio: float
    bright_ratio: float

    sharpness_score: float
    exposure_score: float
    contrast_score: float
    entropy_score: float

    quality_score: float

    accepted: bool
    rejection_reasons: tuple

    def to_dict(self):

        return asdict(self)


class FrameQualityEvaluator:

    def __init__(self, config=None):

        self.cfg = config or QualityConfig()

    def prepare_gray(self, image):

        if image.ndim == 3:

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

        else:

            gray = image.copy()

        h, w = gray.shape[:2]

        scale = min(
            1.0,
            self.cfg.analysis_max_side / max(h, w)
        )

        if scale < 1.0:

            gray = cv2.resize(
                gray,
                (
                    max(1, round(w * scale)),
                    max(1, round(h * scale))
                ),
                interpolation=cv2.INTER_AREA
            )

        return gray

    @staticmethod
    def entropy(gray):

        hist = np.bincount(
            gray.ravel(),
            minlength=256
        ).astype(np.float64)

        probabilities = hist / hist.sum()

        probabilities = probabilities[
            probabilities > 0
        ]

        return float(
            -np.sum(
                probabilities
                * np.log2(probabilities)
            )
        )

    def evaluate(self, image):

        cfg = self.cfg

        gray = self.prepare_gray(image)

        # 1. Sharpness
        blur_score = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )

        # 2. Brightness
        brightness = float(gray.mean())

        # 3. Contrast
        contrast = float(gray.std())

        # 4. Entropy
        entropy = self.entropy(gray)

        # 5. Exposure
        dark_ratio = float(
            np.mean(gray <= 15)
        )

        bright_ratio = float(
            np.mean(gray >= 240)
        )

        # Normalize metrics to [0, 1]
        sharpness_score = float(
            np.clip(
                blur_score / cfg.reference_blur_score,
                0,
                1
            )
        )

        exposure_score = float(
            np.clip(
                1.0 - dark_ratio - bright_ratio,
                0,
                1
            )
        )

        contrast_score = float(
            np.clip(
                contrast / cfg.reference_contrast,
                0,
                1
            )
        )

        entropy_score = float(
            np.clip(
                entropy / 8.0,
                0,
                1
            )
        )

        # Weighted quality fusion
        quality_score = (
            0.45 * sharpness_score
            + 0.25 * exposure_score
            + 0.15 * contrast_score
            + 0.15 * entropy_score
        )

        reasons = []

        if blur_score < cfg.min_blur_score:

            reasons.append("blur")

        if brightness < cfg.min_brightness:

            reasons.append("too_dark")

        if brightness > cfg.max_brightness:

            reasons.append("too_bright")

        if contrast < cfg.min_contrast:

            reasons.append("low_contrast")

        if entropy < cfg.min_entropy:

            reasons.append("low_entropy")

        if dark_ratio > cfg.max_dark_ratio:

            reasons.append("underexposed")

        if bright_ratio > cfg.max_bright_ratio:

            reasons.append("overexposed")

        if quality_score < cfg.min_quality_score:

            reasons.append("low_quality_score")

        return FrameQuality(
            blur_score=blur_score,
            brightness=brightness,
            contrast=contrast,
            entropy=entropy,

            dark_ratio=dark_ratio,
            bright_ratio=bright_ratio,

            sharpness_score=sharpness_score,
            exposure_score=exposure_score,
            contrast_score=contrast_score,
            entropy_score=entropy_score,

            quality_score=float(quality_score),

            accepted=len(reasons) == 0,
            rejection_reasons=tuple(reasons)
        )
