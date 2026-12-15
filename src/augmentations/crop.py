"""Extracted unchanged from 02_query_generation.ipynb; BGR uint8 images."""
import cv2
import numpy as np

# Original notebook cell 12 (zero-based)
def generate_crop(
    image,
    area_ratio,
    rng,
    min_variance=100.0,
    max_attempts=30
):
    if not 0 < area_ratio <= 1:
        raise ValueError("Invalid area ratio")

    h, w = image.shape[:2]

    scale = np.sqrt(area_ratio)

    crop_w = max(1, int(round(w * scale)))
    crop_h = max(1, int(round(h * scale)))

    for attempt in range(max_attempts):

        x = int(rng.integers(0, w - crop_w + 1))
        y = int(rng.integers(0, h - crop_h + 1))

        crop = image[
            y:y + crop_h,
            x:x + crop_w
        ].copy()

        gray = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2GRAY
        )

        variance = float(np.var(gray))

        if variance >= min_variance:

            metadata = {
                "crop_x": x,
                "crop_y": y,
                "crop_width": crop_w,
                "crop_height": crop_h,
                "area_ratio": area_ratio,
                "actual_area_ratio": (
                    crop_w * crop_h / (w * h)
                ),
                "variance": variance,
                "attempts": attempt + 1
            }

            return crop, metadata

    return None, None
