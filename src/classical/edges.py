import cv2
import numpy as np

from .utils import (
    erode_mask,
    l1_normalize
)


def extract_edges(
    gray,
    mask,
    canny_low=50,
    canny_high=150,
    orientation_bins=18
):

    safe_mask = erode_mask(
        mask,
        radius=2
    ) > 0

    edges = cv2.Canny(
        gray,
        canny_low,
        canny_high
    )

    valid_count = safe_mask.sum()

    edge_density = np.sum(
        (edges > 0) & safe_mask
    ) / max(valid_count, 1)

    gx = cv2.Sobel(
        gray,
        cv2.CV_32F,
        1, 0,
        ksize=3
    )

    gy = cv2.Sobel(
        gray,
        cv2.CV_32F,
        0, 1,
        ksize=3
    )

    magnitude, orientation = cv2.cartToPolar(
        gx,
        gy,
        angleInDegrees=True
    )

    orientation = orientation % 180

    histogram, _ = np.histogram(
        orientation[safe_mask],
        bins=orientation_bins,
        range=(0, 180),
        weights=magnitude[safe_mask]
    )

    histogram = l1_normalize(histogram)

    valid_magnitude = magnitude[safe_mask]

    mean_magnitude = (
        valid_magnitude.mean()
        if valid_count else 0.0
    )

    std_magnitude = (
        valid_magnitude.std()
        if valid_count else 0.0
    )

    descriptor = np.concatenate([
        [edge_density],
        histogram,
        [mean_magnitude, std_magnitude]
    ])

    return descriptor.astype(np.float32)