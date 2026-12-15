import cv2
import numpy as np

from .utils import l1_normalize


def histogram_3d(image, mask, bins, ranges):

    histogram = cv2.calcHist(
        [image],
        [0, 1, 2],
        mask.astype(np.uint8),
        list(bins),
        ranges
    )

    return l1_normalize(
        histogram.flatten()
    )


def extract_color(
    image,
    mask,
    hsv_bins=(12, 4, 4),
    lab_bins=(8, 8, 8)
):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )

    hsv_hist = histogram_3d(
        hsv,
        mask,
        hsv_bins,
        [0, 180, 0, 256, 0, 256]
    )

    lab_hist = histogram_3d(
        lab,
        mask,
        lab_bins,
        [0, 256, 0, 256, 0, 256]
    )

    descriptor = np.concatenate([
        hsv_hist,
        lab_hist
    ])

    return l1_normalize(descriptor)