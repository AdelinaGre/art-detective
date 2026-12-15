import numpy as np

from skimage.feature import local_binary_pattern

from .utils import (
    l1_normalize,
    erode_mask
)


def extract_lbp(
    gray,
    mask,
    params=((8, 1), (16, 2), (24, 3))
):

    gray = gray.astype(np.uint8)

    features = []

    for points, radius in params:

        lbp = local_binary_pattern(
            gray,
            P=points,
            R=radius,
            method="uniform"
        )

        safe_mask = erode_mask(
            mask,
            radius=radius
        )

        values = lbp[safe_mask > 0]

        n_bins = points + 2

        histogram, _ = np.histogram(
            values,
            bins=np.arange(n_bins + 1)
        )

        histogram = l1_normalize(
            histogram
        )

        features.append(histogram)

    descriptor = np.concatenate(features)

    return l1_normalize(descriptor)