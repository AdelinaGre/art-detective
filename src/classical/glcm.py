import numpy as np

from skimage.feature import graycoprops


def masked_graycomatrix(
    gray,
    mask,
    levels,
    distances,
    angles
):

    quantized = (
        gray.astype(np.int32) * levels // 256
    )

    quantized = np.clip(
        quantized, 0, levels - 1
    )

    height, width = gray.shape

    matrices = np.zeros(
        (
            levels,
            levels,
            len(distances),
            len(angles)
        ),
        dtype=np.float64
    )

    for di, distance in enumerate(distances):

        for ai, angle in enumerate(angles):

            dy = round(
                distance * np.sin(angle)
            )

            dx = round(
                distance * np.cos(angle)
            )

            y0 = max(0, -dy)
            y1 = min(height, height - dy)

            x0 = max(0, -dx)
            x1 = min(width, width - dx)

            if y1 <= y0 or x1 <= x0:
                continue

            source = quantized[
                y0:y1,
                x0:x1
            ]

            target = quantized[
                y0 + dy:y1 + dy,
                x0 + dx:x1 + dx
            ]

            valid = (
                (mask[y0:y1, x0:x1] > 0)
                &
                (
                    mask[
                        y0 + dy:y1 + dy,
                        x0 + dx:x1 + dx
                    ] > 0
                )
            )

            indices = (
                source[valid] * levels
                + target[valid]
            )

            matrix = np.bincount(
                indices,
                minlength=levels * levels
            ).reshape(levels, levels)

            matrix = (
                matrix + matrix.T
            ).astype(np.float64)

            total = matrix.sum()

            if total > 0:
                matrix /= total

            matrices[:, :, di, ai] = matrix

    return matrices


def extract_glcm(
    gray,
    mask,
    levels=32,
    distances=(1, 3),
    angles=(
        0,
        np.pi / 4,
        np.pi / 2,
        3 * np.pi / 4
    )
):

    glcm = masked_graycomatrix(
        gray,
        mask,
        levels,
        distances,
        angles
    )

    properties = [
        "contrast",
        "homogeneity",
        "energy",
        "correlation"
    ]

    features = []

    for property_name in properties:

        values = graycoprops(
            glcm,
            property_name
        )

        features.extend(
            values.flatten()
        )

    entropy = -np.sum(
        glcm * np.log2(glcm + 1e-12),
        axis=(0, 1)
    )

    features.extend(
        entropy.flatten()
    )

    return np.nan_to_num(
        np.asarray(
            features,
            dtype=np.float32
        )
    )