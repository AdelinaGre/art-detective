import numpy as np

from .normalization import HISTOGRAM_BLOCKS


def chi_square_distance(query, matrix):

    numerator = (matrix - query) ** 2

    denominator = (
        matrix + query + 1e-10
    )

    return 0.5 * np.sum(
        numerator / denominator,
        axis=-1
    )


def l2_distance(query, matrix):

    return np.sqrt(
        np.mean(
            (matrix - query) ** 2,
            axis=-1
        )
    )


def block_distance(
    name,
    query,
    matrix
):

    if name in HISTOGRAM_BLOCKS:

        return chi_square_distance(
            query,
            matrix
        )

    return l2_distance(
        query,
        matrix
    )


def calibrate_distances(
    features,
    normalizer,
    metadata,
    train_indices,
    n_pairs=10000,
    seed=42
):

    rng = np.random.default_rng(seed)

    train_indices = np.asarray(
        train_indices
    )

    object_ids = metadata[
        "objectID"
    ].to_numpy()

    left = rng.choice(
        train_indices,
        size=n_pairs * 2
    )

    right = rng.choice(
        train_indices,
        size=n_pairs * 2
    )

    different = (
        object_ids[left]
        != object_ids[right]
    )

    left = left[different][:n_pairs]
    right = right[different][:n_pairs]

    if len(left) == 0:

        raise ValueError(
            "No different-painting pairs"
        )

    scales = {}

    for name, matrix in features.items():

        a = normalizer.transform_block(
            name,
            matrix[left]
        )

        b = normalizer.transform_block(
            name,
            matrix[right]
        )

        distances = block_distance(
            name, a, b
        )

        scale = np.median(distances)

        if scale <= 1e-8:

            scale = np.mean(distances)

        scales[name] = float(
            max(scale, 1e-8)
        )

    return scales