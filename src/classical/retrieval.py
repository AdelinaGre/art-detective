import numpy as np
import pandas as pd

from .distances import block_distance


class ClassicalRetriever:

    def __init__(
        self,
        metadata,
        features,
        normalizer,
        distance_scales,
        weights,
        batch_size=8192
    ):

        self.metadata = metadata.reset_index(
            drop=True
        )

        self.features = features
        self.normalizer = normalizer

        self.distance_scales = distance_scales

        self.weights = weights

        self.batch_size = batch_size

        self.object_ids = self.metadata[
            "objectID"
        ].to_numpy()

    def compute_distances(
        self,
        query,
        indices=None
    ):

        if indices is None:

            indices = np.arange(
                len(self.metadata)
            )

        indices = np.asarray(indices)

        query = self.normalizer.transform_query(
            query
        )

        scores = {

            name: np.empty(
                len(indices),
                dtype=np.float32
            )

            for name in self.features
        }

        for start in range(
            0,
            len(indices),
            self.batch_size
        ):

            end = min(
                start + self.batch_size,
                len(indices)
            )

            batch_indices = indices[start:end]

            for name, matrix in self.features.items():

                batch = self.normalizer.transform_block(
                    name,
                    matrix[batch_indices]
                )

                distance = block_distance(
                    name,
                    query[name],
                    batch
                )

                scores[name][start:end] = (
                    distance
                    / self.distance_scales[name]
                )

        return scores, indices

    def combine_distances(
        self,
        scores,
        weights=None
    ):

        weights = (
            self.weights
            if weights is None
            else weights
        )

        if any(w < 0 for w in weights.values()):

            raise ValueError("Negative weights")

        total = sum(weights.values())

        if total <= 0:

            raise ValueError("Invalid weights")

        combined = np.zeros_like(
            next(iter(scores.values()))
        )

        for name, weight in weights.items():

            combined += (
                weight / total
            ) * scores[name]

        return combined

    def rank_paintings(
        self,
        scores,
        indices,
        top_k=None
    ):

        ids = self.object_ids[indices]

        unique_ids, inverse = np.unique(
            ids,
            return_inverse=True
        )

        minimum = np.full(
            len(unique_ids),
            np.inf
        )

        np.minimum.at(
            minimum,
            inverse,
            scores
        )

        # Identify best tile for each painting
        candidates = np.flatnonzero(
            scores == minimum[inverse]
        )

        best_tiles = np.full(
            len(unique_ids),
            len(indices),
            dtype=np.int64
        )

        np.minimum.at(
            best_tiles,
            inverse[candidates],
            candidates
        )

        # Deterministic tie-breaking by objectID
        order = np.lexsort(
            (unique_ids, minimum)
        )

        if top_k is not None:

            order = order[:top_k]

        selected = indices[
            best_tiles[order]
        ]

        result = self.metadata.iloc[
            selected
        ].copy()

        result["distance"] = minimum[order]

        result.insert(
            0,
            "rank",
            np.arange(1, len(result) + 1)
        )

        return result.reset_index(drop=True)

    def search(
        self,
        query,
        top_k=5,
        descriptor="combined",
        indices=None
    ):

        scores, indices = self.compute_distances(
            query,
            indices
        )

        if descriptor == "combined":

            distances = self.combine_distances(
                scores
            )

        else:

            distances = scores[descriptor]

        return self.rank_paintings(
            distances,
            indices,
            top_k=top_k
        )