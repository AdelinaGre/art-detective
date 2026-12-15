import faiss
import numpy as np
import pandas as pd

from .config import CNNConfig


class CNNRetriever:

    def __init__(
        self,
        metadata,
        index,
        config=None
    ):

        self.config = config or CNNConfig()

        self.metadata = metadata.reset_index(
            drop=True
        )

        self.index = index

        self.object_ids = self.metadata[
            "objectID"
        ].to_numpy()

        if self.index.ntotal != len(self.metadata):

            raise ValueError(
                "Index/metadata mismatch"
            )

        if self.index.d != self.config.embedding_dim:

            raise ValueError(
                "Invalid embedding dimension"
            )


    def _prepare_query(self, query):

        query = np.asarray(
            query,
            dtype=np.float32
        )

        if query.size != self.index.d:

            raise ValueError(
                "Invalid query dimension"
            )

        query = np.ascontiguousarray(
            query.reshape(1, -1)
        )

        if not np.all(np.isfinite(query)):

            raise ValueError(
                "Invalid query embedding"
            )

        if np.linalg.norm(query) < 1e-8:

            raise ValueError(
                "Zero query embedding"
            )

        faiss.normalize_L2(query)

        return query


    def search_tiles(
        self,
        query,
        top_k=200
    ):

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive"
            )

        query = self._prepare_query(query)

        top_k = min(
            top_k,
            self.index.ntotal
        )

        scores, indices = self.index.search(
            query,
            top_k
        )

        scores = scores[0]

        indices = indices[0]

        valid = indices >= 0

        scores = scores[valid]

        indices = indices[valid]

        result = self.metadata.iloc[
            indices
        ].copy()

        result["similarity"] = np.clip(
            scores,
            -1.0,
            1.0
        )

        # Compatible distance representation
        result["distance"] = (
            1.0 - result["similarity"]
        )

        return result.reset_index(
            drop=True
        )


    def rank_paintings(
        self,
        tile_results,
        top_k=5
    ):

        ranking = tile_results.sort_values(

            by=[
                "similarity",
                "objectID",
                "tile_id"
            ],

            ascending=[
                False,
                True,
                True
            ]
        )

        # Keep the best tile per painting
        ranking = ranking.drop_duplicates(
            subset="objectID",
            keep="first"
        )

        ranking = ranking.head(
            top_k
        ).copy()

        ranking.insert(

            0,

            "rank",

            np.arange(
                1,
                len(ranking) + 1
            )
        )

        return ranking.reset_index(
            drop=True
        )


    def search(
        self,
        query,
        top_k=5,
        descriptor="cnn",
        indices=None
    ):

        if descriptor not in (
            "cnn",
            "combined"
        ):

            raise ValueError(
                "Unsupported CNN descriptor"
            )

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive"
            )

        if indices is not None:

            indices = np.asarray(
                indices,
                dtype=np.int64
            )

            if (
                np.any(indices < 0)
                or np.any(indices >= len(self.metadata))
            ):

                raise ValueError(
                    "Invalid gallery indices"
                )

            indices = np.unique(indices)

            allowed = np.zeros(
                len(self.metadata),
                dtype=bool
            )

            allowed[indices] = True

        else:

            allowed = None

        query = self._prepare_query(query)

        tile_k = min(

            max(
                self.config.tile_top_k,
                top_k
            ),

            self.index.ntotal
        )

        while True:

            scores, tile_indices = (
                self.index.search(
                    query,
                    tile_k
                )
            )

            scores = scores[0]

            tile_indices = tile_indices[0]

            valid = tile_indices >= 0

            scores = scores[valid]

            tile_indices = tile_indices[valid]

            if allowed is not None:

                valid = allowed[tile_indices]

                scores = scores[valid]

                tile_indices = tile_indices[valid]

            results = self.metadata.iloc[
                tile_indices
            ].copy()

            results["similarity"] = np.clip(
                scores,
                -1.0,
                1.0
            )

            results["distance"] = (
                1.0 - results["similarity"]
            )

            ranking = self.rank_paintings(
                results,
                top_k=top_k
            )

            if len(ranking) >= top_k:

                return ranking

            if tile_k >= self.index.ntotal:

                return ranking

            # Expand search if there are too few
            # distinct paintings
            tile_k = min(
                tile_k * 2,
                self.index.ntotal
            )