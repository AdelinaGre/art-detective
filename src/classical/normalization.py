from pathlib import Path

import numpy as np

from sklearn.preprocessing import StandardScaler


HISTOGRAM_BLOCKS = (
    "color",
    "lbp",
    "fft"
)

NUMERIC_BLOCKS = (
    "glcm",
    "edges"
)


class BlockNormalizer:

    def __init__(self):

        self.scalers = {}

    def fit(
        self,
        features,
        train_indices,
        batch_size=8192
    ):

        train_indices = np.asarray(
            train_indices
        )

        if len(train_indices) == 0:

            raise ValueError(
                "No training tiles"
            )

        for name in NUMERIC_BLOCKS:

            scaler = StandardScaler()

            for start in range(
                0,
                len(train_indices),
                batch_size
            ):

                indices = train_indices[
                    start:start + batch_size
                ]

                scaler.partial_fit(
                    features[name][indices]
                )

            self.scalers[name] = scaler

        return self

    def transform_block(
        self,
        name,
        values
    ):

        values = np.asarray(
            values,
            dtype=np.float32
        )

        single_vector = values.ndim == 1

        values = np.atleast_2d(values)

        if name in HISTOGRAM_BLOCKS:

            values = np.maximum(
                values, 0
            )

            values = values / (
                values.sum(
                    axis=1,
                    keepdims=True
                ) + 1e-10
            )

        elif name in NUMERIC_BLOCKS:

            values = self.scalers[
                name
            ].transform(values)

        values = values.astype(np.float32)

        return (
            values[0]
            if single_vector
            else values
        )

    def transform_query(self, query):

        return {

            name: self.transform_block(
                name,
                vector
            )

            for name, vector in query.items()
        }

    def save(self, path):

        import joblib

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            self.scalers,
            path
        )

    @classmethod
    def load(cls, path):

        import joblib

        instance = cls()

        instance.scalers = joblib.load(path)

        return instance