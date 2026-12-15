from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def resolve_path(path, root=None):

    path = Path(path)

    if not path.is_absolute() and root:

        path = Path(root) / path

    return path


def evaluate_retrieval(
    queries,
    extractor,
    retriever,
    query_root=None,
    indices=None
):

    records = []

    methods = [
        "color",
        "lbp",
        "glcm",
        "edges",
        "fft",
        "combined"
    ]

    if indices is None:

        indices = np.arange(
            len(retriever.metadata)
        )

    gallery_ids = set(
        retriever.object_ids[indices]
    )

    for number, (_, row) in enumerate(
        queries.iterrows(),
        start=1
    ):

        object_id = int(row["objectID"])

        if object_id not in gallery_ids:

            raise ValueError(
                f"Ground truth absent: {object_id}"
            )

        image_path = resolve_path(
            row["image_path"],
            query_root
        )

        mask_path = resolve_path(
            row["mask_path"],
            query_root
        )

        image = cv2.imread(
            str(image_path)
        )

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None or mask is None:

            raise FileNotFoundError(
                f"Missing query data: "
                f"{row['query_id']}"
            )

        try:

            query_features = extractor.extract(
                image,
                valid_mask=mask
            )

        except ValueError as error:

            for method in methods:

                records.append({
                    "query_id": row["query_id"],
                    "objectID": object_id,
                    "area_ratio": row["area_ratio"],
                    "method": method,
                    "rank": np.nan,
                    "top1": 0,
                    "top5": 0,
                    "reciprocal_rank": 0.0,
                    "status": "failed",
                    "error": str(error)
                })

            continue

        scores, selected_indices = (
            retriever.compute_distances(
                query_features,
                indices
            )
        )

        scores["combined"] = (
            retriever.combine_distances(
                scores
            )
        )

        for method in methods:

            ranking = retriever.rank_paintings(
                scores[method],
                selected_indices
            )

            correct = ranking.loc[
                ranking["objectID"] == object_id
            ]

            rank = (
                int(correct["rank"].iloc[0])
                if not correct.empty
                else np.inf
            )

            records.append({

                "query_id": row["query_id"],
                "objectID": object_id,

                "area_ratio": row["area_ratio"],

                "family": row.get("family"),
                "augmentation": row.get(
                    "augmentation"
                ),
                "severity": row.get("severity"),

                "method": method,
                "rank": rank,

                "top1": int(rank == 1),
                "top5": int(rank <= 5),

                "reciprocal_rank": (
                    1 / rank
                    if np.isfinite(rank)
                    else 0.0
                ),

                "status": "success"
            })

        if number % 25 == 0:

            print(
                f"Evaluated "
                f"{number}/{len(queries)}"
            )

    return pd.DataFrame(records)


def summarize_results(
    results,
    group_columns=("method",)
):

    summary = results.groupby(
        list(group_columns),
        dropna=False
    ).agg(

        n_queries=("query_id", "count"),

        top1=("top1", "mean"),

        top5=("top5", "mean"),

        mrr=("reciprocal_rank", "mean"),

        failure_rate=(
            "status",
            lambda x: (x == "failed").mean()
        )

    ).reset_index()

    return summary