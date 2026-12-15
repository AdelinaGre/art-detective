
import numpy as np
import pandas as pd


def evaluate_ranking(
    ground_truth,
    predicted_ids,
    latency_ms
):
    ground_truth = str(ground_truth)

    predicted_ids = list(dict.fromkeys(
        str(x) for x in predicted_ids
    ))

    rank = next(
        (
            i + 1
            for i, object_id in enumerate(predicted_ids)
            if object_id == ground_truth
        ),
        None
    )

    return {
        "rank": rank,
        "top1": int(rank == 1),
        "top5": int(rank is not None and rank <= 5),
        "rr": 1.0 / rank if rank else 0.0,
        "latency_ms": float(latency_ms)
    }


def aggregate_metrics(results, group_by=None):

    group_by = group_by or ["method"]

    return (
        results
        .groupby(group_by, dropna=False)
        .agg(
            n_queries=("query_id", "count"),
            top1=("top1", "mean"),
            top5=("top5", "mean"),
            mrr=("rr", "mean"),
            mean_latency_ms=("latency_ms", "mean"),
            median_latency_ms=("latency_ms", "median"),
            p95_latency_ms=(
                "latency_ms",
                lambda x: np.percentile(x, 95)
            )
        )
        .reset_index()
    )
