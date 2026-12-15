
from time import perf_counter

import pandas as pd
from tqdm.auto import tqdm

from .metrics import evaluate_ranking


def evaluate_method(
    queries,
    retrieve,
    method_name,
    ranking_k=20,
    synchronize=None
):

    if not queries["split"].isin(
        ["validation", "val"]
    ).all():
        raise ValueError(
            "Step 7 accepts validation queries only."
        )

    records = []

    for row in tqdm(
        queries.to_dict("records"),
        desc=method_name
    ):

        if synchronize:
            synchronize()

        start = perf_counter()

        ranking = retrieve(row, ranking_k)

        if synchronize:
            synchronize()

        latency_ms = (
            perf_counter() - start
        ) * 1000

        if isinstance(ranking, pd.DataFrame):
            predicted_ids = ranking["objectID"].tolist()
        else:
            predicted_ids = list(ranking)

        predicted_ids = list(dict.fromkeys(
            str(x) for x in predicted_ids
        ))[:ranking_k]

        metrics = evaluate_ranking(
            ground_truth=row["objectID"],
            predicted_ids=predicted_ids,
            latency_ms=latency_ms
        )

        records.append({
            **row,
            "method": method_name,
            "ranking_k": ranking_k,
            "predicted_ids": "|".join(predicted_ids),
            **metrics
        })

    return pd.DataFrame(records)


def compare_methods(
    queries,
    methods,
    ranking_k=20,
    synchronizers=None
):

    synchronizers = synchronizers or {}

    results = []

    for name, retrieve in methods.items():

        result = evaluate_method(
            queries=queries,
            retrieve=retrieve,
            method_name=name,
            ranking_k=ranking_k,
            synchronize=synchronizers.get(name)
        )

        results.append(result)

    combined = pd.concat(
        results,
        ignore_index=True
    )

    counts = combined.groupby("method").size()

    assert (counts == len(queries)).all()

    return combined
