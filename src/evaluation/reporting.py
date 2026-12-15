
from pathlib import Path

from .metrics import aggregate_metrics
from .plots import (
    plot_fragment_size,
    plot_perturbation_heatmap
)


def generate_report(results, output_dir):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        output_dir / "query_results.csv",
        index=False
    )

    groupings = {
        "overall_metrics": ["method"],
        "metrics_by_size": [
            "method", "fragment_pct"
        ],
        "metrics_by_lighting": [
            "method", "lighting"
        ],
        "metrics_by_angle": [
            "method", "angle"
        ],
        "metrics_by_perturbation": [
            "method", "perturbation"
        ]
    }

    summaries = {}

    for name, columns in groupings.items():

        missing = [
            c for c in columns
            if c not in results.columns
        ]

        if missing:
            raise ValueError(
                f"{name}: missing columns {missing}"
            )

        summary = aggregate_metrics(
            results,
            group_by=columns
        )

        summary.to_csv(
            output_dir / f"{name}.csv",
            index=False
        )

        summaries[name] = summary

    plot_fragment_size(
        summaries["metrics_by_size"],
        output_dir / "top5_by_fragment_size.png"
    )

    plot_perturbation_heatmap(
        summaries["metrics_by_perturbation"],
        output_dir / "perturbation_heatmap.png"
    )

    return summaries
