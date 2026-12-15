
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def plot_fragment_size(summary, output_path):

    fig, ax = plt.subplots(figsize=(9, 5))

    for method, group in summary.groupby("method"):

        group = group.sort_values("fragment_pct")

        ax.plot(
            group["fragment_pct"],
            group["top5"] * 100,
            marker="o",
            linewidth=2,
            label=method
        )

    ax.set_xlabel("Fragment area (%)")
    ax.set_ylabel("Top-5 Accuracy (%)")
    ax.set_title("Retrieval accuracy by fragment size")

    ax.set_xticks([5, 10, 20, 40])
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)

    return fig


def plot_perturbation_heatmap(summary, output_path):

    table = summary.pivot(
        index="perturbation",
        columns="method",
        values="top5"
    ) * 100

    values = table.to_numpy()

    fig, ax = plt.subplots(
        figsize=(8, max(4, len(table) * 0.5))
    )

    image = ax.imshow(
        values,
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        aspect="auto"
    )

    ax.set_xticks(range(len(table.columns)))
    ax.set_xticklabels(table.columns)

    ax.set_yticks(range(len(table.index)))
    ax.set_yticklabels(table.index)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):

            value = values[i, j]

            if np.isfinite(value):
                ax.text(
                    j, i,
                    f"{value:.1f}%",
                    ha="center",
                    va="center"
                )

    ax.set_title("Top-5 accuracy by perturbation")

    fig.colorbar(image, ax=ax, label="Top-5 (%)")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)

    return fig
