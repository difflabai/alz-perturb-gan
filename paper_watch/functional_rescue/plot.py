"""Draw the reported axon means and all 24-hour donor-level observations."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def panel_style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9baaaa")
    ax.tick_params(length=0, pad=7, labelcolor="#253637")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8e6", linewidth=0.8)


def main():
    with (HERE / "donors.csv").open() as stream:
        donors = list(csv.DictReader(stream))
    plt.rcParams.update({"font.size": 11})
    fig, (axon, donor) = plt.subplots(1, 2, figsize=(11.4, 4.1))
    fig.subplots_adjust(left=0.185, right=0.97, top=0.76, bottom=0.27, wspace=0.56)
    for axis in (axon, donor):
        panel_style(axis)
    axon.set_title(
        "Axon length after amyloid exposure",
        loc="left",
        fontsize=13,
        weight="bold",
        pad=17,
    )
    y = [2, 1, 0]
    values = [81, 35, 60]  # Gallo et al., results section 3.1 and Figure 1E
    colors = ["#587784", "#ab563f", "#11746f"]
    axon.barh(y, values, height=0.38, color=colors)
    axon.set(
        yticks=y,
        yticklabels=["Scrambled control", "Amyloid alone", "Amyloid + memantine"],
        xlabel="Mean axon length (µm)",
        xlim=(0, 95),
        ylim=(-0.63, 2.65),
    )
    for level, value in zip(y, values):
        axon.text(value + 2, level, str(value), va="center", weight="bold")
    donor.set_title(
        "Response across 19 donor lines", loc="left", fontsize=13, weight="bold", pad=17
    )
    for level, field in enumerate(["ros_24h", "calcium_24h"]):
        values = np.array([float(row[field]) for row in donors])
        # Offset vertically to keep adjacent observations visible.
        offsets = np.random.default_rng(33 + level).permutation(
            np.linspace(-0.17, 0.17, len(values))
        )
        donor.scatter(
            values, level + offsets, s=32, color="#11746f", alpha=0.82, linewidth=0
        )
        donor.scatter(values.mean(), level - 0.31, marker="D", s=32, color="#253637")
    donor.axvline(0, color="#59686a", linewidth=1.1)
    donor.set(
        yticks=[0, 1],
        yticklabels=["Oxidative stress", "Calcium"],
        ylim=(-0.59, 1.55),
        xlabel="Change with 24-hour pretreatment (%)",
        xlim=(-80, 12),
        xticks=[-75, -50, -25, 0],
    )
    fig.text(
        0.04,
        0.94,
        "Memantine in two human-neuron experiments",
        fontsize=17,
        weight="bold",
        color="#183e40",
    )
    fig.text(
        0.04,
        0.075,
        "Bars show group means at 72 hours. Each dot represents one donor. Diamonds mark means. Negative values indicate a reduction.",
        fontsize=9,
        color="#384b4c",
    )
    fig.text(
        0.04,
        0.027,
        "Gallo et al., Figure 1E (2024), and Zivko et al., Figures 2C and 3C (2026).",
        fontsize=8.5,
        color="#536467",
    )
    fig.savefig(HERE / "functional_results.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
