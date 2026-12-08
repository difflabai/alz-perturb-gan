"""Plot differences in documented daily-function maintenance and assessment."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data import HERE


def forest(ax, rows, labels, color):
    y = np.arange(len(rows))
    x = 100 * rows.difference.to_numpy()
    ax.axvline(0, color="#717980", lw=1)
    ax.errorbar(
        x,
        y,
        xerr=[x - 100 * rows.low.to_numpy(), 100 * rows.high.to_numpy() - x],
        color=color,
        fmt="o",
        capsize=3,
        lw=1.7,
    )
    ax.set_yticks(y, labels)
    ax.set_ylim(len(y) - 0.5, -0.5)
    ax.set_xlim(-16, 20)
    ax.set_xticks([-10, 0, 10, 20])
    ax.grid(axis="x", alpha=0.17)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot(out):
    trial = (
        pd.read_csv(HERE / "trial_contrasts.csv")
        .query("stratum=='all' and week==26")
        .set_index("outcome")
    )
    offers = (
        pd.read_csv(HERE / "contrasts.csv").query("adjusted").set_index("reference")
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.6))
    forest(
        axes[0],
        trial.loc[["assessed", "maintained", "improved_4", "both_maintained"]],
        [
            "Function assessed",
            "Function maintained",
            "Improved ≥4 points",
            "Function and leisure\nboth maintained",
        ],
        "#08636b",
    )
    forest(
        axes[1],
        offers.loc[["lottery", "logistic", "more_help", "less_help"]],
        [
            "Lottery",
            "Logistic regression",
            "More help needed first",
            "Less help needed first",
        ],
        "#a64e2d",
    )
    axes[0].set_title(
        "Home therapy vs usual care", loc="left", fontsize=12, fontweight="bold"
    )
    axes[1].set_title(
        "How to allocate 115 places",
        loc="left",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("Difference per 100 eligible families")
    axes[1].set_xlabel("Extra families maintaining function per 100")
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.18, top=0.88, wspace=0.65)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, nargs="?", default=HERE / "home.png")
    plot(p.parse_args().output)
