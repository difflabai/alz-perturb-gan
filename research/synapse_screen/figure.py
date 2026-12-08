"""Show the outcome of five retests and the concentration-dependent structural response."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from source import HERE


def figure(path):
    scores = pd.read_csv(HERE / "queues_scored.csv")
    scores = scores.query(
        "pool=='full' and threshold==30 and slots==5 and require_cell_count and (method!='particlegan' or (setting=='primary' and seed=='both' and step==3000 and mass==.05))"
    ).set_index("method")
    methods = ["direct", "ridge", "three_nearest", "mean", "particlegan"]
    scores = scores.loc[methods]
    colors = ["#257a69", "#bb6447", "#c8ced2"]
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(10, 4.3),
        gridspec_kw={"width_ratios": [1, 1.3]},
        layout="constrained",
    )
    left.set_title("Five compound–dose choices", loc="left", weight="bold")
    left.set_yticks(
        range(5),
        ["Source score", "Ridge", "Nearest three", "Training mean", "ParticleGAN"],
    )
    x = pd.Series(0, index=scores.index)
    for col, name, color in zip(
        ["confirmed", "failed", "unknown"], ["Hit", "Failed", "Unknown"], colors
    ):
        vals = scores[col]
        left.barh(range(5), vals, left=x, label=name, color=color, height=0.65)
        for i, (start, val) in enumerate(zip(x, vals)):
            if val:
                left.text(
                    start + val / 2,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    color="white" if col != "unknown" else "#243640",
                    weight="bold",
                )
        x = x + vals
    left.set_xlim(0, 5)
    left.set_xticks(range(6))
    left.invert_yaxis()
    left.set_xlabel("Retest slots")
    left.legend(
        loc="upper left", bbox_to_anchor=(0, -0.16), ncols=3, frameon=False, fontsize=9
    )
    right.set_title("Measured with microglia present", loc="left", weight="bold")
    wide = pd.read_csv(HERE / "dose_series.csv").set_index("chemical")
    doses = [0.78, 3.13, 12.5, 50]
    for chemical, label, color, mark in [
        ("GNE-3511", "GNE-3511", "#257a69", "o"),
        ("Saracatinib (AZD0530)", "Saracatinib", "#325e92", "D"),
        ("PDI Inhibitor 16F16", "PDI inhibitor 16F16", "#bb6447", "s"),
        ("Ac-Leu-Leu-Nle-CHO", "Ac-Leu-Leu-Nle-CHO", "#745892", "^"),
    ]:
        vals = wide.loc[chemical, [f"score_{k:g}" for k in doses]]
        right.plot(doses, vals, color=color, marker=mark, markersize=5, label=label)
    right.set_xscale("log", base=2)
    right.set_xticks(doses, ["0.78", "3.13", "12.5", "50"])
    right.set_xlabel("Tested concentration (µM)")
    right.set_ylabel("Joint structural rescue score (points)")
    right.axhline(30, linestyle="--", linewidth=0.8, color="#6a777b")
    right.text(30, 32, "Hit", color="#42535d", fontsize=8)
    right.legend(
        loc="upper left", bbox_to_anchor=(0, -0.16), ncols=2, frameon=False, fontsize=9
    )
    for ax in [left, right]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    right.grid(axis="y", linewidth=0.6, color="#e1e7e7")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    figure(p.parse_args().output)
