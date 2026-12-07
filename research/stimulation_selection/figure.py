"""Plot each completer's two-week MMSE contrast and subgroup interval."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def plot():
    rows = np.genfromtxt(ROOT / "predictions.csv", names=True, delimiter=",")
    stats = json.loads((ROOT / "results.json").read_text())["paired"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.axvline(0, color="#76818b", lw=1, linestyle="--", zorder=0)
    for y, group, color in [
        (1, "published_normal", "#39628c"),
        (0, "published_slow", "#197159"),
    ]:
        values = rows["observed_contrast"][rows["published_slow"] == int(y == 0)]
        for x in np.unique(values):
            count = np.sum(values == x)
            offsets = (np.arange(count) - (count - 1) / 2) * 0.065
            ax.scatter(
                np.repeat(x, count),
                y + 0.10 + offsets,
                s=44,
                c=color,
                edgecolors="white",
                linewidths=0.7,
                zorder=2,
            )
        result = stats[group]["paired"]
        ax.plot(result["ci"], [y - 0.22] * 2, lw=2.4, color=color)
        ax.scatter(result["mean"], y - 0.22, s=60, c=color, marker="D", zorder=3)
    ax.set_yticks([1, 0], ["Usual baseline speed", "Slower baseline speed"])
    ax.set_ylim(-0.48, 1.45)
    ax.set_xlabel(
        "Two-week MMSE change with bilateral stimulation minus change with sham (points)"
    )
    ax.set_title(
        "Cognitive response varied within both baseline speed groups",
        loc="left",
        fontweight="bold",
        pad=12,
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    fig.text(
        0.02,
        0.02,
        "Circles show the 24 people who completed both conditions. Diamonds show means with 95% intervals.",
        fontsize=9,
        color="#384450",
    )
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(ROOT / "paired_mmse.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot()
