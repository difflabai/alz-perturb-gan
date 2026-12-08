"""Plot paired changes for program participants with home follow-up."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from practice import changes


def render(cache, output):
    group, delta, _ = changes(cache)
    paired = delta.loc[group, ["daily function", "caregiver distress"]].dropna()
    paired = paired.sort_values(["daily function", "caregiver distress"])
    y = np.arange(len(paired))
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.8), sharey=True)
    fig.subplots_adjust(top=0.76, bottom=0.18, left=0.09, right=0.96, wspace=0.13)
    fig.text(
        0.09,
        0.93,
        "Daily function and caregiver distress",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.09,
        0.86,
        "Each row follows one of the 11 program participants with both assessments.",
        color="#404850",
        fontsize=10,
    )
    for ax, col, sign, color, title, xlabel in zip(
        axes,
        paired,
        [1, -1],
        ["#226477", "#8a491d"],
        ["Everyday function", "Caregiver distress"],
        ["Change in ADCS-ADL points", "Reduction in NPI-Q distress points"],
        strict=True,
    ):
        values = paired[col] * sign
        ax.axvline(0, lw=1, color="#737b80")
        ax.hlines(y, 0, values, color=color, lw=2)
        ax.scatter(values, y, color=color, s=35, zorder=3)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_xlim(-13, 14)
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_yticks(y)
        ax.tick_params(axis="y", length=0, labelleft=False)
        ax.grid(axis="y", color="#dfe4e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.text(
        0.09,
        0.045,
        "Right of zero indicates improvement on each measure. Two more program participants lacked home follow-up.",
        color="#404850",
        fontsize=9,
    )
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    render(a.cache, a.output)
