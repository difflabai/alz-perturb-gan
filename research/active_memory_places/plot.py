"""Plot observed trial contrasts and the estimated value of model-directed places."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data import HERE


def panel(ax, frame, labels, color):
    y = np.arange(len(labels))[::-1]
    ax.axvline(0, color="#6d747b", linewidth=1)
    ax.errorbar(
        frame.difference * 100,
        y,
        xerr=100
        * np.array([frame.difference - frame.lower, frame.upper - frame.difference]),
        fmt="o",
        color=color,
        capsize=4,
        linewidth=2,
    )
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.55, len(y) - 0.45)
    ax.grid(axis="x", alpha=0.16)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7)


def draw(output):
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    trial = pd.read_csv(HERE / "full_trial_contrasts.csv").query(
        "comparator_group==4 and endpoint=='documented_gain'"
    )
    panel(axes[0], trial, ["Post-course", "1 year", "2 years"], "#176651")
    axes[0].set_title("Memory course vs no contact", loc="left", weight="bold")
    axes[0].set_xlabel("Additional documented memory gains per 100")
    frames = []
    for prefix in ["", "additional_", "all_"]:
        frames.append(
            pd.read_csv(HERE / (prefix + "policy_contrasts.csv")).query(
                "adjusted and visit=='hvltt3' and reference=='lottery'"
            )
        )
    f = pd.read_csv(HERE / "function_sensitivity.csv")
    frames.append(
        f.query(
            "visit=='ept4' and endpoint=='maintained' and estimator=='development_adjusted'"
        )
    )
    panel(
        axes[1],
        pd.concat(frames),
        ["First 394", "Additional 239", "Combined 633", "Function¹, 272"],
        "#6a4385",
    )
    axes[1].set_title("Model allocation vs lottery", loc="left", weight="bold")
    axes[1].set_xlabel("Additional people meeting the endpoint per 100")
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.32, top=0.84, wspace=0.54)
    fig.text(
        0.02,
        0.045,
        "Intervals are 95% participant bootstraps within center and assignment. Memory gain is ≥2 total words.\n¹ Two-year maintenance on the Everyday Problems Test, with adjustment fitted in development centers. All other allocation rows use one-year memory gain.",
        fontsize=8.5,
    )
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    draw(p.parse_args().output)
