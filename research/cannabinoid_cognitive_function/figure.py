"""Show how held-out forecasts compare with observed outcomes by participant."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent


def plot():
    d = pd.read_csv(HERE / "participant_decisions.csv")
    colors = {0: "#39679a", 1: "#a84a2f"}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), width_ratios=[1, 1.45])
    fig.subplots_adjust(top=0.79, bottom=0.23, wspace=0.65, left=0.08, right=0.98)
    risk = pd.read_csv(HERE / "observed_risks.csv").set_index("measure")
    for i, metric in enumerate(["maintained_mmse_week26", "maintained_both_week26"]):
        r = risk.loc[metric]
        for arm, name in [(0, "placebo"), (1, "active")]:
            x = i + (arm - 0.5) * 0.36
            hits, n = int(r[f"{name}_yes"]), int(r[f"{name}_total"])
            axes[0].bar(x, hits / n, 0.32, color=colors[arm])
            axes[0].text(x, hits / n + 0.025, f"{hits}/{n}", ha="center", fontsize=9)
    axes[0].set(
        ylim=(0, 1),
        xticks=[0, 1],
        xticklabels=["MMSE", "ADAS-Cog\nand DSRS"],
        ylabel="At or better than baseline",
    )
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_title("Observed at week 26", loc="left", weight="bold", fontsize=12)
    ax = axes[1]
    ax.axvspan(0, 0.20, color="#fbecdf")
    ax.axvline(0.2, color="#816044", linestyle="--", lw=1)
    groups = [
        d[d.maintained.eq(True)],
        d[d.maintained.eq(False)],
        d[d.maintained.isna()],
    ]
    for level, g in enumerate(groups):
        # Stack nearby points to keep every observed person visible.
        levels = {}
        for row in g.sort_values(["prob_maintenance", "key"]).itertuples():
            for lane in [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5]:
                if row.prob_maintenance - levels.get(lane, -1) > 0.022:
                    levels[lane] = row.prob_maintenance
                    break
            ax.scatter(
                row.prob_maintenance,
                level + lane * 0.12,
                s=32,
                color=colors[row.arm],
                edgecolor="white",
                lw=0.5,
                zorder=3,
            )
    ax.set(
        yticks=range(3),
        yticklabels=["Both maintained", "One or both\nworsened", "Outcome missing"],
        xlim=(-0.012, 0.65),
        ylim=(2.48, -0.6),
        xlabel="Predicted chance of maintaining both",
        xticks=np.arange(0, 0.7, 0.1),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(
        "Week-12 forecast for each participant", loc="left", weight="bold", fontsize=12
    )
    for a in axes:
        a.spines[["right", "top"]].set_visible(False)
        a.tick_params(length=3)
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker="o", linestyle="", label=label)
            for c, label in zip(colors.values(), ["Placebo", "THC–CBD extract"])
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.5,
        0.035,
        "Shaded region marks the prespecified threshold for abbreviated follow-up.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(HERE / "followup.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
