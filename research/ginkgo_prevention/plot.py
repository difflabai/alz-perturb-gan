"""Plot new recorded diagnoses by year in each trial's original analysis population."""

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from data import ROOT, source


def render():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.25), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.27, top=0.76, wspace=0.15)
    colors = ("#87939c", "#00685f")
    for ax, trial, title in zip(
        axes,
        ("guidage", "gem"),
        ("GuidAge · probable Alzheimer’s", "GEM · all-cause dementia"),
        strict=True,
    ):
        freq = source(trial)[0]
        rates = 1000 * freq[:, :5] / freq.sum(axis=1, keepdims=True)
        for offset, arm, row, color in zip(
            (-0.19, 0.19), ("Placebo", "Ginkgo"), rates, colors, strict=True
        ):
            ax.bar(np.arange(1, 6) + offset, row, width=0.36, label=arm, color=color)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("Follow-up year", fontsize=10)
        ax.set_title(title, loc="left", fontsize=12, pad=8)
        ax.set_ylim(0, 46)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", length=0, labelsize=9)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#d8dddc", linewidth=0.65)
    axes[0].set_ylabel("People per 1,000 at entry", fontsize=10)
    fig.suptitle(
        "New diagnoses recorded in each follow-up year",
        x=0.09,
        y=0.98,
        ha="left",
        fontsize=15,
        weight="bold",
    )
    axes[1].legend(frameon=False, loc="upper left", fontsize=9)
    fig.text(
        0.09,
        0.10,
        "The last French interval included visits through month 63. Each bar counts first diagnoses only.",
        fontsize=9,
    )
    fig.text(
        0.09,
        0.045,
        "Denominators are fixed at entry. People who left follow-up could have an unrecorded diagnosis.",
        fontsize=9,
    )
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=145)
    plt.close(fig)
    return buf.getvalue()


if __name__ == "__main__":
    (ROOT / "timing.png").write_bytes(render())
