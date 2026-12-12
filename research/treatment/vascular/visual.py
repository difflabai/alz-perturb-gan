"""Render the two-region memory comparison without sharing individual values."""

import argparse
from io import BytesIO

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

from vascular_model import HERE

ink = "#153348"
green = "#007368"
blue = "#4657ae"
grey = "#d9e3e8"
dim = "#466277"


def chart():
    out = (
        pd.read_csv(HERE / "sensitivity.csv")
        .query("outcome=='memory'")
        .set_index(["region", "marker", "controls"])
    )
    ref = (
        pd.read_csv(HERE / "sea_slopes.csv")
        .query("domain=='memory' & adjustment=='base'")
        .set_index(["region", "marker"])
    )
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "xtick.color": dim,
            "axes.edgecolor": grey,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    fig = plt.figure(figsize=(11, 6.6), dpi=140, facecolor="white")

    def label(x, y, s, n=10, c=dim, b=False):
        fig.text(x, y, s, fontsize=n, weight="bold" if b else "normal", color=c)

    label(
        0.05,
        0.929,
        "ALZHEIMER’S RESEARCH     /     SEATTLE     /     EXPLORATORY ASSOCIATIONS",
        10,
        green,
        True,
    )
    label(0.048, 0.854, "Memory decline and a microglial lipid signal", 22, ink, True)
    label(
        0.05,
        0.798,
        "The association weakens after accounting for Alzheimer’s pathology at autopsy.",
        12,
    )
    label(0.05, 0.712, "●  Frontal cortex, 66 people", 11, green, True)
    label(0.34, 0.712, "◆  Temporal cortex, 68 people", 11, blue, True)
    label(0.73, 0.712, "65 appear in both groups", 10)
    ax = fig.add_axes([0.316, 0.244, 0.44, 0.399])
    ax.set_xlim(-0.8, 0.5)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xticks([-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4])
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=5)
    ax.grid(axis="x", color=grey, lw=0.7, zorder=0)
    ax.axvline(0, color=dim, lw=1.1)
    for y, (name, subtitle, key) in enumerate(
        [
            ("Three-gene mean", "Also accounting for pathology", "pathology"),
            ("Three-gene mean", "GPNMB, LPL and MYO1E", "lipid"),
            ("ParticleGAN", "Final separate models", "separate 3000"),
            ("PLA2G7", "Enzyme targeted by rilapladib", "PLA2G7"),
        ]
    ):
        if y % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color="#f1f6f8", zorder=-3)
        ax.text(
            -0.605,
            y + 0.095,
            name,
            fontsize=11,
            weight="bold",
            va="center",
            transform=ax.get_yaxis_transform(),
        )
        ax.text(
            -0.605,
            y - 0.14,
            subtitle,
            fontsize=9.3,
            color=dim,
            va="center",
            transform=ax.get_yaxis_transform(),
        )
        for r, c, m, k in [("DLPFC", green, "o", 0.129), ("MTG", blue, "D", -0.129)]:
            row = (
                ref.loc[(r, key)]
                if key != "pathology"
                else out.loc[(r, "lipid", "pathology")]
            )
            ax.plot(
                [row.low, row.high],
                [y + k, y + k],
                color=c,
                lw=2,
                solid_capstyle="round",
            )
            ax.plot(row.r, y + k, marker=m, ms=7, color=c, mec="white", mew=0.8)
            text = f"{row.r:+.2f}  [{row.low:+.2f}, {row.high:+.2f}]".replace("-", "−")
            ax.text(
                1.028,
                y + k,
                text,
                va="center",
                color=c,
                fontsize=10,
                transform=ax.get_yaxis_transform(),
            )
    label(
        0.05,
        0.143,
        "Negative correlations mean higher RNA scores at death accompanied faster earlier memory loss.",
        11,
        ink,
        True,
    )
    label(
        0.05,
        0.093,
        "Adjusted for age group, sex, time to tissue collection, cell count and RNA depth. Bars show 95% donor bootstrap intervals.",
        9.4,
    )
    label(
        0.05,
        0.05,
        "SEA-AD and Adult Changes in Thought. Two regions from largely the same people. These data do not establish the effect of intervening.",
        9,
    )
    raw = BytesIO()
    fig.savefig(raw, format="png", metadata={"Software": "Matplotlib"})
    plt.close(fig)
    return raw.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    target = HERE / "memory.png"
    if p.parse_args().write:
        target.write_bytes(chart())
    elif chart() != target.read_bytes():
        raise ValueError("Check numerical inputs, fonts and Matplotlib versions")
