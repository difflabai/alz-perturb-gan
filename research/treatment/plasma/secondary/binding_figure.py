"""A log-scale view of the readouts, explicitly retaining censoring and missingness."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from secondary import HERE

NAVY = "#112b40"
STEEL = "#465e6c"
BLUE = "#006879"
ORANGE = "#b24d1b"
GREY = "#d7e0e3"


def figure():
    d = pd.read_csv(HERE / "displacement.csv")
    assert len(d) == 7 and d.op.eq("=").all() and d.binding_op.eq(">").all()
    assert d.antagonist_op.equals(d.agonist_op) and d.antagonist_op.count() == 5
    assert d.antagonist_ac50.equals(d.agonist_ac50)
    fig = plt.figure(figsize=(11.6, 6.35), facecolor="white")
    fig.text(
        0.039,
        0.932,
        "Seven CNR1 hits did not repeat in a second binding assay",
        color=NAVY,
        size=18,
        weight="bold",
    )
    fig.text(
        0.039,
        0.882,
        "120 matched compounds   /   7 met the 1 µM cutoff in assay 15916   /   0 of those 7 met it in assay 3235",
        size=11,
        color=STEEL,
    )
    ax = fig.add_axes([0.177, 0.226, 0.595, 0.538])
    ax.set_xscale("log")
    ax.set_xlim(0.09, 185000)
    ax.set_ylim(6.5, -0.5)
    ax.set_yticks(range(len(d)), [s.capitalize() for s in d.name])
    ax.tick_params(which="both", length=0, colors=NAVY)
    ax.tick_params(axis="y", pad=25, labelsize=11)
    ax.tick_params(axis="x", pad=8, labelsize=10)
    ax.minorticks_off()
    ax.set_xticks(
        10.0 ** np.arange(-1, 6),
        ["0.1", "1", "10", "100", "1,000", "10,000", "100,000"],
    )
    for k in ax.spines:
        ax.spines[k].set_visible(False)
    for j in range(len(d)):
        if j % 2 == 0:
            ax.axhspan(j - 0.49, j + 0.49, color="#f2f7f8", zorder=0)
    ax.grid(axis="x", color=GREY, lw=0.75, zorder=1)
    ax.axvline(1000, linestyle=(0, (3, 3)), color="#566d77", lw=1)
    for i, r in enumerate(d.itertuples()):
        x = r.ac50 * 1000
        y = r.binding_ac50 * 1000
        ax.plot([x, y], [i, i], lw=1.5, color="#9bb0b9", zorder=2)
        ax.plot(x, i, "o", ms=8, color=BLUE, zorder=4)
        ax.text(
            x * 1.32,
            i - 0.07,
            f"{x:g}",
            fontsize=10,
            color=BLUE,
            va="center",
            weight="bold",
            bbox={"pad": 1, "ec": "none", "fc": "white"},
        )
        ax.annotate(
            "",
            xy=(y * 2.5, i),
            xytext=(y, i),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 1.8,
                "color": ORANGE,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        ax.plot(y, i, "o", ms=6, mfc="white", mec=ORANGE, mew=1.5, zorder=4)
        ax.text(
            y / 1.24,
            i - 0.07,
            f">{y:,.0f}",
            fontsize=10,
            color=ORANGE,
            ha="right",
            va="center",
            bbox={"pad": 1, "ec": "none", "fc": "white"},
        )
        fig.text(
            0.88,
            0.226 + 0.538 * (6.5 - i) / 7,
            "Unavailable" if pd.isna(r.agonist_ac50) else ">30,000 each",
            size=10.5,
            ha="center",
            va="center",
            color=STEEL,
        )
    fig.text(
        0.178, 0.801, "●  15916   Reported AC₅₀", color=BLUE, size=11, weight="bold"
    )
    fig.text(
        0.522, 0.801, "○→  3235   Lower bound", color=ORANGE, size=11, weight="bold"
    )
    fig.text(
        0.88, 0.801, "Both cell assays", color=NAVY, size=11, ha="center", weight="bold"
    )
    fig.text(
        0.475, 0.133, "Concentration (nM, log scale)", color=NAVY, ha="center", size=11
    )
    fig.text(
        0.039,
        0.073,
        "An arrow marks a censored result. Its tip has no numerical meaning. Cell assays 5469 and 5470 measure calcium responses.",
        color=STEEL,
        size=9.6,
    )
    fig.text(
        0.039,
        0.036,
        "Reanalysis of Sutherland et al. (2023), Supplementary Data 1 and 3. Matched by full InChIKey using the source’s preferred records.",
        color=STEEL,
        size=9.6,
    )
    fig.savefig(HERE / "cnr1.png", dpi=144, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    figure()
