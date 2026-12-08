"""Plot measured paired exposures and feasible target counts in the later trial."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from source import HERE


def main():
    pts = pd.read_csv(HERE / "participants.csv")
    bounds = pd.read_csv(HERE / "exposure_bounds.csv").query("mode=='rounded'")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.0), layout="constrained")
    for (dose, g), c, m in zip(
        pts.groupby("dose_mg"), ["#356a87", "#e79029", "#7b4587"], ["v", "D", "o"]
    ):
        left.scatter(
            g.free_plasma_nM,
            g.csf_nM,
            color=c,
            marker=m,
            s=46,
            label=f"{dose} mg",
            edgecolor="white",
            linewidth=0.45,
            zorder=4,
        )
    x = np.array([0, 46])
    left.plot(x, x / 3, color="#666e78", lw=1.3, label="Plasma ÷ 3")
    left.axvline(30, color="#9ca6b0", ls="--", lw=1)
    for t in [5, 10]:
        left.axhline(t, color="#9ca6b0", lw=0.8, ls=":")
    left.set(
        xlim=(0, 47),
        ylim=(0, 16),
        xlabel="Free plasma concentration (nM)",
        ylabel="CSF concentration (nM)",
    )
    left.legend(loc="upper left", frameon=False, ncol=2, fontsize=8)
    for i, row in enumerate(bounds.itertuples()):
        right.hlines(i, row.min_count, row.max_count, lw=4, color="#007a75")
        right.scatter(
            [row.min_count, row.max_count], [i, i], s=31, color="#007a75", zorder=3
        )
        label = (
            f"{row.min_count}–{row.max_count}"
            if row.min_count != row.max_count
            else str(row.min_count)
        )
        right.annotate(
            label,
            ((row.min_count + row.max_count) / 2, i),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    right.set(
        yticks=range(4),
        yticklabels=["≥2 nM", "≥5 nM", "≥10 nM", "≥780 nM"],
        xticks=[0, 2, 4, 6, 8, 10, 12, 13],
        xlim=(-0.6, 13.6),
        ylim=(3.45, -0.6),
        xlabel="Possible number of 13 participants",
    )
    for ax, title in [
        (left, "Week 4 · paired patient measurements"),
        (right, "Week 52 · counts compatible with the summary"),
    ]:
        ax.set_title(
            title, loc="left", fontsize=11, weight="bold", color="#273744", pad=10
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#dce2e5", lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=9, length=0, pad=6)
    fig.savefig(HERE / "saracatinib_exposure.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
