"""Plot recovery of the known contrast and the people affected by a follow-up rule."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fit import HERE
from matplotlib.lines import Line2D

COLOR = {"shared": "#236c70", "separate": "#a44e24"}


def figure():
    data = pd.read_csv(HERE / "arm_contrasts.csv")
    positive = data[(data.case == "positive") & (data.setting == "primary")]
    metrics = pd.read_csv(HERE / "clinical_scores.csv")
    final = metrics[
        (metrics.seed == "ensemble")
        & (
            ((metrics.updates == 3000) & (metrics.setting == "primary"))
            | (metrics.setting == "reference")
        )
    ].set_index("method")
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.12, 1]}
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.83, bottom=0.23, wspace=0.54)
    a, b = axes
    for j, (col, outcome) in enumerate(
        [
            ("late_adas_contrast_sd", "ADAS-Cog"),
            ("late_dsrs_contrast_sd", "Caregiver DSRS"),
        ]
    ):
        for i, method in enumerate(["shared", "separate"]):
            pos = j + (i - 0.5) * 0.22
            values = positive[(positive.method == method) & (positive.updates == 3000)][
                col
            ].to_numpy()
            a.hlines(pos, values.min(), values.max(), color=COLOR[method], lw=2)
            a.scatter(
                values,
                [pos] * len(values),
                s=42,
                color=COLOR[method],
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
    a.axvline(0, color="#90999c", lw=1)
    a.axvline(2, color="#263b4a", ls="--", lw=1.4)
    a.set_yticks([0, 1], ["ADAS-Cog", "Caregiver DSRS"])
    a.set_ylim(1.6, -0.6)
    a.set_xlabel("Generated arm difference (template SD)")
    a.set_title(
        "Can the model recover a known difference?",
        loc="left",
        fontweight="bold",
        fontsize=11,
    )
    a.legend(
        handles=[
            Line2D([], [], marker="o", color=COLOR[m], linestyle="None", label=n)
            for m, n in [("shared", "Shared network"), ("separate", "Separate arms")]
        ]
        + [Line2D([], [], color="#263b4a", ls="--", label="Imposed difference")],
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=2,
    )
    methods = [
        "shared",
        "arm_mean_corrected",
        "separate",
        "pooled_frequency",
        "arm_frequency",
    ]
    labels = [
        "Shared network",
        "Arm means corrected",
        "Separate arms",
        "Pooled rate",
        "Arm rate",
    ]
    ys = np.arange(len(methods))
    flagged = final.loc[methods, "flagged_measured"].to_numpy()
    missed = final.loc[methods, "flagged_maintainers"].to_numpy()
    b.barh(ys, missed, color="#a44e24", label="Maintained both outcomes")
    b.barh(
        ys,
        flagged - missed,
        left=missed,
        color="#adc2c2",
        label="Did not maintain both",
    )
    for y, (m, n) in enumerate(zip(missed, flagged)):
        b.text(n + 0.13, y, f"{int(m)} of {int(n)}", va="center", fontsize=8)
    b.set_yticks(ys, labels)
    b.invert_yaxis()
    b.set_xlim(0, max(4, flagged.max()) + 2.7)
    b.xaxis.get_major_locator().set_params(integer=True)
    b.set_xlabel("Assessed people flagged below 20%")
    b.set_title(
        "Who would receive less follow-up?", loc="left", fontweight="bold", fontsize=11
    )
    b.legend(frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.23), loc="upper center")
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.16)
        ax.set_axisbelow(True)
    fig.savefig(HERE / "treatment_conditioning.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    figure()
