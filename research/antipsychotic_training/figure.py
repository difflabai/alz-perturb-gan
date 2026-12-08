"""Display documented drug-use transitions and the yield of the held-home selections."""

import argparse
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from medication_data import HERE


def figure(write):
    clinical = pd.read_csv(HERE / "confirmation.csv").set_index("arm")
    h = pd.read_csv(HERE / "balanced_scores.csv")
    h = h[h.scope.eq("all")].set_index("method")
    fig, axes = plt.subplots(
        1, 2, figsize=(11.2, 4.9), gridspec_kw={"width_ratios": [1, 1]}
    )
    ax, bx = axes
    for arm, label, color, offset in [
        (0, "Usual care (72)", "#597582", -0.17),
        (1, "WHELD (69)", "#af593c", 0.17),
    ]:
        vals = clinical.loc[
            arm, ["off", "off_stable", "off_stable_history_agrees"]
        ].to_numpy()
        pos = np.arange(3) + offset
        bars = ax.barh(pos, vals, height=0.31, color=color, label=label)
        ax.bar_label(bars, fmt="%d", fontsize=10, padding=3)
    ax.set(
        yticks=range(3),
        yticklabels=[
            "Off at follow-up",
            "Also stable agitation",
            "Also recorded prior use",
        ],
        xlim=(0, 15),
        xlabel="Residents",
        title="Medication and symptoms at nine months",
    )
    ax.invert_yaxis()
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.42, -0.20),
        frameon=False,
        ncol=2,
        fontsize=9,
    )
    keys = [
        "balanced_primary_3000",
        "primary_3000",
        "arm_rate",
        "logistic",
        "neighbors10",
        "lottery",
    ]
    labels = [
        "Balanced ParticleGAN",
        "Original ParticleGAN",
        "Care-arm rate",
        "Logistic regression",
        "10 neighbors",
        "Lottery",
    ]
    vals = h.loc[keys].reached.to_numpy()
    bars = bx.barh(
        range(len(keys)),
        vals,
        color=["#af593c", "#597582", *["#a7b5ac"] * 4],
        height=0.62,
    )
    bx.bar_label(bars, fmt="%.1f", padding=3, fontsize=10)
    bx.set(
        yticks=range(len(keys)),
        yticklabels=labels,
        xlim=(0, max(vals) + 1.3),
        xlabel="Recorded successes reached",
        title="Selection for 46 study places",
    )
    bx.invert_yaxis()
    for a in axes:
        a.spines[["top", "right", "left"]].set_visible(False)
        a.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.83, bottom=0.23, wspace=0.70)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    p = HERE / "medication_outcomes.png"
    if write:
        p.write_bytes(buf.getvalue())
    elif p.read_bytes() != buf.getvalue():
        raise ValueError("Figure differs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    figure(p.parse_args().write)
