"""Plot directly measured care needs and the incremental yield of modeling."""

import argparse
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from team_data import HERE

LABELS = {
    "lottery": "Lottery",
    "admission_transfer": "Admission transfer",
    "last_mmse": "Follow-up MMSE",
    "gain": "Cognitive change",
    "nearest10": "10 real neighbors",
    "logistic_admission": "Admission regression",
    "logistic_full": "Full regression",
    "primary_3000": "ParticleGAN",
}


def figure(write):
    r = pd.read_csv(HERE / "priority_results.csv")
    c = pd.read_csv(HERE / "cognition_and_assistance.csv")
    c = c[(c.mmse_threshold == 3) & (c.group == "improved")].set_index("ward")
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.4, 4.5),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.35]},
    )
    ax, bx = axes
    index = ["usual", "specialist"]
    left = np.zeros(2)
    for key, label, color in [
        ("help", "Needed assistance", "#a5482f"),
        ("independent", "Independent", "#3c746b"),
        ("missing_transfer", "Unrecorded", "#bcbab4"),
    ]:
        v = c.loc[index, key].to_numpy()
        ax.barh([1, 0], v, left=left, color=color, height=0.48, label=label)
        for y, start, n in zip([1, 0], left, v, strict=True):
            if n >= 5:
                ax.text(
                    start + n / 2, y, str(n), color="white", ha="center", va="center"
                )
        left += v
    ax.set_yticks([1, 0], ["Usual care", "Specialist"])
    ax.set_xlabel("People gaining ≥3 MMSE points")
    ax.set_title("Transfer ability at 90 days", loc="left", fontweight="bold")
    ax.set_ylim(-1.1, 1.6)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    vals = r.groupby("method").reached.sum().loc[list(LABELS)].sort_values()
    bx.barh(
        [LABELS[k] for k in vals.index],
        vals,
        color=["#30598a" if k == "primary_3000" else "#7a8891" for k in vals.index],
    )
    for i, value in enumerate(vals):
        bx.text(value + 1, i, f"{value:.1f}", va="center", fontsize=9)
    bx.set_xlim(0, vals.max() * 1.17)
    bx.set_title("Whom did the first checks reach?", loc="left", fontweight="bold")
    bx.set_xlabel("Confirmed people needing help reached")
    for a in axes:
        a.spines[["right", "top", "left"]].set_visible(False)
        a.tick_params(axis="y", length=0)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=160, facecolor="white")
    plt.close(fig)
    path = HERE / "transfer_checks.png"
    if write:
        path.write_bytes(buffer.getvalue())
    elif path.read_bytes() != buffer.getvalue():
        raise ValueError("Generated plot changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    figure(p.parse_args().write)
