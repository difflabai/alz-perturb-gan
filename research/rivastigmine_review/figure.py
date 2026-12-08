"""Plot cognitive and functional changes and fixed-capacity review results."""

import argparse
from pathlib import Path

import pandas as pd
from data import HERE
from matplotlib import pyplot as plt


def figure(path):
    held = pd.read_csv(HERE / "measured_followup.csv").query("mri==2")
    scores = pd.read_csv(HERE / "scores.csv").query("adl_loss==3")
    fig, (ax, review) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for color, mask, name in [
        (
            "#497682",
            ~((held.mmse_change >= 0) & (held.adl_change <= -3)),
            "Other participants",
        ),
        (
            "#a43d21",
            (held.mmse_change >= 0) & (held.adl_change <= -3),
            "Function fell despite stable or better MMSE",
        ),
    ]:
        group = (
            held[mask]
            .groupby(["mmse_change", "adl_change"])
            .size()
            .reset_index(name="n")
        )
        ax.scatter(
            group.mmse_change,
            group.adl_change,
            s=25 * group.n,
            color=color,
            alpha=0.82,
            label=name,
            zorder=3,
        )
    ax.axhline(-3, color="#6b6b6b", ls="--", lw=1)
    ax.axvline(-3, color="#6b6b6b", ls=":", lw=1)
    ax.set(
        xlabel="Change in MMSE (points)",
        ylabel="Change in daily function (ADCS-ADL points)",
        title="62 people on rivastigmine patches",
    )
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for method, color, label, marker in [
        ("logistic", "#164e63", "Logistic regression", "o"),
        ("mmse_loss", "#95834c", "Largest MMSE decline", "s"),
        ("primary_generated_3000", "#8b62a1", "ParticleGAN alone", "^"),
        ("primary_mixed_3000", "#a43d21", "ParticleGAN + observed data", "D"),
    ]:
        g = scores[scores.method == method].sort_values("slots")
        review.plot(g.slots, g.found, color=color, marker=marker, label=label)
    review.axhline(21, color="#616161", ls=":", lw=1)
    review.text(8, 20.15, "21 people had functional loss", va="top", fontsize=9)
    review.set(
        xlabel="Expedited caregiver interviews",
        ylabel="People with ≥3-point loss reached",
        title="What each review rule found",
        xticks=[8, 16, 31],
        ylim=(0, 22),
    )
    review.legend(frameon=False, fontsize=8)
    for panel in (ax, review):
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    figure(p.parse_args().path)
