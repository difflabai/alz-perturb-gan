"""Plot selected randomized contrasts without combining trials or adverse events."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
PANELS = {
    "Rivastigmine patch versus capsules": (
        "IDEAL",
        [("Nausea", "nausea"), ("Vomiting", "vomiting"), ("Diarrhea", "diarrhea")],
    ),
    "Modified versus original donanemab schedule": (
        "TRAILBLAZER-ALZ 6",
        [
            ("MRI swelling, 24 weeks", "MRI edema or effusion at 24 weeks"),
            (
                "Symptomatic swelling, 76 weeks",
                "symptomatic edema or effusion at 76 weeks",
            ),
            ("Bleeding on MRI, 76 weeks", "hemorrhagic MRI abnormalities at 76 weeks"),
        ],
    ),
}


def main():
    results = json.loads((HERE / "risk_differences.json").read_text())
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.4), sharex=True)
    fig.subplots_adjust(left=0.35, right=0.94, top=0.80, bottom=0.22, hspace=0.65)
    for ax, (heading, (study, pairs)) in zip(axes, PANELS.items()):
        ax.set_title(heading, loc="left", pad=10, size=12, weight="bold")
        for row, (_, event) in enumerate(pairs):
            result = results[study][event]
            diff = result["difference_points"]
            low, high = result["interval_95_points"]
            ax.errorbar(
                diff,
                row,
                xerr=[[diff - low], [high - diff]],
                fmt="o",
                color="#126663",
                capsize=3,
                linewidth=1.8,
            )
        ax.set(
            yticks=range(len(pairs)),
            yticklabels=[label for label, _ in pairs],
            ylim=(2.55, -0.55),
            xlim=(-25, 12),
        )
        ax.axvline(0, color="#667372", linewidth=1)
        ax.grid(axis="x", color="#dce4e2", linewidth=0.7)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(length=0, labelsize=10, pad=6)
        ax.xaxis.set_major_locator(MultipleLocator(5))
    axes[-1].set_xlabel("Difference in people affected per 100 treated", labelpad=9)
    fig.text(
        0.055,
        0.92,
        "Which harms changed in randomized trials?",
        fontsize=17,
        weight="bold",
        color="#183e40",
    )
    fig.text(
        0.055,
        0.09,
        "Values left of zero mean fewer events with the patch or modified schedule. Bars show 95% intervals.",
        fontsize=9,
    )
    fig.text(
        0.055,
        0.045,
        "IDEAL followed patients for 24 weeks. Each row uses the trial’s original comparator.",
        fontsize=9,
    )
    fig.savefig(HERE / "clinical_harms.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
