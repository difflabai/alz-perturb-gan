"""Visualize published class probabilities and what day-14 outreach can identify."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from source import CLASSES, read

ROOT = Path(__file__).resolve().parent


def main():
    fig, (risk, bounds) = plt.subplots(
        1,
        2,
        figsize=(11, 4.25),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.1, 1]},
    )
    fc = read("forecasts.csv")
    y = np.arange(len(CLASSES))
    for method, label, symbol, color, offset in [
        ("class_rate", "Published class rate", "o", "#26463e", -0.12),
        ("primary", "ParticleGAN primary", "D", "#c16833", 0.12),
    ]:
        selected = {
            r["class"]: 100 * float(r["risk"])
            for r in fc
            if r["method"] == method
            and r["step"] in ("0", "3000")
            and r["seed"] in ("na", "mean")
            and r["readout"] in ("na", "risk")
            and r["repeat"] == "0"
        }
        risk.scatter(
            [selected[c] for c in CLASSES],
            y + offset,
            label=label,
            marker=symbol,
            c=color,
            s=36,
        )
    risk.set(
        yticks=y,
        yticklabels=CLASSES,
        xlim=(-3, 103),
        ylim=(5.5, -0.55),
        xlabel="Low CPAP use by day 90 (%)",
        title="Use patterns in the 1,000-person study",
    )
    risk.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), frameon=False, ncol=2)
    rows = read("early_flags.csv")
    for ix, (metric, label, color) in enumerate(
        [
            ("sensitivity", "Later low users flagged", "#324b87"),
            ("ppv", "Flagged users with later low use", "#26705c"),
        ]
    ):
        selected = [
            r for r in rows if r["metric"] == metric and r["allow_rounding"] == "1"
        ]
        for i, row in enumerate(selected):
            a, b = (100 * float(row[key]) for key in ("low", "high"))
            bounds.plot(
                [a, b],
                [i + (ix - 0.5) * 0.24] * 2,
                lw=4,
                color=color,
                solid_capstyle="round",
                label=label if i == 0 else None,
            )
    bounds.set(
        yticks=range(4),
        yticklabels=["Day 3", "Day 7", "Day 14", "Day 30"],
        ylim=(3.45, -0.45),
        xlim=(40, 102),
        xlabel="Range compatible with published data (%)",
        title="Flagging on observed low use",
    )
    bounds.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), frameon=False)
    for ax in (risk, bounds):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.18)
    fig.savefig(ROOT / "early_use.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
