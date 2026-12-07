"""Plot adjudicated dementia effects and forecasts in the CRHCP trial."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def draw():
    results = json.loads((ROOT / "results.json").read_text())
    with (ROOT / "crhcp.csv").open() as f:
        rows = list(csv.DictReader(f))
    labels = [
        "All assessed",
        "Age ≥69 years",
        "Age <69 years",
        "Systolic BP ≥157.2 mm Hg",
        "Systolic BP <157.2 mm Hg",
    ]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 4.1), sharey=True, gridspec_kw={"width_ratios": [1.02, 1.35]}
    )
    for y, r in enumerate(rows):
        rr, low, high = [float(r[k]) for k in ("rr", "lower", "upper")]
        left.errorbar(
            rr,
            y,
            xerr=[[rr - low], [high - rr]],
            fmt="o",
            color="#164665",
            capsize=3,
            markersize=6,
        )
        key = r["group"]
        values = [
            results["observations"][key]["program"],
            results["methods"]["empirical"]["forecast"][key],
            results["methods"]["primary"]["forecast"][key],
        ]
        for prob, offset, color, marker, name in zip(
            values,
            [-0.18, 0, 0.18],
            ["#164665", "#b34a21", "#76639b"],
            ["o", "D", "x"],
            ["Observed", "SPRINT rates", "ParticleGAN"],
            strict=True,
        ):
            right.scatter(
                100 * prob,
                y + offset,
                s=31,
                c=color,
                marker=marker,
                label=name if y == 0 else None,
            )
    left.set_yticks(range(len(labels)), labels)
    left.set_ylim(len(labels) - 0.45, -0.6)
    left.axvline(1, color="#777777", ls="--", lw=1)
    left.set_xlabel("Village-adjusted risk ratio (95% CI)")
    right.set_xlabel("Dementia among assessed participants (%)")
    left.set_title("Program versus usual care", loc="left", fontsize=12)
    right.set_title("Four-year program risk", loc="left", fontsize=12)
    right.legend(
        loc="upper center",
        bbox_to_anchor=(0.47, -0.21),
        frameon=False,
        ncol=3,
        fontsize=9,
    )
    for ax in [left, right]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.24, right=0.98, bottom=0.25, top=0.9, wspace=0.22)
    fig.savefig(ROOT / "dementia.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
