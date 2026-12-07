"""Plot four-week randomized arm contrasts in each instrument's native units."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
data = json.loads((root / "results.json").read_text())["native_scale_contrasts"]
rows = [
    ("insulin_vs_placebo", "Insulin vs placebo"),
    ("empa_vs_placebo", "Empagliflozin vs placebo"),
    ("both_vs_placebo", "Both vs placebo"),
    ("add_empa_to_insulin", "Adding empagliflozin to insulin"),
]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout="constrained")
for ax, key, title, xlabel in zip(
    axes,
    ("PACC5", "ADAS14"),
    ("Cognitive composite", "ADAS-Cog14"),
    (
        "Difference in change (higher is better)",
        "Difference in change (lower is better)",
    ),
    strict=True,
):
    ax.axvline(0, color="#888", lw=1, ls="--")
    for i, (name, label) in enumerate(rows):
        v = data[key][name]
        val = v["estimate"]
        lower, upper = v["ci"]
        ax.errorbar(
            val,
            3 - i,
            xerr=np.array([[val - lower], [upper - val]]),
            fmt="o",
            capsize=4,
            color="#8d3e14" if name == "add_empa_to_insulin" else "#136a73",
            lw=1.8,
        )
    ax.set(
        yticks=[3, 2, 1, 0],
        yticklabels=[s for _, s in rows],
        ylim=(-0.6, 3.7),
        xlabel=xlabel,
    )
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=0.14)
fig.suptitle(
    "Four-week cognitive effects in the insulin–empagliflozin trial",
    fontsize=15,
    fontweight="bold",
)
fig.savefig(root / "cognitive_effects.png", dpi=150)
