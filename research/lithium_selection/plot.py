"""Show individual cortical and serum assays on their original scales."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from score import GROUPS, read, values

root = Path(__file__).resolve().parent
fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.5), layout="constrained")
rng = np.random.default_rng(102)
panels = (
    ("development", "ROSMAP cortex", "ng/g wet tissue", GROUPS),
    ("external", "Independent cortex", "ng/g wet tissue", ("NCI", "AD")),
    ("serum", "ROSMAP serum", "ng/mL", GROUPS),
)
for ax, (panel, title, unit, groups) in zip(axes, panels, strict=True):
    rows = read(panel)
    cutoff = np.quantile(
        values(read("serum" if panel == "serum" else "development"), "NCI"), 0.25
    )
    ax.axhline(cutoff, color="#777777", ls="--", lw=1)
    labels = []
    for i, g in enumerate(groups):
        v = values(rows, g)
        color = {"NCI": "#236681", "MCI": "#8b5d99", "AD": "#ad4f3c"}[g]
        ax.scatter(
            i + rng.uniform(-0.20, 0.20, len(v)),
            v,
            s=13,
            alpha=0.55,
            c=color,
            edgecolors="none",
        )
        ax.plot([i - 0.24, i + 0.24], np.repeat(np.median(v), 2), color="#141f21", lw=2)
        labels.append(f"{g}\nn = {len(v)}")
    ax.set(
        xticks=range(len(labels)),
        xticklabels=labels,
        ylabel=unit,
        title=title,
        yscale="log",
        xlim=(-0.55, len(labels) - 0.45),
        ylim=(0.19, 13.5),
    )
    ax.set_yticks([0.25, 0.5, 1, 2, 4, 8], labels=["0.25", "0.5", "1", "2", "4", "8"])
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(root / "assays.png", dpi=150)
