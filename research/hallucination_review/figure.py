"""Plot randomized relapse counts and the independent Alzheimer's subgroup."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
fig, (left, right) = plt.subplots(
    1,
    2,
    figsize=(10.6, 4.4),
    gridspec_kw={"width_ratios": [1.18, 1]},
    layout="constrained",
)
colors = ["#17646f", "#ab4e36"]
arms = ["Continued", "Switched to placebo"]
z = norm.ppf(0.975)
for file, offset in [("development.csv", 0), ("review.csv", 2.3)]:
    with (ROOT / file).open() as f:
        rows = list(csv.DictReader(f))
    for j, row in enumerate(rows):
        n, k = int(row["total"]), int(row["relapse"])
        p = k / n
        ctr = (p + z * z / (2 * n)) / (1 + z * z / n)
        hw = z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        x = offset + j % 2 + [-0.115, 0.115][j // 2]
        left.errorbar(
            x,
            100 * p,
            yerr=[[100 * (p - ctr + hw)], [100 * (ctr + hw - p)]],
            fmt="o",
            capsize=3,
            color=colors[j // 2],
            label=arms[j // 2] if file == "development.csv" and j % 2 == 0 else None,
        )
        left.annotate(
            f"{k}/{n}",
            (x, 100 * p),
            xytext=(0, 8 if j // 2 else -14),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.83, "edgecolor": "none", "pad": 0.5},
        )
left.set_xticks([0, 1, 2.3, 3.3], ["Absent", "Present", "Absent", "Present"])
left.axvline(1.67, color="#ccc", lw=0.8)
left.text(0.19, -0.17, "Before treatment", ha="center", transform=left.transAxes)
left.text(0.8, -0.17, "At medication review", ha="center", transform=left.transAxes)
left.set(
    xlim=(-0.5, 3.8),
    ylim=(0, 103),
    ylabel="Participants with recorded relapse (%)",
    title="Risperidone in ADAD at 16 weeks",
)
left.legend(loc="upper left", frameon=False, fontsize=8)
external = json.loads((ROOT / "harmony.json").read_text())
for label, color, arm in zip(arms, colors, ("continue", "withdraw"), strict=True):
    data = external[arm]
    times = np.r_[0, data["event_weeks"], 26]
    risk = np.r_[0, data["cumulative_risk"], data["km_risk_26"]] * 100
    right.step(times, risk, where="post", color=color, label=label, lw=2.2)
    right.plot(16, 100 * data["km_risk_16"], "o", color=color)
    right.annotate(
        f"{100 * data['km_risk_16']:.1f}%",
        (16, 100 * data["km_risk_16"]),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=9,
    )
right.axvline(16, color="#777", lw=0.8, ls=":", zorder=0)
right.set(
    xlim=(0, 26.5),
    ylim=(0, 43),
    xticks=[0, 4, 8, 12, 16, 20, 26],
    xlabel="Weeks after randomization",
    ylabel="Estimated cumulative relapse (%)",
    title="Pimavanserin in HARMONY’s AD subgroup",
)
for ax in (left, right):
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["right", "top"]].set_visible(False)
    ax.title.set(fontsize=12, weight="bold")
fig.savefig(ROOT / "relapse.png", dpi=155)
