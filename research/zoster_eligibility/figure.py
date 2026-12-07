"""Plot eligibility effects and out-of-country forecasts on their natural scales."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from wales import ROOT


def plot():
    sources = json.loads((ROOT / "evidence.json").read_text())
    scores = json.loads((ROOT / "scores.json").read_text())["evaluations"][
        "risk_percent_24_0"
    ]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.3, 4.45))
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.19, top=0.82, wspace=0.4)
    for i, k in enumerate(
        ("Ontario_1945", "Ontario_1946", "Australia", "Wales", "England")
    ):
        if k == "England":
            est, lo, hi = sources["england_signed_itt_pp"]["dementia"]
        else:
            row = sources["natural_experiments"][k]
            est = -row["policy_reduction_pp"]
            hi, lo = -np.array(row["policy_ci"])
        left.errorbar(
            est, i, xerr=[[est - lo], [hi - est]], fmt="o", color="#186b68", capsize=3
        )
    left.axvline(0, ls="--", lw=1, color="#818d99")
    left.set(
        yticks=range(5),
        yticklabels=[
            "Ontario, 1945 cutoff",
            "Ontario, 1946 cutoff",
            "Australia",
            "Wales",
            "England (hospital)",
        ],
        xlabel="Difference in diagnoses (percentage points)",
        title="Effect of eligibility at the birth cutoff",
        ylim=(-0.65, 4.65),
    )
    x = np.array(scores["months"])
    right.scatter(
        x,
        scores["observed"],
        color="#273c4c",
        label="English monthly risk",
        s=22,
        zorder=4,
    )
    for k, color, ls, lbl in [
        ("zero", "#687986", "-", "Local age trend"),
        ("primary_3000", "#1c7d76", "--", "Age trend + ParticleGAN"),
        ("empirical", "#ae572b", ":", "Age trend + Welsh estimate"),
    ]:
        right.plot(
            x,
            scores["methods"][k]["absolute"]["forecasts"],
            ls,
            color=color,
            lw=2.2,
            label=lbl,
        )
    right.set(
        title="Forecasts for twelve English birth cohorts",
        xlabel="Months from September 1933",
        ylabel="Eight-year hospital-coded dementia risk (%)",
        xticks=[0, 3, 6, 9, 11],
    )
    right.legend(frameon=False, fontsize=8)
    for a in (left, right):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=9)
        a.title.set_fontsize(12)
    fig.savefig(ROOT / "eligibility.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
