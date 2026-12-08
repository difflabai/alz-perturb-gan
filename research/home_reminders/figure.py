"""Plot observed weekly outcomes and first-week performance in the held people."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cohort import HERE, WEEKS
from matplotlib.ticker import PercentFormatter
from scipy.stats import t


def figure(path):
    d = pd.read_csv(HERE / "participant_outcomes.csv")
    fig, (l, r) = plt.subplots(1, 2, figsize=(10.6, 4.7), layout="constrained")
    colors = ["#175f79", "#b14c23"]
    for arm, (name, c) in enumerate(
        zip(["Coached voice recorder", "Timed reminders"], colors)
    ):
        arm_data = d[d.arm.eq(arm)][WEEKS]
        n = arm_data.count()
        span = t.ppf(0.975, n - 1) * arm_data.std() / np.sqrt(n)
        x = np.arange(1, 5) + (-0.04 if arm == 0 else 0.04)
        l.errorbar(
            x,
            arm_data.mean(),
            yerr=span,
            fmt="o-",
            color=c,
            lw=2,
            ms=5,
            capsize=3,
            label=name,
        )
    l.set(
        xticks=range(1, 5),
        xlabel="Study week",
        ylabel="Assigned memory tasks completed",
        ylim=(-0.035, 1.04),
    )
    l.yaxis.set_major_formatter(PercentFormatter(1))
    l.legend(frameon=False, loc="lower left", fontsize=9)
    l.set_title("Observed outcomes by assigned aid", loc="left", fontsize=12)
    h = d[d.held].dropna(subset=[WEEKS[0], "later"])
    for (x, y), g in h.groupby([WEEKS[0], "later"]):
        spread = (np.arange(len(g)) - (len(g) - 1) / 2) * 0.018
        r.scatter(
            x + spread,
            np.full(len(g), y),
            s=48,
            c=[colors[int(a)] for a in g.arm],
            edgecolor="white",
            lw=0.6,
            zorder=3,
        )
    r.axhline(0.5, ls="--", lw=1.2, c="#555")
    r.set(
        xticks=[0.25, 0.50, 0.75, 1],
        xlim=(0.17, 1.07),
        ylim=(-0.035, 1.04),
        xlabel="Tasks completed in week 1",
        ylabel="Average completed in weeks 2–4",
    )
    r.set_title("Each held participant with follow-up (23)", loc="left", fontsize=12)
    r.yaxis.set_major_formatter(PercentFormatter(1))
    r.xaxis.set_major_formatter(PercentFormatter(1))
    for ax in [l, r]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.16)
    fig.suptitle(
        "Remembering scheduled calls and photos", x=0.01, ha="left", fontsize=17
    )
    fig.supxlabel(
        "Bars show 95% intervals for each arm mean. The dashed line marks 50% later completion.\n"
        "Dots at the same coordinate are separated horizontally. One held participant had no task data.",
        fontsize=9,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    figure(p.parse_args().output)
