"""Plot frozen groups' randomized recall differences across the three years."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from data import HERE


def plot(path):
    effects = pd.read_csv(HERE / "randomized_effects.csv")
    fig, axes = plt.subplots(
        1, 3, sharey=True, figsize=(10.4, 3.9), layout="constrained"
    )
    for ax, rule, name, color in zip(
        axes,
        ["urine", "diet", "primary_3000"],
        ["Low urine flavanols", "Low diet score", "Model-selected"],
        ["#126966", "#815527", "#54509a"],
    ):
        group = effects.loc[
            effects.rule.eq(rule) & effects.stratum.eq("selected")
        ].sort_values("year")
        ax.axhline(0, color="#646464", lw=1, ls="--")
        ax.errorbar(
            group.year,
            group.effect,
            yerr=[group.effect - group.lower, group.upper - group.effect],
            color=color,
            fmt="o",
            capsize=4,
        )
        ax.set(xticks=[1, 2, 3], xlim=(0.5, 3.5), xlabel="Year")
        ax.set_title(name, fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Additional words recalled\n(cocoa extract minus placebo)")
    fig.suptitle(
        "Memory among people selected before follow-up · 95% intervals", fontsize=14
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    plot(p.parse_args().output)
