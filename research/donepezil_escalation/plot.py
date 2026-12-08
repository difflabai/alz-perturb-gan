"""Plot external schedule forecasts and observed outcomes after randomization."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from data import HERE


def plot(output):
    forecasts = (
        pd.read_csv(HERE / "forecasts.csv").query("event=='Nausea'").set_index("method")
    )
    obs = (
        pd.read_csv(HERE / "korean_comparisons.csv")
        .query("strategy=='either_intermediate'")
        .set_index("event")
    )
    cognitive = pd.read_csv(HERE / "cognitive_errors.csv").set_index("reference")
    japan = pd.read_csv(HERE / "japanese_outcomes.csv").set_index("outcome").loc["SIB"]
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(10, 3.9),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.38, 1]},
    )
    for ax, title in [
        (left, "12-week tolerability"),
        (right, "24-week cognition"),
    ]:
        ax.axvline(0, ls="--", lw=1, color="#9ba3a5")
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left", weight="bold", pad=12)
    for i, which in enumerate(["Nausea", "AE discontinuation"]):
        row = obs.loc[which]
        left.errorbar(
            100 * row.difference,
            i,
            xerr=[
                [100 * (row.difference - row.lower95)],
                [100 * (row.upper95 - row.difference)],
            ],
            fmt="o",
            color="#096b65",
            capsize=3,
        )
    for y, name in [(2, "primary_3000"), (3, "empirical")]:
        left.scatter(
            100 * forecasts.loc[name, "slow_minus_direct"],
            y,
            marker="D",
            color="#a8652e",
        )
    left.set_yticks(
        range(4),
        [
            "Nausea, observed",
            "Stopped for any adverse event",
            "Nausea, ParticleGAN forecast",
            "Nausea, empirical forecast",
        ],
    )
    left.set_xlabel("Difference per 100, slower minus direct")
    left.set_xlim(-33, 16)
    left.set_ylim(3.5, -0.55)
    right.errorbar(
        japan.high_minus_continue,
        0,
        xerr=[[-japan.lower95], [japan.upper95]],
        fmt="o",
        color="#096b65",
        capsize=3,
    )
    for y, name in [(1, "all"), (2, "source_MMSE_0_to_16")]:
        right.scatter(
            cognitive.loc[name, "sib_difference"], y, marker="D", color="#a8652e"
        )
    right.set_yticks(
        range(3),
        ["Japan, observed", "International, all", "International, more impaired"],
    )
    right.set_ylim(2.6, -0.43)
    right.set_xlim(-2.3, 4)
    right.set_xlabel("SIB points, 23 mg minus 10 mg")
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    plot(p.parse_args().output)
