"""Plot each treatment prediction beside its held-out electrical measurement."""

import argparse
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from source import HERE, MOLECULES


def figure(write):
    frame = pd.read_csv(HERE / "arm_scores.csv", dtype={"arm": str})
    base = frame[frame.method == "empirical"].set_index(["antibody", "arm"])
    frame = frame[
        (frame.method == "primary")
        & (frame.seed == "ensemble")
        & (frame.updates == 3000)
        & frame.arm.isin(["3", "5"])
    ].set_index(["antibody", "arm"])
    doses = pd.read_csv(HERE / "observed_doses.csv")
    observed = doses[(doses.method == "bar")].set_index("antibody")
    neural = pd.read_csv(HERE / "dose_forecasts.csv")
    neural = neural[
        (neural.method == "primary")
        & (neural.seed == "ensemble")
        & (neural.updates == 3000)
    ].set_index("antibody")
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(11.2, 4.7),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.08, 1]},
    )
    order = [(ab, arm) for ab in MOLECULES[:3] for arm in ["3", "5"]]
    y = np.array([6, 5, 3.6, 2.6, 1.2, 0.2])
    arm = frame.loc[order].copy()
    arm["empirical"] = base.loc[order, "forecast"]
    for label, field, marker, color, offset in [
        ("Br.1 model", "forecast", "D", "#ba4f12", 0.22),
        ("Br.1 empirical", "empirical", "x", "#6e5681", 0.08),
        ("Br.4 bar", "observed_bar", "o", "#143b65", 0),
        ("Br.4 marker mean", "observed_markers", "|", "#19846f", -0.14),
    ]:
        ax.scatter(
            arm[field],
            y + offset,
            s=78 if marker == "|" else 39,
            color=color,
            label=label,
            zorder=3,
            marker=marker,
        )
    ax.set_yticks(y, [f"{ab}   {dose}" for ab, dose in order])
    ax.set_ylim(-0.3, 6.65)
    ax.grid(axis="x", alpha=0.18)
    ax.set_xlabel("Potentiation (% of pre-stimulation baseline)")
    ax.set_title(
        "A   Forecasts for the second donor",
        loc="left",
        fontweight="bold",
        fontsize=12,
        pad=12,
    )
    ax.set_ylabel("Research antibody and concentration (µg/mL)")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    positions = np.arange(3)
    bx.axhline(0, color="#aaa", linewidth=0.8)
    bx.axhline(
        0.15, color="#7c6d58", linestyle="--", linewidth=1, label="Omission threshold"
    )
    for values, xoff, c, m, label in [
        (neural, -0.12, "#ba4f12", "D", "Br.1 model"),
        (observed, 0.12, "#143b65", "o", "Br.4 bar"),
    ]:
        bx.scatter(
            positions + xoff,
            values.loc[list(MOLECULES[:3]), "added"],
            s=48,
            color=c,
            marker=m,
            zorder=3,
            label=label,
        )
    bx.set_xticks(positions, ["1C22", "SAR228810", "aducanumab"])
    bx.set_xlim(-0.45, 2.45)
    bx.set_ylim(
        min(
            -0.06,
            float(neural.added.min()) - 0.05,
            float(observed.loc[list(MOLECULES[:3]), "added"].min()) - 0.05,
        ),
        max(
            0.50,
            float(neural.added.max()) + 0.05,
            float(observed.loc[list(MOLECULES[:3]), "added"].max()) + 0.05,
        ),
    )
    bx.set_ylabel("Additional share of lost potentiation restored")
    bx.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    bx.grid(axis="y", alpha=0.18)
    bx.set_title(
        "B   Gain from 3 to 5 µg/mL", loc="left", fontweight="bold", fontsize=12, pad=12
    )
    bx.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="#7c6d58",
                linestyle="--",
                label="Higher dose can be omitted only below 15% gain\nand with at least 50% restoration at 3 µg/mL",
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        frameon=False,
        fontsize=8,
    )
    for panel in [ax, bx]:
        panel.spines[["top", "right"]].set_visible(False)
        panel.tick_params(length=3)
    dest = HERE / "antibody_plasticity.png"
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=160)
    plt.close(fig)
    if write:
        dest.write_bytes(stream.getvalue())
    elif dest.read_bytes() != stream.getvalue():
        raise ValueError("Figure changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    figure(p.parse_args().write)
