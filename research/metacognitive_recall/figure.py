"""Plot paired patient changes on two complementary components of the memory score."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from recall_data import HERE, frame


def figure(cache):
    df = frame(cache, ["pre", "six"]).dropna(subset=["six_net", "pre_net"])
    fig, axes = plt.subplots(
        1, 2, figsize=(8.4, 4.2), sharey=True, layout="constrained"
    )
    limits = []
    for ax, key, title in zip(
        axes,
        ["wrong", "correct"],
        ["Incorrect answers submitted", "Correct answers submitted"],
        strict=True,
    ):
        for arm, color in [(0, "#456c99"), (1, "#00796c")]:
            people = df[df.arm == arm]
            changes = (people["six_" + key] - people["pre_" + key]).to_numpy()
            limits.extend(changes)
            # Spread people with the same discrete change on either side of the center.
            for d in np.unique(changes):
                n = (changes == d).sum()
                offsets = (np.arange(n) - (n - 1) / 2) * 0.044
                ax.scatter(
                    arm + offsets,
                    np.repeat(d, n),
                    s=25,
                    color=color,
                    alpha=0.67,
                    linewidths=0,
                )
            ax.plot(
                [arm - 0.23, arm + 0.23],
                [changes.mean()] * 2,
                color=color,
                linewidth=3.0,
            )
        ax.set_xlim(-0.44, 1.44)
        ax.set_xticks([0, 1], ["Cognitive exercises", "Strategy coaching"])
        ax.set_title(title, loc="left", fontsize=12)
        ax.axhline(0, color="#526069", linewidth=0.85, linestyle="--")
        ax.grid(axis="y", color="#dce1e3", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
    lo, hi = min(limits), max(limits)
    axes[0].set_ylim(lo - 0.6, hi + 0.6)
    axes[0].set_yticks(range(int(lo), int(hi) + 1))
    axes[0].set_ylabel("Change from baseline (answers out of eight)")
    fig.suptitle(
        "Delayed recall six months after training",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=16,
    )
    fig.savefig(HERE / "delayed_recall.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    figure(p.parse_args().cache)
