"""Plot the held-block estimates and their paired home-bootstrap intervals."""

import argparse
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wheld_data import HERE


def figure(write):
    d = pd.read_csv(HERE / "block_comparisons.csv", dtype={"test_block": str})
    d = d[(d.endpoint == "documented") & (d.reference == "lottery")].set_index(
        ["method", "test_block"]
    )
    fig, ax = plt.subplots(figsize=(7.8, 4.3), layout="constrained")
    x = np.arange(4)
    for method, label, color, shift in [
        ("primary_3000", "ParticleGAN", "#23628A", -0.11),
        ("moderate_severe", "More residents at FAST stage 6", "#A74F26", 0.11),
    ]:
        s = d.loc[method].loc[["1", "2", "3", "all"]]
        y = s.difference * 100
        ax.errorbar(
            x + shift,
            y,
            yerr=[y - s.lower * 100, s.upper * 100 - y],
            marker="o",
            linestyle="none",
            capsize=4,
            color=color,
            label=label,
        )
    ax.axhline(0, color="#444444", lw=1)
    ax.set_xticks(
        x,
        [
            "Block 1\n24 homes",
            "Block 2\n24 homes",
            "Primary block\n19 homes",
            "All blocks\n67 homes",
        ],
    )
    ax.set_ylabel(
        "Additional residents per 100 with\ndocumented quality of life maintained"
    )
    ax.set_title(
        "Offering training to half the homes, compared with a lottery",
        loc="left",
        fontsize=13,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    image = BytesIO()
    fig.savefig(image, format="png", dpi=140, metadata={"Software": "Matplotlib"})
    plt.close(fig)
    path = HERE / "home_allocation.png"
    if write:
        path.write_bytes(image.getvalue())
    elif image.getvalue() != path.read_bytes():
        raise ValueError("Allocation plot differs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    figure(p.parse_args().write)
