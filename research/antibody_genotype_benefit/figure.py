"""Display measured clinical benefit and absolute risk of imaging-detected swelling."""

import argparse
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sources import HERE


def plot():
    safety = pd.read_csv(HERE / "safety.csv")
    fig, axes = plt.subplots(
        1, 2, figsize=(10.3, 4.2), layout="constrained", sharey=True
    )
    for drug, offset, color, marker in [
        ("lecanemab", 0.10, "#235778", "o"),
        ("donanemab", -0.10, "#9b472c", "s"),
    ]:
        clinical = (
            pd.read_csv(HERE / (drug + ".csv"))
            .query("endpoint == 'CDR-SB'")
            .sort_values("copies")
        )
        risk = safety[safety.trial == drug].sort_values("copies")
        for ax, d, field, scale in [
            (axes[0], clinical, "benefit", 1),
            (axes[1], risk, "excess_ARIA_E", 100),
        ]:
            vals = d[field].to_numpy() * scale
            errors = np.stack(
                [vals - d.lower.to_numpy() * scale, d.upper.to_numpy() * scale - vals]
            )
            ax.errorbar(
                vals,
                np.array([2, 1, 0]) + offset,
                xerr=errors,
                fmt=marker,
                color=color,
                capsize=3,
                lw=1.6,
                ms=6,
                label=drug.title(),
            )
    axes[0].set(
        title="Slower clinical decline", xlabel="CDR-SB points favoring treatment"
    )
    axes[1].set(
        title="Excess brain swelling on MRI",
        xlabel="Additional people per 100 with ARIA-E",
    )
    axes[0].set_yticks([2, 1, 0], ["No ε4 copies", "One ε4 copy", "Two ε4 copies"])
    axes[0].legend(frameon=False, loc="lower left", ncol=2, fontsize=9)
    for ax in axes:
        ax.set_ylim(-0.6, 2.5)
        ax.axvline(0, color="#78858a", lw=1, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#a6b2b5", alpha=0.25)
        ax.set_axisbelow(True)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    path = HERE / "benefit_and_swelling.png"
    data = plot()
    if a.write:
        path.write_bytes(data)
    elif path.read_bytes() != data:
        raise ValueError("Figure differs")
