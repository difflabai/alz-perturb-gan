"""Chart recorded communication difficulty by randomized arm and visit."""

import argparse
from io import BytesIO

import matplotlib

from score import ROOT, read

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render():
    later = read("external")["achieve"]["visits"]
    early = read("development")
    rows = [early, *later.values()]
    forecast = read("results")["forecast"]["primary"]
    months = [6, 12, 24, 36]
    fig, ax = plt.subplots(figsize=(8.4, 4.4), layout="constrained")
    for i, (name, color, offset) in enumerate(
        [("Hearing care", "#08796f", -16), ("Health education", "#95522c", 12)]
    ):
        risk = [100 * r["events"][i] / r["assessed"][i] for r in rows]
        ax.plot(
            months, risk, color=color, marker="o", linewidth=2.1, label=name, zorder=3
        )
        for x, y, r in zip(months, risk, rows, strict=True):
            ax.annotate(
                f"{r['events'][i]}/{r['assessed'][i]}",
                (x, y),
                xytext=(0, 12 if x == 36 else offset),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=9,
                color=color,
            )
        ax.scatter(
            [36],
            [100 * forecast[i]],
            marker="x",
            s=74,
            linewidth=2,
            color=color,
            zorder=4,
        )
    ax.scatter(
        [], [], marker="x", color="#344355", label="ParticleGAN year-three forecast"
    )
    ax.set(
        xlim=(3, 39),
        ylim=(0, 95),
        xticks=months,
        xlabel="Months after randomization",
        ylabel="Assessed participants with HHIE-S ≥10 (%)",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(
        "Communication difficulty after allocation to hearing care or education",
        fontsize=14,
    )
    out = BytesIO()
    fig.savefig(out, format="png", dpi=150)
    plt.close(fig)
    return out.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    path = ROOT / "communication.png"
    content = render()
    if args.write:
        path.write_bytes(content)
    elif path.read_bytes() != content:
        raise ValueError("Figure differs")
