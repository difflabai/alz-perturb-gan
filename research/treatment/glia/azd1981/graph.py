"""Render the held aggregate treatment check. No shared participant identity is assumed."""

import argparse
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from transfer import HERE, MOUSE

DARK = "#173452"
GRAY = "#4b6172"
AD = "#006c69"
OTHER = "#984818"


def render():
    x = pd.read_csv(HERE / "forecast.csv").set_index("endpoint").loc[MOUSE]
    y = pd.read_csv(HERE / "outcomes.csv").set_index("endpoint").loc[MOUSE]
    d = pd.read_csv(HERE / "exposure.csv").query(
        "protein=='measurement' and ratio_model=='ridge'"
    )
    g = d.groupby("mg_per_administration").brain_scenario_nm
    p = pd.read_csv(HERE / "potency.csv")
    ref = p.loc[p.species.eq("human") & p.assay.eq("DP2_binding"), "ic50_nm"].item()
    fig = plt.figure(figsize=(11.9, 6.5), facecolor="white")
    fig.text(
        0.05,
        0.917,
        "AZD1981 closed less of the cell-count gap than forecast",
        fontsize=20.2,
        weight="bold",
        color=DARK,
    )
    fig.text(
        0.051,
        0.854,
        "The four predictions came from a different injury model. Neither comparison measures memory.",
        fontsize=12.9,
        color=GRAY,
    )
    fig.text(
        0.05, 0.759, "A    Mouse cell counts", weight="bold", color=DARK, fontsize=14
    )
    left = fig.add_axes([0.185, 0.282, 0.298, 0.403])
    left.set_xlim(0, 0.81)
    left.set_ylim(-0.4, 3.47)
    left.set_yticks(
        range(4),
        [
            "Mature neurons",
            "Immature neurons",
            "Radial glia-like",
            "Proliferating cells",
        ],
    )
    left.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    left.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:.0%}"))
    left.set_xlabel(
        "Fraction of gap to healthy control closed",
        color=GRAY,
        fontsize=10.5,
        labelpad=7,
    )
    for i, k in enumerate(reversed(MOUSE)):
        row = y.loc[k]
        val = x.loc[k, "same_marker"]
        left.plot([row.fraction, val], [i, i], lw=1.15, zorder=1, color="#b0bdc6")
        left.hlines(i, row.fraction_lo, row.fraction_hi, color=AD, zorder=2, lw=2.0)
        left.scatter([row.fraction], [i], s=58, c=AD, zorder=4)
        left.scatter([val], [i], s=58, marker="D", c=OTHER, zorder=4)
        for px, col in [(row.fraction, AD), (val, OTHER)]:
            left.text(
                px,
                i + 0.175,
                f"{px:.0%}",
                color=col,
                ha="center",
                fontsize=10.0,
                weight="bold",
            )
    fig.text(
        0.05,
        0.151,
        "●  5xFAD reading and ±2-pixel range",
        color=AD,
        weight="bold",
        fontsize=9.7,
    )
    fig.text(
        0.314,
        0.151,
        "◆  Immune injury forecast",
        color=OTHER,
        weight="bold",
        fontsize=9.7,
    )
    fig.text(
        0.544, 0.759, "B    Exposure check", weight="bold", color=DARK, fontsize=14
    )
    right = fig.add_axes([0.694, 0.282, 0.254, 0.403])
    right.set_xscale("log")
    right.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    right.set_xlim(0.8, 18200)
    right.set_ylim(-0.58, 3.46)
    right.set_yticks(
        range(4),
        ["DP2 binding IC₅₀", "Brain scenario", "Rat cell screen", "Human cell study"],
    )
    right.set_xlabel(
        "Concentration (nM, log scale)", color=GRAY, fontsize=10.5, labelpad=7
    )
    right.tick_params(which="minor", length=0)
    for v, r, s, c in [
        (ref, 0, "4", DARK),
        (1000, 2, "1,000", DARK),
        (10000, 3, "10,000", DARK),
    ]:
        right.scatter(v, r, s=57, color=c, zorder=5)
        right.text(v, r + 0.18, s, ha="center", color=c, weight="bold", fontsize=10)
    for a, (mg, t) in enumerate(g):
        q = 1.21 - 0.43 * a
        right.hlines(q, t.min(), t.max(), color=OTHER, lw=3)
        right.scatter(t, [q] * len(t), color=OTHER, s=27)
        right.text(
            t.max() * 1.35,
            q,
            f"{t.min():.0f}–{t.max():.0f}",
            ha="left",
            va="center",
            weight="bold",
            fontsize=10,
            color=OTHER,
        )
    fig.text(
        0.547,
        0.151,
        "Brain scenarios use measured binding and two plasma peaks per group.",
        fontsize=9.3,
        color=GRAY,
    )
    for axis in [left, right]:
        axis.spines[:].set_visible(False)
        axis.grid(axis="x", color="#e2e7eb", lw=0.95)
        axis.set_axisbelow(True)
        axis.tick_params(
            axis="both", which="major", labelsize=10.2, length=0, pad=5, colors=DARK
        )
    fig.text(
        0.05,
        0.083,
        "Left    Four vs five animals per group. Pixel ranges address graph reading alone. Sources include Science Advances adg8148 and adv1492.",
        color=GRAY,
        fontsize=9.6,
    )
    fig.text(
        0.05,
        0.042,
        "Right   Brain values are model estimates. Nominal culture levels and free tissue drug differ. No dose inference. Sources include bph.12053 and bcp.13102.",
        color=GRAY,
        fontsize=9.6,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=162)
    plt.close(fig)
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    f = HERE / "azd1981.png"
    img = render()
    if p.parse_args().write:
        f.write_bytes(img)
    elif img != f.read_bytes():
        raise ValueError("Output changed")
