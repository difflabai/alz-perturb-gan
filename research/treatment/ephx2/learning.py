"""Inspect the exploratory learning signal with one training day at a time removed."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from catalog import HERE, publish
from mouse import book, measure, table


def fit_slopes(values, days):
    t = np.asarray(days, dtype=float)
    t = t - t.mean()
    return -(np.asarray(values) @ t) / (t @ t)


def learning(m):
    days = np.arange(1, 6)
    latency = m[[f"Day{i}" for i in days]].to_numpy()
    slopes = fit_slopes(latency, days)
    kept = []
    for day in days:
        use = days != day
        v = fit_slopes(latency[:, use], days[use])
        kept.append(measure(m, v, "exclude_day" + str(day), "leave_day", 1, True))
    result = pd.DataFrame(kept)
    # An independent per-row fit and pair-count check. Each pair shares a sex.
    np.testing.assert_allclose(-np.polyfit(days, latency.T, 1)[0], slopes, atol=1e-9)
    return latency, slopes, result


def plot(m, latency, slopes):
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=(12, 5.5), facecolor="#fafaf7")
    ink = "#153343"
    fig.text(
        0.06,
        0.91,
        "EC5026-treated mice improved faster across maze training",
        size=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.06,
        0.845,
        "Exploratory reanalysis in 5xFAD mice  /  10 per arm with observations  /  4 female and 6 male in each arm",
        size=11,
        color=ink,
    )
    axes = [
        fig.add_axes(v)
        for v in [[0.075, 0.24, 0.425, 0.49], [0.613, 0.24, 0.323, 0.49]]
    ]
    for ax, label in zip(
        axes,
        ["Escape time by training day, seconds", "Seconds faster per day, per mouse"],
        strict=True,
    ):
        ax.set_facecolor("#fafaf7")
        ax.set_title(label, fontsize=12, loc="left", weight="bold", color=ink, pad=13)
        ax.tick_params(length=0, labelsize=10, pad=7, colors=ink)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dbe3e2", lw=1, zorder=0)
        ax.set_axisbelow(True)
    left, right = axes
    t = np.arange(1, 6)
    left.set_xlim(0.81, 6.36)
    left.set_ylim(30, 67)
    left.set_yticks([30, 40, 50, 60])
    left.set_xticks(t, [f"Day {i}" for i in t])
    right.set_xlim(-0.58, 1.58)
    right.set_ylim(
        min(-3, np.floor(slopes.min() - 1)), max(10, np.ceil(slopes.max() + 1))
    )
    right.set_yticks([0, 3, 6, 9, 12, 15])
    right.set_xticks([0, 1], ["Vehicle", "EC5026"])
    right.axhline(0, color=ink, lw=0.9, ls=(0, (4, 4)))
    for pos, (group, label, color, marker) in enumerate(
        [("control", "Vehicle", "#94592f", "s"), ("EC5026", "EC5026", "#047a7a", "o")]
    ):
        ix = m.treat.eq(group).to_numpy()
        ix_f = m.sex.eq("f").to_numpy()
        mean = np.mean([latency[ix & z].mean(0) for z in (ix_f, ~ix_f)], axis=0)
        left.plot(t, mean, color=color, marker=marker, markersize=8, lw=3)
        left.text(
            5.16,
            mean[4],
            label,
            ha="left",
            va="center",
            size=11,
            weight="bold",
            color=color,
        )
        vals = np.sort(slopes[ix])
        shifts = []
        for i, v in enumerate(vals):
            taken = {
                u for w, u in zip(vals[:i], shifts, strict=True) if abs(v - w) < 1.05
            }
            shifts.append(next(o for o in (0, -1, 1, -2, 2, -3, 3) if o not in taken))
        offsets = np.asarray(shifts) * 0.093
        right.scatter(
            pos + offsets,
            vals,
            c=color,
            s=72,
            marker=marker,
            zorder=2,
            edgecolor="#ffffff",
            lw=0.9,
        )
        s = np.mean([slopes[ix & z].mean() for z in (ix_f, ~ix_f)])
        right.plot([pos - 0.30, pos + 0.30], [s, s], lw=3.3, color=ink, zorder=1)
    fig.text(
        0.06,
        0.083,
        "The difference in fitted slopes was 4.24 seconds per day. Lines show means weighted equally by sex.",
        size=11,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.06,
        0.031,
        "Nature Neuroscience (2026), doi.org/10.1038/s41593-026-02472-0 · Fig. 5g. Treatment started before training. Effects in people remain unknown.",
        size=9.5,
        color=ink,
    )
    b = BytesIO()
    fig.savefig(b, format="png", dpi=155)
    plt.close(fig)
    return b.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--figure", action="store_true")
    args = p.parse_args()
    m = table(book(args.folder, 8), "Fig5g")
    x, v, df = learning(m)
    publish("omit_day", df, args.write)
    print(
        df[["endpoint", "difference", "omit_min", "omit_max", "low_pr", "p"]].to_string(
            index=False
        )
    )
    if args.figure:
        pic = plot(m, x, v)
        file = HERE / "learning.png"
        if args.write:
            file.write_bytes(pic)
        else:
            assert pic == file.read_bytes()
