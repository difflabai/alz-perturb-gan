"""Display measured diary days and the on- and off-diet cognitive changes."""

import argparse
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from diet import HERE


def figure(write):
    d = pd.read_csv(HERE / "paired.csv")
    # Either admissible linkage has the same numbers at the thresholds.
    t = (
        pd.read_csv(HERE / "persistence.csv")
        .query("gain_cut==4")
        .drop(columns="linkage")
        .drop_duplicates()
    )
    assert len(t) == 1
    r = t.iloc[0]
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(8.8, 4.1),
        gridspec_kw={"width_ratios": [1.6, 1]},
        layout="constrained",
    )
    for changed, col, marker, label in [
        (False, "#146789", "o", "No reported discontinuation"),
        (True, "#a94b24", "D", "Stopped cholinesterase inhibitor"),
    ]:
        g = d[d.subject.eq(5) == changed]
        a.scatter(
            g.diary_pct, g.gain, c=col, marker=marker, s=48, label=label, zorder=3
        )
    a.axvline(50, linestyle=":", color="#68696b")
    a.axhline(4, linestyle="--", color="#68696b")
    a.set(
        xlim=(0, 103),
        ylim=(-8, 13),
        xlabel="Diary days with at least trace urine ketones (%)",
        ylabel="ADAS-Cog improvement from baseline (points)",
    )
    a.set_title("At three months", loc="left")
    a.legend(loc="lower left", frameon=False, fontsize=8)
    y = [
        r.retained_gain,
        r.responders_with_washout - r.retained_gain,
        r.responders_missing_washout,
    ]
    for i, (v, lab, color) in enumerate(
        zip(
            y,
            ["Retained ≥4 points", "Below 4 points", "Unmeasured"],
            ["#146789", "#7a8b96", "#c4c4c4"],
            strict=True,
        )
    ):
        b.barh(i, v, color=color, height=0.48)
        b.text(0.1, i - 0.32, lab, va="center", fontsize=9)
        b.text(v + 0.08, i, str(int(v)), va="center")
    b.set(
        ylim=(2.6, -0.8),
        xlim=(0, 6),
        yticks=[],
        xticks=range(7),
        xlabel="People among the seven on-diet responders",
    )
    b.set_title("One month after stopping", loc="left")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    b.spines["left"].set_visible(False)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    p = HERE / "ketones_and_cognition.png"
    if write:
        p.write_bytes(buf.getvalue())
    elif p.read_bytes() != buf.getvalue():
        raise AssertionError(p)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    figure(p.parse_args().write)
