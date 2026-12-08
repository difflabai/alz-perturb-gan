"""Render or verify the held-out forecasts against the trial curves."""

import argparse
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from score import observed
from source import HERE


def figure(write):
    _, steps = observed()
    pred = pd.read_csv(HERE / "predictions.csv")
    final = pred.query("method=='primary' and seed=='ensemble' and updates==3000")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 4.6), layout="constrained")
    for ax in [left, right]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e7ea", lw=0.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("Months from randomization")
    left.set_title("When memantine was started", loc="left", fontsize=13)
    for arm, action, color in [("B", "stop", "#a4492f"), ("D", "continue", "#116477")]:
        s = steps.query("arm==@arm and month<=12")
        left.step(
            np.r_[s.month, 12],
            100 * np.r_[s.risk, s.risk.iloc[-1]],
            where="post",
            color=color,
            lw=2.2,
            label=f"{action.capitalize()} donepezil",
        )
        f = final.query("future=='arm' and action==@action and month<=12")
        left.plot(f.month, 100 * f.risk, color=color, ls="--", lw=1.5)
    left.plot([], [], color="#555", ls="--", label="Model forecast")
    left.set(
        xticks=[0, 3, 6, 9, 12],
        xlim=(0, 12),
        ylim=(0, 41),
        ylabel="Estimated permanent placements per 100",
    )
    left.legend(frameon=False, loc="upper left", fontsize=9)
    right.set_title("How long did the difference last?", loc="left", fontsize=13)
    dates = np.unique(np.r_[steps.query("arm in ['B','D']").month, 48])

    def values(arm):
        s = steps[steps.arm == arm]
        return s.risk.to_numpy()[np.searchsorted(s.month, dates, side="right") - 1]

    right.step(
        dates,
        (values("B") - values("D")) * 100,
        where="post",
        color="#21343d",
        lw=2,
        label="Observed in memantine groups",
    )
    for future, color, name in [
        ("arm", "#a4492f", "Keep each arm’s first-year rate"),
        ("common", "#28798c", "Use a common later rate"),
    ]:
        f = final.query("future==@future").pivot(
            index="month", columns="action", values="risk"
        )
        right.plot(
            f.index,
            (f.stop - f["continue"]) * 100,
            color=color,
            ls="--",
            lw=1.7,
            label=name,
        )
    right.axhline(0, color="#777", lw=0.7)
    right.axvline(12, color="#777", ls=":", lw=1)
    right.scatter(
        [48],
        [-10],
        color="#21343d",
        marker="D",
        s=30,
        clip_on=False,
        label="Month 48, printed table",
        zorder=4,
    )
    right.set(
        xticks=[0, 12, 24, 36, 48],
        xlim=(0, 48),
        ylim=(-13, 42),
        ylabel="Extra placements per 100 after stopping",
    )
    right.legend(frameon=False, loc="upper left", fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=155, format="png", facecolor="white")
    plt.close(fig)
    path = HERE / "placement.png"
    if write:
        path.write_bytes(buf.getvalue())
    elif path.read_bytes() != buf.getvalue():
        raise ValueError("Figure changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    figure(p.parse_args().write)
