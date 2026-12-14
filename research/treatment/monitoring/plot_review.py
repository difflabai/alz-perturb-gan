"""Replot only published aggregates. No individual data are needed."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
GREY = "#506576"
GREEN = "#00756a"
INK = "#182e46"
ORANGE = "#a04409"


def plot():
    df = (
        pd.read_csv(HERE / "review.csv")
        .query("size=='full' and held=='all' and budget=='overall'")
        .set_index(["study", "model"])
    )
    lev = (
        pd.read_csv(HERE / "levels.csv")
        .query("model=='primary_3000'")
        .set_index(["study", "budget", "list", "field"])
    )
    mpl.rcParams.update(
        {
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "xtick.color": GREY,
        }
    )
    f = plt.figure(figsize=(12.5, 7.35), facecolor="white")

    def txt(x, y, s, c=INK, w=False, size=11, ha="left"):
        f.text(x, y, s, color=c, weight="bold" if w else "regular", size=size, ha=ha)

    txt(0.04, 0.933, "Who would get an extra follow-up?", w=True, size=21)
    txt(
        0.04,
        0.88,
        "One slot per three people, rounded up per held group. Rankings use only baseline information.",
        GREY,
        size=12,
    )
    txt(0.04, 0.794, "Study goal missed", w=True)
    txt(0.345, 0.794, "Share of calls reaching a shortfall", w=True)
    txt(0.732, 0.794, "Reached", w=True, ha="center")
    txt(0.897, 0.794, "Missed", w=True, ha="center")
    ax = f.add_axes([0.345, 0.292, 0.287, 0.466])
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], labels=["0", "25", "50", "75", "100%"])
    ax.set_yticks([])
    ax.set_frame_on(False)
    ax.tick_params(length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8ea")
    ax.set_ylim(2.5, -0.5)
    for row, (study, title, sub) in enumerate(
        [
            ("alz", "Alzheimer’s", "Worse cognition or daily function"),
            ("osteo", "Osteoporosis", "Large lumbar density loss"),
            ("copd", "COPD", "Missed walking or symptom goal"),
        ]
    ):
        a, b = [df.loc[study, rule] for rule in ("primary_3000", "logistic")]
        y = 0.292 + 0.466 * (2.5 - row) / 3
        txt(0.04, y + 0.013, title, w=True, size=13)
        txt(0.04, y - 0.025, sub, GREY, size=10)
        txt(
            0.04,
            y - 0.052,
            f"{int(a.shortfalls)} of {int(a.n)} people fell short",
            GREY,
            size=9,
        )
        for g, detail, c in [(-0.127, a, GREEN), (0.127, b, INK)]:
            frac = detail.reached / detail.calls
            ax.plot([0, frac], [row + g] * 2, lw=6.3, color=c, solid_capstyle="round")
            yy = y - g * 0.466 / 3 - 0.008
            txt(
                0.732,
                yy,
                f"{int(detail.reached)} of {int(detail.calls)}",
                c,
                True,
                12,
                "center",
            )
            txt(0.897, yy, str(int(detail.missed)), c, True, 12, "center")
        x = a.random_expected / a.calls
        ax.plot([x, x], [row - 0.23, row + 0.23], color=ORANGE, lw=2.2)
    txt(0.04, 0.188, "━  ParticleGAN 0.18.0", GREEN, True)
    txt(0.28, 0.188, "━  Logistic regression, same inputs", INK, True)
    txt(0.635, 0.188, "┃  Uniform selection in expectation", ORANGE, True)
    cat = [lev.loc["copd", "within_arm", s, "cat_post"].iloc[-1] for s in ["on", "off"]]
    txt(
        0.04,
        0.113,
        "Forecasting change can miss people with worse symptoms.",
        w=True,
        size=12,
    )
    txt(
        0.04,
        0.072,
        f"With 10 slots in each COPD program, the model chose people with lower follow-up CAT scores ({cat[0]:.1f} vs {cat[1]:.1f}). Lower is better.",
        GREY,
        size=10,
    )
    txt(
        0.04,
        0.034,
        "Simulated offers in three different cohorts. No extra calls were made. The analysis cannot measure the benefit of a call.",
        GREY,
        size=10,
    )
    f.savefig(HERE / "review.png", dpi=165)
    plt.close(f)


if __name__ == "__main__":
    plot()
