"""Plot actual memory scores and held-out model forecasts."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

from forecast import CUTOFFS
from source import HERE, STUDIES


def draw(path):
    frame = pd.read_csv(HERE / "predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained", sharey=True)
    for ax, study in zip(axes, STUDIES):
        source = pd.read_csv(HERE / f"{study}.csv")
        threshold = CUTOFFS[study][0]
        final = frame[
            (frame.study == study)
            & (frame.method == "primary")
            & (frame.seed == "both")
            & (frame.step == 3000)
            & (frame.mass == 0.05)
            & (frame.threshold == threshold)
        ]
        data = source.merge(
            final[["person", "prediction"]], on="person", validate="one_to_one"
        )
        ax.axhspan(0, threshold, color="#f5efe5", zorder=0)
        ax.axhline(threshold, color="#a08156", lw=1, ls="--")
        ax.vlines(data.predictor, data.prediction, data.outcome, color="#aeb9bb", lw=1)
        ax.scatter(
            data.predictor,
            data.outcome,
            color="#195e67",
            s=38,
            marker="o",
            label="Measured score",
            zorder=3,
        )
        ax.scatter(
            data.predictor,
            data.prediction,
            color="#b14f2b",
            s=31,
            marker="x",
            label="Held-out forecast",
            zorder=4,
        )
        ax.set(ylim=(-0.025, 1.025))
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        if study == "event":
            ax.set(
                title="Personal-event recall · 15 people",
                xlabel="Spontaneous recall during training",
                ylabel="Spontaneous recall at follow-up",
            )
            ax.xaxis.set_major_formatter(PercentFormatter(1))
        else:
            ax.set(
                title="App recognition · 20 people",
                xlabel="Total practice time (minutes)",
                ylabel="Studied items recognized on first test",
            )
            ax.tick_params(labelleft=True)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    draw(p.parse_args().output)
