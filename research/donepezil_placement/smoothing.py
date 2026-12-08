"""Post-scoring comparison of simple source-only smoothing rules."""

import argparse

import numpy as np
import pandas as pd

from score import observed
from source import HERE, table


def smoothing(write):
    source = pd.read_csv(HERE / "source.csv").pivot(
        index="month", columns="arm", values="risk"
    )
    obs, _ = observed()
    target = obs[["B", "D"]].to_numpy()[1:13]
    raw = -np.diff(np.log1p(-source[["A", "C"]].to_numpy()), axis=0)
    rows = []
    for label, width in [
        ("same_month", 1),
        ("nearest_three", 3),
        ("nearest_six", 6),
        ("constant_rate", 12),
    ]:
        inc = []
        for m in range(12):
            nearest = np.argsort(abs(np.arange(12) - m), kind="stable")[:width]
            inc.append(raw[nearest].mean(axis=0))
        pred = -np.expm1(-np.cumsum(inc, axis=0))
        delta = pred[:, 0] - pred[:, 1]
        gap = target[:, 0] - target[:, 1]
        rows.append(
            (
                label,
                width,
                100 * abs(delta - gap).mean(),
                100 * abs(pred - target).mean(),
                100 * delta[-1],
            )
        )
    table(
        pd.DataFrame(
            rows,
            columns=[
                "method",
                "months_used",
                "gap_mae_points",
                "arm_mae_points",
                "month12_gap_points",
            ],
        ),
        "smoothing.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    smoothing(p.parse_args().write)
