"""Quantify ratio uncertainty and report secondary, directly measured outcomes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate import ARMS, mover
from scipy.stats import binomtest, norm

ROOT = Path(__file__).resolve().parent


def fieller(rate, n):
    c, l, h = rate
    numerator, denominator = l - c, h - c
    vc, vl, vh = rate * (1 - rate) / n
    z2 = norm.ppf(0.975) ** 2
    a = denominator**2 - z2 * (vh + vc)
    b = -2 * (denominator * numerator - z2 * vc)
    g = numerator**2 - z2 * (vl + vc)
    # Invert a*f**2+b*f+g <= 0 over the real line. None means an open-ended limit.
    if abs(a) < 1e-14:
        if abs(b) < 1e-14:
            return [[None, None]] if g <= 0 else []
        return [[None, -g / b]] if b > 0 else [[-g / b, None]]
    disc = b * b - 4 * a * g
    if disc < 0:
        return [[None, None]] if a < 0 else []
    lo, hi = sorted(((-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)))
    return [[lo, hi]] if a > 0 else [[None, lo], [hi, None]]


def main():
    t = (
        pd.concat([pd.read_csv(ROOT / "anchors.csv"), pd.read_csv(ROOT / "lower.csv")])
        .set_index("arm")
        .loc[ARMS]
    )
    n = t.assessed.to_numpy()
    intervals = fieller(t.favorable.to_numpy() / n, n)
    (ROOT / "ratio_limits.json").write_text(
        json.dumps(
            {
                "method": "Fieller, shared-comparator covariance",
                "intervals95": intervals,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    secondary = pd.read_csv(ROOT / "additional.csv")
    rows = []
    for outcome, frame in secondary.groupby("outcome", sort=False):
        g = frame.set_index("arm").loc[ARMS]
        count = g.events.to_numpy()
        size = g.assessed.to_numpy()
        if np.any((count < 0) | (count > size) | (size <= 0)):
            raise ValueError("Invalid additional outcome counts")
        rate = count / size
        intervals = np.array(
            [
                binomtest(y, n).proportion_ci(0.95, method="wilson")
                for y, n in zip(count, size)
            ]
        )
        w = np.array([0, 1, -1])
        lower, upper = mover(w, rate, intervals)
        rows.append(
            {
                "outcome": outcome,
                "comparator_rate": rate[0],
                "lower_rate": rate[1],
                "higher_rate": rate[2],
                "lower_minus_higher": w @ rate,
                "lower95": lower,
                "upper95": upper,
            }
        )
    pd.DataFrame(rows).to_csv(
        ROOT / "additional_contrasts.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
