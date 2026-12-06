"""Absolute contrasts, uncertainty and unobserved outcomes in the withdrawal trials."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
Z = norm.isf(0.025)


def wilson(x, n):
    p = x / n
    v = Z**2 / n
    center = (p + v / 2) / (1 + v)
    half = Z * np.sqrt(p * (1 - p) / n + v / (4 * n)) / (1 + v)
    return center - half, center + half


def absolute(row):
    # The two arms always use the stopping strategy first, continuation second.
    a, n, ns = row["stop"]
    b, m, nc = row["continue"]
    if not (0 <= a <= n <= ns and 0 <= b <= m <= nc and min(n, m) > 0):
        raise ValueError("Invalid event or follow-up counts")
    p, q = a / n, b / m
    pl, pu = wilson(a, n)
    ql, qu = wilson(b, m)
    diff = p - q
    return dict(
        outcome=row["outcome"],
        stop_events=a,
        stop_measured=n,
        stop_randomized=ns,
        continue_events=b,
        continue_measured=m,
        continue_randomized=nc,
        stop_per100=100 * p,
        continue_per100=100 * q,
        difference_per100=100 * diff,
        lower95=100 * (diff - np.hypot(p - pl, qu - q)),
        upper95=100 * (diff + np.hypot(pu - p, q - ql)),
        missing_min_per100=100 * (a / ns - (b + nc - m) / nc),
        missing_max_per100=100 * ((a + ns - n) / ns - b / nc),
    )


def main():
    evidence = json.loads((ROOT / "clinical_inputs.json").read_text())
    rows = [absolute(row) for row in evidence["counts"]]
    pd.DataFrame(rows).to_csv(ROOT / "absolute.csv", index=False, float_format="%.12g")
    rows = []
    for r in evidence["contrasts"]:
        if not r["lower"] < r["estimate"] < r["upper"]:
            raise ValueError("Estimate must lie inside its reported interval")
        for limit in r["thresholds"]:
            rows.append(
                dict(
                    outcome=r["outcome"],
                    unit=r["unit"],
                    estimate=r["estimate"],
                    lower95=r["lower"],
                    upper95=r["upper"],
                    margin=limit,
                    clears=r["upper"] < limit,
                    above_margin=r["lower"] > limit,
                )
            )
    pd.DataFrame(rows).to_csv(
        ROOT / "clinical_margins.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
