"""Verify restricted-mean variance against uncensored patient times and KM covariance."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from precision import ARMS, landmarks, read, summarize


def uncensored_check():
    # Two arms with tied events. An observation at four contributes four
    # restricted days even if the underlying event is later than the horizon.
    groups = [
        [0.5, 1.5, 1.5, 2.5, 3.5, 4, 4, 4],
        [0.5, 0.5, 1.5, 2.5, 2.5, 3.5, 4, 4, 4],
    ]
    times = np.arange(5)
    centers = times[:-1] + 0.5
    risk = pd.DataFrame(index=np.r_[0, centers, 4])
    curves = []
    for arm, data in zip(ARMS, groups, strict=True):
        x = np.array(data)
        curves.append(np.r_[1, [(x > t).mean() for t in centers]])
        risk[arm] = [(x >= t).sum() for t in risk.index]
    result = summarize(times, np.array(curves).T, risk, 1, "interpolated")
    empirical_variance = sum(np.var(x, ddof=0) / len(x) for x in groups)
    np.testing.assert_allclose(result["se_days"] ** 2, empirical_variance, rtol=1e-12)
    np.testing.assert_allclose(
        result["difference_days"], np.mean(groups[0]) - np.mean(groups[1]), atol=1e-12
    )


def covariance_check():
    # Compute area variance directly as w' Cov(S) w on the published grid.
    # This independent calculation includes within-arm covariance across time.

    spec = json.loads((Path(__file__).resolve().parent / "design.json").read_text())
    risk = read("at_risk")
    dense = read("dense")
    end = risk.index[-1]
    t = np.unique(
        np.r_[risk.index, dense.index[dense.index <= end], spec["horizon"] / 2]
    )
    s = landmarks(dense, t)
    n = landmarks(risk, (t[1:] + t[:-1]) / 2)
    widths = np.diff(t) * spec["days_per_unit"]
    weights = (np.r_[0, widths] + np.r_[widths, 0]) / 2
    variance = 0.0
    for probabilities, at_risk in zip(s.T, n.T, strict=True):
        deaths = at_risk * (1 - probabilities[1:] / probabilities[:-1])
        g = np.r_[0, np.cumsum(deaths / (at_risk * (at_risk - deaths)))]
        covariance = np.outer(probabilities, probabilities) * np.minimum.outer(g, g)
        variance += weights @ covariance @ weights
    saved = pd.read_csv(Path(__file__).resolve().parent / "precision.csv").iloc[0]
    np.testing.assert_allclose(saved.se_days**2, variance, rtol=1e-7)
    np.testing.assert_allclose(
        saved.difference_days, weights @ (s[:, 0] - s[:, 1]), atol=1e-7
    )


if __name__ == "__main__":
    uncensored_check()
    covariance_check()
