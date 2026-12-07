"""Uncertainty calculations for independent randomized groups."""

from math import sqrt
from statistics import NormalDist

from scipy.stats import t

Z = NormalDist().inv_cdf(0.975)


def wilson(events, total):
    p = events / total
    center = (p + Z**2 / (2 * total)) / (1 + Z**2 / total)
    radius = Z * sqrt(p * (1 - p) / total + Z**2 / (4 * total**2)) / (1 + Z**2 / total)
    return center - radius, center + radius


def difference_in_rates(usual, treated, n_usual, n_treated):
    control, intervention = usual / n_usual, treated / n_treated
    benefit = intervention - control
    lc, uc = wilson(usual, n_usual)
    lt, ut = wilson(treated, n_treated)
    return {
        "benefit": benefit,
        "ci": [
            benefit - sqrt((intervention - lt) ** 2 + (uc - control) ** 2),
            benefit + sqrt((ut - intervention) ** 2 + (control - lc) ** 2),
        ],
    }


def welch(benefit, variances_of_means, totals):
    v = sum(variances_of_means)
    df = v**2 / sum(
        se2**2 / (n - 1) for se2, n in zip(variances_of_means, totals, strict=True)
    )
    delta = t.ppf(0.975, df) * sqrt(v)
    return {"benefit": benefit, "ci": [benefit - delta, benefit + delta]}
