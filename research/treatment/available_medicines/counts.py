"""Independent two-arm counts. The unit is a person with at least one event."""

from math import hypot, sqrt
from statistics import NormalDist

Z = NormalDist().inv_cdf(0.975)


def wilson(k, n):
    if any(type(i) is not int for i in (k, n)) or not 0 <= k <= n or n == 0:
        raise ValueError(
            "Need two whole numbers with 0 <= events <= total and total > 0"
        )
    p = k / n
    mid = (k + Z**2 / 2) / (n + Z**2)
    half = Z * sqrt(k * (1 - p) + Z**2 / 4) / (n + Z**2)
    return max(0, mid - half), min(1, mid + half)


def difference(x, n, y, m):
    """Newcombe hybrid score interval, uncorrected for continuity or multiplicity."""
    a, b = wilson(x, n)
    c, d = wilson(y, m)
    p = x / n
    q = y / m
    v = p - q
    return tuple(100 * t for t in (v, v - hypot(p - a, d - q), v + hypot(b - p, q - c)))


def risk(x, n, y, m):
    v, lo, hi = difference(x, n, y, m)
    return {
        "treated": x,
        "n_treated": n,
        "control": y,
        "n_control": m,
        "difference_pp": v,
        "low_pp": lo,
        "high_pp": hi,
    }


def bounds(x, n, y, m, randomized_x, randomized_y):
    """Deterministic identification range if excluded outcomes could go either way."""
    wilson(x, n)
    wilson(y, m)
    wilson(n, randomized_x)
    wilson(m, randomized_y)
    return (
        100 * (x / randomized_x - (y + randomized_y - m) / randomized_y),
        100 * ((x + randomized_x - n) / randomized_x - y / randomized_y),
    )
