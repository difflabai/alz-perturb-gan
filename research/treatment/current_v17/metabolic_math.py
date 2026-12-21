"""Conditional comparisons of two trial arms, stratified by trial."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp


def log_choose(n, i):
    return gammaln(n + 1) - gammaln(i + 1) - gammaln(n - i + 1)


def log_multiply(a, b):
    # Sum of two independent counts. Work in log space to retain both tails.
    if len(a) > len(b):
        a, b = b, a
    out = np.full(len(a) + len(b) - 1, -np.inf)
    for i, value in enumerate(a):
        np.logaddexp(out[i : i + len(b)], value + b, out=out[i : i + len(b)])
    return out


@dataclass(frozen=True)
class Trial:
    active: int
    n: int
    control: int
    m: int

    def __post_init__(self):
        if (
            any(
                not isinstance(x, (int, np.integer)) or isinstance(x, bool)
                for x in (self.active, self.n, self.control, self.m)
            )
            or self.n < 1
            or self.m < 1
            or not 0 <= self.active <= self.n
            or not 0 <= self.control <= self.m
        ):
            raise ValueError("Invalid trial counts")

    @property
    def expected(self):
        return Fraction(
            int(self.n) * int(self.active + self.control), int(self.n + self.m)
        )

    @property
    def lower(self):
        return max(0, self.active + self.control - self.m)

    @property
    def upper(self):
        return min(self.n, self.active + self.control)

    @property
    def useful(self):
        return self.lower < self.upper

    @property
    def direction(self):
        return int(self.active * self.m > self.control * self.n) - int(
            self.active * self.m < self.control * self.n
        )

    def coefficients(self):
        i = np.arange(self.lower, self.upper + 1)
        z = log_choose(self.n, i) + log_choose(self.m, self.active + self.control - i)
        return z - logsumexp(z)


def conditional(records):
    active = [row for row in records if row.useful]
    if not active:
        return {
            "informative": 0,
            "favor": 0,
            "higher": 0,
            "estimate": np.nan,
            "low": np.nan,
            "high": np.nan,
            "p": np.nan,
            "direction": np.nan,
        }
    poly = np.zeros(1)
    for row in active:
        poly = log_multiply(poly, row.coefficients())
    obs = sum(row.active - row.lower for row in active)
    dev = np.arange(len(poly)) - obs
    null = sum(row.expected - row.active for row in active)
    sign = int(null < 0) - int(null > 0)

    def mass(log_odds):
        weights = poly + log_odds * dev
        return np.exp(weights - logsumexp(weights))

    def root(fn):
        return np.exp(brentq(lambda x: fn(mass(x)), -70.0, 70.0, xtol=2e-13))

    lower = 0.0 if obs == 0 else root(lambda w: w[obs:].sum() - 0.025)
    upper = (
        np.inf if obs == len(poly) - 1 else root(lambda w: w[: obs + 1].sum() - 0.025)
    )
    est = (
        0.0
        if obs == 0
        else np.inf
        if obs == len(poly) - 1
        else 1.0
        if sign == 0
        else root(lambda w: w @ dev)
    )
    w = mass(0.0)
    p = min(1.0, 2 * min(w[: obs + 1].sum(), w[obs:].sum()))
    if not (lower <= est <= upper and 0 <= p <= 1) or (
        sign and (est < 1) != (sign == -1)
    ):
        raise ValueError("Ill-conditioned exact calculation")
    return {
        "informative": len(active),
        "favor": sum(a.direction < 0 for a in active),
        "higher": sum(a.direction > 0 for a in active),
        "estimate": est,
        "low": lower,
        "high": upper,
        "p": p,
        "direction": sign,
    }


def grade(r):
    if r["informative"] == 0:
        return "unknown"
    if r["direction"] >= 0:
        return "fail"
    return "pass" if r["favor"] >= 2 and r["high"] < 1 else "unknown"


def holm(values):
    p = np.array(values, float)
    if p.ndim != 1 or not len(p) or np.isinf(p).any() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probability")
    p = np.where(np.isnan(p), 1.0, p)
    k = np.argsort(p, kind="stable")
    out = np.zeros_like(p)
    out[k] = np.minimum(1.0, np.maximum.accumulate(p[k] * np.arange(len(p), 0, -1)))
    return out
