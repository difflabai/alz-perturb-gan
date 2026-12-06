"""Optimize ordinal treatment-effect probabilities over feasible joint distributions."""

import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta


def indicators(k):
    delta = np.arange(k)[:, None] - np.arange(k)
    return {
        "better": delta > 0,
        "better_by_two": delta >= 2,
        "worse": delta < 0,
        "same": delta == 0,
    }


def optimize(k, constraints, limits):
    unit = np.ones((1, k * k))
    results = {}
    for event, mask in indicators(k).items():
        endpoints = []
        for sign in (1, -1):
            fit = linprog(
                sign * mask.ravel().astype(float),
                A_ub=constraints,
                b_ub=limits,
                A_eq=unit,
                b_eq=[1],
                bounds=(0, None),
                method="highs",
            )
            if not fit.success:
                raise ValueError(fit.message)
            endpoints.append(float(np.clip(sign * fit.fun, 0, 1)))
        results[event] = endpoints
    return results


def margins(k):
    # Row sums give active ranks and column sums give control ranks.
    eye = np.eye(k)
    return np.stack([np.repeat(eye, k, axis=1), np.tile(eye, (1, k))])


def sharp(known_mass):
    """Each arm's known masses are lower bounds. Unassigned mass may go anywhere."""
    mass = np.asarray(known_mass, dtype=float)
    if (
        mass.ndim != 2
        or mass.shape[0] != 2
        or mass.shape[1] < 2
        or not np.isfinite(mass).all()
        or np.min(mass) < 0
        or np.max(mass.sum(axis=1)) > 1 + 1e-10
    ):
        raise ValueError("Invalid known marginal masses")
    k = mass.shape[1]
    return optimize(k, -margins(k).reshape(2 * k, -1), -mass.ravel())


def sampling_envelope(counts, population, alpha=0.05):
    counts = np.asarray(counts)
    n = np.asarray(population)[:, None]
    if (
        counts.ndim != 2
        or counts.shape[0] != 2
        or counts.shape[1] < 2
        or n.shape != (2, 1)
        or counts.dtype.kind not in "iu"
        or n.dtype.kind not in "iu"
        or (n < 1).any()
        or (counts < 0).any()
        or (counts.sum(axis=1, keepdims=True) > n).any()
        or not 0 < alpha < 1
    ):
        raise ValueError("Invalid observed counts or population")
    k = counts.shape[1]
    tail = alpha / (4 * (k - 1))
    definite = counts.cumsum(axis=1)[:, :-1]
    possible = definite + n - counts.sum(axis=1, keepdims=True)
    lo = np.where(definite == 0, 0, beta.ppf(tail, definite, n - definite + 1))
    hi = np.where(possible == n, 1, beta.isf(tail, possible + 1, n - possible))
    cdf = margins(k).cumsum(axis=1)[:, :-1, :].reshape(2 * (k - 1), -1)
    return optimize(k, np.vstack([-cdf, cdf]), np.r_[-lo.ravel(), hi.ravel()])


def independent(prob):
    table = np.outer(*prob)
    return {
        key: float(table[mask].sum())
        for key, mask in indicators(table.shape[0]).items()
    }
