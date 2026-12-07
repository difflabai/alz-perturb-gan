"""Bound residual communication difficulty without imputing individual outcomes."""

from itertools import product

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def count_bounds(n, mean, sd, quartiles=None):
    """Integer histograms on the HHIE-S lattice consistent with published summaries."""
    scores = np.arange(0, 41, 2)
    objective = (scores >= 10).astype(float)
    counts = []
    for total in range(int(n * (mean - 0.05)), int(n * (mean + 0.05)) + 1):
        if total % 2 or abs(total / n - mean) > 0.05000001:
            continue
        rows = [np.ones(len(scores)), scores, scores**2]
        lo = [n, total, (n - 1) * (sd - 0.05) ** 2 + total**2 / n]
        hi = [n, total, (n - 1) * (sd + 0.05) ** 2 + total**2 / n]
        if quartiles is not None:
            # Weak order-statistic constraints allow conventional interpolation choices.
            for frac, value in zip((0.25, 0.5, 0.75), quartiles, strict=True):
                rows.extend([scores <= value, scores >= value])
                lo.extend([np.floor(frac * n), np.floor((1 - frac) * n)])
                hi.extend([n, n])
        constraints = LinearConstraint(np.stack(rows), lo, hi)
        for sign in (1, -1):
            fit = milp(
                sign * objective,
                integrality=np.ones(len(scores)),
                bounds=Bounds(0, n),
                constraints=constraints,
                options={"mip_rel_gap": 0.0},
            )
            if fit.status == 2:
                continue
            if not fit.success:
                raise RuntimeError(f"Count optimization failed: {fit.message}")
            freq = np.rint(fit.x).astype(int)
            if (
                np.any(freq < 0)
                or np.any(np.stack(rows) @ freq < np.array(lo) - 1e-7)
                or np.any(np.stack(rows) @ freq > np.array(hi) + 1e-7)
            ):
                raise ValueError("Invalid integer witness")
            counts.append(int(objective @ freq))
    if not counts:
        raise ValueError("No histogram meets the published constraints")
    return {"low": min(counts), "high": max(counts)}


def pilot_waitlist(baselines, quartiles, mean, sd):
    """Enumerate paired changes with published mean, SD and type-7 visit quantiles."""
    n = len(baselines)
    assert n == 7
    # Sum of squared changes equals (n-1)*SD^2 + n*mean^2.
    max_ss = (n - 1) * (sd + 0.05) ** 2 + n * (abs(mean) + 0.05) ** 2
    increments = np.arange(-int(np.sqrt(max_ss)) // 2 * 2, int(np.sqrt(max_ss)) + 1, 2)

    # Meet in the middle to avoid iterating over the full 7-person Cartesian product.
    def combinations(starts):
        possibles = [
            increments[(b + increments >= 0) & (b + increments <= 40)] for b in starts
        ]
        for row in product(*possibles):
            squares = sum(int(d) ** 2 for d in row)
            if squares <= max_ss:
                yield sum(row), squares, tuple(a + b for a, b in zip(starts, row))

    left = {}
    for total, squares, outcomes in combinations(baselines[:3]):
        left.setdefault((total, squares), []).append(outcomes)
    totals = [
        s for s in range(-n * 40, n * 40 + 1, 2) if abs(s / n - mean) <= 0.05000001
    ]
    constraints = [
        (s, ss)
        for s in totals
        for ss in range(0, int(max_ss) + 1, 4)
        if ss >= s * s / n
        and abs(np.sqrt((ss - s * s / n) / (n - 1)) - sd) <= 0.05000001
    ]
    observed, median_only = set(), set()
    for total, squares, outcomes in combinations(baselines[3:]):
        for target_sum, target_ss in constraints:
            for start in left.get((target_sum - total, target_ss - squares), []):
                values = sorted(start + outcomes)
                if values[3] == quartiles[1]:
                    median_only.add(int(sum(v >= 10 for v in values)))
                if [
                    (values[1] + values[2]) / 2,
                    values[3],
                    (values[4] + values[5]) / 2,
                ] == quartiles:
                    observed.add(int(sum(v >= 10 for v in values)))
    if not observed:
        raise ValueError("No paired configuration reproduces the pilot table")
    return {
        "interpolated_quartiles": sorted(observed),
        "median_only": sorted(median_only),
    }
