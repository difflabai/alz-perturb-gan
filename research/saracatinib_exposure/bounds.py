"""Bound threshold counts from a nonnegative sample's rounded mean and sample SD."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from source import save


def endpoints(n, k, t, mean, low_cap):
    """At fixed total these vectors minimize and maximize sum of squares."""
    total = n * mean
    if total < k * t or (k == 0 and mean > low_cap):
        return None
    if k == 0:
        lo = np.full(n, mean)
        hi = np.clip(total - low_cap * np.arange(n), 0, low_cap)
    else:
        if k == n:
            lo = np.full(n, mean)
        else:
            high = max(t, (total - (n - k) * low_cap) / k)
            lo = np.r_[np.full(k, high), np.full(n - k, (total - k * high) / (n - k))]
        hi = np.r_[total - (k - 1) * t, np.full(k - 1, t), np.zeros(n - k)]
    return lo, hi


def possible(n, k, t, mlo, mhi, slo, shi):
    # In the closed relaxation, the least SD is attained nearest to mean=t.
    # The largest is attained at an endpoint, or at a saturated low-value bin
    # when k=0. Within each such bin the maximum variance is convex in mean.
    lower = max(mlo, k * t / n)
    upper = min(mhi, t) if k == 0 else mhi
    if lower > upper:
        return False
    pivots = [lower, upper, np.clip(t, lower, upper)]
    if k == 0:
        pivots.extend(j * t / n for j in range(n + 1) if lower <= j * t / n <= upper)
    pairs = [endpoints(n, k, t, m, t) for m in pivots]
    smin = min(a.std(ddof=1) for a, b in pairs if a is not None)
    smax = max(b.std(ddof=1) for a, b in pairs if a is not None)
    return smin <= shi + 1e-10 and smax >= slo - 1e-10


def sd_difference(v, a, b, target):
    return (a + v * (b - a)).std(ddof=1) - target


def witness(n, k, t, mlo, mhi, slo, shi):
    means = np.linspace(mlo, mhi, 501)
    # Use interior summaries for rounded values and strict lows below t.
    if mlo < mhi:
        means = means[1:-1]
    for mean in means:
        pair = endpoints(n, k, t, mean, t - 1e-7)
        if pair is None:
            continue
        a, b = pair
        amin, bmax = a.std(ddof=1), b.std(ddof=1)
        target = (min(shi, bmax) + max(slo, amin)) / 2
        if not (amin <= target <= bmax and slo - 1e-10 <= target <= shi + 1e-10):
            continue
        if slo < shi and not slo < target < shi:
            continue
        if abs(amin - target) < 1e-11:
            x = a
        elif abs(bmax - target) < 1e-11:
            x = b
        else:
            alpha = brentq(sd_difference, 0.0, 1.0, args=(a, b, target))
            x = a + alpha * (b - a)
        # Remove roundoff from coordinates that sit on the threshold.
        x[np.abs(x - t) < 1e-11] = t
        assert np.all(x >= -1e-10) and (x >= t).sum() == k
        assert np.isclose(x.mean(), mean) and np.isclose(x.std(ddof=1), target)
        return np.round(x, 9).tolist()
    raise ValueError(f"No strict constructive witness for k={k} at {t} nM")


def bounds(n=13, mean=4.3, sd=2.5):
    rows = []
    examples = []
    # Additional sensitivity if both mass and molar summaries for the same 13
    # were independently rounded, using the free-base molecular mass.
    to_nm = 1000 / 542.0
    both = (
        max(mean - 0.05, 2.25 * to_nm),
        min(mean + 0.05, 2.35 * to_nm),
        max(sd - 0.05, 1.25 * to_nm),
        min(sd + 0.05, 1.35 * to_nm),
    )
    for mode, spans in [
        ("as_printed", (mean, mean, sd, sd)),
        ("rounded", (mean - 0.05, mean + 0.05, sd - 0.05, sd + 0.05)),
        ("both_reported_units", both),
    ]:
        for target in [2, 5, 10, 780]:
            allowed = [k for k in range(n + 1) if possible(n, k, target, *spans)]
            for k in allowed:
                values = witness(n, k, target, *spans)
                examples.append(
                    {
                        "mode": mode,
                        "threshold": target,
                        "above": k,
                        "values": json.dumps(values),
                    }
                )
            rows.append(
                {
                    "mode": mode,
                    "threshold": target,
                    "n": n,
                    "min_count": min(allowed),
                    "max_count": max(allowed),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(examples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    summary, examples = bounds()
    save(summary, "exposure_bounds.csv", args.write)
    save(examples, "feasibility_examples.csv", args.write)
