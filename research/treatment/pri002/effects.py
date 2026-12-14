"""Estimate the change in score in the PRI-002 arm relative to change on placebo."""

import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from clinical import MEASURES, VISITS, read, save


@lru_cache(maxsize=32)
def weights(n, k):
    """All label differences. The randomization block identities are unavailable."""
    idx = np.array(list(combinations(range(n), k)))
    x = np.full((len(idx), n), -1.0 / (n - k))
    x[np.arange(len(idx))[:, None], idx] = 1.0 / k
    return x


def difference(v, a):
    return v[a].mean() - v[~a].mean()


def reference(v, a):
    mat = weights(len(v), int(a.sum()))
    deltas = mat @ v
    actual = difference(v, a)
    count = (np.abs(deltas) >= abs(actual) - 1e-10).sum()
    assert count > 0
    return len(deltas), count, count / len(deltas)


def standardized(v, a):
    df = len(v) - 2
    pooled = sum(np.sum((v[b] - v[b].mean()) ** 2) for b in (a, ~a))
    return difference(v, a) / np.sqrt(pooled / df) if pooled > 0 else np.nan


def adjusted(before, after, a):
    x = np.column_stack([np.ones(len(a)), a, before - before.mean()])
    if np.linalg.matrix_rank(x) < 3:
        return np.full(4, np.nan)
    inv = np.linalg.solve(x.T @ x, x.T)
    beta = inv @ after
    leverage = (x * inv.T).sum(axis=1)
    if max(leverage) >= 1 - 1e-10:
        return beta[1], np.nan, np.nan, np.nan
    se = np.linalg.norm(inv[1] * (after - x @ beta) / (1 - leverage))
    interval = se * t.ppf(0.975, len(a) - 3)
    return beta[1], se, beta[1] - interval, beta[1] + interval


def holm(p):
    order = np.argsort(p)
    res = np.empty_like(p, dtype=float)
    res[order] = np.minimum(
        1, np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    )
    return res


def contrasts(data):
    out = []
    for name in MEASURES:
        for day in VISITS[1:]:
            use = data[name][[1, day]].dropna()
            arm = use.index.get_level_values("arm") == "PRI-002"
            initial, end = use.values.T
            delta = end - initial
            assert min(arm.sum(), (~arm).sum()) > 2
            a, se, lo, hi = adjusted(initial, end, arm)
            n_perm, tail, p = reference(delta, arm)
            omissions = []
            for i in range(len(arm)):
                subset = np.arange(len(arm)) != i
                omissions.append(difference(delta[subset], arm[subset]))
            desc = {}
            for label, ix in [("active", arm), ("placebo", ~arm)]:
                desc.update(
                    {
                        label + "_n": int(ix.sum()),
                        label + "_baseline": initial[ix].mean(),
                        label + "_end": end[ix].mean(),
                        label + "_change": delta[ix].mean(),
                    }
                )
            out.append(
                {
                    "measure": name,
                    "visit": day,
                    "better": "lower"
                    if name in ("TMT-A", "TMT-B", "CDR-SB")
                    else "unspecified"
                    if name == "Clock"
                    else "higher",
                    **desc,
                    "baseline_difference": difference(initial, arm),
                    "end_difference": difference(end, arm),
                    "end_d": standardized(end, arm),
                    "change_difference": difference(delta, arm),
                    "change_d": standardized(delta, arm),
                    "adjusted": a,
                    "hc3_se": se,
                    "hc3_lo": lo,
                    "hc3_hi": hi,
                    "omit_change_min": min(omissions),
                    "omit_change_max": max(omissions),
                    "allocations": n_perm,
                    "as_extreme": tail,
                    "p": p,
                }
            )
    frame = pd.DataFrame(out)
    assert len(frame) == 20 and frame.p.notna().all()
    frame["holm"] = holm(frame.p.to_numpy())
    return frame


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data, checks = read(args.folder)
    save("checks", checks, False)
    results = contrasts(data)
    save("effects", results, args.write)
    print(
        results[
            [
                "measure",
                "visit",
                "active_n",
                "placebo_n",
                "change_difference",
                "adjusted",
                "hc3_lo",
                "hc3_hi",
                "p",
                "holm",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
