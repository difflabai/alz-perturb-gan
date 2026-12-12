"""Read the Fig. 6c field literally, then check two possible adjustment conventions."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import norm

from claims import tab
from freeze import output, source

FAMILY = 210


def wald(hr, low, high):
    # Assume a two-sided Wald interval on a log scale, and rounding to 0.01.
    # The extrema of -beta / se on this polygon with se > 0 occur at vertices.
    x = np.asarray([hr, low, high])
    a, b = np.log(x - 0.005), np.log(x + 0.005)
    z = norm.ppf(0.975)
    M = np.array([[1.0, 0.0], [1.0, -z], [1.0, z]])
    A = np.vstack([M, -M])
    u = np.r_[b, -a]
    pts = []
    for i, j in combinations(range(6), 2):
        pair = A[[i, j]]
        if abs(np.linalg.det(pair)) < 1e-10:
            continue
        pt = np.linalg.solve(pair, u[[i, j]])
        if (A @ pt <= u + 1e-12).all() and pt[1] > 0:
            pts.append(pt)
    if not pts:
        return np.nan, np.nan
    beta, se = np.array(pts).T
    p = 2 * norm.sf(np.abs(beta / se))
    return p.min(), p.max()


def check(table):
    tests = table[
        ["Drug", "method", "HR_MCI", "Lower_CI", "Upper_CI", "FDR_MCI"]
    ].copy()
    tests.columns = ["ingredient", "model", "hr", "low", "high", "file_q"]
    tests["below_0_05"] = tests.file_q < 0.05
    tests[["wald_low", "wald_high"]] = [
        wald(a, b, c) for a, b, c in tests[["hr", "low", "high"]].values
    ]
    tests["bonf_low"] = (FAMILY * tests.wald_low).clip(upper=1)
    tests["bonf_high"] = (FAMILY * tests.wald_high).clip(upper=1)
    tests["possible_times_210"] = tests.file_q.between(tests.bonf_low, tests.bonf_high)
    # Every smaller value among the other 11 drugs increases the minimal BH rank.
    # The 198 unreported drugs can only lower this conservative upper bound.
    for model, x in tests.groupby("model"):
        ranks = 1 + (x.wald_high.to_numpy()[:, None] < x.wald_low.to_numpy()).sum(0)
        ceiling = np.minimum(1.0, FAMILY * x.wald_high.to_numpy() / ranks)
        tests.loc[x.index, "min_rank"] = ranks
        tests.loc[x.index, "bh_ceiling"] = ceiling
        tests.loc[x.index, "above_bh_ceiling"] = x.file_q.to_numpy() > ceiling
    by_drug = tests.pivot(index="ingredient", columns="model", values="file_q")
    by_drug["below_0_05"] = by_drug.lt(0.05).sum(axis=1)
    return tests.sort_values(["ingredient", "model"]), by_drug.reset_index()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    arg = p.parse_args()
    tests, by_drug = check(tab(source(arg.folder)["Fig6c"]))
    output(tests, "adjustment_check", arg.write)
    output(by_drug, "threshold", arg.write)
    print(tests[["below_0_05", "possible_times_210", "above_bh_ceiling"]].sum())
    print(
        tests.loc[
            ~tests.possible_times_210,
            ["ingredient", "model", "file_q", "bonf_low", "bonf_high"],
        ].head(6)
    )
    print(tests.wald_low.isna().sum(), "missing")
