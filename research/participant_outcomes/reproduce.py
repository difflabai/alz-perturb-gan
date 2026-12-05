"""Assess prediction and precision of the randomized difference in daily function."""

import argparse

import numpy as np
from scipy.stats import t

from cohort import FEATURES
from data import participants
from performance import METHODS, comparisons, forecasts, write_results


def persistence(train, test):
    test["persistence"] = test[FEATURES[0]].fillna(train[FEATURES[0]].median())


def contrast(a, b):
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    if se == 0:
        width = 0.0
    else:
        df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
        width = t.ppf(0.975, df) * se
    diff = float(a.mean() - b.mean())
    return dict(difference=diff, se=float(se), approx95=[diff - width, diff + width])


def conventional_ancova(observed):
    """Sensitivity analysis using the usual baseline-adjusted randomized comparison."""
    x = np.column_stack((np.ones(len(observed)), observed.arm, observed[FEATURES[0]]))
    if not np.isfinite(x).all() or np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("ANCOVA needs complete, non-collinear baseline and arm")
    y = observed.outcome.to_numpy()
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    leverage = np.einsum("ij,jk,ik->i", x, bread, x)
    residual = (y - x @ beta) / np.sqrt(1 - leverage)
    robust = bread @ ((x * residual[:, None]).T @ (x * residual[:, None])) @ bread
    se = np.sqrt(robust[1, 1])
    width = t.ppf(0.975, len(y) - x.shape[1]) * se
    return dict(difference=beta[1], se=se, approx95=[beta[1] - width, beta[1] + width])


def study(refit=False):
    data = participants()
    rows = forecasts(data, persistence, refit)
    observed = rows.dropna(subset=["outcome"]).copy()
    methods = ["persistence"] + METHODS
    losses = (observed[methods].to_numpy() - observed.outcome.to_numpy()[:, None]) ** 2
    score = comparisons(losses, methods, rmse=True)
    raw = contrast(
        observed.loc[observed.arm == 1, "outcome"],
        observed.loc[observed.arm == 0, "outcome"],
    )
    estimates = {"unadjusted": raw}
    for m in methods:
        residual = observed.outcome - observed[m]
        estimates[m] = contrast(
            residual[observed.arm == 1], residual[observed.arm == 0]
        )
        estimates[m]["se_ratio_to_unadjusted"] = estimates[m]["se"] / raw["se"]
    score["contrasts"] = estimates
    score["sensitivity_conventional_ancova_hc2"] = conventional_ancova(observed)
    score["arms"] = {}
    for group, arm in rows.groupby("arm"):
        base, post = arm[FEATURES[0]], arm.outcome
        change = post - base
        report = dict(
            n=len(arm),
            n_post=int(post.count()),
            baseline_mean=float(base.mean()),
            post_mean=float(post.mean()),
            change_mean=float(change.mean()),
            change_sd=float(change.std()),
            distinct_change_values=int(change.round(7).nunique()),
        )
        if "later_adl" in arm:
            report["later_n"] = int(arm.later_adl.count())
            report["later_mean"] = float(arm.later_adl.mean())
        score["arms"][int(group)] = report
    from details import trial_audit

    score["source_audit"] = trial_audit(rows)
    write_results(score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    study(parser.parse_args().refit)
