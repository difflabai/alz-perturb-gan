"""Compare arm contrasts, conditional precision and planning estimates on the same participants."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from sizing import normal_count, t_count

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / ".inputs"
PLAN = json.loads((ROOT / "design.json").read_text())
ARMS = [PLAN["active"], PLAN["control"]]


def write(rows, name):
    pd.DataFrame(rows).to_csv(ROOT / name, index=False, float_format="%.9f")


def welch(active, control):
    av, cv = np.var(active, ddof=1) / len(active), np.var(control, ddof=1) / len(
        control
    )
    se = np.sqrt(av + cv)
    df = (av + cv) ** 2 / (av**2 / (len(active) - 1) + cv**2 / (len(control) - 1))
    return (np.mean(active) - np.mean(control)) * PLAN["direction"], se, df


def estimate(method, value, se, df):
    width = se * t.ppf(0.975, df)
    return dict(
        method=method,
        benefit=value,
        se=se,
        df=df,
        lower95=value - width,
        upper95=value + width,
    )


def ancova(d):
    group = d.arm.eq(ARMS[0]).astype(float)
    x = np.column_stack([np.ones(len(d)), group, d.baseline - d.baseline.mean()])
    y = d.outcome.to_numpy()
    inverse = np.linalg.inv(x.T @ x)
    coef = inverse @ x.T @ y
    leverage = np.sum((x @ inverse) * x, axis=1)
    residual = (y - x @ coef) / (1 - leverage)
    meat = (x * residual[:, None]).T @ (x * residual[:, None])
    covariance = inverse @ meat @ inverse
    return estimate(
        "baseline_ancova",
        PLAN["direction"] * coef[1],
        np.sqrt(covariance[1, 1]),
        len(d) - x.shape[1],
    )


def main():
    records = pd.read_csv(
        INPUTS / "participants.csv", float_precision="round_trip"
    ).set_index("key", verify_integrity=True)
    labels = pd.read_csv(INPUTS / "labels.csv").set_index("key", verify_integrity=True)
    if set(records.index) != set(labels.index):
        raise ValueError("Randomization file does not match participant projection")
    d = records.join(labels)
    d = d.rename(columns={"baseline": "starting_score"})
    pred = pd.read_csv(
        INPUTS / "predictions.csv",
        float_precision="round_trip",
        # The frozen baseline and zero forecasts inherit the source baseline dtype.
        dtype={method: d.starting_score.dtype for method in ("baseline", "unadjusted")},
    ).set_index("key", verify_integrity=True)
    hashes = pd.read_csv(ROOT / "forecast_hashes.csv").set_index(
        "method", verify_integrity=True
    )
    if set(pred.index) != set(
        d.index[d.starting_score.notna()]
    ) or not pred.fold.equals(d.loc[pred.index, "fold"]):
        raise ValueError("Wrong held-out cohort or fold")
    preds = pred.drop(columns="fold")
    if set(preds) != set(hashes.index):
        raise ValueError("Wrong forecast methods")
    for method, series in preds.items():
        if (
            hashlib.sha256(series.round(10).to_csv().encode()).hexdigest()
            != hashes.at[method, "sha256"]
            or len(series) != hashes.at[method, "people"]
        ):
            raise ValueError("Forecast differs from the frozen digest")
    flow = []
    for arm, g in d.groupby("arm"):
        pair = g.dropna(subset=["starting_score", "outcome"])
        flow.append(
            dict(
                arm=arm,
                randomized=PLAN["randomized"][arm],
                in_file=len(g),
                baseline=g.starting_score.count(),
                outcome=g.outcome.count(),
                paired=len(pair),
                baseline_paired_mean=pair.starting_score.mean(),
                outcome_paired_mean=pair.outcome.mean(),
                mean_change=(pair.outcome - pair.starting_score).mean(),
            )
        )
    write(flow, "flow.csv")
    d = d.dropna(subset=["starting_score", "outcome"])
    rng = np.random.default_rng(74033)
    indices = [np.flatnonzero(d.arm.eq(arm).to_numpy()) for arm in ARMS]
    resamples = [rng.choice(ix, size=(4000, len(ix)), replace=True) for ix in indices]
    effects = []
    planning = []
    fold_scores = []
    accuracy = []
    for method, s in preds.loc[d.index].items():
        residual = (d.outcome - s).to_numpy()
        a, c = [residual[i] for i in indices]
        effects.append(estimate(method, *welch(a, c)))
        variance = np.var(a, ddof=1) + np.var(c, ddof=1)
        target = PLAN["planning_effect"]
        n = normal_count(variance, target)
        simulated = normal_count(
            sum(residual[b].var(axis=1, ddof=1) for b in resamples), target
        )
        lo, hi = np.quantile(np.ceil(simulated), [0.025, 0.975], method="nearest")
        planning.append(
            dict(
                method=method,
                pooled_arm_sd=np.sqrt(variance / 2),
                analyzable_per_arm=int(np.ceil(n)),
                t_per_arm=t_count(variance, target),
                conditional_lower=int(lo),
                conditional_upper=int(hi),
            )
        )
        if method != "unadjusted":
            accuracy.append(
                dict(
                    method=method,
                    assessed=len(d),
                    rmse=np.sqrt(np.mean(residual**2)),
                    mae=np.mean(abs(residual)),
                    bias=-np.mean(residual),
                )
            )
            for fold, g in d.groupby("fold"):
                e = (g.outcome - s.loc[g.index]).to_numpy()
                fold_scores.append(
                    dict(
                        method=method,
                        fold=fold,
                        assessed=len(e),
                        rmse=np.sqrt(np.mean(e**2)),
                        residual_sd=np.std(e, ddof=1),
                    )
                )
    effects.append(ancova(d.rename(columns={"starting_score": "baseline"})))
    fx = pd.DataFrame(effects).set_index("method")
    fx["se_relative_to_unadjusted"] = fx.se / fx.at["unadjusted", "se"]
    write(fx.reset_index(), "contrasts.csv")
    write(planning, "planning.csv")
    write(fold_scores, "folds.csv")
    write(accuracy, "prediction_error.csv")
    err = pd.DataFrame(accuracy).set_index("method").rmse
    simple = ["baseline", "mean_change", "ridge", "kernel"]
    result = dict(
        best_simple_rmse=err[simple].idxmin(),
        best_simple_se=fx.loc[
            simple + ["unadjusted", "baseline_ancova"], "se"
        ].idxmin(),
    )
    for m in ("primary", "challenger"):
        result[m + "_advances"] = bool(
            err[m] < err[result["best_simple_rmse"]]
            and fx.at[m, "se"] < fx.at[result["best_simple_se"], "se"]
        )
    (ROOT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
