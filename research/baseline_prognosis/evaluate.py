"""Compare prognosis on reserved controls and summarize arm-level residual changes."""

import json

import numpy as np
import pandas as pd

from learn import FEATURES, model, predict
from trial import ROOT, participants, split

SIMPLE = ["baseline", "baseline_plus_change", "control_mean", "linear", "empirical"]
METHODS = [*SIMPLE, "primary", "challenger"]


def forecasts(data):
    output = []
    for fold in (0, 1):
        train, test = split(data, fold)
        frame = test.copy()
        x, xt = model.standardize(train[FEATURES].to_numpy(), test[FEATURES].to_numpy())
        y = train.after.to_numpy()
        frame["baseline"] = test.before
        frame["baseline_plus_change"] = (
            test.before + (train.after - train.before).mean()
        )
        frame["control_mean"] = y.mean()
        design = np.column_stack([np.ones(len(x)), x])
        coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
        frame["linear"] = coefficients[0] + xt @ coefficients[1:]
        frame["empirical"] = model.smooth(x, y, xt)
        for variant in ("primary", "challenger"):
            frame[variant] = np.mean(
                [predict(data, fold, variant, seed, True) for seed in (22, 251)], axis=0
            )
        output.append(frame)
    return pd.concat(output, ignore_index=True)


def main():
    rows = forecasts(participants())
    controls = rows[rows.arm.eq("control")]
    scores, wins = [], []
    for name, group in [("all", controls), *controls.groupby("fold")]:
        errors = group[METHODS].sub(group.after, axis=0)
        metrics = pd.DataFrame(
            dict(mae=errors.abs().mean(), rmse=np.sqrt(errors.pow(2).mean()))
        )
        wins.append(bool(metrics.loc[SIMPLE].gt(metrics.loc["primary"]).all().all()))
        for method, result in metrics.iterrows():
            scores.append(
                dict(fold=name, n=len(group), method=method, **result.to_dict())
            )
    pd.DataFrame(scores).to_csv(ROOT / "scores.csv", index=False, float_format="%.12g")
    estimates = []
    for method in METHODS:
        group = (rows.after - rows[method]).groupby(rows.arm).mean()
        estimates.extend(
            dict(
                method=method,
                active=a,
                comparator="control",
                residual_difference=v - group["control"],
            )
            for a, v in group.items()
            if a != "control"
        )
    pd.DataFrame(estimates).to_csv(
        ROOT / "residuals.csv", index=False, float_format="%.12g"
    )
    result = dict(
        primary_beats_all_baselines_overall_and_in_each_fold=all(wins),
        wins_by_subset=dict(zip(["all", "0", "1"], wins)),
    )
    (ROOT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
