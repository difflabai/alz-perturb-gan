"""Score frozen treatment contrasts and decisions on held-out observed outcomes."""

import json

import numpy as np
import pandas as pd
from scipy.stats import t

from learn import ARMS, DESIGN, FORMULATION, ROOT, cohort, fit_or_draw, split

SIMPLE = ["arm mean", "group mean", "half-pooled"]
POLICIES = ["everyone", "nobody"]


def forecasts(data, fold, train, groups):
    training = train.assign(change=train.after - train.before)
    by_arm = training.groupby("arm").change.mean()
    by_cell = training.groupby(["arm", "group"]).change.mean()
    estimates = {}
    for group in groups:
        for arm in ARMS:
            cell = arm + "/" + group
            estimates[cell] = {
                "arm mean": by_arm[arm],
                "group mean": by_cell[arm, group],
                "half-pooled": (by_arm[arm] + by_cell[arm, group]) / 2,
            }
    for variant in FORMULATION["variants"]:
        seeds = [
            fit_or_draw(data, fold, variant, seed, True)
            for seed in FORMULATION["seeds"]
        ]
        for cell, values in estimates.items():
            values[variant] = np.mean([draws[cell] for draws in seeds])
    return estimates


def welch_interval(block, contrast):
    stats = block.groupby("arm").change.agg(["count", "var"]).reindex(ARMS)
    if stats["count"].isna().any() or stats["count"].min() < 2:
        return np.nan, np.nan
    terms = stats["var"] / stats["count"]
    variance = terms.sum()
    if variance == 0:
        return contrast, contrast
    degrees = variance**2 / (terms**2 / (stats["count"] - 1)).sum()
    margin = t.ppf(0.975, degrees) * np.sqrt(variance)
    return contrast - margin, contrast + margin


def evaluate_fold(data, fold, rows):
    train, test, cut, supported = split(data, fold)
    for band in ("lower", "higher"):
        for arm in ARMS:
            rows["support"].append(
                dict(
                    fold=fold,
                    oriented_cut=cut,
                    band=band,
                    arm=arm,
                    train_n=int(((train.arm == arm) & (train.band == band)).sum()),
                    test_n=int(((test.arm == arm) & (test.band == band)).sum()),
                    fit_uses_bands=supported,
                )
            )
    groups = sorted(train.group.unique())
    if not set(test.group).issubset(groups):
        raise ValueError("Held-out group absent from training")
    estimates = forecasts(data, fold, train, groups)
    scores, policies = [], []
    control, active = ARMS
    for group in groups:
        block = test[test.group.eq(group)].copy()
        if block.empty:
            continue
        block["change"] = block.after - block.before
        observed = block.groupby("arm").change.mean().reindex(ARMS)
        actual = observed[active] - observed[control]
        lower, upper = welch_interval(block, actual)
        for method in [*SIMPLE, *FORMULATION["variants"]]:
            pred = {arm: estimates[arm + "/" + group][method] for arm in ARMS}
            delta = pred[active] - pred[control]
            mae = float((block.arm.map(pred) - block.change).abs().mean())
            rows["contrasts"].append(
                dict(
                    fold=fold,
                    group=group,
                    n=len(block),
                    method=method,
                    observed_active=observed[active],
                    observed_comparator=observed[control],
                    predicted_active=pred[active],
                    predicted_comparator=pred[control],
                    predicted_contrast=delta,
                    observed_contrast=actual,
                    observed_lower95=lower,
                    observed_upper95=upper,
                )
            )
            scores.append(
                dict(
                    fold=fold,
                    n=len(block),
                    method=method,
                    observed_arm_mae=mae,
                    group_contrast_mae=abs(actual - delta),
                )
            )
        for method in [*SIMPLE, *FORMULATION["variants"], *POLICIES]:
            delta = (
                estimates[active + "/" + group][method]
                - estimates[control + "/" + group][method]
                if method not in POLICIES
                else None
            )
            for burden in DESIGN["burdens"]:
                select = method == "everyone" if method in POLICIES else delta > burden
                policies.append(
                    dict(
                        fold=fold,
                        n=len(block),
                        method=method,
                        burden=burden,
                        selected_fraction=float(select),
                        gain_over_nobody=actual - burden if select else 0.0,
                    )
                )
    rows["scores"].extend(scores)
    rows["policies"].extend(policies)


def summarize(records, keys, values):
    frame = pd.DataFrame(records)

    def weighted(group, label):
        result = {name: group[name].iloc[0] for name in keys}
        result.update(fold=label, n=int(group.n.sum()))
        for name in values:
            result[name] = np.average(group[name], weights=group.n)
        return result

    folds = [
        weighted(g, str(g.fold.iloc[0]))
        for _, g in frame.groupby(["fold", *keys], sort=True)
    ]
    by_method = keys[0] if len(keys) == 1 else keys
    pooled = [weighted(g, "both") for _, g in frame.groupby(by_method, sort=True)]
    return pd.DataFrame(folds + pooled)


def run():
    data = cohort()
    rows = {name: [] for name in ["support", "contrasts", "scores", "policies"]}
    for fold in (0, 1):
        evaluate_fold(data, fold, rows)
    support = pd.DataFrame(rows["support"])
    scores = summarize(
        rows["scores"], ["method"], ["observed_arm_mae", "group_contrast_mae"]
    )
    policies = summarize(
        rows["policies"],
        ["method", "burden"],
        ["selected_fraction", "gain_over_nobody"],
    )
    checks = {}
    for fold in ("0", "1"):
        error = scores.loc[scores.fold == fold].set_index("method").group_contrast_mae
        gains = policies.loc[
            (policies.fold == fold) & (policies.burden == DESIGN["burdens"][1])
        ]
        gains = gains.set_index("method").gain_over_nobody
        checks[fold] = dict(
            training_support=bool(
                support.loc[support.fold == int(fold)].fit_uses_bands.all()
            ),
            beats_simple_contrasts=bool((error["primary"] < error[SIMPLE]).all()),
            improves_on_both_uniform_rules=bool(
                (gains["primary"] > gains[POLICIES]).all()
            ),
        )
    passed = all(all(result.values()) for result in checks.values())
    result = dict(
        complete_participants=len(data),
        randomized=DESIGN["randomized"],
        by_fold=checks,
        passes_performance_rule=passed,
        advance_personalization=passed and DESIGN["randomized"],
    )
    for name, table in (
        ("support", support),
        ("contrasts", pd.DataFrame(rows["contrasts"])),
        ("scores", scores),
        ("policies", policies),
    ):
        table.to_csv(ROOT / (name + ".csv"), index=False, float_format="%.12g")
    (ROOT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
