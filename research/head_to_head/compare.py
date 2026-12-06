"""Freeze placebo-anchored contrasts and score them against direct randomization."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
GRID = [0, 1, 2, 4, 8, math.inf]


def save(name, rows):
    with (ROOT / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pooled_means(frame, penalty):
    global_mean = frame.groupby("study").effect.mean().mean()
    groups = frame.groupby("condition").effect.agg(["sum", "count"])
    if np.isinf(penalty):
        return {c: global_mean for c in groups.index}, global_mean
    return (
        (groups["sum"] + penalty * global_mean) / (groups["count"] + penalty)
    ).to_dict(), global_mean


def tune(source):
    losses = {k: [] for k in GRID}
    for study, test in source.groupby("study"):
        train = source[source.study != study]
        for k in GRID:
            means, fallback = pooled_means(train, k)
            losses[k].append(
                float(
                    (test.condition.map(means).fillna(fallback) - test.effect)
                    .abs()
                    .mean()
                )
            )
    table = [
        {"pseudo_trials": str(k), "trial_mae": np.mean(v)} for k, v in losses.items()
    ]
    best = min(GRID, key=lambda k: (np.mean(losses[k]), -k))
    return best, table


def random_effects(group):
    effects = group.effect.to_numpy()
    variances = group.se.to_numpy() ** 2
    weights = 1 / variances
    fixed = np.average(effects, weights=weights)
    q = sum(weights * (effects - fixed) ** 2)
    c = weights.sum() - (weights @ weights) / weights.sum()
    tau2 = max(0, (q - len(effects) + 1) / c) if c > 0 and len(effects) > 1 else 0
    return float(np.average(effects, weights=1 / (variances + tau2))), float(tau2)


def freeze():
    from train import FORMULATION, run

    source = (
        pd.read_csv(ROOT / "development.csv")
        .groupby(["study", "condition"], as_index=False)[["effect", "se"]]
        .mean()
    )
    best, cv = tune(source)
    save("source_cv.csv", cv)
    arithmetic, _ = pooled_means(source, 0)
    shrunk, _ = pooled_means(source, best)
    estimates = {
        "no_difference": dict.fromkeys(arithmetic, 0.0),
        "class_mean": arithmetic,
        "learned_pooling": shrunk,
    }
    re = {c: random_effects(g) for c, g in source.groupby("condition")}
    estimates["random_effects"] = {c: x[0] for c, x in re.items()}
    n = source.groupby("condition").size().to_dict()
    fits = []
    for variant in FORMULATION["variants"]:
        predictions = []
        for seed in FORMULATION["seeds"]:
            run(variant, seed, True, study_dir=ROOT)
            receipt = json.loads((ROOT / f"fits/{variant}-{seed}.json").read_text())
            predictions.append(receipt["forecast"])
            fits.extend(
                dict(variant=variant, seed=seed, condition=c, effect=v)
                for c, v in receipt["forecast"].items()
            )
        estimates[variant] = {
            c: np.mean([m[c] for m in predictions]) for c in predictions[0]
        }
    save("seed_effects.csv", fits)
    save(
        "source_effects.csv",
        [
            dict(method=m, condition=c, studies=n[c], estimate=v)
            for m, values in estimates.items()
            for c, v in values.items()
        ],
    )
    spec = json.loads((ROOT / "design.json").read_text())
    forecasts = []
    for a, c in spec["pairs"]:
        for method, values in estimates.items():
            supported = min(n.get(a, 0), n.get(c, 0)) >= 2
            forecasts.append(
                dict(
                    active=a,
                    control=c,
                    method=method,
                    covered=supported,
                    contrast=values[a] - values[c] if supported else "",
                )
            )
    save("frozen.csv", forecasts)
    (ROOT / "model_selection.json").write_text(
        json.dumps(
            dict(
                selected_pseudo_trials=str(best),
                source_studies=int(source.study.nunique()),
                random_effects_tau2={c: x[1] for c, x in re.items()},
            ),
            indent=2,
        )
        + "\n"
    )


def evaluate():
    from clinical import direct

    outcomes = direct()
    source = set(pd.read_csv(ROOT / "development.csv").study)
    if any(r["study"] in source for r in outcomes) or len(
        {r["study"] for r in outcomes}
    ) != len(outcomes):
        raise ValueError("Source overlap or repeated evaluation study")
    predictions = pd.read_csv(ROOT / "frozen.csv")
    result = []
    for r in outcomes:
        pair = predictions[
            (predictions.active == r["active"]) & (predictions.control == r["control"])
        ]
        if pair.empty:
            raise ValueError("Missing forecast pair")
        for row in pair.itertuples():
            if row.covered:
                result.append(
                    dict(
                        study=r["study"],
                        role=r["role"],
                        method=row.method,
                        predicted=row.contrast,
                        observed=r["contrast"],
                        error=abs(row.contrast - r["contrast"]),
                    )
                )
    save("scores.csv", result)
    scored = pd.DataFrame(result)
    by_trial = scored[scored.role == "primary"].pivot(
        index="study", columns="method", values="error"
    )
    if (
        len(by_trial) != sum(r["role"] == "primary" for r in outcomes)
        or by_trial.isna().any().any()
    ):
        raise ValueError("Primary scores incomplete")
    table = []
    for method in by_trial.columns:
        diff = by_trial.primary - by_trial[method]
        wins = int((diff < -1e-12).sum())
        losses = int((diff > 1e-12).sum())
        p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
        table.append(
            dict(
                method=method,
                trials=len(diff),
                mae=by_trial[method].mean(),
                primary_minus_method=diff.mean(),
                primary_wins=wins,
                primary_losses=losses,
                two_sided_p=p,
            )
        )
    save("comparison.csv", table)
    refs = {
        r["method"]: bool(r["primary_minus_method"] < 0 and r["two_sided_p"] < 0.05)
        for r in table
        if r["method"] in ("no_difference", "learned_pooling")
    }
    (ROOT / "decision.json").write_text(
        json.dumps(dict(passes_against=refs, advantage=all(refs.values())), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    if parser.parse_args().stage == "freeze":
        freeze()
    else:
        evaluate()
