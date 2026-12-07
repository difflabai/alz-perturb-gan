"""Evaluate held-out rehabilitation offers at half capacity."""

import argparse
import sys
from collections import defaultdict
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import (
    ARMS,
    effect,
    invert_binomial_cdf,
    read,
    rendered,
    table,
)

RANDOMIZED = {"active": 39, "control": 37}
GROUPS = (0, 1)


def counts():
    folds = defaultdict(dict)
    for row in read(HERE / "cells.csv"):
        fold, group, arm = int(row["fold"]), int(row["priority"]), row["arm"]
        n, assessed, events = (int(row[key]) for key in ("n", "assessed", "events"))
        if not 0 <= events <= assessed <= n or not n or (group, arm) in folds[fold]:
            raise ValueError("Invalid subgroup counts")
        folds[fold][group, arm] = (n, assessed, events)
    if set(folds) != {0, 1} or any(
        set(f) != set(product(GROUPS, ARMS)) for f in folds.values()
    ):
        raise ValueError("Expected two complete folds")
    return folds


@cache
def simultaneous_interval(events, n):
    # Four two-sided exact binomial intervals, family coverage at least 95%.
    tail = 0.05 / 8
    low = 0.0 if events == 0 else invert_binomial_cdf(events - 1, n, 1 - tail)
    high = 1.0 if events == n else invert_binomial_cdf(events, n, tail)
    return low, high


def forecasts(train_fold, cells):
    yield "source frequencies", {key: e / n for key, (n, _, e) in cells.items()}
    for setting in ("primary", "challenger"):
        members = []
        for seed in (22, 251):
            path = HERE / f"fold{train_fold}" / f"{setting}_{seed}.csv"
            rows = read(path)
            by_profile = {row["profile"]: row for row in rows}
            if len(rows) != len(cells) or set(by_profile) != {
                f"{a}_{g}" for g, a in cells
            }:
                raise ValueError(f"Unexpected profiles in {path}")
            members.append(by_profile)
        for scale in ("positive", "continuous"):
            rates = {
                (g, a): mean(float(m[f"{a}_{g}"][scale]) for m in members)
                for g, a in cells
            }
            if any(not 0 <= p <= 1 for p in rates.values()):
                raise ValueError("Invalid forecast probability")
            yield f"{setting} {scale}", rates


def evaluate_policy(cells, weights, preferred):
    offer = dict.fromkeys(GROUPS, 0.5)
    if preferred is not None:
        other = 1 - preferred
        offer[preferred] = min(1, 0.5 / weights[preferred])
        offer[other] = (0.5 - weights[preferred] * offer[preferred]) / weights[other]
    value = gain = lower = upper = 0.0
    for (g, arm), (n, _, events) in cells.items():
        probability = offer[g] if arm == "active" else 1 - offer[g]
        value += weights[g] * probability * events / n
        coefficient = weights[g] * (probability - 0.5)
        gain += coefficient * events / n
        endpoints = [coefficient * p for p in simultaneous_interval(events, n)]
        lower += min(endpoints)
        upper += max(endpoints)
    return rendered([offer[0], offer[1], value, gain, lower, upper])


def policies(folds):
    rows = []
    for train in (0, 1):
        target = folds[1 - train]
        total = sum(n for n, _, _ in target.values())
        weights = {g: sum(target[g, arm][0] for arm in ARMS) / total for g in GROUPS}
        rules = [("lottery", None, ""), ("clinical priority", 1, "")]
        for method, rates in forecasts(train, folds[train]):
            diff = [rates[g, "active"] - rates[g, "control"] for g in GROUPS]
            # Each saved seed probability is rounded to ten decimal places.
            # Half that resolution in the two-seed mean is still distinguishable.
            prefer = None if abs(diff[0] - diff[1]) < 1e-11 else int(diff[1] > diff[0])
            loss = (
                sum(
                    e * (1 - rates[key]) ** 2 + (n - e) * rates[key] ** 2
                    for key, (n, _, e) in target.items()
                )
                / total
            )
            rules.append((method, prefer, f"{loss:.10f}"))
        for method, prefer, loss in rules:
            rows.append(
                [
                    train,
                    1 - train,
                    method,
                    "tie" if prefer is None else prefer,
                    *evaluate_policy(target, weights, prefer),
                    loss,
                ]
            )
    return rows


def outcomes(folds):
    rows = []
    for scope, groups in (
        ("all randomized", GROUPS),
        ("group 0", (0,)),
        ("group 1", (1,)),
    ):
        arms = []
        for arm in ARMS:
            cells = [f[g, arm] for f in folds.values() for g in groups]
            n, assessed, events = map(sum, zip(*cells, strict=True))
            if scope == "all randomized":
                if n > RANDOMIZED[arm]:
                    raise ValueError("Available sample exceeds randomized arm")
                n = RANDOMIZED[arm]
            arms.extend([n, assessed, events])
        (
            active_n,
            active_assessed,
            active_events,
            control_n,
            control_assessed,
            control_events,
        ) = arms
        active_risk = active_events / active_n
        control_risk = control_events / control_n
        difference = active_risk - control_risk
        interval = effect(active_events, active_n, control_events, control_n)
        missing_low = difference - (control_n - control_assessed) / control_n
        missing_high = difference + (active_n - active_assessed) / active_n
        rows.append(
            [
                scope,
                *arms,
                *rendered([difference, *interval, missing_low, missing_high]),
            ]
        )
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    folds = counts()
    table(
        HERE / "policies.csv",
        [
            "train_fold",
            "evaluation_fold",
            "method",
            "preferred_group",
            "offer_group0",
            "offer_group1",
            "response",
            "gain_vs_lottery",
            "gain_lower95",
            "gain_upper95",
            "brier",
        ],
        policies(folds),
        args.write,
    )
    table(
        HERE / "outcomes.csv",
        [
            "scope",
            "active_total",
            "active_assessed",
            "active_events",
            "control_total",
            "control_assessed",
            "control_events",
            "documented_difference",
            "lower95",
            "upper95",
            "missing_low",
            "missing_high",
        ],
        outcomes(folds),
        args.write,
    )


if __name__ == "__main__":
    main()
