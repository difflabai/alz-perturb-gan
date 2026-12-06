"""Evaluate frozen two-stratum treatment rules on the opposite randomized half."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from learn import FORMULATION, probabilities
from split_trial import ARMS, GROUPS, cells, cutpoint, development, split_people

ROOT = Path(__file__).resolve().parent
LEVELS = (0.0, 0.05)
TAIL = 0.05 / (2 * 8)


def write(frame, name):
    frame.to_csv(ROOT / name, index=False, float_format="%.9f", lineterminator="\n")


def freeze():
    rows = []
    for half in (0, 1):
        dev = pd.read_csv(ROOT / f"development{half}.csv")
        empirical = (dev.events / dev.total).to_numpy().reshape(2, 2)
        models = {"empirical": empirical}
        for name in FORMULATION["variants"]:
            seeds = [
                probabilities(half, name, seed, True) for seed in FORMULATION["seeds"]
            ]
            models[name] = np.array(
                [
                    [np.mean([s[group, arm] for s in seeds]) for arm in ARMS]
                    for group in GROUPS
                ]
            )
        for method, estimates in models.items():
            for margin in LEVELS:
                for group, (control, active) in zip(GROUPS, estimates, strict=True):
                    rows.append(
                        dict(
                            half_trained=half,
                            method=method,
                            threshold=margin,
                            subgroup=group,
                            predicted_comparator=control,
                            predicted_active=active,
                            choose_active=int(active - control > margin),
                        )
                    )
    write(pd.DataFrame(rows), "frozen_rules.csv")


def cp_limits(events, totals):
    lower = np.zeros(events.shape)
    upper = np.ones(events.shape)
    pos, neg = events > 0, events < totals
    lower[pos] = beta.ppf(TAIL, events[pos], totals[pos] - events[pos] + 1)
    upper[neg] = beta.ppf(1 - TAIL, events[neg] + 1, totals[neg] - events[neg])
    return lower, upper


def interval(coeff, low, high):
    return (
        float(np.sum(np.where(coeff >= 0, coeff * low, coeff * high))),
        float(np.sum(np.where(coeff >= 0, coeff * high, coeff * low))),
    )


def evaluate(counts, actions, weights, target):
    e, n, m = (
        counts[col].to_numpy().reshape(2, 2) for col in ("events", "total", "missing")
    )
    selected = np.eye(2)[actions]
    if target == "response":
        coef = weights[:, None] * selected
    else:
        ref = np.eye(2)[ARMS.index(target)]
        coef = weights[:, None] * (selected - ref)
    obs = float(np.sum(coef * e / n))
    cp_lo, cp_hi = cp_limits(e, n)
    sampling = interval(coef, cp_lo, cp_hi)
    missing = interval(coef, e / n, (e + m) / n)
    _, complete_hi = cp_limits(e + m, n)
    combined = interval(coef, cp_lo, complete_hi)
    return dict(
        documented=obs,
        simultaneous_low=sampling[0],
        simultaneous_high=sampling[1],
        response_missing_low=missing[0],
        response_missing_high=missing[1],
        response_combined_low=combined[0],
        response_combined_high=combined[1],
    )


def score():
    people = split_people()
    rules = pd.read_csv(ROOT / "frozen_rules.csv")
    rows, cell_rows = [], []
    for half in (0, 1):
        train, test = people[people.half == half], people[people.half != half]
        # Confirm the fitted aggregate covers every training record and excludes test outcomes.
        encoded = pd.read_csv(ROOT / f"development{half}.csv").set_index(
            ["subgroup", "arm"]
        )
        pd.testing.assert_frame_equal(development(people, half), encoded)
        changed = people.copy()
        changed.loc[test.index, ["baseline", "margin"]] = np.nan
        pd.testing.assert_frame_equal(development(changed, half), encoded)
        cut = cutpoint(train)
        counts = cells(test, cut)
        if len(train.index.intersection(test.index)) or counts.total.min() == 0:
            raise ValueError(
                "Participant overlap or unsupported held-out treatment group"
            )
        cell_rows.append(
            counts.reset_index().assign(half_trained=half, baseline_cut=cut)
        )
        weights = counts.total.to_numpy().reshape(2, 2).sum(axis=1) / len(test)
        chosen = rules.loc[rules.half_trained == half]
        policies = [
            (
                method,
                threshold,
                g.set_index("subgroup")
                .loc[list(GROUPS), "choose_active"]
                .to_numpy(dtype=int),
            )
            for (method, threshold), g in chosen.groupby(["method", "threshold"])
        ]
        policies.extend(
            [(arm, 0.0, np.full(2, idx, dtype=int)) for idx, arm in enumerate(ARMS)]
        )
        # Both prespecified one-group rules complete the four possible allocation patterns.
        policies.extend(
            [
                ("active_lower_only", 0.0, np.array([1, 0])),
                ("active_upper_only", 0.0, np.array([0, 1])),
            ]
        )
        for method, threshold, actions in policies:
            active_share = float(weights @ actions)
            for target in ("response", *ARMS):
                measure = evaluate(counts, actions, weights, target)
                rows.append(
                    dict(
                        half_trained=half,
                        method=method,
                        threshold=threshold,
                        lower_action=ARMS[actions[0]],
                        upper_action=ARMS[actions[1]],
                        evaluated=len(test),
                        active_share=active_share,
                        estimand=target,
                        **measure,
                    )
                )
    write(pd.concat(cell_rows, ignore_index=True), "evaluation_counts.csv")
    write(pd.DataFrame(rows), "policy_values.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        score()
