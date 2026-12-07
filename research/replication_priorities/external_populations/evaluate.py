"""Check treatment forecasts and their randomized target comparisons."""

import argparse
import math
import sys
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "risk_readout"))

from calibrate import read, table

sys.path.insert(0, str(HERE.parent))
from daily_function.evaluate import interval

MODES = ("shared",)
ARMS = ("10mg", "5mg", "placebo")


def target_risk(row):
    return int(row["reported_pct"]) / 100


def event_counts(row):
    n = int(row["total"])
    pct = int(row["reported_pct"])
    # Enumerate every numerator compatible with the published whole percent.
    counts = [
        e
        for e in range(n + 1)
        if pct - Fraction(1, 2) <= Fraction(100 * e, n) < pct + Fraction(1, 2)
    ]
    if not counts:
        raise ValueError("Rounded percentage cannot have the stated denominator")
    return counts


def effect(e, n, f, m):
    p, q = e / n, f / m
    pl, pu = interval(p, n)
    ql, qu = interval(q, m)
    return (p - q - math.hypot(p - pl, qu - q), p - q + math.hypot(pu - p, q - ql))


def fitted(outcome, keys):
    methods = {}
    for setting in ("primary", "challenger"):
        members = defaultdict(list)
        for seed in (22, 251):
            seen = set()
            for row in read(HERE / f"{outcome}_{setting}_{seed}.csv"):
                key = (row["group"], row["arm"])
                mode = row.get("weights", "shared")
                if key not in keys or (mode, key) in seen:
                    raise ValueError(f"Unexpected or duplicate group in {outcome}")
                seen.add((mode, key))
                for scale in ("positive", "continuous"):
                    value = float(row["risk_" + scale])
                    if not 0 <= value <= 1:
                        raise ValueError("Invalid forecast")
                    members[(mode, scale, key)].append(value)
            if seen != {(mode, key) for mode in MODES for key in keys}:
                raise ValueError("Missing model group")
        for (mode, scale, key), values in members.items():
            methods.setdefault(f"{mode} {setting} {scale}", {})[key] = mean(values)
    return methods


def forecasts(outcome, source):
    keys = [(r["group"], r["arm"]) for r in source]
    direct = dict(
        zip(keys, (int(r["events"]) / int(r["total"]) for r in source), strict=True)
    )
    methods = fitted(outcome, keys)
    methods["source frequencies"] = direct
    pool = {}
    for group in dict.fromkeys(k[0] for k in keys):
        rows = [r for r in source if r["group"] == group]
        pool[group] = sum(int(r["events"]) for r in rows) / sum(
            int(r["total"]) for r in rows
        )
    methods["common risk"] = {key: pool[key[0]] for key in keys}
    methods["half pooled"] = {
        key: (value + pool[key[0]]) / 2 for key, value in direct.items()
    }

    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    development = read(HERE / "development.csv")
    observed = read(HERE / "observed.csv")
    scores, effects = [], []
    for outcome in dict.fromkeys(r["outcome"] for r in development):
        source = [r for r in development if r["outcome"] == outcome]
        methods = forecasts(outcome, source)
        populations = defaultdict(dict)
        for r in observed:
            if r["outcome"] == outcome:
                arms = populations[(r["trial"], r["group"])]
                if r["arm"] in arms:
                    raise ValueError("Repeated target arm")
                arms[r["arm"]] = r
        if not populations:
            raise ValueError("Missing target outcome")
        for (trial, group), arms in populations.items():
            if set(arms) != set(ARMS):
                raise ValueError(f"Unexpected target arms in {trial}, {group}")
            for active, control in combinations(ARMS, 2):
                a, c = arms[active], arms[control]
                obs_a, obs_c = target_risk(a), target_risk(c)
                difference = obs_a - obs_c
                intervals = [
                    effect(e, int(a["total"]), f, int(c["total"]))
                    for e, f in product(event_counts(a), event_counts(c))
                ]
                lo = min(v[0] for v in intervals)
                hi = max(v[1] for v in intervals)
                labels = [trial, outcome, group, active, control]
                effects.append(labels + pp([obs_a, obs_c, difference, lo, hi]))
                for name, pred in methods.items():
                    pa, pc = pred[(group, active)], pred[(group, control)]
                    delta = pa - pc
                    scores.append(
                        labels
                        + [name]
                        + pp(
                            [
                                pa,
                                pc,
                                delta,
                                abs(delta - difference),
                                (abs(pa - obs_a) + abs(pc - obs_c)) / 2,
                            ]
                        )
                    )
    labels = ["trial", "outcome", "group", "arm", "comparator"]
    table(
        HERE / "effects.csv",
        labels
        + [
            "observed_arm_pct",
            "observed_comparator_pct",
            "difference_pp",
            "lower95_pp",
            "upper95_pp",
        ],
        effects,
        args.write,
    )
    table(
        HERE / "scores.csv",
        labels
        + [
            "method",
            "forecast_arm_pct",
            "forecast_comparator_pct",
            "forecast_difference_pp",
            "absolute_contrast_error_pp",
            "mean_absolute_arm_error_pp",
        ],
        scores,
        args.write,
    )
    withdrawals = read(HERE / "withdrawals.csv")
    risks = []
    by_arm = {r["arm"]: r for r in withdrawals}
    for active, comparator in combinations(ARMS, 2):
        a, c = by_arm[active], by_arm[comparator]
        e, n, f, m = [int(r[key]) for r in (a, c) for key in ("events", "total")]
        risks.append([a["arm"], c["arm"], *pp([e / n - f / m, *effect(e, n, f, m)])])
    table(
        HERE / "withdrawal_differences.csv",
        ["arm", "comparator", "difference_pp", "lower95_pp", "upper95_pp"],
        risks,
        args.write,
    )


def pp(values):
    return [f"{100 * v:.5f}" for v in values]


if __name__ == "__main__":
    main()
