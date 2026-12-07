"""Evaluate frozen offers against randomized target assignments and functional outcomes."""

import argparse
import sys
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, variance

from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import read, table
from external_populations.evaluate import effect

GAINS = (0, 0.05, 0.10, 0.20)
GROUPS = ("0", "1", "unknown")
NONE = dict.fromkeys(GROUPS, 0)
ALL = dict.fromkeys(GROUPS, 1)


def people(frame):
    """Expand sufficient counts in memory. Each observation represents one trial participant."""
    result = []
    for r in frame:
        n, assessed, e = (int(r[k]) for k in ("randomized", "assessed", "successes"))
        if not 0 <= e <= assessed <= n:
            raise ValueError("Invalid target cell")
        ys = [1] * e + [0] * (assessed - e) + [None] * (n - assessed)
        result.extend((r["arm"], r["lower"], y) for y in ys)
    return result


def rules(gain):
    policies = {
        "standard for all": NONE,
        "add-on for all": ALL,
        "lower group only": {"0": 0, "1": 1, "unknown": 0},
    }
    for row in read(HERE / "forecasts.csv"):
        policy = policies.setdefault(row["method"], NONE.copy())
        policy[row["lower"]] = int(float(row["additional_success"]) > gain)
    return policies


def sampling_bounds(values, shifts, penalty):
    """Score interval for nested choices; simultaneous exact bounds if choices cross."""
    changed = set(shifts) - {0}
    if not changed:
        return 0.0, 0.0
    a, c = values["active"], values["control"]
    if len(changed) == 1:
        sign = changed.pop()
        lo, hi = effect(a.count(sign), len(a), c.count(sign), len(c))
        return min(sign * lo, sign * hi) - penalty, max(sign * lo, sign * hi) - penalty
    low = high = -penalty
    for arm, arm_sign in ((a, 1), (c, -1)):
        for value in (-1, 1):
            ci = binomtest(arm.count(value), len(arm)).proportion_ci(
                confidence_level=0.9875
            )
            factor = arm_sign * value
            low += min(factor * ci.low, factor * ci.high)
            high += max(factor * ci.low, factor * ci.high)
    return low, high


def comparison(rows, policy, reference, threshold):
    n = len(rows)
    arms = Counter(a for a, _, _ in rows)
    values = defaultdict(list)
    count = 0
    # Bounds use the same assignment and possible outcome for both policies.
    outcome_low = outcome_high = full_low = full_high = 0.0
    for arm, group, y in rows:
        shift = policy[group] - reference[group]
        count += shift
        values[arm].append(shift * int(y == 1))
        factor = (1 if arm == "active" else -1) / arms[arm]
        labels = (0, 1) if y is None else (y,)
        known = [shift * (factor * v - threshold / n) for v in labels]
        outcome_low += min(known)
        outcome_high += max(known)
        groups = ("0", "1", "unknown") if group == "unknown" else (group,)
        allowed = [
            (policy[g] - reference[g]) * (factor * v - threshold / n)
            for g in groups
            for v in labels
        ]
        full_low += min(allowed)
        full_high += max(allowed)
    raw = mean(values["active"]) - mean(values["control"])
    net = raw - threshold * count / n
    se = sqrt(sum(variance(v) / len(v) for v in values.values()))
    lower, upper = sampling_bounds(
        values, [policy[g] - reference[g] for _, g, _ in rows], threshold * count / n
    )
    return [
        raw,
        net,
        lower,
        upper,
        net - 1.96 * se,
        net + 1.96 * se,
        outcome_low,
        outcome_high,
        full_low,
        full_high,
    ]


def standardized(rows, policy, reference, threshold):
    """Case-mix standardized sensitivity in marker-observed people with support in both arms."""
    known = [r for r in rows if r[1] != "unknown"]
    est = 0.0
    for g in ("0", "1"):
        members = [r for r in known if r[1] == g]
        delta = policy[g] - reference[g]
        if not members or not delta:
            continue
        a = [int(r[2] == 1) for r in members if r[0] == "active"]
        c = [int(r[2] == 1) for r in members if r[0] == "control"]
        if not a or not c:
            return ""
        est += len(members) / len(known) * delta * (mean(a) - mean(c) - threshold)
    return f"{est:.8f}"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    frames = defaultdict(list)
    for r in read(HERE / "target_cells.csv"):
        frames[r["cutoff_rule"]].append(r)
    contrasts, groups = [], []
    for label, frame in frames.items():
        rows = people(frame)
        for g in GROUPS:
            both = [
                next(r for r in frame if r["lower"] == g and r["arm"] == a)
                for a in ("active", "control")
            ]
            e, n, f, m = [
                int(r[key]) for r in both for key in ("successes", "randomized")
            ]
            stats = [e / n - f / m, *effect(e, n, f, m)] if n and m else []
            groups.append(
                [
                    label,
                    g,
                    n,
                    e,
                    m,
                    f,
                    *[f"{x:.8f}" for x in stats],
                    *([""] * (3 - len(stats))),
                ]
            )
        for b in GAINS:
            policies = rules(b)
            for name, policy in policies.items():
                offered = sum(policy[g] for _, g, _ in rows)
                for ref_name, reference in [
                    ("standard for all", NONE),
                    ("add-on for all", ALL),
                    ("source group rates", policies["source group rates"]),
                ]:
                    summary = comparison(rows, policy, reference, b)
                    adjusted = standardized(rows, policy, reference, b)
                    contrasts.append(
                        [
                            label,
                            b,
                            name,
                            ref_name,
                            len(rows),
                            offered,
                            *[f"{x:.8f}" for x in summary],
                            adjusted,
                        ]
                    )
    table(
        HERE / "group_effects.csv",
        [
            "cutoff_rule",
            "lower",
            "active_randomized",
            "active_success",
            "control_randomized",
            "control_success",
            "risk_difference",
            "low95",
            "high95",
        ],
        groups,
        args.write,
    )
    table(
        HERE / "policy_values.csv",
        [
            "cutoff_rule",
            "required_gain",
            "policy",
            "versus",
            "randomized",
            "offered",
            "success_difference",
            "net_difference",
            "net_low95",
            "net_high95",
            "wald_low95",
            "wald_high95",
            "outcome_bound_low",
            "outcome_bound_high",
            "marker_and_outcome_bound_low",
            "marker_and_outcome_bound_high",
            "known_marker_standardized_net",
        ],
        contrasts,
        args.write,
    )


if __name__ == "__main__":
    main()
