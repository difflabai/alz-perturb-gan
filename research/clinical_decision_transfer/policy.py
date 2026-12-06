"""Freeze decisions on source trial counts and evaluate them on the target endpoint."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

from scipy.stats import beta

from train import FORMULATION, probabilities

ROOT = Path(__file__).resolve().parent


def read_rows(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


def write_rows(name, rows):
    with (ROOT / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def choose(values, actions, threshold, orientation):
    return max(
        actions,
        key=lambda a: (
            orientation * values[a["name"]] - threshold * a["burden"],
            -a["burden"],
        ),
    )["name"]


def freeze(design):
    source = read_rows("development.csv")
    raw = {
        (r["subgroup"], r["arm"]): int(r["events"]) / int(r["total"]) for r in source
    }
    estimates = {"empirical": raw}
    for variant in FORMULATION["variants"]:
        seeds = [probabilities(variant, s, True) for s in FORMULATION["seeds"]]
        estimates[variant] = {
            key: sum(pred[key] for pred in seeds) / len(seeds) for key in raw
        }
    actions = design["actions"]
    control = actions[0]
    for method, factor in [("half_effect", 0.5), ("no_benefit", 0.0)]:
        estimates[method] = {
            key: raw[key[0], control["source_arm"]]
            + factor * (v - raw[key[0], control["source_arm"]])
            for key, v in raw.items()
        }
    rows = []
    predictions = []
    for subgroup in design["stratum_sizes"]:
        for method, est in estimates.items():
            values = {a["name"]: est[subgroup, a["source_arm"]] for a in actions}
            for action, y in values.items():
                predictions.append(
                    dict(
                        subgroup=subgroup,
                        method=method,
                        action=action,
                        source_probability=y,
                    )
                )
            for t in design["thresholds"]:
                rows.append(
                    dict(
                        subgroup=subgroup,
                        method=method,
                        threshold=t,
                        action=choose(values, actions, t, design["orientation"]),
                    )
                )
        for t in design["thresholds"]:
            for a in actions:
                rows.append(
                    dict(
                        subgroup=subgroup,
                        method="uniform_" + a["name"],
                        threshold=t,
                        action=a["name"],
                    )
                )
    write_rows("source_estimates.csv", predictions)
    write_rows("frozen_rules.csv", rows)


@lru_cache(maxsize=None)
def risk(events, total, cells):
    if not 0 <= events <= total or total <= 0:
        raise ValueError("Invalid arm counts")
    tail = 0.05 / (2 * cells)
    lo = beta.ppf(tail, events, total - events + 1) if events else 0.0
    hi = beta.ppf(1 - tail, events + 1, total - events) if events < total else 1.0
    return events / total, float(lo), float(hi)


def contrast(risks, choice, comparator, weights, orientation):
    result = [0.0, 0.0, 0.0]
    for group, weight in weights.items():
        a, b = choice[group], comparator[group]
        if a == b:
            continue
        if orientation < 0:
            a, b = b, a
        p, pl, pu = risks[group, a]
        q, ql, qu = risks[group, b]
        for i, v in enumerate((p - q, pl - qu, pu - ql)):
            result[i] += weight * v
    return result


def score(design):
    sizes = design["stratum_sizes"]
    weights = {g: n / sum(sizes.values()) for g, n in sizes.items()}
    actions = design["actions"]
    costs = {a["name"]: a["burden"] for a in actions}
    control = {g: actions[0]["name"] for g in sizes}
    rules = {}
    for r in read_rows("frozen_rules.csv"):
        rules.setdefault((float(r["threshold"]), r["method"]), {})[r["subgroup"]] = r[
            "action"
        ]
    trial = read_rows("evaluation.csv")
    groups = {}
    for r in trial:
        key = (r["subgroup"], r["arm"])
        group = groups.setdefault(r["endpoint"], {})
        if key in group:
            raise ValueError("Duplicate trial cell")
        group[key] = (int(r["events"]), int(r["total"]))
    keys = {(g, a) for g in sizes for a in costs}
    if any(set(counts) != keys for counts in groups.values()):
        raise ValueError("Incomplete randomized comparison")
    observed = {
        ep: {k: risk(*v, len(counts)) for k, v in counts.items()}
        for ep, counts in groups.items()
    }
    primary = observed["primary"]
    predictions = {
        (r["method"], r["subgroup"], r["action"]): float(r["source_probability"])
        for r in read_rows("source_estimates.csv")
    }
    transfer = []
    for (method, g, a), v in predictions.items():
        if a == control[g]:
            continue
        source_gain = design["orientation"] * (v - predictions[method, g, control[g]])
        target_gain = design["orientation"] * (
            primary[g, a][0] - primary[g, control[g]][0]
        )
        transfer.append(
            dict(
                method=method,
                subgroup=g,
                action=a,
                predicted_gain_per_1000=1000 * source_gain,
                observed_gain_per_1000=1000 * target_gain,
                absolute_error_per_1000=1000 * abs(source_gain - target_gain),
            )
        )
    write_rows("effect_transfer.csv", transfer)
    pairs = []
    rows = []
    for (t, method), rule in rules.items():
        if set(rule) != set(weights):
            raise ValueError("Incomplete source rule")
        burden = sum(weights[g] * costs[rule[g]] for g in weights)
        use = sum(weights[g] for g in weights if rule[g] != control[g])
        best = {
            g: choose(
                {a: primary[g, a][0] for a in costs}, actions, t, design["orientation"]
            )
            for g in weights
        }
        best_burden = sum(weights[g] * costs[best[g]] for g in weights)
        p, lo, hi = contrast(primary, rule, control, weights, design["orientation"])
        regret = contrast(primary, best, rule, weights, design["orientation"])[
            0
        ] - t * (best_burden - burden)
        row = dict(
            threshold=t,
            method=method,
            active_fraction=use,
            burden_per_person=burden,
            benefit_per_1000=1000 * p,
            benefit_lower=1000 * lo,
            benefit_upper=1000 * hi,
            net_per_1000=1000 * (p - t * burden),
            net_lower=1000 * (lo - t * burden),
            net_upper=1000 * (hi - t * burden),
            gap_to_target_best_point_per_1000=1000 * max(0.0, regret),
        )
        if "mortality_90d" in observed:
            h, hl, hu = contrast(observed["mortality_90d"], rule, control, weights, 1)
            row.update(
                extra_90d_deaths_per_1000=h * 1000,
                death_lower=hl * 1000,
                death_upper=hu * 1000,
            )
        rows.append(row)
        for a in costs:
            uniform = {g: a for g in weights}
            b, bl, bu = contrast(primary, rule, uniform, weights, design["orientation"])
            penalty = t * (burden - costs[a])
            pairs.append(
                dict(
                    threshold=t,
                    method=method,
                    uniform_action=a,
                    net_difference_per_1000=1000 * (b - penalty),
                    lower=1000 * (bl - penalty),
                    upper=1000 * (bu - penalty),
                )
            )
    write_rows("policy_values.csv", rows)
    write_rows("uniform_comparisons.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    args = parser.parse_args()
    design = json.loads((ROOT / "design.json").read_text())
    (freeze if args.stage == "freeze" else score)(design)
