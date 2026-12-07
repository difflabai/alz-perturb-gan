"""Compare observed functional outcomes and validate the fixed exercise-selection rules."""

import argparse
import hashlib
import json
import sys
from statistics import mean

from scipy.stats import beta
from source import ARMS, ROOT, STRATA, THRESHOLDS, archive

sys.path.insert(0, str(ROOT.parent / "replication_priorities"))
from external_populations.evaluate import effect

BURDEN = 0.05


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def summary(hist):
    n = sum(hist.values())
    return {
        "paired": n,
        "average_change": sum(int(change) * count for change, count in hist.items())
        / n,
        "nondeclining": sum(v for k, v in hist.items() if int(k) >= 0),
        "improving": sum(v for k, v in hist.items() if int(k) > 0),
    }


def trial():
    source = read("clinical")
    arms = {}
    for arm, c in source.items():
        adl = summary(c["barthel_changes"])
        balance = summary(c["berg_changes"])
        n, dead = c["assigned"], c["deaths"]
        unknown = n - dead - adl["paired"]
        endpoints = {
            "daily_function_preserved": [adl["nondeclining"], unknown],
            "daily_function_improved": [adl["improving"], unknown],
        }
        gains = {}
        for t in THRESHOLDS:
            pairs = {tuple(k.split("/")): v for k, v in c["pairs"][str(t)].items()}
            if sum(pairs.values()) != n:
                raise ValueError("Paired responses do not cover the randomized group")
            both = pairs.get(("yes", "yes"), 0)
            possible = sum(v for (a, b), v in pairs.items() if "no" not in (a, b))
            endpoints[f"both_berg_{t}_and_adl_preserved"] = [both, possible - both]
            gains[str(t)] = {
                state: sum(
                    v for (a, b), v in pairs.items() if a == state and b == "yes"
                )
                for state in ("yes", "no", "unknown")
            }
        arms[arm] = {
            "assigned": n,
            "deaths": dead,
            "withdrawals": c["withdrawals"],
            "undocumented_carried_berg": c["carried_forward_berg"],
            "barthel": adl,
            "berg": balance,
            "endpoints_success_unknown": endpoints,
            "barthel_preservation_among_balance_gainers": gains,
        }
    a, c = arms["exercise"], arms["leisure"]
    diffs = {}
    for name, (e, u) in a["endpoints_success_unknown"].items():
        f, v = c["endpoints_success_unknown"][name]
        n, m = a["assigned"], c["assigned"]
        d = e / n - f / m
        diffs[name] = {
            "documented_difference": d,
            "newcombe_95ci": list(effect(e, n, f, m)),
            "sample_bounds_missing": [d - v / m, d + u / n],
        }
    return {"arms": arms, "exercise_minus_leisure": diffs}


def measured(cell):
    hist = cell["changes"]
    return sum(v for k, v in hist.items() if int(k) >= 0), sum(hist.values())


def predict(development):
    spec_path = ROOT.parent / "replication_priorities/inputs/formulation.json"
    spec = json.loads(spec_path.read_text())
    source_hash = hashlib.sha256((ROOT / "development.json").read_bytes()).hexdigest()
    spec_hash = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    forecasts = {"arm_only": {}, "matched": {}}
    for arm in ARMS:
        cells = [development[f"{arm}/{s}"] for s in STRATA]
        arm_rate = (sum(measured(c)[0] for c in cells) + 0.5) / (
            sum(c["eligible"] for c in cells) + 1
        )
        for s, c in zip(STRATA, cells, strict=True):
            name = f"{arm}/{s}"
            forecasts["arm_only"][name] = arm_rate
            forecasts["matched"][name] = (measured(c)[0] + 0.5) / (c["eligible"] + 1)
    for variant in spec["variants"]:
        draws = []
        for seed in spec["seeds"]:
            fit = read(f"fits/{variant}-{seed}")
            if (
                fit["seed"],
                fit["variant"],
                fit["release"],
                fit["draws"],
                fit["formulation_sha256"],
                fit["development_sha256"],
            ) != (seed, variant, spec["release"], 4096, spec_hash, source_hash):
                raise ValueError("Archived fit differs from its inputs or formulation")
            counts = fit["preserved_draws"]
            if counts.keys() != development.keys() or any(
                type(x) is not int or not 0 <= x <= 4096 for x in counts.values()
            ):
                raise ValueError("Invalid model draw counts")
            draws.append(counts)
        forecasts[variant] = {
            k: mean(d[k] / 4096 for d in draws) * measured(c)[1] / c["eligible"]
            for k, c in development.items()
        }
    return forecasts


def outcomes(cell):
    y, observed = measured(cell)
    n = cell["eligible"]
    unknown = n - observed - cell["dead"]
    if n <= 0 or unknown < 0:
        raise ValueError("Invalid reserved arm or missing outcomes")
    # Four independent binomial intervals have at least 95% simultaneous coverage
    # by Bonferroni even without assuming independence between their coverage events.
    tail = 0.05 / (2 * len(ARMS) * len(STRATA))
    lo = 0.0 if y == 0 else float(beta.ppf(tail, y, n - y + 1))
    hi = 1.0 if y == n else float(beta.ppf(1 - tail, y + 1, n - y))
    return {
        "n": n,
        "documented": y,
        "unknown": unknown,
        "risk": y / n,
        "binomial_bounds": [lo, hi],
        "missing_bounds": [y / n, (y + unknown) / n],
    }


def compare(policy, reference, weights, cells):
    point = 0.0
    bounds = {"binomial_bounds": [0.0, 0.0], "missing_bounds": [0.0, 0.0]}
    for s, w in weights.items():
        shift = int(policy[s]) - int(reference[s])
        if not shift:
            continue
        active, control = cells[f"exercise/{s}"], cells[f"leisure/{s}"]
        point += w * shift * (active["risk"] - control["risk"] - BURDEN)
        for key, (lower, upper) in bounds.items():
            a, b = active[key], control[key]
            limits = sorted(
                [shift * (a[0] - b[1] - BURDEN), shift * (a[1] - b[0] - BURDEN)]
            )
            bounds[key] = [lower + w * limits[0], upper + w * limits[1]]
    return {"difference": point, **bounds}


def evaluate_policy():
    predictions = predict(read("development"))
    cells = {k: outcomes(v) for k, v in read("validation").items()}
    n = sum(c["n"] for c in cells.values())
    weights = {s: sum(cells[f"{a}/{s}"]["n"] for a in ARMS) / n for s in STRATA}
    policies = {
        m: {s: p[f"exercise/{s}"] - p[f"leisure/{s}"] > BURDEN for s in STRATA}
        for m, p in predictions.items()
    }
    policies["exercise_all"] = dict.fromkeys(STRATA, True)
    policies["leisure_all"] = dict.fromkeys(STRATA, False)
    results = {}
    for method, policy in policies.items():
        offered = sum(c["n"] for key, c in cells.items() if policy[key.split("/")[1]])
        net_value = sum(
            w
            * (
                cells[f"{'exercise' if policy[s] else 'leisure'}/{s}"]["risk"]
                - BURDEN * policy[s]
            )
            for s, w in weights.items()
        )
        result = {
            "exercise_by_baseline": policy,
            "offered": offered,
            "net_value": net_value,
        }
        if method in predictions:
            p = predictions[method]
            result["brier"] = (
                sum(
                    c["documented"] * (1 - p[k]) ** 2
                    + (c["n"] - c["documented"]) * p[k] ** 2
                    for k, c in cells.items()
                )
                / n
            )
        result["comparisons"] = {
            ref: compare(policy, policies[ref], weights, cells)
            for ref in ("exercise_all", "leisure_all", "matched")
        }
        results[method] = result
    primary = results["primary"]
    advance = all(
        primary["brier"] < results[m]["brier"] for m in ("arm_only", "matched")
    ) and all(
        primary["comparisons"][m]["binomial_bounds"][0] > 0
        for m in ("exercise_all", "leisure_all")
    )
    return {
        "eligible_reserved": n,
        "reserved_cells": cells,
        "development_predictions": predictions,
        "rules": results,
        "advance_model": advance,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    archive(
        ROOT / "results.json",
        {"clinical": trial(), "selection": evaluate_policy()},
        args.write,
    )
