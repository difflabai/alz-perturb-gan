"""Evaluate whole-person forecasts, medication-review rules and symptom-history bounds."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from freeze import load_rows, risks
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
PATTERNS = list(product([0, 1], repeat=2))
THRESHOLDS = [0.1, 0.2, 0.3]


def simple(n, e):
    arm = (e.reshape(2, 2).sum(axis=1) / n.reshape(2, 2).sum(axis=1)).repeat(2)
    marker = np.tile(e.reshape(2, 2).sum(axis=0) / n.reshape(2, 2).sum(axis=0), 2)
    x = np.array([[1, a, m] for a in [0, 1] for m in [0, 1]])

    def likelihood(b):
        eta = x @ b
        return np.sum(n * np.logaddexp(0, eta) - e * eta), x.T @ (n * expit(eta) - e)

    fit = minimize(likelihood, np.zeros(3), method="BFGS", jac=True, tol=1e-8)
    if np.max(np.abs(fit.jac)) > 1e-5:
        raise RuntimeError(fit.message)
    return {
        "pooled": np.repeat(e.sum() / n.sum(), 4),
        "arm": arm,
        "marker": marker,
        "empirical": e / n,
        "shrunk": (e + 5 * arm) / (n + 5),
        "additive": expit(x @ fit.x),
    }


def score_loo(totals, events):
    weighted = {}
    for g in range(4):
        for y in [0, 1]:
            n, e = totals.copy(), events.copy()
            n[g] -= 1
            e[g] -= y
            forecasts = simple(n, e)
            for variant in ("primary", "challenger"):
                for readout in ("hard", "soft"):
                    forecasts[f"{variant}_{readout}"] = risks(
                        2 * g + y, variant, readout
                    )
            for key, p in forecasts.items():
                weight = events[g] if y else totals[g] - events[g]
                weighted[key] = weighted.get(key, 0.0) + weight * (p[g] - y) ** 2
    return {key: float(val / totals.sum()) for key, val in weighted.items()}


def effect(value, replicates):
    return [float(value), *np.quantile(replicates, [0.025, 0.975]).tolist()]


def policies(total, event, rng):
    n = total.reshape(2, 2)
    e = event.reshape(2, 2)
    rates = e / n
    w = n.sum(axis=0) / n.sum()
    boot = rng.binomial(n, rates, size=(100000, 2, 2)) / n
    arr = rates[1] - rates[0]
    barr = boot[:, 1] - boot[:, 0]
    decisions = {}
    for name, pattern in [
        ("continue_all", (1, 1)),
        ("withdraw_all", (0, 0)),
        ("continue_if_present", (0, 1)),
        ("continue_if_absent", (1, 0)),
    ]:
        arm = 1 - np.asarray(pattern)
        observed = rates[arm, [0, 1]] @ w
        sims = boot[:, arm, [0, 1]] @ w
        avoid = rates[1] @ w - observed
        extra = observed - rates[0] @ w
        decisions[name] = {
            "continuation": float(np.dot(pattern, w)),
            "relapse": effect(observed, sims),
            "prevented_vs_withdrawal": effect(avoid, boot[:, 1] @ w - sims),
            "extra_vs_continuation": effect(extra, sims - boot[:, 0] @ w),
            "net_at_thresholds": {
                str(t): float(-observed - t * np.dot(pattern, w)) for t in THRESHOLDS
            },
        }
    return {
        "policy": decisions,
        "risk_reduction": {
            k: effect(arr[i], barr[:, i]) for i, k in enumerate(("absent", "present"))
        },
        "interaction": effect(arr[1] - arr[0], barr[:, 1] - barr[:, 0]),
    }


def bounds(totals, events, rtot, rev):
    # Within each arm and outcome the unreported 2x2 table has one free count.
    out = {}
    for arm, (base, now, ns, ms) in enumerate(
        zip(
            events.reshape(2, 2),
            rev.reshape(2, 2),
            totals.reshape(2, 2),
            rtot.reshape(2, 2),
            strict=True,
        )
    ):
        out[["continue", "withdraw"][arm]] = {}
        for cls, first, second in [
            ("relapse", base, now),
            ("no_relapse", ns - base, ms - now),
        ]:
            assert sum(first) == sum(second)
            p, q, n = int(first[1]), int(second[1]), int(sum(first))
            possible_overlap = range(max(0, p + q - n), min(p, q) + 1)
            lost = [p - both for both in possible_overlap]
            new = [q - both for both in possible_overlap]
            out[["continue", "withdraw"][arm]][cls] = {
                "present_initially_absent_at_review": [min(lost), max(lost)],
                "absent_initially_present_at_review": [min(new), max(new)],
            }
    return out


def assess():
    totals, events = load_rows()
    with (ROOT / "review.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["arm"] + r["hallucinations"] for r in rows] == [
        "continueabsent",
        "continuepresent",
        "withdrawabsent",
        "withdrawpresent",
    ]
    rtot = np.array([int(r["total"]) for r in rows])
    rev = np.array([int(r["relapse"]) for r in rows])
    assert np.array_equal(
        rtot.reshape(2, 2).sum(axis=1), totals.reshape(2, 2).sum(axis=1)
    )
    rng = np.random.default_rng(20261207)
    baseline = policies(totals, events, rng)
    current = policies(rtot, rev, rng)
    result = {
        "loo_brier": score_loo(totals, events),
        "baseline": baseline,
        "current": current,
        "paired_bounds": bounds(totals, events, rtot, rev),
        "threshold_choices": {},
        "external": {},
    }
    forecasts = json.loads((ROOT / "external_forecasts.json").read_text())
    external = json.loads((ROOT / "harmony.json").read_text())
    for model, row in forecasts.items():
        cells = np.asarray(row["group_risk"])
        result["threshold_choices"][model] = {}
        for t in THRESHOLDS:
            choices = tuple((cells[1] - cells[0] >= t).astype(int))
            name = {
                (1, 1): "continue_all",
                (0, 0): "withdraw_all",
                (0, 1): "continue_if_present",
                (1, 0): "continue_if_absent",
            }[choices]
            result["threshold_choices"][model][str(t)] = name
        km = np.array([external[a]["km_risk_16"] for a in ("continue", "withdraw")])
        crude = np.array(
            [
                external[a]["any_relapse"] / external[a]["assessed"]
                for a in ("continue", "withdraw")
            ]
        )
        result["external"][model] = {
            "min_overprediction_16": (cells.min(axis=1) - km).tolist(),
            "min_overprediction_crude": (cells.min(axis=1) - crude).tolist(),
            "error_16_at_source_mix": (
                np.asarray(row["source_mix_risk"]) - km
            ).tolist(),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = json.dumps(assess(), allow_nan=False, indent=2, sort_keys=True) + "\n"
    dest = ROOT / "results.json"
    if args.write:
        dest.write_text(result)
    else:
        assert dest.read_text() == result
    print(
        "Verified patient-held-out losses, policy outcomes, relapse history bounds and transfer."
    )
