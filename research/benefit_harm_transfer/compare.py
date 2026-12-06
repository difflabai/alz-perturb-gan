"""Freeze predictions using the historical pairs and first trial, then score the confirmation."""

import argparse
import json
from math import exp, hypot, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from model import FORMULATION, balanced_pairs, run, smooth

ROOT = Path(__file__).resolve().parent
Z = norm.ppf(0.975)


def evidence(stage):
    return json.loads((ROOT / f"{stage}.json").read_text())


def efficacy(row):
    kind = row["efficacy_kind"]
    if kind == "risk_ratio":
        a, c = row["active_efficacy"], row["comparator_efficacy"]
        an, cn = row["active_efficacy_n"], row["comparator_efficacy_n"]
        e = -log((a / an) / (c / cn))
        se = sqrt(1 / a - 1 / an + 1 / c - 1 / cn)
        return e, se, [e - Z * se, e + Z * se]
    lo, hi = row["reported_ci95"]
    if kind == "rate_ratio":
        return (
            -log(row["reported_effect"]),
            log(hi / lo) / (2 * Z),
            [-log(hi), -log(lo)],
        )
    if kind == "point_difference":
        return -row["reported_effect"], (hi - lo) / (2 * Z), [-hi, -lo]
    raise ValueError("Unknown efficacy endpoint")


def references(pairs, x):
    a, b = pairs.T
    beta = float(np.mean(a * b) / (np.mean(a * a) + 1))
    return {
        "zero": 0.0,
        "carry_forward": x,
        "half": 0.5 * x,
        "ridge": beta * x,
        "empirical": smooth(pairs, x, 0.6 * a.std()),
    }


def baseline_validation():
    history = pd.read_csv(ROOT / "history.csv")
    rows = []
    for drug, held in history.groupby("drug"):
        pairs = balanced_pairs(history[history.drug != drug])
        for h in held.itertuples():
            for method, v in references(pairs, h.x).items():
                rows.append(
                    dict(
                        drug=drug,
                        first=h.first,
                        next=h.next,
                        method=method,
                        absolute_error=abs(v - h.y),
                    )
                )
    errors = pd.DataFrame(rows)
    avg = (
        errors.groupby(["method", "drug"])
        .absolute_error.mean()
        .groupby("method")
        .mean()
        .sort_values(kind="stable")
    )
    return (
        errors,
        str(avg.index[0]),
        {method: float(mae) for method, mae in avg.items()},
    )


def save(name, record):
    (ROOT / name).write_text(
        json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def freeze():
    first = evidence("anchor")
    anchor, se, _ = efficacy(first)
    pairs = balanced_pairs()
    x = anchor / se
    methods = references(pairs, x)
    details = {}
    for variant in FORMULATION["variants"]:
        predictions = []
        for seed in FORMULATION["seeds"]:
            draws = run(variant, seed, True)
            predictions.append(smooth(draws, x, 0.6 * pairs[:, 0].std()))
        methods[variant] = float(np.mean(predictions))
        details[variant] = [float(v * se) for v in predictions]
    errors, best, avg = baseline_validation()
    errors.to_csv(
        ROOT / "historical_errors.csv",
        index=False,
        float_format="%.10g",
        lineterminator="\n",
    )
    save(
        "locked.json",
        dict(
            anchor=first["trial"],
            anchor_z=x,
            historical_x_range=[
                float(v) for v in (pairs[:, 0].min(), pairs[:, 0].max())
            ],
            baseline_selected=best,
            historical_macro_mae=avg,
            predicted_oriented_effect={m: float(v * se) for m, v in methods.items()},
            forecasts_by_seed=details,
            earlier_harm_difference=first["active_harm_events"] / first["active_harm_n"]
            - first["comparator_harm_events"] / first["comparator_harm_n"],
        ),
    )


def wilson(e, n, z):
    p = e / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def difference(a, n, c, m, alpha=0.05):
    p, q = a / n, c / m
    z = norm.ppf(1 - alpha / 2)
    la, ua = wilson(a, n, z)
    lc, uc = wilson(c, m, z)
    return [p - q, p - q - hypot(p - la, uc - q), p - q + hypot(ua - p, q - lc)]


def score():
    first = evidence("anchor")
    target = evidence("confirmation")
    if (
        first["trial"] == target["trial"]
        or first["efficacy_kind"] != target["efficacy_kind"]
    ):
        raise ValueError("Unmatched external comparison")
    locked = json.loads((ROOT / "locked.json").read_text())
    a, sa, _ = efficacy(first)
    b, sb, ci = efficacy(target)
    delta = b - a
    rows = []
    for method, v in locked["predicted_oriented_effect"].items():
        ratio = target["efficacy_kind"] != "point_difference"
        rows.append(
            dict(
                method=method,
                predicted_effect=v,
                observed_effect=b,
                absolute_error=abs(v - b),
                predicted_native=exp(-v) if ratio else -v,
                observed_native=exp(-b) if ratio else -b,
            )
        )
    pd.DataFrame(rows).to_csv(
        ROOT / "scores.csv", index=False, float_format="%.10g", lineterminator="\n"
    )
    arms = {}
    for trial in (first, target):
        arms[trial["trial"]] = difference(
            trial["active_harm_events"],
            trial["active_harm_n"],
            trial["comparator_harm_events"],
            trial["comparator_harm_n"],
        )
    h = arms[target["trial"]][0]
    save(
        "effects.json",
        dict(
            held_out_primary_effect=b,
            held_out_primary_ci=ci,
            confirmation_minus_anchor=delta,
            approximate_shift_ci=[delta - Z * hypot(sa, sb), delta + Z * hypot(sa, sb)],
            observed_harm_differences=arms,
            absolute_harm_forecast_error=abs(h - locked["earlier_harm_difference"]),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        score()
