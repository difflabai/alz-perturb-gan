"""Use source-only forecasts and local control counts to predict a treated-arm outcome."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "arm_transport"
PRIMARY = "separate_primary/odds_ratio"
REFERENCE = ("empirical/odds_ratio", "separate_primary/unanchored")


def read(name, directory=ROOT):
    with (directory / name).open() as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (ROOT / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def local_counts():
    rows = read("local_controls.csv")
    counts = {}
    for row in rows:
        key = row["setting"]
        c, n, m = (int(row[k]) for k in ("control_events", "control_n", "active_n"))
        if key in counts or not (0 <= c <= n and n > 0 and m > 0):
            raise ValueError("Invalid control count, sample size or duplicate setting")
        counts[key] = (c, n, m)
    if sum(row["role"] == "primary" for row in rows) != 1:
        raise ValueError("Expected one primary evaluation")
    return rows, counts


def clamp(p):
    return min(1.0, max(0.0, p))


def smoothed(probability, n):
    return (n * probability + 0.5) / (n + 1)


def calibrate(a, c, n_a, n_c, baseline):
    """Transport each effect scale separately using the same source denominators."""
    sa, sc = smoothed(a, n_a), smoothed(c, n_c)
    return {
        "odds_ratio": float(expit(logit(baseline) + logit(sa) - logit(sc))),
        "risk_difference": clamp(baseline + a - c),
        "risk_ratio": clamp(baseline * sa / sc),
        "unanchored": a,
    }


def empirical_interval(source, control, treated_n):
    # Fixed Monte Carlo draws from actual counts with a Jeffreys prior on each risk.
    rng = np.random.default_rng(614)
    draws = 100_000
    a, c, b = [rng.beta(k + 0.5, n - k + 0.5, draws) for k, n in (*source, control)]
    risk = expit(logit(b) + logit(a) - logit(c))
    lower, median, upper = np.quantile(risk, [0.025, 0.5, 0.975])
    cases = rng.binomial(treated_n, risk)
    lo, hi = np.quantile(cases, [0.025, 0.975], method="inverted_cdf")
    return dict(
        risk_lower95=lower,
        risk_median=median,
        risk_upper95=upper,
        cases_lower95=int(lo),
        cases_upper95=int(hi),
        treated_n=treated_n,
    )


def freeze():
    rows, counts = local_counts()
    source_rows = read("source.csv", SOURCE)
    if [r["arm"] for r in source_rows] != ["active", "control"]:
        raise ValueError("Expected two ordered source arms")
    source = [(int(r["events"]), int(r["total"])) for r in source_rows]
    forecasts = read("forecasts.csv", SOURCE)
    keep = {
        "joint_primary",
        "separate_primary",
        "joint_challenger",
        "separate_challenger",
        "empirical",
    }
    models = {
        r["method"]: (float(r["active"]), float(r["control"]))
        for r in forecasts
        if r["method"] in keep
    }
    if set(models) != keep:
        raise ValueError("Missing a source model")
    predictions, intervals = [], []
    for row in rows:
        key = row["setting"]
        c, n, m = counts[key]
        baseline = (c + 0.5) / (n + 1)
        other, other_n, _ = counts[row["other_trial"]]
        other_baseline = (other + 0.5) / (other_n + 1)
        estimates = {"control_only": baseline}
        n_a, n_c = source[0][1], source[1][1]
        for name, (active, control) in models.items():
            for method, p in calibrate(active, control, n_a, n_c, baseline).items():
                estimates[name + "/" + method] = p
        estimates["empirical/other_trial_control"] = calibrate(
            *models["empirical"], n_a, n_c, other_baseline
        )["odds_ratio"]
        for method, p in estimates.items():
            predictions.append(dict(setting=key, method=method, active_risk=p))
        intervals.append(dict(setting=key, **empirical_interval(source, (c, n), m)))
    write("forecasts.csv", predictions)
    write("empirical_intervals.csv", intervals)


def observed_effect(a, m, c, n):
    active, control = a / m, c / n
    al, au = binomtest(a, m).proportion_ci(method="wilson")
    cl, cu = binomtest(c, n).proportion_ci(method="wilson")
    rd = active - control
    return dict(
        difference=rd,
        lower95=rd - math.hypot(active - al, cu - control),
        upper95=rd + math.hypot(au - active, control - cl),
    )


def brier(p, q):
    return q * (1 - p) ** 2 + (1 - q) * p * p


def score():
    settings, counts = local_counts()
    target_rows = read("active_outcomes.csv")
    active = {r["setting"]: int(r["active_events"]) for r in target_rows}
    if set(active) != set(counts) or len(active) != len(target_rows):
        raise ValueError("Target outcomes must cover each setting once")
    frozen = {key: {} for key in counts}
    for row in read("forecasts.csv"):
        frozen[row["setting"]][row["method"]] = float(row["active_risk"])
    results, comparisons, effects = [], [], []
    for row in settings:
        key = row["setting"]
        c, n, m = counts[key]
        a = active[key]
        q = a / m
        ci = binomtest(a, m).proportion_ci(method="exact")
        effects.append(
            dict(
                setting=key,
                role=row["role"],
                active_events=a,
                active_n=m,
                control_events=c,
                control_n=n,
                **observed_effect(a, m, c, n),
            )
        )
        model = frozen[key][PRIMARY]
        for method, p in frozen[key].items():
            loss = brier(p, q)
            results.append(
                dict(
                    setting=key,
                    method=method,
                    absolute_risk_error=abs(p - q),
                    brier=loss,
                )
            )
            if method != PRIMARY:
                ends = sorted((model - p) * (model + p - 2 * t) for t in ci)
                comparisons.append(
                    dict(
                        setting=key,
                        reference=method,
                        brier_difference=brier(model, q) - loss,
                        lower95=ends[0],
                        upper95=ends[1],
                    )
                )
    primary = next(r["setting"] for r in settings if r["role"] == "primary")
    passed = {
        r["reference"]: r["upper95"] < 0
        for r in comparisons
        if r["setting"] == primary and r["reference"] in REFERENCE
    }
    if set(passed) != set(REFERENCE):
        raise ValueError("Missing prespecified comparison")
    write("external_scores.csv", results)
    write("paired_brier.csv", comparisons)
    write("observed_effects.csv", effects)
    (ROOT / "decision.json").write_text(
        json.dumps(
            dict(
                setting=primary,
                model=PRIMARY,
                passes_against=passed,
                predictive_advantage=all(passed.values()),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    if parser.parse_args().stage == "freeze":
        freeze()
    else:
        score()
