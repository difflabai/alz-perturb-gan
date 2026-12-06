"""Forecast first recorded events from a source trial and evaluate the reserved observations."""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent


def read(name, *, study=ROOT):
    with (study / name).open() as f:
        return list(csv.DictReader(f))


def write(name, rows, *, study=ROOT):
    with (study / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def risk_over_time(risk, duration_ratio):
    return 1 - (1 - risk) ** duration_ratio


def design(*, study=ROOT):
    spec = json.loads((study / "design.json").read_text())
    arms = [spec["active"], spec["comparator"]]
    rows = read("source.csv", study=study)
    if [row["arm"] for row in rows] != arms:
        raise ValueError("Source arms differ from the specified comparison")
    counts = {r["arm"]: (int(r["events"]), int(r["total"])) for r in rows}
    return spec, arms, counts


def freeze(*, study=ROOT):
    from train import FORMULATION, model_risks

    spec, arms, counts = design(study=study)
    seeds = []
    estimates = {}
    for variant in FORMULATION["variants"]:
        repeated = []
        for seed in FORMULATION["seeds"]:
            fitted = model_risks(variant, seed, True, study=study)
            repeated.append(fitted)
            for arm in arms:
                seeds.append(
                    dict(variant=variant, seed=seed, arm=arm, source_risk=fitted[arm])
                )
        estimates[variant] = {
            arm: statistics.mean(x[arm] for x in repeated) for arm in arms
        }
    empirical = {arm: k / n for arm, (k, n) in counts.items()}
    pooled = sum(k for k, n in counts.values()) / sum(n for k, n in counts.values())
    estimates.update(
        empirical=empirical,
        jeffreys={a: (k + 0.5) / (n + 1) for a, (k, n) in counts.items()},
        pooled={a: pooled for a in arms},
        carry_forward=empirical,
    )
    rows = []
    for scenario in spec["evaluations"]:
        same = scenario["cohort"] == "same_cohort"
        ratio = scenario["duration"] / spec["source_duration"] - int(same)
        if ratio <= 0 or scenario["cohort"] not in ("same_cohort", "external"):
            raise ValueError("Invalid forecast duration or cohort")
        for model, values in estimates.items():
            for arm in arms:
                if model == "carry_forward":
                    forecast = 0.0 if same else values[arm]
                else:
                    forecast = risk_over_time(values[arm], ratio)
                early = empirical[arm] if same else 0.0
                rows.append(
                    dict(
                        setting=scenario["setting"],
                        model=model,
                        arm=arm,
                        interval_probability=forecast,
                        cumulative_probability=early + (1 - early) * forecast,
                    )
                )
    write("seed_risks.csv", seeds, study=study)
    write("frozen.csv", rows, study=study)


def evaluate(*, study=ROOT):
    sys.path.insert(0, str(ROOT.parent / "arm_transport"))
    from score import brier, paired_bounds

    sys.path.insert(0, str(ROOT.parent / "local_risk"))
    from calibrate import observed_effect

    spec, arms, source = design(study=study)
    target_rows = read("evaluation.csv", study=study)
    target = {
        (r["setting"], r["arm"]): (int(r["events"]), int(r["total"]))
        for r in target_rows
    }
    expected = {(s["setting"], arm) for s in spec["evaluations"] for arm in arms}
    if set(target) != expected or len(target) != len(target_rows):
        raise ValueError("Target must have exactly one row per evaluation arm")
    frozen = read("frozen.csv", study=study)
    metrics, comparisons, effects = [], [], []
    for setting in spec["evaluations"]:
        key = setting["setting"]
        interval = []
        cumulative = [target[key, a] for a in arms]
        for arm, (k, n) in zip(arms, cumulative, strict=True):
            early_k, early_n = source[arm]
            if setting["cohort"] == "same_cohort":
                if n != early_n or k < early_k:
                    raise ValueError(
                        "Incompatible cumulative counts for repeated observations"
                    )
                k, n = k - early_k, n - early_k
            if n <= 0 or not 0 <= k <= n:
                raise ValueError("Invalid outcome counts")
            interval.append((k, n))
        observed = [k / n for k, n in interval]
        pair = observed_effect(*cumulative[0], *cumulative[1])
        effects.append(
            dict(
                setting=key,
                active_events=cumulative[0][0],
                active_n=cumulative[0][1],
                control_events=cumulative[1][0],
                control_n=cumulative[1][1],
                active_interval_events=interval[0][0],
                active_interval_n=interval[0][1],
                control_interval_events=interval[1][0],
                control_interval_n=interval[1][1],
                **pair,
            )
        )
        limits = [
            binomtest(k, n).proportion_ci(confidence_level=0.975, method="exact")
            for k, n in interval
        ]
        prediction = {}
        for row in frozen:
            if row["setting"] == key:
                prediction.setdefault(row["model"], {})[row["arm"]] = row
        forecasts = {
            model: [float(group[a]["interval_probability"]) for a in arms]
            for model, group in prediction.items()
        }
        for name, probs in forecasts.items():
            rows = prediction[name]
            predicted_effect = float(rows[arms[0]]["cumulative_probability"]) - float(
                rows[arms[1]]["cumulative_probability"]
            )
            metrics.append(
                dict(
                    setting=key,
                    model=name,
                    mean_brier=brier(probs, observed),
                    mean_interval_absolute_error=statistics.mean(
                        abs(p - q) for p, q in zip(probs, observed)
                    ),
                    cumulative_difference=predicted_effect,
                    cumulative_difference_error=abs(
                        predicted_effect - pair["difference"]
                    ),
                )
            )
            if name != "primary":
                pg = forecasts["primary"]
                lo, hi = paired_bounds(pg, probs, limits)
                comparisons.append(
                    dict(
                        setting=key,
                        reference=name,
                        brier_difference=brier(pg, observed) - brier(probs, observed),
                        lower95=lo,
                        upper95=hi,
                    )
                )
    primary = next(s["setting"] for s in spec["evaluations"] if s["role"] == "primary")
    passed = {
        r["reference"]: r["upper95"] < 0
        for r in comparisons
        if r["setting"] == primary and r["reference"] in ("empirical", "carry_forward")
    }
    if set(passed) != {"empirical", "carry_forward"}:
        raise ValueError("Missing comparison")
    write("metrics.csv", metrics, study=study)
    write("comparisons.csv", comparisons, study=study)
    write("effects.csv", effects, study=study)
    (study / "decision.json").write_text(
        json.dumps(
            dict(
                primary_setting=primary,
                passes_against=passed,
                predictive_advantage=all(passed.values()),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    if parser.parse_args().stage == "freeze":
        freeze()
    else:
        evaluate()
