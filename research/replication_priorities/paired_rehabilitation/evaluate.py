"""Summarize randomized paired responses and score forecasts on distinct participants."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import ARMS, effect, read, table


def formatted(values):
    return [f"{x:.10f}" for x in values]


def clinical_results():
    patterns = defaultdict(Counter)
    for r in read(HERE / "patterns.csv"):
        patterns[r["endpoint"], r["arm"]][r["first"], r["second"]] += int(r["people"])
    arm_rows = []
    contrasts = []
    for label in sorted({label for label, _ in patterns}):
        arm_values = []
        for arm in ARMS:
            counts = patterns[label, arm]
            n = counts.total()
            joint = counts["yes", "yes"]
            failed = sum(v for pair, v in counts.items() if "no" in pair)
            unknown = n - joint - failed
            paired = sum(v for pair, v in counts.items() if "unknown" not in pair)
            first = sum(v for (a, _), v in counts.items() if a == "yes")
            second = sum(v for (_, b), v in counts.items() if b == "yes")
            arm_rows.append(
                [label, arm, n, first, second, paired, joint, failed, unknown]
            )
            arm_values.append((joint, n, unknown))
        (a, n, u), (c, m, v) = arm_values
        diff = a / n - c / m
        lower, upper = effect(a, n, c, m)
        contrasts.append(
            [
                label,
                *formatted(
                    [100 * x for x in (diff, lower, upper, diff - v / m, diff + u / n)]
                ),
            ]
        )
    return arm_rows, contrasts


def profile(r):
    return r["arm"] + "_" + r["stratum"]


def read_models(folder, expected):
    seeds = []
    for seed in (22, 251):
        rows = read(folder / f"primary_{seed}.csv")
        q = {r["profile"]: float(r["positive"]) for r in rows}
        if (
            len(rows) != len(expected)
            or q.keys() != expected
            or not all(0 <= v <= 1 for v in q.values())
        ):
            raise ValueError(
                "Model probabilities or profile labels differ from training cells"
            )
        seeds.append(q)
    return {k: mean(s[k] for s in seeds) for k in expected}


def jeffreys(e, n):
    return (e + 0.5) / (n + 1)


BASELINES = ("arm only", "cell joint frequency", "product of cell frequencies")
MODELS = ("joint ParticleGAN", "product of ParticleGAN margins")


def predictions(training, fold, first_study):
    expected = {profile(r) for r in training}
    first = read_models(first_study / f"fold{fold}", expected)
    second = read_models(HERE / f"fold{fold}" / "second", expected)
    both = read_models(HERE / f"fold{fold}" / "both", expected)
    results = {}
    for arm in ARMS:
        rows = [r for r in training if r["arm"] == arm]
        arm_risk = jeffreys(
            sum(int(r["both"]) for r in rows), sum(int(r["n"]) for r in rows)
        )
        for r in rows:
            label = profile(r)
            n = int(r["n"])
            qs = [
                arm_risk,
                jeffreys(int(r["both"]), n),
                jeffreys(int(r["first"]), n) * jeffreys(int(r["second"]), n),
                both[label],
                first[label] * second[label],
            ]
            results[label] = dict(zip((*BASELINES, *MODELS), qs, strict=True))
    return results


def summarize(predicted_cells):
    totals = {arm: [0, 0, 0.0] for arm in ARMS}
    loss = 0.0
    for arm, n, e, p in predicted_cells:
        totals[arm][0] += n
        totals[arm][1] += e
        totals[arm][2] += n * p
        loss += e * (1 - p) ** 2 + (n - e) * p**2
    (n, a, p), (m, c, q) = (totals[arm] for arm in ARMS)
    return n + m, loss / (n + m), 100 * (p / n - q / m), 100 * (a / n - c / m)


def score(first_study):
    cells = read(HERE / "cells.csv")
    scored = defaultdict(list)
    predictions_table = []
    for train in (0, 1):
        training = [r for r in cells if int(r["fold"]) == train]
        rates = predictions(training, train, first_study)
        test = 1 - train
        for r in (r for r in cells if int(r["fold"]) == test):
            n, e = int(r["n"]), int(r["both"])
            for method, p in rates[profile(r)].items():
                row = r["arm"], n, e, p
                scored[test, method].append(row)
                scored["combined", method].append(row)
                predictions_table.append(
                    [train, test, r["arm"], r["stratum"], method, n, e, *formatted([p])]
                )
    scores = []
    losses = {}
    for test in (0, 1, "combined"):
        for method in (*BASELINES, *MODELS):
            n, loss, guess, observed = summarize(scored[test, method])
            scores.append(
                [test, method, n, *formatted((loss, guess, observed, guess - observed))]
            )
            losses[test, method] = loss
    decisions = [
        [
            m,
            int(
                all(losses[t, m] < min(losses[t, b] for b in BASELINES) for t in (0, 1))
            ),
        ]
        for m in MODELS
    ]
    return predictions_table, scores, decisions


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument(
        "--first-study",
        type=Path,
        required=True,
        help="Previously fitted first component in the same participant folds",
    )
    args = cli.parse_args()
    arms, contrasts = clinical_results()
    pred, scores, decisions = score(args.first_study)
    outputs = [
        (
            "endpoints.csv",
            "endpoint,arm,randomized_or_subgroup_n,documented_first,documented_second,both_assessed,documented_both,known_joint_failure,indeterminate",
            arms,
        ),
        (
            "differences.csv",
            "endpoint,documented_difference_pp,lower95_pp,upper95_pp,missing_lower_pp,missing_upper_pp",
            contrasts,
        ),
        (
            "predictions.csv",
            "training_fold,test_fold,arm,stratum,method,people,joint_responses,predicted_probability",
            pred,
        ),
        (
            "accuracy.csv",
            "test_fold,method,people,brier,predicted_difference_pp,observed_difference_pp,error_pp",
            scores,
        ),
        ("model_comparison.csv", "method,beats_all_baselines_in_both_folds", decisions),
    ]
    for name, header, rows in outputs:
        table(HERE / name, header.split(","), rows, args.write)


if __name__ == "__main__":
    main()
