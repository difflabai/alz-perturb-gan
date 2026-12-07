"""Evaluate how local randomized outcomes update forecasts for separate participants."""

import argparse
import math
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from agitation_tolerability.transfer import predictive_interval
from clinical_events.evaluate import ARMS, read, rendered, table
from treatment_forecasts.evaluate import PROCESS_OUTCOME, weights

PANEL = HERE.parent / "treatment_forecasts"
LANDMARKS = (5, 10, 25, 50, 100, 200)
ANCHORS = ("trial frequencies", "ParticleGAN")
STRENGTHS = (0, 5, 20, 80, 320, math.inf)


@cache
def draw_probabilities(events, total, size):
    """Probability of each supported event count in a simple random sample."""
    if not 0 <= events <= total or not 0 < size <= total:
        raise ValueError("Invalid sampling counts")
    denominator = math.comb(total, size)
    counts = range(max(0, size - (total - events)), min(size, events) + 1)
    return [
        (x, math.comb(events, x) * math.comb(total - events, size - x) / denominator)
        for x in counts
    ]


@dataclass(frozen=True)
class ArmScore:
    prediction: float
    observed: float
    error_variance: float
    brier: float


@cache
def arm_score(events, total, size, history, strength, external_risk):
    """Use only the pilot to forecast a distinct group in the same or another trial."""
    if external_risk is None and size >= total:
        raise ValueError("No participants left to evaluate")
    mean_q = mean_y = squared_error = brier = 0.0
    for x, probability in draw_probabilities(events, total, size):
        q = (
            history
            if math.isinf(strength)
            else (x + strength * history) / (size + strength)
        )
        y = (events - x) / (total - size) if external_risk is None else external_risk
        mean_q += probability * q
        mean_y += probability * y
        squared_error += probability * (q - y) ** 2
        brier += probability * (y * (1 - q) ** 2 + (1 - y) * q * q)
    return ArmScore(
        mean_q, mean_y, max(0, squared_error - (mean_q - mean_y) ** 2), brier
    )


@dataclass(frozen=True)
class TrialScore:
    prediction: float
    observed: float
    mse: float
    brier: float


def score(row, sizes, anchor, strength, external=None):
    scores = []
    for arm, size in zip(ARMS, sizes, strict=True):
        e, n = (int(row[f"target_{arm}_{field}"]) for field in ("events", "n"))
        if anchor == "trial frequencies":
            history = int(row[f"source_{arm}_events"]) / int(row[f"source_{arm}_n"])
        elif anchor == "ParticleGAN":
            history = float(row["primary_positive_" + arm])
        else:
            history = float(row["primary_continuous_" + arm])
        target = (
            None
            if external is None
            else int(external[arm + "_events"]) / int(external[arm + "_n"])
        )
        scores.append(arm_score(e, n, size, history, strength, target))
    active, control = scores
    pred = active.prediction - control.prediction
    observed = active.observed - control.observed
    # Pilot samples in the two randomized arms are drawn independently.
    mse = (pred - observed) ** 2 + active.error_variance + control.error_variance
    return TrialScore(pred, observed, mse, (active.brier + control.brier) / 2)


def methods(strengths):
    yield "local only", ANCHORS[0], 0
    for anchor in ANCHORS:
        yield anchor + " only", anchor, math.inf
        yield anchor + " fixed 20", anchor, 20
        yield anchor + " learned weight", anchor, strengths[anchor]
    yield "ParticleGAN continuous only", "continuous", math.inf


def learn(training):
    learned = {}
    losses = []
    w = weights(training)
    for anchor in ANCHORS:
        scores = []
        for strength in STRENGTHS:
            mse = sum(
                v * score(r, (25, 25), anchor, strength).mse
                for r, v in zip(training, w, strict=True)
            )
            scores.append((mse, strength))
        chosen = min(scores)[1]
        learned[anchor] = chosen
        losses.extend(
            [anchor, strength, 100 * math.sqrt(value), strength == chosen]
            for value, strength in scores
        )
    return learned, losses


def available(row, size):
    return min(int(row[f"target_{a}_n"]) for a in ARMS) > size


def weight_name(value):
    return "history only" if math.isinf(value) else int(value)


def checks(panel):
    rows = []
    for r in panel:
        for m in LANDMARKS:
            if not available(r, m):
                continue
            for a in ARMS:
                n, e = int(r[f"target_{a}_n"]), int(r[f"target_{a}_events"])
                se, sn = int(r[f"source_{a}_events"]), int(r[f"source_{a}_n"])
                _, high = predictive_interval(se, sn, m, 0.5, tail=0.025)
                draws = draw_probabilities(e, n, m)
                zero = sum(p for x, p in draws if x == 0)
                above = sum(p for x, p in draws if x > high)
                rows.append(
                    [
                        r["comparison"],
                        a,
                        m,
                        se,
                        sn,
                        e,
                        n,
                        high,
                        *rendered([zero, above]),
                    ]
                )
    return rows


def analyze(panel, application_rows):
    fitted = []
    curves = []
    aggregates = []
    crossings = []
    independent = []
    for label, cohort in (
        ("full panel", panel),
        (
            "without treatment starts",
            [r for r in panel if r["comparison"] != PROCESS_OUTCOME],
        ),
    ):
        disease_names = sorted({r["disease"] for r in cohort})
        learned = {}
        for held in disease_names:
            training = [r for r in cohort if r["disease"] != held]
            learned[held], losses = learn(training)
            for anchor, w, rmse, selected in losses:
                fitted.append(
                    [
                        label,
                        held,
                        anchor,
                        weight_name(w),
                        *rendered([rmse]),
                        int(selected),
                    ]
                )
        for m in LANDMARKS:
            eligible = [r for r in cohort if available(r, m)]
            # Cache held-out forecasts here so aggregates and individual tables use identical scores.
            results = {}
            for r in eligible:
                for method, anchor, w in methods(learned[r["disease"]]):
                    value = score(r, (m, m), anchor, w)
                    results[r["comparison"], method] = value
                    curves.append(
                        [
                            label,
                            r["disease"],
                            r["comparison"],
                            m,
                            method,
                            weight_name(w),
                            *rendered(
                                [
                                    100 * value.prediction,
                                    100 * value.observed,
                                    100 * math.sqrt(value.mse),
                                    value.brier,
                                ]
                            ),
                        ]
                    )
            for restriction in ("available", "also eligible at 100"):
                if restriction == "also eligible at 100" and m > 100:
                    continue
                base = (
                    eligible
                    if restriction == "available"
                    else [r for r in eligible if available(r, 100)]
                )
                for disease in [*disease_names, "all"]:
                    rows = [
                        r for r in base if disease == "all" or r["disease"] == disease
                    ]
                    if not rows:
                        continue
                    wt = weights(rows)
                    for method, _, _ in methods(learned[rows[0]["disease"]]):
                        selected = [results[r["comparison"], method] for r in rows]
                        mse = sum(w * q.mse for w, q in zip(wt, selected, strict=True))
                        brier = sum(
                            w * q.brier for w, q in zip(wt, selected, strict=True)
                        )
                        aggregates.append(
                            [
                                label,
                                restriction,
                                disease,
                                m,
                                len(rows),
                                len(
                                    {
                                        (r["disease"], r["development_family"])
                                        for r in rows
                                    }
                                ),
                                method,
                                *rendered([100 * math.sqrt(mse), brier]),
                            ]
                        )
        if label != "full panel":
            continue
        for r in cohort:
            sizes = [m for m in LANDMARKS if available(r, m)]
            better = [
                m
                for m in sizes
                if score(r, (m, m), ANCHORS[0], 0).mse
                < score(r, (m, m), ANCHORS[0], math.inf).mse
            ]
            crossings.append(
                [
                    r["disease"],
                    r["comparison"],
                    max(sizes),
                    min(better) if better else "none",
                ]
            )
        for a in application_rows:
            r = next(
                row for row in cohort if row["comparison"] == a["matched_comparison"]
            )
            for size_label, sizes in (
                ("25 per arm", (25, 25)),
                (
                    "full calibration arms",
                    tuple(int(r[f"target_{arm}_n"]) for arm in ARMS),
                ),
            ):
                for method, anchor, w in methods(learned[r["disease"]]):
                    value = score(r, sizes, anchor, w, external=a)
                    independent.append(
                        [
                            a["study"],
                            r["comparison"],
                            size_label,
                            *sizes,
                            method,
                            weight_name(w),
                            *rendered(
                                [
                                    100 * value.prediction,
                                    100 * value.observed,
                                    100 * math.sqrt(value.mse),
                                    value.brier,
                                ]
                            ),
                        ]
                    )
    return fitted, curves, aggregates, crossings, independent


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    panel = [r for r in read(PANEL / "panel.csv") if r["role"] == "primary"]
    if any(not available(r, 25) for r in panel):
        raise ValueError("Insufficient participants at the primary landmark")
    outputs = analyze(panel, read(PANEL / "applications.csv"))
    specs = [
        (
            "weights.csv",
            "analysis,held_out,anchor,prior_weight,training_rmse_pp,selected",
        ),
        (
            "trial_curves.csv",
            "analysis,disease,comparison,local_n_per_arm,method,prior_weight,expected_prediction_pp,expected_observed_pp,contrast_rmse_pp,brier",
        ),
        (
            "accuracy.csv",
            "analysis,panel,disease,local_n_per_arm,comparisons,source_families,method,contrast_rmse_pp,brier",
        ),
        (
            "crossings.csv",
            "disease,comparison,largest_evaluated_n_per_arm,first_local_win_n_per_arm",
        ),
        (
            "separate_trials.csv",
            "trial,calibration_source,pilot,pilot_active_n,pilot_control_n,method,prior_weight,expected_prediction_pp,observed_pp,contrast_rmse_pp,brier",
        ),
    ]
    for (name, header), rows in zip(specs, outputs, strict=True):
        table(HERE / name, header.split(","), rows, args.write)
    table(
        HERE / "alerts.csv",
        [
            "comparison",
            "arm",
            "local_n",
            "source_events",
            "source_n",
            "target_events",
            "target_n",
            "predictive_upper_count",
            "probability_zero",
            "probability_above_upper",
        ],
        checks(panel),
        args.write,
    )


if __name__ == "__main__":
    main()
