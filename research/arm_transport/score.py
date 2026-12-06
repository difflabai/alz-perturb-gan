"""Freeze source-only forecasts and evaluate them on an independent two-arm trial."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
ARMS = ("active", "control")


def read(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (ROOT / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def arm_counts(name):
    rows = read(name)
    if [r["arm"] for r in rows] != list(ARMS):
        raise ValueError(f"{name} requires exactly the active and control arms")
    counts = [(int(r["events"]), int(r["total"])) for r in rows]
    if any(n <= 0 or not 0 <= k <= n for k, n in counts):
        raise ValueError(f"Invalid binomial counts in {name}")
    return counts


def forecast_row(method, pair):
    active, control = pair
    return dict(
        method=method, active=active, control=control, difference=active - control
    )


def freeze():
    from train import FORMULATION, fit

    source = arm_counts("source.csv")
    empirical = [k / n for k, n in source]
    seed_rows, forecasts = [], []
    for variant in FORMULATION["variants"]:
        by_fit = {"joint": [], "separate": []}
        for seed in FORMULATION["seeds"]:
            joint = fit("joint", variant, seed, True)
            separate = {
                **fit("active", variant, seed, True),
                **fit("control", variant, seed, True),
            }
            for approach, model in [("joint", joint), ("separate", separate)]:
                by_arm = {arm: p for (_, arm), p in model.items()}
                pair = [by_arm[arm] for arm in ARMS]
                by_fit[approach].append(pair)
                seed_rows.append(
                    dict(seed=seed, **forecast_row(f"{approach}_{variant}", pair))
                )
        for approach, pairs in by_fit.items():
            forecasts.append(
                forecast_row(
                    f"{approach}_{variant}", map(mean, zip(*pairs, strict=True))
                )
            )
    pooled = sum(k for k, n in source) / sum(n for k, n in source)
    forecasts += [
        forecast_row("empirical", empirical),
        forecast_row("jeffreys", [(k + 0.5) / (n + 1) for k, n in source]),
        forecast_row("pooled", [pooled, pooled]),
    ]
    for row in forecasts:
        row["source_mean_absolute_arm_error"] = mean(
            abs(row[arm] - p) for arm, p in zip(ARMS, empirical)
        )
    write("seed_forecasts.csv", seed_rows)
    write("forecasts.csv", forecasts)


def brier(pair, observed):
    return mean(
        q * (1 - p) ** 2 + (1 - q) * p**2 for p, q in zip(pair, observed, strict=True)
    )


def paired_bounds(pair, ref, limits):
    """Over the joint confidence rectangle, take extrema of the affine loss difference."""
    lower, upper = 0.0, 0.0
    for p, r, (lo, hi) in zip(pair, ref, limits, strict=True):
        # Half of the per-arm loss difference for equally weighted arms.
        constant = (p * p - r * r) / 2
        ends = [(r - p) * q for q in (lo, hi)]
        lower += constant + min(ends)
        upper += constant + max(ends)
    return lower, upper


def score():
    counts = arm_counts("target.csv")
    observed = [k / n for k, n in counts]
    limits = [
        binomtest(k, n).proportion_ci(confidence_level=0.975, method="exact")
        for k, n in counts
    ]
    primary = {
        row["method"]: [float(row[a]) for a in ARMS] for row in read("forecasts.csv")
    }
    scenarios = {"original": primary}
    horizon = ROOT / "horizon_sensitivity.json"
    if horizon.exists():
        spec = json.loads(horizon.read_text())
        exponent = spec["target_months"] / spec["source_months"]
        adjusted = {
            method: [1 - (1 - p) ** exponent for p in pair]
            for method, pair in primary.items()
        }
        adjusted["reported_time_matched"] = [spec["reported_risk"][a] for a in ARMS]
        scenarios["time_matched"] = adjusted
    scores, comparisons = [], []
    for scenario, methods in scenarios.items():
        results = {}
        for method, pair in methods.items():
            row = forecast_row(method, pair)
            row["rd_absolute_error"] = abs(
                row["difference"] - (observed[0] - observed[1])
            )
            row["brier"] = brier(pair, observed)
            results[method] = row
            scores.append(dict(scenario=scenario, **row))
        for variant in ("primary", "challenger"):
            method = "separate_" + variant
            for ref in methods:
                if ref == method:
                    continue
                lo, hi = paired_bounds(methods[method], methods[ref], limits)
                delta = results[method]["brier"] - results[ref]["brier"]
                rd_delta = (
                    results[method]["rd_absolute_error"]
                    - results[ref]["rd_absolute_error"]
                )
                comparisons.append(
                    dict(
                        scenario=scenario,
                        method=method,
                        reference=ref,
                        rd_error_difference=rd_delta,
                        brier_difference=delta,
                        lower95=lo,
                        upper95=hi,
                        passes=delta < 0 and rd_delta < 0 and hi < 0,
                    )
                )
    relevant = [
        r
        for r in comparisons
        if r["scenario"] == "original"
        and r["method"] == "separate_primary"
        and r["reference"] in ("empirical", "joint_primary")
    ]
    assert len(relevant) == 2
    decision = dict(
        primary="separate_primary",
        target_active=observed[0],
        target_control=observed[1],
        target_difference=observed[0] - observed[1],
        passes_against={r["reference"]: r["passes"] for r in relevant},
        predictive_advantage=all(r["passes"] for r in relevant),
    )
    write("external_scores.csv", scores)
    write("comparisons.csv", comparisons)
    (ROOT / "decision.json").write_text(
        json.dumps(decision, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    if parser.parse_args().stage == "freeze":
        freeze()
    else:
        score()
