"""Evaluate out-of-fold probabilities for a second, participant-linked goal."""

import argparse
import csv
import hashlib
import json
from math import hypot
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parent
TRIAL = json.loads((ROOT.parent / "trial.json").read_text())
LIMIT = TRIAL["limit"]
GRID = np.linspace(-1, 1, LIMIT + 1)
SPEC = ROOT.parents[1] / "replication_priorities" / "inputs" / "formulation.json"


def read_counts():
    rows = []
    with (ROOT / "paired_counts.csv").open() as stream:
        for row in csv.DictReader(stream):
            rows.extend(
                [
                    (
                        int(row["fold"]),
                        int(row["arm"]),
                        row["status"],
                        int(row["low"]),
                        int(row["goal"]),
                        bool(int(row["uncertain_success"])),
                    )
                ]
                * int(row["count"])
            )
    if [sum(row[1] == arm for row in rows) for arm in (0, 1)] != TRIAL["n"]:
        raise ValueError("Unexpected randomized denominator")
    return rows


def fit_link(train):
    paired = [
        (GRID[tick], goal)
        for _, _, status, tick, goal, _ in train
        if status == "score" and goal >= 0
    ]
    if len(paired) < 2:
        raise ValueError("Insufficient goal and score pairs")
    # A center observation with fractional response 0.5 represents both half-counts.
    score, goal = np.asarray([*paired, (0, 0.5)]).T
    design = np.column_stack((np.ones_like(score), score))
    penalty = np.diag([0.0, 1.0])
    beta = np.zeros(2)
    for _ in range(80):
        prob = 1 / (1 + np.exp(-(design @ beta)))
        gradient = design.T @ (prob - goal) + penalty @ beta
        if max(abs(gradient)) < 1e-10:
            break
        curvature = design.T @ (design * (prob * (1 - prob))[:, None]) + penalty
        beta -= np.linalg.solve(curvature, gradient)
    else:
        raise ValueError("Outcome calibration did not converge")
    return beta, 1 / (1 + np.exp(-(beta[0] + beta[1] * GRID)))


def rates(rows):
    totals, successes = np.zeros(2, dtype=int), np.zeros(2, dtype=int)
    for _, arm, _, _, goal, _ in rows:
        if goal >= 0:
            totals[arm] += 1
            successes[arm] += goal
    if min(totals) == 0:
        raise ValueError("Both arms require known goals")
    return totals, successes


def forecasts(train, heldout):
    beta, linked = fit_link(train)
    totals, successes = rates(train)
    by_arm = successes / totals
    pooled = np.repeat(successes.sum() / totals.sum(), 2)
    result = {
        "direct": by_arm,
        "pooled": pooled,
        "half_shrinkage": (by_arm + pooled) / 2,
    }
    hist = np.zeros((2, LIMIT + 1), dtype=int)
    deaths = np.zeros(2, dtype=int)
    for _, arm, status, tick, _, _ in train:
        if status == "score":
            hist[arm, tick] += 1
        if status == "death":
            deaths[arm] += 1
    living = hist.sum(axis=1)
    survival = living / (living + deaths)
    result["empirical_link"] = (hist @ linked) / (living + deaths)
    spec = json.loads(SPEC.read_text())
    for setting in ("primary", "challenger"):
        per_seed = []
        for seed in spec["seeds"]:
            fit = json.loads(
                (
                    ROOT.parent / "fits" / f"fold{heldout}-{setting}-{seed}.json"
                ).read_text()
            )
            if (
                (fit["heldout"], fit["seed"], fit["setting"])
                != (heldout, seed, setting)
                or fit["training_living_counts"] != living.tolist()
                or fit["formulation_sha256"]
                != hashlib.sha256(SPEC.read_bytes()).hexdigest()
                or fit["cohort_sha256"]
                != hashlib.sha256((ROOT.parent / "cohort.csv").read_bytes()).hexdigest()
            ):
                raise ValueError("Archived fit provenance or fold differs")
            draws = np.asarray(fit["living_histograms"])
            if (
                draws.shape != hist.shape
                or np.any(draws < 0)
                or not np.all(draws.sum(axis=1) == 4096)
            ):
                raise ValueError("Invalid draw histogram")
            per_seed.append(survival * (draws @ linked) / 4096)
        result[setting] = np.mean(per_seed, axis=0)
    return beta, result


def newcombe(successes, totals):
    p = successes / totals
    z = NormalDist().inv_cdf(0.975)
    denominator = 1 + z * z / totals
    center = (p + z * z / (2 * totals)) / denominator
    half = z * np.sqrt(p * (1 - p) / totals + z * z / (4 * totals**2)) / denominator
    lo, hi = center - half, center + half
    diff = p[1] - p[0]
    return [
        diff - hypot(p[1] - lo[1], hi[0] - p[0]),
        diff + hypot(hi[1] - p[1], p[0] - lo[0]),
    ]


def describe(rows):
    totals, successes = rates(rows)
    n = np.asarray(TRIAL["n"])
    unresolved = n - totals - np.asarray(TRIAL["unlinked_deaths"])
    flagged = np.asarray(
        [
            sum(uncertain for _, j, _, _, _, uncertain in rows if j == arm)
            for arm in (0, 1)
        ]
    )
    if np.any(unresolved < 0) or np.any(flagged > successes):
        raise ValueError("Invalid bounds for unascertained goals")
    low, high = successes / n, (successes + unresolved) / n

    def bounds(lower):
        return [lower[1] - high[0], high[1] - lower[0]]

    return {
        "successes": successes.tolist(),
        "individually_known": totals.tolist(),
        "randomized": n.tolist(),
        "unlinked_deaths": TRIAL["unlinked_deaths"],
        "arm_bounds": np.column_stack((low, high)).tolist(),
        "difference": float(np.diff(successes / totals)[0]),
        "newcombe_95": newcombe(successes, totals),
        "full_difference_bounds": bounds(low),
        "uncertain_successes": flagged.tolist(),
        "sensitivity_difference_bounds": bounds((successes - flagged) / n),
    }


def evaluate():
    rows = read_counts()
    folds = []
    scores = {}
    for heldout in (0, 1):
        train = [row for row in rows if row[0] == 1 - heldout]
        test = [row for row in rows if row[0] == heldout]
        beta, pred = forecasts(train, heldout)
        totals, successes = rates(test)
        observed = float(np.diff(successes / totals)[0])
        for name, prob in pred.items():
            squared = successes * (1 - prob) ** 2 + (totals - successes) * prob**2
            if name not in scores:
                scores[name] = {"sum_squared": 0.0, "absolute_errors": []}
            scores[name]["sum_squared"] += float(squared.sum())
            scores[name]["absolute_errors"].append(
                abs(float(prob[1] - prob[0]) - observed)
            )
        folds.append(
            {
                "heldout": heldout,
                "known": totals.tolist(),
                "successes": successes.tolist(),
                "paired_training": sum(
                    row[2] == "score" and row[4] >= 0 for row in train
                ),
                "link_coefficients": beta.tolist(),
                "observed_difference": observed,
                "predictions": {k: v.tolist() for k, v in pred.items()},
            }
        )
    tested = sum(sum(f["known"]) for f in folds)
    performance = {
        k: {
            "brier": v["sum_squared"] / tested,
            "contrast_mae": float(np.mean(v["absolute_errors"])),
        }
        for k, v in scores.items()
    }
    passes = all(
        performance["primary"][m] + 1e-12 < performance[k][m]
        for k in ("direct", "pooled", "half_shrinkage", "empirical_link")
        for m in ("brier", "contrast_mae")
    )
    return {
        "arms": ["control", "intervention"],
        "outcome": describe(rows),
        "folds": folds,
        "performance": performance,
        "advance_forecast": passes,
    }


def round_floats(value):
    if isinstance(value, dict):
        return {k: round_floats(v) for k, v in value.items()}
    if isinstance(value, list):
        return [round_floats(v) for v in value]
    return round(value, 12) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    content = json.dumps(round_floats(evaluate()), indent=2) + "\n"
    path = ROOT / "results.json"
    if args.write:
        path.write_text(content)
    elif content != path.read_text():
        raise ValueError("Goal evaluation differs from the archive")
