"""Evaluate randomized comparisons and learner performance from aggregate counts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TRIAL = json.loads((ROOT / "trial.json").read_text())
DEAD = -100
GRID = np.r_[DEAD, np.arange(TRIAL["limit"] + 1)]
DIFF = GRID[:, None] - GRID[None, :]
PAIR = (DIFF >= TRIAL["margin"]).astype(int) - (DIFF <= -TRIAL["margin"]).astype(int)


def arms():
    groups = [[], []]
    with (ROOT / "cohort.csv").open() as stream:
        for row in csv.DictReader(stream):
            record = (
                int(row["fold"]),
                row["status"],
                int(row["low"]),
                int(row["high"]),
            )
            groups[int(row["arm"])].extend([record] * int(row["count"]))
    if [len(group) for group in groups] != TRIAL["n"]:
        raise ValueError("Randomized denominators changed")
    return groups


def ranked_intervals(group, unlinked_deaths):
    pairs = [(low, high) for _, _, low, high in group]
    for _ in range(unlinked_deaths):
        pairs.remove((DEAD, TRIAL["limit"]))
        pairs.append((DEAD, DEAD))
    return np.asarray(pairs, dtype=int)


def histogram(group, fold=None):
    return np.asarray(
        [
            sum(
                1
                for f, status, x, _ in group
                if status in ("score", "death")
                and x == tick
                and (fold is None or f == fold)
            )
            for tick in GRID
        ]
    )


def direct_comparison(groups):
    control, active = [
        ranked_intervals(group, deaths)
        for group, deaths in zip(groups, TRIAL["unlinked_deaths"], strict=True)
    ]
    lower = PAIR[
        np.searchsorted(GRID, active[:, 0])[:, None],
        np.searchsorted(GRID, control[:, 1]),
    ]
    upper = PAIR[
        np.searchsorted(GRID, active[:, 1])[:, None],
        np.searchsorted(GRID, control[:, 0]),
    ]
    fixed = lower == upper
    if np.any(lower > upper):
        raise ValueError("Inconsistent monotone ranks")
    c, a = [histogram(group) for group in groups]
    counts = np.outer(a, c)
    net = float(np.sum(PAIR * counts) / counts.sum())
    rng = np.random.default_rng(7201)
    # Resample people separately in each arm, preserving all comparisons for each person.
    cb = rng.multinomial(c.sum(), c / c.sum(), size=10000)
    ab = rng.multinomial(a.sum(), a / a.sum(), size=10000)
    bootstrap = np.sum((ab @ PAIR) * cb, axis=1) / counts.sum()
    return {
        "randomized": TRIAL["n"],
        "evaluated": [int(c.sum()), int(a.sum())],
        "evaluated_win_tie_loss": [int(counts[PAIR == v].sum()) for v in (1, 0, -1)],
        "evaluated_net": net,
        "bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "fixed_win_tie_loss": [int((fixed & (lower == v)).sum()) for v in (1, 0, -1)],
        "unresolved": int((~fixed).sum()),
        "all_pairs": int(fixed.size),
        "net_bounds": [float(lower.mean()), float(upper.mean())],
    }


def predictions(heldout, train):
    totals = train.sum(axis=1, keepdims=True)
    empirical = train / totals
    pooled = np.tile(train.sum(axis=0) / totals.sum(), (2, 1))
    output = {
        "empirical": empirical,
        "pooled": pooled,
        "half_shrinkage": (empirical + pooled) / 2,
    }
    for setting in ("primary", "challenger"):
        estimates = []
        for seed in (22, 251):
            fit = json.loads(
                (ROOT / "fits" / f"fold{heldout}-{setting}-{seed}.json").read_text()
            )
            draws = np.asarray(fit["living_histograms"])
            if (fit["heldout"], fit["setting"], fit["seed"]) != (
                heldout,
                setting,
                seed,
            ) or fit["cohort_sha256"] != hashlib.sha256(
                (ROOT / "cohort.csv").read_bytes()
            ).hexdigest():
                raise ValueError("Stale fit or fold assignment")
            if fit["training_living_counts"] != train[:, 1:].sum(
                axis=1
            ).tolist() or np.any(draws.sum(axis=1) != 4096):
                raise ValueError("Training denominator or draw count changed")
            death = empirical[:, :1]
            estimates.append(
                np.concatenate((death, (1 - death) * draws / 4096), axis=1)
            )
        output[setting] = np.mean(estimates, axis=0)
    return output


def validate(groups):
    folds = []
    for heldout in (0, 1):
        test = np.stack([histogram(g, heldout) for g in groups])
        train = np.stack([histogram(g, 1 - heldout) for g in groups])
        observed = test / test.sum(axis=1, keepdims=True)
        actual = round(float(observed[1] @ PAIR @ observed[0]), 12)
        preds = {
            name: round(float(dist[1] @ PAIR @ dist[0]), 12)
            for name, dist in predictions(heldout, train).items()
        }
        folds.append(
            {
                "heldout": heldout,
                "control": int(test[0].sum()),
                "active": int(test[1].sum()),
                "observed": actual,
                "predicted": preds,
            }
        )
    errors = {
        name: float(np.mean([abs(f["predicted"][name] - f["observed"]) for f in folds]))
        for name in folds[0]["predicted"]
    }
    return folds, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    groups = arms()
    comparison = direct_comparison(groups)
    folds, errors = validate(groups)
    beats = all(
        errors["primary"] < errors[name] - 1e-12
        for name in ("empirical", "pooled", "half_shrinkage")
    )
    content = (
        json.dumps(
            {
                "comparison": comparison,
                "folds": folds,
                "mean_absolute_error": errors,
                "beats_baselines": beats,
                "prioritize_model_test": bool(
                    beats and comparison["net_bounds"][0] > 0
                ),
            },
            indent=2,
        )
        + "\n"
    )
    path = ROOT / "summary.json"
    if args.write:
        path.write_text(content)
    elif content != path.read_text():
        raise ValueError("Results differ from summary.json")


if __name__ == "__main__":
    main()
