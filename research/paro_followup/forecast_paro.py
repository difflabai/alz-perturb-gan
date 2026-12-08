"""Freeze individual week-10 forecasts using held participants' week-6 information only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from fit_paro import SPEC_FILE
from paro_data import ARMS, EARLY, HERE, features, frame, save, training

STEPS = (750, 1500, 3000)
PRIMARY = "primary_3000"
SIMPLE = [
    "uniform",
    "early_gain",
    "persistence",
    "training_mean",
    "nearest5",
    "regression",
]


def weights_at_cutoff(scores, k):
    scores = np.round(np.asarray(scores, dtype=float), 12)
    cutoff = np.partition(scores, len(scores) - k)[-k]
    better, ties = scores > cutoff, scores == cutoff
    weights = better.astype(float)
    weights[ties] = (k - better.sum()) / ties.sum()
    return weights


def local_scores(x, y, targets, current, k):
    means, risks = [], []
    for row, now in zip(targets, current, strict=True):
        dist = np.square(x - row).sum(axis=1)
        w = weights_at_cutoff(-dist, k) / k
        means.append(w @ y)
        risks.append(w @ (y <= now - 2))
    return np.column_stack((means, risks))


def generated(a, draws, x):
    target = (x - a["mean"][:3]) / a["sd"][:3]
    outcome = np.clip(draws[:, 3].astype(float) * a["sd"][3] + a["mean"][3], 0, 30)
    return local_scores(draws[:, :3].astype(float), outcome, target, x[:, 1], 128)


def forecasts(cache):
    spec = json.loads(SPEC_FILE.read_bytes())
    results = []
    for source in ARMS:
        src, raw, digest = training(cache, source)
        mean, sd = raw[:, :3].mean(axis=0), raw[:, :3].std(axis=0)
        sx = (raw[:, :3] - mean) / sd
        y = raw[:, 3]
        declines = y <= raw[:, 1] - 2
        ridge = Ridge(alpha=1).fit(sx, y)
        logistic = (
            LogisticRegression(C=1).fit(sx, declines)
            if len(set(declines)) == 2
            else None
        )
        for arm in ARMS:
            held = frame(cache, EARLY, arm, held=True)
            x = features(held)
            target = (x - mean) / sd
            n = len(held)
            unknown = np.full(n, np.nan)
            local = local_scores(sx, y, target, x[:, 1], 5)
            risk = (
                logistic.predict_proba(target)[:, 1]
                if logistic is not None
                else np.full(n, declines.mean())
            )
            scores = {
                "uniform": (unknown, unknown, np.zeros(n)),
                "early_gain": (unknown, unknown, x[:, 1] - x[:, 0]),
                "persistence": (x[:, 1], np.zeros(n), np.zeros(n)),
                "training_mean": (
                    np.full(n, y.mean()),
                    np.full(n, declines.mean()),
                    np.zeros(n),
                ),
                "nearest5": (local[:, 0], local[:, 1], local[:, 1]),
                "regression": (np.clip(ridge.predict(target), 0, 30), risk, risk),
            }
            for variant in spec["variants"]:
                by_step = {step: [] for step in STEPS}
                for seed in spec["seeds"]:
                    with np.load(
                        HERE / "weights" / f"{source}-{variant}-{seed}.npz"
                    ) as a:
                        assert digest == a["input_sha256"].item()
                        np.testing.assert_array_equal(src.index, a["source_rows"])
                        for step in STEPS:
                            by_step[step].append(generated(a, a[f"draws_{step}"], x))
                for step, values in by_step.items():
                    m, r = np.mean(values, axis=0).T
                    scores[f"{variant}_{step}"] = (m, r, r)
            for method, (expected, prob, rank) in scores.items():
                results.append(
                    pd.DataFrame(
                        {
                            "ID": held.index,
                            "source": source,
                            "held": arm,
                            "method": method,
                            "expected_mmse": expected,
                            "risk": prob,
                            "rank_score": rank,
                            "priority": weights_at_cutoff(rank, n // 3),
                        }
                    )
                )
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    save(forecasts(a.cache), "forecasts.csv", a.write)
