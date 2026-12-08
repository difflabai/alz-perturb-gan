"""Freeze each held resident's assigned-care probability before inspecting their outcomes."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from fit_medication import SPEC_FILE, archive
from medication_data import FEATURES, HERE, split, table, training

sys.path.insert(0, str(HERE.parent / "wheld_allocation"))
from offer import neighbors, weights_at_cutoff

PRIMARY = "primary_3000"
PROB = ["arm_rate", "neighbors10", "logistic"]


def generated(a, draws, x):
    z = (x - a["mean"][:-1]) / a["sd"][:-1]
    outcome = draws[:, -1].astype(float) * a["sd"][-1] + a["mean"][-1]
    probability = neighbors(draws[:, :-1], outcome > 0, z, 128)
    if "success_prior" in a:
        balanced_odds = (128 * probability + 0.5) / (128 * (1 - probability) + 0.5)
        prior = a["success_prior"].item()
        odds = balanced_odds * prior / (1 - prior)
        probability = odds / (1 + odds)
    return probability


def forecasts_frame(include_balanced=False):
    prefixes = ["", "balanced_"] if include_balanced else [""]
    return pd.concat(
        [
            pd.read_csv(HERE / f"{prefix}forecasts_block{b}.csv")
            for b in (1, 2, 3)
            for prefix in prefixes
        ],
        ignore_index=True,
    )


def forecast(cache, block, write, balanced=False):
    dev, held = split(cache, block)
    raw, meta = training(dev)
    x, y = raw[:, :-1], raw[:, -1] > 0
    target = held[FEATURES].fillna(dev[FEATURES].median()).to_numpy(float)
    mean, sd = x.mean(axis=0), x.std(axis=0)
    z, q = (x - mean) / sd, (target - mean) / sd
    rates = dev.groupby("arm").success.mean()
    scores = {
        "arm_rate": held.arm.map(rates).to_numpy(),
        "neighbors10": neighbors(z, y, q, 10),
        "logistic": LogisticRegression().fit(z, y).predict_proba(q)[:, 1],
        "low_psychosis": -target[:, 1],
        "low_agitation": -target[:, 0],
        "lottery": np.zeros(len(held)),
    }
    prefix = "balanced_" if balanced else ""
    if balanced:
        _, meta = training(dev, balanced=True)
        scores = {"pooled_rate": np.full(len(held), y.mean())}
    spec = json.loads(SPEC_FILE.read_bytes())
    for variant in spec["variants"]:
        steps = {step: [] for step in (750, 1500, 3000)}
        for seed in spec["seeds"]:
            with np.load(archive(block, variant, seed, balanced)) as a:
                for k, v in meta.items():
                    np.testing.assert_array_equal(v, a[k])
                for step, byseed in steps.items():
                    byseed.append(generated(a, a[f"draws_{step}"], target))
        for step, byseed in steps.items():
            scores[f"{prefix}{variant}_{step}"] = np.mean(byseed, axis=0)
    frames = []
    for method, score in scores.items():
        selected = weights_at_cutoff(score, len(held) // 3)
        assert np.isclose(selected.sum(), len(held) // 3)
        frames.append(
            pd.DataFrame(
                {
                    "id": held.index,
                    "block": block,
                    "home": held.home.to_numpy(),
                    "arm": held.arm.to_numpy(),
                    "method": method,
                    "score": score,
                    "selected": selected,
                }
            )
        )
    table(pd.concat(frames), f"{prefix}forecasts_block{block}.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--block", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    forecast(a.cache, a.block, a.write, a.balanced)
