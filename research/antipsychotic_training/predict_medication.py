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
SIMPLE = [*PROB, "low_psychosis", "low_agitation", "lottery"]


def generated(a, draws, x):
    z = (x - a["mean"][:-1]) / a["sd"][:-1]
    outcome = draws[:, -1].astype(float) * a["sd"][-1] + a["mean"][-1]
    return neighbors(draws[:, :-1], outcome > 0, z, 128)


def forecast(cache, block, write):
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
    spec = json.loads(SPEC_FILE.read_bytes())
    for variant in spec["variants"]:
        steps = {step: [] for step in (750, 1500, 3000)}
        for seed in spec["seeds"]:
            with np.load(archive(block, variant, seed)) as a:
                for k, v in meta.items():
                    np.testing.assert_array_equal(v, a[k])
                for step, byseed in steps.items():
                    byseed.append(generated(a, a[f"draws_{step}"], target))
        for step, byseed in steps.items():
            scores[f"{variant}_{step}"] = np.mean(byseed, axis=0)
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
    table(pd.concat(frames), "forecasts_block%d.csv" % block, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--block", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    forecast(a.cache, a.block, a.write)
