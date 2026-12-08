"""Freeze counterfactual arm forecasts and capacity-limited training offers."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fit_wheld import SPEC_FILE, archive
from sklearn.linear_model import LogisticRegression
from wheld_data import FEATURES, HERE, design, development, save, training

sys.path.append(str(HERE.parent / "paro_followup"))
from forecast_paro import weights_at_cutoff

PRIMARY = "primary_3000"
BASE = [
    "lottery",
    "low_quality",
    "high_agitation",
    "moderate_severe",
    "logistic",
    "real_neighbors",
]
STEPS = (750, 1500, 3000)


def neighbors(x, y, q, k):
    return np.array(
        [weights_at_cutoff(-np.square(x - row).sum(axis=1), k) @ y / k for row in q]
    )


def generated(a, draws, x):
    q = (x - a["mean"][:3]) / a["sd"][:3]
    positive = draws[:, 3].astype(float) * a["sd"][3] + a["mean"][3] > 0
    return neighbors(draws[:, :3], positive, q, 128)


def data(cache, block=3):
    dev = development(cache, block)
    d = design(cache)
    held = d[d.block == block].copy()
    x = held[FEATURES].fillna(dev[FEATURES].median()).to_numpy(float)
    return dev, held, x


def forecast(cache, write, block=3):
    dev, held, x = data(cache, block)
    spec = json.loads(SPEC_FILE.read_bytes())
    scores = {}
    rates = []
    for arm in (0, 1):
        raw, meta = training(dev, arm)
        x0, y = raw[:, :3], raw[:, 3] > 0
        mean, sd = x0.mean(axis=0), x0.std(axis=0)
        z = (x0 - mean) / sd
        q = (x - mean) / sd
        scores[("logistic", arm)] = (
            LogisticRegression().fit(z, y).predict_proba(q)[:, 1]
        )
        scores[("real_neighbors", arm)] = neighbors(z, y, q, 15)
        for variant in spec["variants"]:
            results = {step: [] for step in STEPS}
            for seed in spec["seeds"]:
                with np.load(archive(arm, variant, seed, block)) as a:
                    for k, v in meta.items():
                        np.testing.assert_array_equal(a[k], v)
                    for step, preds in results.items():
                        preds.append(generated(a, a[f"draws_{step}"], x))
            for step, preds in results.items():
                scores[(f"{variant}_{step}", arm)] = np.mean(preds, axis=0)
        rates.append(
            {
                "arm": arm,
                "homes": dev.loc[dev.arm == arm, "home"].nunique(),
                "mean_home_rate": dev[dev.arm == arm]
                .groupby("home")
                .documented.mean()
                .mean(),
            }
        )
    save(pd.DataFrame(rates), "development_rates.csv", write, block)
    ppl = held[["home", "arm"]].copy()
    for (method, arm), v in scores.items():
        ppl[f"{method}_arm{arm}"] = v
    save(ppl.reset_index(), "resident_forecasts.csv", write, block)
    need = pd.DataFrame(
        {
            "home": held.home,
            "low_quality": -x[:, 0],
            "high_agitation": x[:, 1],
            "moderate_severe": x[:, 2] == 6,
            "lottery": 0.0,
        },
        index=held.index,
    )
    for m, a in scores:
        if a == 1:
            need[m] = scores[(m, 1)] - scores[(m, 0)]
    ranks = need.groupby("home").mean()
    rows = []
    for m, series in ranks.items():
        offer = weights_at_cutoff(series, len(series) // 2)
        for home, v, w in zip(ranks.index, series, offer, strict=True):
            rows.append({"home": home, "method": m, "score": v, "offer": w})
    save(pd.DataFrame(rows), "home_offers.csv", write, block)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--block", type=int, choices=[1, 2, 3], default=3)
    a = p.parse_args()
    forecast(a.cache, a.write, a.block)
