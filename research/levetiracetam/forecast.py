"""Freeze one out-of-fold forecast per plotted participant and method."""

import argparse
import json

import numpy as np
from study import ROOT, participants, record, training


def forecast():
    predictions = []
    for fold in range(4):
        ids, group, delta = training(fold)
        models = {}
        for variant in ("primary", "challenger"):
            runs = [
                json.loads(
                    (ROOT / f"fits/fold{fold}-{variant}-{seed}.json").read_text()
                )
                for seed in (22, 251)
            ]
            assert all(r["training_rows"] == ids for r in runs)
            models[variant] = np.mean(
                [[r["mean"], r["positive"]] for r in runs], axis=0
            )
        for r in participants():
            if r["fold"] != fold:
                continue
            g = r["epi"]
            subgroup = delta[group == g]
            pooled = np.array([delta.mean(), (delta > 0).mean()])
            empirical = np.array([subgroup.mean(), (subgroup > 0).mean()])
            values = {
                "pooled": pooled,
                "subgroup": empirical,
                "shrink4": (len(subgroup) * empirical + 4 * pooled)
                / (len(subgroup) + 4),
                **{k: v[:, g] for k, v in models.items()},
            }
            predictions.append(
                {
                    "row": r["row"],
                    "epi": g,
                    "fold": fold,
                    "predictions": {
                        k: {"mean": v[0], "positive": v[1]} for k, v in values.items()
                    },
                }
            )
    return sorted(predictions, key=lambda r: r["row"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    record("forecasts.json", forecast(), p.parse_args().write)
