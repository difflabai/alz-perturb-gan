"""Freeze the estimated case contrast from paired microglia before scoring other donors."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from vascular_model import HERE, SEEDS, inputs, predictions, save, space

sys.path.insert(0, str(HERE.parent / "current_v17"))
from reconstruct import coefficient

TARGET = "PLA2G7"
LIPID = ["GPNMB", "LPL", "MYO1E"]
REST = ["P2RY12", "CX3CR1", "TMEM119"]
PANEL = [TARGET, *LIPID, *REST, "APOE", "SPP1", "TREM2", "HPRT1", "TBP"]
SIMPLE = ("zero", "direct", "empirical")


def contrast(y, values):
    if not np.array_equal(np.unique(y), [0, 1]) or len(y) != len(values):
        raise ValueError("One row per training donor and both diagnoses required")
    return values[y == 1].mean(0) - values[y == 0].mean(0)


def project(s, x, states):
    train = s.train
    y = s.labels[train]
    values = x.iloc[train][PANEL].to_numpy(dtype=float)
    xx = x.iloc[train].loc[:, s.genes].to_numpy(dtype=float)
    z = (xx - xx.mean(0)) @ s.dual
    np.testing.assert_allclose(z, s.coord[train], rtol=1e-5, atol=1e-5)
    beta = coefficient(z, values)
    if len(states) != len(SEEDS):
        raise ValueError("Incomplete ensemble")
    yield "zero", 0, np.zeros(len(PANEL))
    yield "direct", 0, contrast(y, values)
    yield "empirical", 0, contrast(y, s.coord[train].astype(float) @ beta)
    for method in ("conditional", "separate"):
        for step in (750, 1500, 3000):
            centers = np.mean([v[method][step].mean(axis=1) for v in states], axis=0)
            yield method, step, (centers[1] - centers[0]) @ beta


def study(folder, write=False):
    meta, x = inputs(folder)
    cells = x["microglia"]
    rows = []
    for i in range(3):
        s = space(cells, meta, i)
        states = [predictions(s, HERE, seed) for seed in SEEDS]
        for name, step, difference in project(s, cells, states):
            if not np.isfinite(difference).all():
                raise ValueError("Missing forecast")
            rows.append(
                {
                    "fold": i,
                    "method": name,
                    "step": step,
                    **dict(zip(PANEL, difference, strict=True)),
                }
            )
    data = pd.DataFrame(rows)
    if len(data) != 27 or data.duplicated(["fold", "method", "step"]).any():
        raise ValueError("Missing or duplicated model")
    avg = data.groupby(["method", "step"], sort=False)[PANEL].mean().reset_index()
    save("forecast_folds.csv", data, write)
    save("forecast.csv", avg, write)
    print(avg[["method", "step", TARGET]].round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    options = p.parse_args()
    study(options.folder, options.write)
