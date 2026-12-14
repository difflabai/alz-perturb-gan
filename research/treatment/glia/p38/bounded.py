"""Post hoc physical bound and absolute-error guard against two very large responses."""

import argparse

import numpy as np
import pandas as pd

from cytokines import METHODS, POTENCY, mass, predictions
from lock import HERE, save


def losses(x, y, k):
    raw = predictions(x, y, k)
    med = np.array([np.median(np.delete(y, i)) for i in range(len(y))])
    all_predictions = np.column_stack([raw, med])
    errors = all_predictions - y[:, None]
    clipped = np.maximum(all_predictions, -100.0) - y[:, None]
    mse = (clipped**2).mean(0)
    mae = abs(clipped).mean(0)
    return np.array(
        [
            (errors**2).mean(0),
            mse,
            mae,
            1 - mse / mse[0],
            1 - mae / mae[-1],
            (all_predictions < -100.0).sum(0),
        ]
    )


def bounded():
    source = pd.read_csv(HERE / "cytokine_plot.csv")
    results = []
    for outcome, f in source.groupby("outcome"):
        k = POTENCY[outcome] * mass("neflamapimod") / 1000
        x = f.trough_ng_ml.to_numpy()
        y = f.change_pct.to_numpy()
        a = losses(x, y, k)
        other = np.stack(
            [losses(np.delete(x, i), np.delete(y, i), k) for i in range(7)]
        )
        for j, name in enumerate([*METHODS, "median"]):
            results.append(
                {
                    "outcome": outcome,
                    "model": name,
                    "n_below_minimum": a[5, j],
                    "raw_rmse": np.sqrt(a[0, j]),
                    "bounded_rmse": np.sqrt(a[1, j]),
                    "gain_mse": a[3, j],
                    "mae": a[2, j],
                    "gain_vs_median_mae": a[4, j],
                    "min_gain_mse": other[:, 3, j].min(),
                    "min_gain_mae": other[:, 4, j].min(),
                }
            )
    return pd.DataFrame(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    x = bounded()
    save("bounded.csv", x, args.write)
    print(x.round(2).to_string(index=False))
