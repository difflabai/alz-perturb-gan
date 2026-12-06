"""Freeze predictions from the other two diseases before scoring local trials."""

import numpy as np
import pandas as pd
from train import ROOT, inputs, model, predict


def main():
    source, query, _ = inputs()
    x, y, q = (a.to_numpy() for a in (source.x, source.y, query.x))
    z, zq = model.standardize(x[:, None], q[:, None])
    slope, intercept = np.polyfit(x, y, 1)
    estimates = {
        "zero": np.zeros(len(q)),
        "same": q,
        "half": q * 0.5,
        "linear": slope * q + intercept,
        "empirical": model.smooth(z, y, zq),
    }
    for variant in ("primary", "challenger"):
        estimates[variant] = np.mean(
            [predict(variant, seed, True) for seed in (22, 251)], axis=0
        )
    supported = (q >= x.min()) & (q <= x.max())
    frames = []
    for method, estimate in estimates.items():
        rows = query.assign(
            method=method,
            prediction=estimate,
            supported=supported,
            train_min=x.min(),
            train_max=x.max(),
        )
        rows["forecast_ratio"] = np.exp(-rows.prediction * rows.unit).where(
            rows.panel == "supplement"
        )
        frames.append(rows)
    pd.concat(frames).to_csv(ROOT / "forecasts.csv", index=False, float_format="%.12f")


if __name__ == "__main__":
    main()
