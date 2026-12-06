"""Apply the training-anchor range to forecasts from the frozen clinical model."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "vitamin_d_transfer"))
import train


def clinical_query():
    (anchor,) = pd.read_csv(ROOT / "anchor.csv").itertuples()
    values = np.array([anchor.estimate, anchor.lower, anchor.upper])
    if anchor.scale == "points":
        effect, lower, upper = values
    elif anchor.scale == "ratio" and (values > 0).all():
        effect, upper, lower = -np.log(values)
    else:
        raise ValueError("Unknown endpoint scale or nonpositive ratio")
    if not lower < effect < upper:
        raise ValueError("Expected the anchor inside its published 95% interval")
    unit = (upper - lower) / 3.92
    return {"key": anchor.key, "x": effect / unit, "unit": unit, "panel": "clinical"}


def predict_queries(clinical):
    source, previous, _ = train.inputs()
    query = pd.concat([previous, clinical], ignore_index=True)
    x, y, q = (s.to_numpy() for s in (source.x, source.y, query.x))
    z, zq = train.model.standardize(x[:, None], q[:, None])
    slope, intercept = np.polyfit(x, y, 1)
    methods = {
        "zero": np.zeros_like(q),
        "same": q,
        "half": q / 2,
        "linear": slope * q + intercept,
        "empirical": train.model.smooth(z, y, zq),
    }
    for variant in ("primary", "challenger"):
        predictions = []
        for seed in (22, 251):
            samples = []
            original = train.predict(variant, seed, True, observe_draws=samples.append)
            (draws,) = samples
            pred = (
                train.model.smooth(draws[:, :-1], draws[:, -1], zq) * y.std() + y.mean()
            )
            np.testing.assert_allclose(
                pred[: len(original)], original, atol=1e-10, rtol=0
            )
            predictions.append(pred)
        methods[variant] = np.mean(predictions, axis=0)

    eligible = (x.min() <= q) & (q <= x.max())
    tables = []
    for method, raw in methods.items():
        tables.append(
            query.assign(
                method=method,
                train_min=x.min(),
                train_max=x.max(),
                eligible=eligible,
                audit_prediction=raw,
                returned_prediction=np.where(eligible, raw, np.nan),
            )
        )
    return pd.concat(tables, ignore_index=True)


def main():
    table = predict_queries(pd.DataFrame([clinical_query()]))
    table.to_csv(ROOT / "forecasts.csv", index=False, float_format="%.12f")


if __name__ == "__main__":
    main()
