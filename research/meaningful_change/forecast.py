"""Freeze event probabilities using source fits and external baseline scores only."""

import sys

import numpy as np
import pandas as pd
from common import DESIGN, PREVIOUS, ROOT, adverse, write
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(PREVIOUS))
from train import data, model, predict


def kernel_risk(x, change, q, scale, *, direct=False):
    weights = -0.5 * ((x - q[:, None]) / (scale * model.BANDWIDTH)) ** 2
    weights = np.exp(weights - weights.max(axis=1, keepdims=True))
    deltas = change + x - q[:, None] if direct else change
    return (weights * adverse(q[:, None], deltas)).sum(axis=1) / weights.sum(axis=1)


def forecasts():
    source, target, _ = data(False)
    target = target[["key", "earlier"]].assign(cohort="trial")
    if "retest_source" in DESIGN:
        retest = pd.read_csv(ROOT / "retest_inputs.csv").dropna(subset=["earlier"])
        target = pd.concat([target, retest.assign(cohort="retest")], ignore_index=True)
    x, y, q = [a.to_numpy() for a in (source.earlier, source.later, target.earlier)]
    z, zq = model.standardize(x[:, None], q[:, None])
    events = adverse(x, y - x)
    logistic = LogisticRegression(C=1, max_iter=500).fit(z, events)
    probs = {
        "prevalence": np.full(len(q), events.mean()),
        "logistic": logistic.predict_proba(zq)[:, 1],
        "observed_events": model.smooth(z, events.astype(float), zq),
        "observed_changes": kernel_risk(x, y - x, q, x.std()),
    }
    for variant in ("primary", "challenger"):
        direct, anchored = [], []
        for seed in (22, 251):
            draws = []
            predict(variant, seed, True, observe_draws=draws.append)
            (pairs,) = draws
            gx, gy = pairs.astype(float).T
            gx = gx * x.std() + x.mean()
            gy = gy * y.std() + y.mean()
            direct.append(kernel_risk(gx, gy - gx, q, x.std(), direct=True))
            anchored.append(kernel_risk(gx, gy - gx, q, x.std()))
        probs[variant] = np.mean(direct, axis=0)
        probs[variant + "_anchored"] = np.mean(anchored, axis=0)
    rows = []
    for method, prob in probs.items():
        if not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1 + 1e-12).any():
            raise ValueError(f"Invalid probability from {method}")
        rows.append(
            target[["cohort", "key"]].assign(method=method, risk=prob.clip(0, 1))
        )
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    write(forecasts(), "forecasts.csv")
