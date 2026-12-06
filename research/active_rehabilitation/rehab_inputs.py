"""Apply the locked joint source distribution to pretreatment trial measurements."""

import json

import numpy as np
import pandas as pd
from train import ROOT, data, model, predict

DESIGN = json.loads((ROOT / "design.json").read_text())


def responds(x, y):
    return (y - x) >= DESIGN["threshold"]


def project():
    source, queries, _ = data(reverse=False)
    inputs = pd.read_csv(ROOT / "target_inputs.csv").set_index(
        "key", verify_integrity=True
    )
    x, y = source.earlier.to_numpy(), source.later.to_numpy()
    z, query = model.standardize(x[:, None], queries[["earlier"]].to_numpy())
    event = responds(x, y)
    scores = pd.DataFrame(index=inputs.index)
    scores["source_prevalence"] = event.mean()
    estimates = {"empirical_kernel": model.smooth(z, event, query)}
    for variant in ("primary", "challenger"):
        forecasts = []
        for seed in (22, 251):
            batches = []
            replay = predict(variant, seed, replay=True, observe_draws=batches.append)
            if replay.index.tolist() != queries.key.tolist():
                raise ValueError("Unexpected order of target measurements")
            (draws,) = batches
            before = x.mean() + x.std() * draws[:, 0]
            after = y.mean() + y.std() * draws[:, 1]
            if DESIGN["unit"] == "ADCS-ADL points":
                before, after = (np.clip(np.rint(v), 0, 78) for v in (before, after))
            forecasts.append(model.smooth(draws[:, :1], responds(before, after), query))
        estimates[variant] = np.mean(forecasts, axis=0)
    for name, values in estimates.items():
        scores[name] = (
            pd.Series(values, index=queries.key)
            .reindex(inputs.index)
            .fillna(event.mean())
        )
    support = pd.DataFrame(
        [
            dict(
                source_complete=len(x),
                source_min=x.min(),
                source_max=x.max(),
                target_arm=arm,
                baseline_available=g.earlier.count(),
                within_source_range=g.earlier.between(x.min(), x.max()).sum(),
            )
            for arm, g in inputs.groupby("arm")
        ]
    )
    # Scores are complete before reading the external outcome column.
    outcomes = pd.read_csv(ROOT / "target_outcomes.csv").set_index(
        "key", verify_integrity=True
    )
    if set(inputs.index) != set(outcomes.index):
        raise ValueError("Target follow-up keys differ from target inputs")
    trial = inputs.join(outcomes, validate="one_to_one")
    trial["response"] = (
        responds(trial.earlier, trial.later)
        .where(trial.earlier.notna() & trial.later.notna())
        .astype(float)
    )
    return trial, scores, support
