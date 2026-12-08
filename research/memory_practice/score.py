"""Evaluate saved out-of-fold forecasts against participant observations."""

import argparse

import numpy as np
import pandas as pd

from forecast import CUTOFFS, fractional_nearest, low
from source import HERE, STUDIES, csv_file

GROUP = ["study", "method", "step", "seed", "mass", "threshold"]


def summarize(group):
    study = group.study.iat[0]
    event = low(group.outcome, study, group.threshold.iat[0]).to_numpy()
    predictions = group.prediction.to_numpy()
    rank_only = group.method.iat[0] == "lowest_predictor"
    row = dict(
        n=len(group),
        low_count=event.sum(),
        mean_prediction=np.nan,
        mae=np.nan,
        brier=np.nan,
        mean_probability=np.nan,
    )
    if not rank_only:
        row.update(
            mean_prediction=predictions.mean(),
            mae=np.abs(predictions - group.outcome).mean(),
            brier=np.mean((group.probability - event) ** 2),
            mean_probability=group.probability.mean(),
        )
    for slots in (1, 2):
        for pooled in (False, True):
            capture = 0.0
            blocks = (
                [np.arange(len(group))]
                if pooled
                else [
                    np.flatnonzero(group.fold.to_numpy() == fold) for fold in range(5)
                ]
            )
            k = 5 * slots if pooled else slots
            for idx in blocks:
                selection = k * fractional_nearest(predictions[idx], k)
                capture += selection @ event[idx]
            row[f"{'pooled' if pooled else 'within_fold'}_capture_{5 * slots}"] = (
                capture
            )
    return row


def score():
    predictions = pd.read_csv(HERE / "predictions.csv", keep_default_na=False)
    joined = []
    for study in STUDIES:
        people = pd.read_csv(HERE / f"{study}.csv")
        part = predictions[predictions.study == study].merge(
            people, on="person", validate="many_to_one"
        )
        assert (part.fold == (part.person - 1) % 5).all()
        for threshold in CUTOFFS[study]:
            raw = part[
                (part.method == "fold_mean") & (part.threshold == threshold)
            ].copy()
            raw["method"] = "lowest_predictor"
            raw["prediction"] = raw.predictor
            raw["probability"] = np.nan
            joined.append(raw)
        joined.append(part)
    scored = []
    for key, group in pd.concat(joined).groupby(GROUP):
        assert group.person.is_unique and len(group) == {"event": 15, "app": 20}[key[0]]
        scored.append(dict(zip(GROUP, key), **summarize(group)))
    return pd.DataFrame(scored)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    csv_file(score(), "scores.csv", p.parse_args().write)
