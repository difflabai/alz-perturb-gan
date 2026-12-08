"""Reproduce the observed scores and descriptive checks in the report."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import sem, t

from forecast import CUTOFFS, low
from source import HERE, STUDIES, csv_file


def observations():
    rows = []
    for study in STUDIES:
        data = pd.read_csv(HERE / f"{study}.csv")
        cutoff = CUTOFFS[study][0]
        below = low(data.outcome, study, cutoff)
        diff = data.outcome - data.unpractised
        summary = dict(
            n=len(data),
            mean_outcome=data.outcome.mean(),
            mean_unpractised=data.unpractised.mean(),
            low_count=below.sum(),
            predictor_median_in_low=data.loc[below, "predictor"].median(),
            predictor_median_in_others=data.loc[~below, "predictor"].median(),
        )
        if study == "app":
            interval = t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=sem(diff))
            summary.update(
                mean_paired_difference=diff.mean(),
                ci_low=interval[0],
                ci_high=interval[1],
                positive_pairs=(diff > 0).sum(),
                max_printed_difference_error=abs(diff - data.printed_difference).max(),
            )
        else:
            train_low = low(data.predictor, study, cutoff)
            summary.update(
                mean_training=data.predictor.mean(),
                flagged_in_training=train_low.sum(),
                true_positives=np.sum(below & train_low),
                missed=np.sum(below & ~train_low),
            )
        rows.extend(dict(study=study, statistic=k, value=v) for k, v in summary.items())
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    csv_file(observations(), "observed.csv", p.parse_args().write)
