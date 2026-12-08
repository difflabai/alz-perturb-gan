"""Compare one- and two-hour sampling against the separate four-hour blood measurement."""

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

# isort: split
from cohort import HERE, profiles, table
from score_pk import ranks


def freeze(cache, hour, write):
    first = profiles(cache, 1)
    column = f"c{hour}"
    query = profiles(cache, 28, sample_column=column).dropna()
    rows = []
    for i, r in query.iterrows():
        train = first[first.fold != r.fold]
        assert i not in train.index and len(train) == 6
        ratio = (train.c4 / train[column]).median()
        rows.append(
            {
                "person": i,
                "fold": int(r.fold),
                "concentration": r[column],
                "predicted_c4": ratio * r[column],
            }
        )
    table(f"timing_{hour}h.csv", pd.DataFrame(rows), write)


def score(cache, write):
    late = profiles(cache, 28, sample_column="c4").dropna()
    x = [pd.read_csv(HERE / f"timing_{h}h.csv").set_index("person") for h in [1, 2]]
    ids = late.index.intersection(x[0].index).intersection(x[1].index)
    truth = late.loc[ids, "c4"]
    rows = []
    for h, d in zip((1, 2), x):
        for which in ("concentration", "predicted_c4"):
            q = d.loc[ids, which]
            picks = ranks(q)[:3]
            low = ranks(truth)[:3]
            rows.append(
                {
                    "sample_hour": h,
                    "rule": which,
                    "n": len(ids),
                    "mae": (q - truth).abs().mean()
                    if which == "predicted_c4"
                    else None,
                    "rho": spearmanr(q, truth).statistic,
                    "picked": "|".join(map(str, picks)),
                    "low": "|".join(map(str, low)),
                    "hits": len(set(picks) & set(low)),
                }
            )
    table("timing_comparison.csv", pd.DataFrame(rows), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["hour1", "hour2", "score"])
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.stage == "score":
        score(a.cache, a.write)
    else:
        freeze(a.cache, int(a.stage[-1]), a.write)
