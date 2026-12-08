"""Compare locked early flags and area estimates with the measured follow-up curves."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# isort: split
from cohort import COLS, HERE, TARGETS, book, profiles, table


def auc_comparison(cache, first, repeat):
    wb = book(cache, 5)
    sheet = wb["Table S4"]
    rows = []
    for day, observed, source_row in [(1, first, 4), (28, repeat, 10)]:
        for person, row in observed.iterrows():
            column = person + 2
            assert sheet.cell(2, column).value == person
            reported = pd.to_numeric(
                sheet.cell(source_row, column).value, errors="coerce"
            )
            rows.append(
                {
                    "person": person,
                    "day": day,
                    "linear_trapezoid": row.total,
                    "reported_auc": reported,
                    "difference": row.total - reported,
                }
            )
    wb.close()
    return pd.DataFrame(rows)


def ranks(score):
    return score.sort_index().sort_values(kind="stable").index


def selected(scores, reference, k):
    ideal = ranks(reference)[:k]
    picks = ranks(scores)[:k]
    missed = [i for i in ideal if i not in picks]
    return {
        "k": k,
        "n": len(scores),
        "picked": "|".join(map(str, picks)),
        "true_low": "|".join(map(str, ideal)),
        "recovered": len(set(picks) & set(ideal)),
        "missed": "|".join(map(str, missed)),
        "missed_late_area": "|".join(f"{reference[i]:.6g}" for i in missed),
    }


def score(cache, write):
    first, repeat = profiles(cache, 1), profiles(cache, 28)
    full = pd.concat([first.assign(visit=1), repeat.assign(visit=28)]).reset_index()
    table("measured_profiles.csv", full, write)
    table("author_auc.csv", auc_comparison(cache, first, repeat), write)
    preds = pd.read_csv(HERE / "forecasts.csv")
    eligible = repeat.dropna(subset=["c1", "c2", "c4"])
    assert eligible.index.is_unique and set(eligible.index) == set(preds.person)
    rows = []
    for method, group in preds.groupby("method"):
        group = group.set_index("person")
        for target in TARGETS:
            known = repeat[target].dropna().reindex(group.index).dropna()
            forecast = group.loc[known.index, target]
            rows.append(
                {
                    "method": method,
                    "target": target,
                    "n": len(known),
                    "mae": (forecast - known).abs().mean(),
                    "median_absolute_error": (forecast - known).abs().median(),
                    "bias": (forecast - known).mean(),
                    "rho": spearmanr(forecast, known).statistic
                    if forecast.nunique() > 1
                    else np.nan,
                }
            )
    table("errors.csv", pd.DataFrame(rows), write)
    rankfile = pd.read_csv(HERE / "early_ranks.csv")
    flags, omit = [], []
    for method, group in rankfile.groupby("method"):
        xs = group.set_index("person").late.reindex(eligible.index)
        for k in (2, 3, 4):
            flags.append({"method": method, **selected(xs, eligible.late, k)})
        for person in eligible.index:
            omit.append(
                {
                    "method": method,
                    "omitted": person,
                    **selected(xs.drop(person), eligible.late.drop(person), 3),
                }
            )
    table("triage.csv", pd.DataFrame(flags), write)
    table("omit_one.csv", pd.DataFrame(omit), write)
    assert repeat[COLS].notna().sum(axis=1).sum() > 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    score(a.cache, a.write)
