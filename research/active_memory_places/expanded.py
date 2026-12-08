"""Map the publisher's ordered baseline extracts and freeze expanded-cohort offers."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import HERE, source, table
from predict import allocate, probabilities

BROAD = (
    "active.miss.csv",
    "eaaf77a1004d0466ffc5d114028b869592e71f04539203f71221137e56011a03",
)
FUNCTION = (
    "active.full.csv",
    "e21a296ec71aac725146cc3d0cce7b69c874f8e80a6d0657215a9efb99c00ad1",
)
COMMON = ["group", "sex", "age", "edu", "mmse", "hvltt"]
DETAIL = [*COMMON, "site", "reason", "ufov"]


def positions(subset, broad, columns):
    """Accept only a unique, order-preserving match based on baseline variables."""

    def rows(d):
        return list(d[columns].fillna(-1).itertuples(index=False, name=None))

    def scan(small, large):
        found = []
        for i, record in enumerate(large):
            if len(found) < len(small) and record == small[len(found)]:
                found.append(i)
        assert len(found) == len(small)
        return np.array(found)

    x, y = rows(subset), rows(broad)
    first = scan(x, y)
    last = len(y) - 1 - scan(x[::-1], y[::-1])[::-1]
    np.testing.assert_array_equal(first, last)
    return first


def population(cache):
    broad = pd.read_csv(source(cache, *BROAD), usecols=DETAIL)
    first = pd.read_csv(source(cache), usecols=["id", *DETAIL])
    fun = pd.read_csv(
        source(cache, *FUNCTION),
        usecols=["group", "gender", "age", "edu", "mmse", "hvltt1", "ept1"],
    ).rename(columns={"gender": "sex", "hvltt1": "hvltt"})
    assert [len(broad), len(first), len(fun)] == [2802, 1575, 1114]
    subset = positions(first, broad, DETAIL)
    tasks = positions(fun, broad, COMMON)
    broad["id"] = np.arange(1, len(broad) + 1)
    broad["extract_id"] = 0
    broad.loc[subset, "extract_id"] = first.id.to_numpy()
    broad["example"] = (broad.id <= 10) | broad.extract_id.between(1, 10)
    broad["functional"] = False
    broad.loc[tasks, "functional"] = fun.ept1.between(0, 28).to_numpy()
    return broad, tasks


def freeze(cache, write):
    broad, _ = population(cache)
    held = broad.loc[
        broad.site.ge(4)
        & ~broad.example
        & broad.group.isin([1, 4])
        & broad.hvltt.between(0, 36)
    ].copy()
    pred = probabilities(cache, held)
    shared = held.join(pred.drop(columns=["id", "site"])).merge(
        pd.read_csv(HERE / "forecasts.csv"),
        left_on="extract_id",
        right_on="id",
        suffixes=("_new", "_old"),
    )
    for col in pred.columns.difference(["id", "site"]):
        np.testing.assert_allclose(
            shared[col + "_new"], shared[col + "_old"], rtol=1e-10, atol=1e-12
        )
    frames = []
    for cohort, group in [
        ("all", held),
        ("additional", held.loc[held.extract_id.eq(0)]),
        ("function", held.loc[held.functional]),
    ]:
        frames.append(allocate(group, pred).assign(cohort=cohort))
        print(cohort, len(group), "capacity", int(frames[-1].offer_primary_3000.sum()))
    table(pd.concat(frames, ignore_index=True), "expanded_forecasts.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    freeze(args.cache, args.write)
