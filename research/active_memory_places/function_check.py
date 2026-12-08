"""Check whether assignment imbalance explains the exploratory functional result."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import HERE, source, table
from evaluate import boot_counts, interval
from expanded import FUNCTION, population
from sklearn.linear_model import LogisticRegression, Ridge


def sensitivity(cache, write):
    broad, rows = population(cache)
    d = broad.iloc[rows].reset_index(drop=True)
    visits = ["ept1", "ept4", "ept6"]
    d[visits] = pd.read_csv(source(cache, *FUNCTION), usecols=visits)[visits]
    assert (
        np.isfinite(d[visits]).all().all()
        and d[visits].ge(0).all().all()
        and d[visits].le(28).all().all()
    )
    frozen = pd.read_csv(HERE / "expanded_forecasts.csv").loc[
        lambda f: f.cohort == "function"
    ]
    held = d.merge(frozen, on=["site", "id"], validate="one_to_one")
    train = d.loc[d.site.le(3) & d.group.isin([1, 4])]
    features = ["hvltt", "age", "mmse", "ept1"]
    estimates, cells = [], []
    arm = held.group.eq(1).to_numpy(int)
    prop = held.assign(arm=arm).groupby("site").arm.transform("mean").to_numpy()
    select = held.offer_primary_3000.to_numpy()
    lotto = held.offer_lottery.to_numpy()
    counts = boot_counts(held)
    for visit in ["ept4", "ept6"]:
        for (site, offer, group), g in held.groupby(
            ["site", "offer_primary_3000", "group"]
        ):
            delta = g[visit] - g.ept1
            cells.append(
                [
                    visit,
                    site,
                    offer,
                    group,
                    len(g),
                    g.ept1.mean(),
                    g.hvltt.mean(),
                    delta.mean(),
                    delta.ge(0).sum(),
                ]
            )
        for binary in [False, True]:
            y = (held[visit] - held.ept1).to_numpy()
            if binary:
                y = (y >= 0).astype(float)
            pred = []
            for group in [4, 1]:
                fit = train.loc[train.group == group]
                mean = fit[features].mean()
                sd = fit[features].std(ddof=0)
                a = (fit[features] - mean) / sd
                b = (held[features] - mean) / sd
                change = fit[visit] - fit.ept1
                if binary:
                    model = LogisticRegression(C=1).fit(a, change.ge(0))
                    pred.append(model.predict_proba(b)[:, 1])
                else:
                    model = Ridge(alpha=10).fit(a, change)
                    pred.append(model.predict(b))
            diff = (select - lotto) * (
                pred[1]
                - pred[0]
                + arm * (y - pred[1]) / prop
                - (1 - arm) * (y - pred[0]) / (1 - prop)
            )
            estimates.append(
                [
                    visit,
                    "maintained" if binary else "change",
                    "development_adjusted",
                    len(held),
                    diff.mean(),
                    *interval(counts @ diff / len(held)),
                ]
            )
            # Standardize directly to each site's offered and unoffered groups.
            score = np.zeros(len(held))
            for idx in held.groupby(["site", "offer_primary_3000"]).indices.values():
                p = arm[idx].mean()
                assert 0 < p < 1
                score[idx] = (
                    (select[idx] - lotto[idx])
                    * y[idx]
                    * (arm[idx] / p - (1 - arm[idx]) / (1 - p))
                )
            strat = (
                held.assign(stratum=held.site * 2 + select)
                .drop(columns="site")
                .rename(columns={"stratum": "site"})
            )
            estimates.append(
                [
                    visit,
                    "maintained" if binary else "change",
                    "standardized_offer_groups",
                    len(held),
                    score.mean(),
                    *interval(boot_counts(strat) @ score / len(held)),
                ]
            )
    table(
        pd.DataFrame(
            estimates,
            columns=[
                "visit",
                "endpoint",
                "estimator",
                "n",
                "difference",
                "lower",
                "upper",
            ],
        ),
        "function_sensitivity.csv",
        write,
    )
    table(
        pd.DataFrame(
            cells,
            columns=[
                "visit",
                "site",
                "offered",
                "group",
                "n",
                "entry_ept",
                "entry_hvlt",
                "change",
                "maintained",
            ],
        ),
        "function_cells.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    sensitivity(args.cache, args.write)
