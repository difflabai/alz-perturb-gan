"""Explore two practical constraints on recruitment using the urine assay."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import FEATURES, HERE, source, table
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def interval(count, total):
    p = count / total
    z = norm.ppf(0.975)
    den = 1 + z * z / total
    mid = (p + z * z / (2 * total)) / den
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return [p, mid - half, mid + half]


def audit(cache, write):
    f = pd.read_csv(HERE / "forecasts.csv")
    target = f.select_urine.to_numpy()
    risk = np.zeros(len(f))
    x = f[FEATURES]
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=417).split(
        x, target
    ):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1))
        model.fit(x.iloc[tr], target[tr])
        risk[te] = model.predict_proba(x.iloc[te])[:, 1]
    counts = []
    for method, score in [("low_diet", -f.diet), ("cross_validated_logistic", risk)]:
        k = len(f) // 2
        order = (
            f.assign(score=score)
            .sort_values(["score", "id"], ascending=[False, True])
            .index[:k]
        )
        found = int(target[order].sum())
        counts.append(
            [
                method,
                len(f),
                k,
                int(target.sum()),
                found,
                found / k,
                found / target.sum(),
                roc_auc_score(target, score),
            ]
        )
    table(
        pd.DataFrame(
            counts,
            columns=[
                "method",
                "eligible",
                "assays",
                "true_low",
                "detected_low",
                "yield",
                "sensitivity",
                "auc",
            ],
        ),
        "assay_triage.csv",
        write,
    )
    raw = pd.read_csv(
        source(cache), usecols=["id", "visit", "CF", "bl_gvlm", "bl_gvlm_tert", "gvlm"]
    )
    d = raw.loc[raw.bl_gvlm.notna()].copy()
    assert d.bl_gvlm.le(1.42).eq(d.bl_gvlm_tert.eq(0)).all()
    repeat = []
    for (year, arm), g in d.loc[d.visit.gt(0)].groupby(["visit", "CF"]):
        for low in (True, False):
            part = g.loc[g.bl_gvlm_tert.eq(0).eq(low)]
            measured = part.gvlm.dropna()
            k = int(measured.le(1.42).sum())
            repeat.append(
                [
                    year,
                    arm,
                    low,
                    len(part),
                    len(measured),
                    k,
                    *interval(k, len(measured)),
                ]
            )
    table(
        pd.DataFrame(
            repeat,
            columns=[
                "year",
                "active",
                "initially_low",
                "baseline_n",
                "retested",
                "still_or_now_low",
                "proportion",
                "lower",
                "upper",
            ],
        ),
        "repeat_assay.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    audit(a.cache, a.write)
