"""Separate diagnosis from progression with age-matched and held-pair comparisons."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

import blood_axes as ba
import blood_data as bd
import blood_fit as bf
import blood_subsets as bs
import blood_validate as v

GENS = bd.TRAIN
AD = bd.EVAL


def directions(g, folder):
    bf.eligible()
    axes = ba.frozen()
    bs.publish(g, folder, True)
    subset = bd.cd.read(bs.EX / "axes.csv.gz").set_index("gene")
    data = axes.join(subset, validate="1:1")
    keep = ["tissue_generated"] + [
        k
        for k in data
        if k.endswith(("_generated", "_complete", "_projected", "_direct"))
        and not k.startswith("tissue_")
        and "_half_" not in k
    ]
    return data[keep]


def probabilities(x, y, keep):
    if not np.isfinite(x).all() or len(np.unique(y[keep])) != 2:
        raise ValueError("Incomplete design")
    if x.shape[1] == 0:
        return np.full((~keep).sum(), y[keep].mean())
    norm = StandardScaler().fit(x[keep])
    z = norm.transform(x)
    model = LogisticRegression(
        max_iter=1000, C=1, solver="lbfgs", fit_intercept=True, tol=1e-10
    ).fit(z[keep], y[keep])
    if model.n_iter_[0] >= 1000:
        raise ValueError("No convergence")
    return model.predict_proba(z[~keep])[:, 1]


def probability_scores(x, y):
    indices = np.arange(len(y))
    pred = np.array([probabilities(x, y, indices != i).item() for i in indices])
    return {"brier": brier_score_loss(y, pred), "loss": log_loss(y, pred)}


def held_pairs(x, y):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    wins = []
    for i in pos:
        for j in neg:
            keep = np.ones(len(y), bool)
            keep[[i, j]] = False
            scores = probabilities(x, y, keep)
            diff = scores[int(i > j)] - scores[int(i < j)]
            wins.append(0.5 if abs(diff) <= 1.0e-12 else float(diff > 0))
    return {"pairs": len(wins), "auc": np.mean(wins)}


def progress(g, folder, axes, check):
    valid_data = v.read(g, folder, AD)
    first, people, _ = v.persons(*valid_data)
    ok = people.age.notna()
    cov = people.loc[ok, ["age", "sex"]].to_numpy()
    y = people.loc[ok, "y"].values
    raw = first.loc[ok].to_numpy() @ ba.unit(axes.loc[first.columns].to_numpy().T).T
    rows = []
    terms = {"mean": cov[:, :0], "age": cov[:, :1], "age_sex": cov}
    for j, k in enumerate(axes):
        if not k.endswith("generated"):
            continue
        terms[k] = raw[:, [j]]
        terms["age_sex_" + k] = np.column_stack([cov, raw[:, j]])
    for key, x in terms.items():
        result = dict(
            method=key,
            n=len(y),
            cases=int(y.sum()),
            **probability_scores(x, y),
            **held_pairs(x, y),
        )
        rows.append(result)
        print(key, "complete", flush=True)
    summary = pd.DataFrame(rows)
    ref = summary[summary.method == "age_sex"].iloc[0]
    summary["gain"] = summary.auc - ref.auc
    summary["brier_gain"] = ref.brier - summary.brier
    summary["log_gain"] = ref.loss - summary.loss
    summary["better"] = summary[["gain", "brier_gain", "log_gain"]].gt(0).all(axis=1)
    bd.publish("progression.csv", summary, check)


def scores(data, axes):
    return pd.DataFrame(
        data.to_numpy() @ ba.unit(axes.loc[data.columns].to_numpy().T).T,
        index=data.index,
        columns=axes.columns,
    )


def compare(tag, x, y, people):
    if (
        not x.index.equals(people.index)
        or not x.index.is_unique
        or not y.index.equals(x.index)
    ):
        raise ValueError("Misaligned comparison")
    y = y.astype(int).values
    available = people.age.notna().values
    t = x.to_numpy()
    r = v.partial(
        t[available], y[available], people.loc[available, ["age", "sex"]].to_numpy()
    )
    bsamp = v.interval(t, y, y, True)
    for j, key in enumerate(x):
        lo, hi = np.quantile(bsamp[j], [0.025, 0.975])
        yield {
            "group": tag,
            "method": key,
            "n": len(y),
            "cases": int(y.sum()),
            "adjusted_n": int(available.sum()),
            "auc": roc_auc_score(y, t[:, j]),
            "low": lo,
            "high": hi,
            "adjusted": r[j],
        }
    age = people.age.values[available]
    lo, hi = np.quantile(
        v.interval(age[:, None], y[available], y[available], True), [0.025, 0.975]
    )
    yield {
        "group": tag,
        "method": "age",
        "n": int(available.sum()),
        "cases": int(y[available].sum()),
        "auc": roc_auc_score(y[available], age),
        "low": lo,
        "high": hi,
    }


def stages(g, folder, axes, check):
    table = []
    for n in GENS:
        twin = next(k for k in GENS if k != n)
        a = axes[
            [
                k
                for k in axes
                if k.startswith(str(twin) + "_") or k == "tissue_generated"
            ]
        ]
        data, m, _ = bd.series(g, n, bd.dictionaries(g))
        labels = bd.training(n, m)
        use = m.status.isin(["AD", "MCI", "CTL"])
        values = data.loc[use, a.index]
        ranked = pd.DataFrame(
            bd.rank(values), columns=values.columns, index=values.index
        )
        x, y, genes = bd.load_training(folder, n)
        np.testing.assert_array_equal(x, ranked.loc[labels.index, genes].values)
        np.testing.assert_array_equal(y, labels)
        s = scores(ranked, a)
        info = m.loc[use, ["age", "gender", "status"]].copy()
        info["sex"] = info.gender.map({"Male": 1, "Female": 0})
        info["age"] = pd.to_numeric(info.age)
        if info.sex.isna().any():
            raise ValueError("Missing sex")
        for pos, neg in [("AD", "CTL"), ("MCI", "CTL"), ("AD", "MCI")]:
            chosen = info.status.isin([pos, neg])
            table.extend(
                compare(
                    f"{n}_{pos}_vs_{neg}",
                    s.loc[chosen],
                    info.loc[chosen, "status"].eq(pos),
                    info.loc[chosen],
                )
            )
    raw, m = v.read(g, folder, AD)
    first, p, _ = v.persons(raw, m)
    ids = p.index[p.y.eq(0)]
    patients = m[m["disease state"].eq("AD") & ~m["subject id"].isin(p.index)].copy()
    patients["age"] = pd.to_numeric(patients.age.str.removesuffix("y"))
    patients["sex"] = patients.Sex.map({"M": 1, "F": 0})
    grouped = patients.groupby("subject id")
    if len(grouped) != 34 or grouped.sex.nunique().max() > 1:
        raise ValueError("Participants changed")
    a = grouped.agg(age=("age", "min"), sex=("sex", "first"))
    youngest = grouped.age.transform("min")
    chosen = patients[patients.age.eq(youngest) | youngest.isna()]
    ad = raw.loc[chosen.index].groupby(chosen["subject id"]).mean()
    cohort = pd.concat([p.loc[ids, ["age", "sex"]], a])
    data = pd.concat([first.loc[ids], ad])
    if (
        len(cohort) != 64
        or not cohort.index.is_unique
        or not data.index.equals(cohort.index)
    ):
        raise ValueError("Repeated participant")
    table.extend(
        compare(
            "AD_vs_stable",
            scores(data, axes),
            pd.Series(cohort.index.isin(a.index), index=cohort.index),
            cohort,
        )
    )
    bd.publish("stages.csv", pd.DataFrame(table), check)
    print("Disease status comparisons complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--part", choices=["stages", "progression"])
    a = p.parse_args()
    axes = directions(a.raw, a.folder)
    if a.part != "progression":
        stages(a.raw, a.folder, axes, a.check)
    if a.part != "stages":
        progress(a.raw, a.folder, axes, a.check)
