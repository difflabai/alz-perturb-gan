"""Evaluate the archived neuron models on the separate published human association list."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from freeze import ASSAY, HERE, choose, output, source, subsets


def tab(ws):
    it = ws.values
    return pd.DataFrame(it, columns=next(it))


def average_precision(y, score, w):
    idx = np.argsort(-np.asarray(score), kind="stable")
    last = np.r_[np.flatnonzero(np.diff(np.asarray(score)[idx])), len(idx) - 1]
    hits = (w[:, idx] * np.asarray(y)[idx]).cumsum(axis=1)[:, last]
    n = w[:, idx].cumsum(axis=1)[:, last]
    pr = np.divide(hits, n, out=np.zeros(hits.shape), where=n > 0)
    return np.divide(
        (pr * np.diff(hits, axis=1, prepend=0)).sum(axis=1),
        hits[:, -1],
        out=np.full(len(hits), np.nan),
        where=hits[:, -1] != 0,
    )


def ranking(scope, x, methods):
    rng = np.random.default_rng(61226)
    ids, index = np.unique(x.family, return_inverse=True)
    w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=10000)[:, index]
    y = x.listed.astype(int).to_numpy()
    w = w[w @ y > 0]
    stats = []
    for rule in methods:
        scores = x[rule].to_numpy()
        assert np.isfinite(scores).all()
        mult = average_precision(y, scores, w)
        ap = average_precision(y, scores, np.ones((1, len(y))))[0]
        top = x.sort_values([rule, "ingredient"], ascending=[False, True]).head(10)
        k = int(top.listed.sum())
        stats.append(
            {
                "scope": scope,
                "n": len(x),
                "families": len(ids),
                "listed": y.sum(),
                "rule": rule,
                "in_ten": k,
                "expected": 10 * y.mean(),
                "tail": hypergeom.sf(k - 1, len(y), y.sum(), 10),
                "ap": ap,
                "draws": mult,
                "usable_draws": len(mult),
            }
        )
    if len(w):
        for row in stats[1:]:
            gap = stats[0]["draws"] - row["draws"]
            row["network_AP_minus_rule"] = stats[0]["ap"] - row["ap"]
            row["lo"], row["hi"] = np.quantile(gap, [0.025, 0.975])
    return pd.DataFrame(stats).drop(columns="draws")


def annotations(registry, pred, labels):
    comp = (
        labels.groupby("ingredient")
        .agg(
            target=("ID", "first"),
            smallest_hr=("HR_MCI", "min"),
            largest_hr=("HR_MCI", "max"),
            largest_fdr=("FDR_MCI", "max"),
        )
        .reset_index()
    )
    old = pd.read_csv(ASSAY / "amyloid_model" / "held_out.csv")
    revised = pd.read_csv(
        ASSAY / "amyloid_model" / "revised_assay_identities.csv", keep_default_na=False
    )
    exclude = set(revised.screen_name)
    take = old.assay_names.map(lambda s: not bool(set(s.split(" | ")) & exclude))
    amyloid = old.loc[
        take, ["parent", "ab42", "ratio", "survival", "amyloid_only", "joint"]
    ]
    data = (
        comp.merge(
            registry[["ingredient", "parent", "known"]], validate="1:1", how="left"
        )
        .merge(
            pred[["ingredient", "network", "worst_tau", "worst_viability", "hit"]],
            validate="1:1",
            how="left",
        )
        .merge(amyloid, how="left", validate="1:1")
    )
    injury = pd.read_csv(ASSAY / "neuronal_tolerance" / "market_matches.csv")
    assays = data[["ingredient", "parent"]].merge(injury, on="parent", validate="1:m")
    return data.drop(columns="parent"), assays[
        [
            "ingredient",
            "system",
            "sample",
            "pattern",
            "hit_neurite",
            "acc_uM_neurite",
            "hit_cell",
            "acc_uM_cell",
        ]
    ]


def evaluate(folder):
    registry = pd.read_csv(HERE / "registry.csv", keep_default_na=False)
    pred = pd.read_csv(HERE / "predictions.csv")
    output(choose(pred), "picks", False)
    book = source(folder)
    membership = tab(book["Fig6b"]).rename(columns={"Drug_name": "ingredient"})
    labels = tab(book["Fig6c"])
    labels["ingredient"] = labels.Drug.str.upper()
    assert membership.ingredient.is_unique and set(membership.ingredient) == set(
        registry.ingredient
    )
    assert (
        len(labels) == 48 and labels.groupby("ingredient").method.nunique().eq(4).all()
    )
    active = set(labels.ingredient)
    assert active <= set(membership.ingredient)
    pred["listed"] = pred.ingredient.isin(active)
    metrics = pd.concat(
        [ranking(g, x, m) for g, x, m in subsets(pred)], ignore_index=True
    )
    picks = choose(pred)
    picks["listed"] = picks.ingredient.isin(active)
    audit = membership[["ingredient", "Abs", "EXP", "MPR", "Rel", "MR"]].copy()
    audit["listed"] = audit.ingredient.isin(active)
    audit["models"] = audit[["Abs", "EXP", "MPR", "Rel"]].sum(1)
    counts = (
        audit.groupby(["models", "MR", "listed"], as_index=False)
        .ingredient.count()
        .rename(columns={"ingredient": "drugs"})
    )
    evidence, injury = annotations(registry, pred, labels)
    return {
        "performance": metrics,
        "tested": picks,
        "overlap": counts,
        "evidence": evidence,
        "injury": injury,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for name, df in evaluate(args.folder).items():
        output(df, name, args.write)
