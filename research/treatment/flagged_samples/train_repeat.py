"""Cross-fit 16 predictors. No access to reserved outcomes."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from comparison import (
    COMP,
    FRACTIONS,
    KEY,
    STUDIES,
    order,
    output,
    read,
    verify,
    weights,
)

ROOT = Path(os.environ["LUNG"]) / "research/treatment"
sys.path.insert(0, str(ROOT / "growth_transfer"))
from model import kernels, standardize, vector_data

VEC = "ee479a014f7c1876b8b8a8fe87716fc7b192eb2e4c52535ccc8882a4a63661fd"
TECH = [
    "log_level",
    "n_flags",
    "rep",
    "row",
    "column",
    "edge",
    "controls",
    "has_controls",
    "count_mean",
    "count_cv",
    "qc_f_logp",
    "qc_iqr",
    "qc_slope",
    "dyn_range",
    "inv_level_10",
]
SIG = ["flag_direct", "corrected", "sd", "spread", "min_flag", "max_flag"]


def inputs(cache):
    a = read("flagged.csv.gz")
    v = np.load(cache / "vectors.npy", allow_pickle=False)
    if hashlib.sha256(v.tobytes()).hexdigest() != VEC or len(v) != len(a):
        raise ValueError("Different RNA")
    a["ix"] = np.arange(len(a))
    a = a[a.study.isin(STUDIES) & (a.available.gt(0) | a.role.eq("listed"))].copy()
    y = read("development.csv")
    a = a.merge(y[KEY + ["direct"]], on=KEY, how="left", validate="1:1")
    if not a.direct.notna().equals(a.role.eq("development")):
        raise ValueError("Labels")
    z = read(ROOT / "growth_transfer/families.csv")
    if set(z[z.role.eq("development")].family) & set(a[a.role.eq("listed")].family):
        raise ValueError("Family")
    ids = pd.Index(sorted(set(a.key) & set(z.loc[z.role.ne("no features"), "key"])))
    k = ids.get_indexer(a.key)
    a["context"] = k >= 0
    if (a.direct.notna() & ~a.context).any():
        raise ValueError("Training representation missing")
    a["key_index"] = k
    return a, v, vector_data(ids)


def fit(t, tr, te, data, rna):
    if set(t.iloc[tr].family) & set(t.iloc[te].family):
        raise ValueError("Train / test overlap")
    y = t.direct.to_numpy()[tr]
    w = weights(t.iloc[tr])
    x = standardize(t[TECH + SIG].to_numpy(float), tr, w)
    result = [np.full(len(te), np.average(y, weights=w))]

    def ridge(x):
        m = Ridge(alpha=0.25, solver="cholesky").fit(x[tr], y, sample_weight=w)
        return m.predict(x[te])

    def linear(col):
        v = t[col].to_numpy()
        m = np.average(v[tr], weights=w)
        xc = v[tr] - m
        beta = np.dot(xc * w, y) / max(np.dot(xc * w, xc), 1e-14)
        return result[0] + beta * (v[te] - m)

    result.extend(
        [
            ridge(x[:, : len(TECH)]),
            t.flag_direct.to_numpy()[te],
            t.corrected.to_numpy()[te],
            linear("flag_direct"),
            ridge(x),
        ]
    )
    tree = HistGradientBoostingRegressor(
        max_iter=70,
        learning_rate=0.05,
        max_leaf_nodes=7,
        l2_regularization=1,
        min_samples_leaf=12,
        random_state=22,
        early_stopping=False,
    )
    tree.fit(x[tr], y, sample_weight=w)
    result.append(tree.predict(x[te]))
    # Evaluate a weighted kernel ridge including a scaled linear covariate term.
    # Use only the training and test-by-training blocks.
    pos = t.key_index.to_numpy()
    a = pos[tr]
    b = pos[te]
    xx = x[tr]
    log = t.log_level.to_numpy()

    def cond(s):
        return 1 + np.exp(-0.5 * (log[s, None] - log[None, tr]) ** 2)

    base = xx @ xx.T / x.shape[1]
    cross = x[te] @ xx.T / x.shape[1]
    mult = cond(tr)
    other = cond(te)

    def estimate(K, L):
        from scipy.linalg import solve

        mat = base + K * mult + np.diag(0.25 / w)
        yy, ones = solve(
            mat,
            np.column_stack([y, np.ones(len(y))]),
            assume_a="pos",
            check_finite=False,
        ).T
        intercept = yy.sum() / ones.sum()
        return intercept + (cross + other * L) @ (yy - intercept * ones)

    cols = t.ix.to_numpy()
    A = rna[cols[tr]]
    result.append(estimate(A @ A.T, rna[cols[te]] @ A.T))
    for j, k in enumerate(kernels(data, np.unique(a))):
        if j == 5:
            result.append(linear("flag_separate"))
        m = estimate(k[np.ix_(a, a)], k[np.ix_(b.clip(min=0), a)])
        result.append(np.where(b >= 0, m, result[5]))
    out = np.clip(np.stack(result, axis=1), -1, 1)
    if out.shape != (len(te), len(COMP)) or not np.isfinite(out).all():
        raise ValueError("Missing predictions")
    return out


def subsets(table, d):
    t = table[table.study.eq(d)].reset_index(drop=True).copy()
    eligible = t.role.eq("development")
    idx = order(t.loc[eligible, "family"])
    t["order"] = t.family.map(idx).fillna(-1).astype(int)
    if not t.order.ge(0).equals(eligible):
        raise ValueError("Development split")
    t["fold"] = np.where(eligible, t.order % 5, -1)
    return t


def run(cache, check):
    verify("INPUTS.sha256")
    df, rna, data = inputs(cache)
    rna -= rna.mean(axis=1, keepdims=True)
    rna /= np.linalg.norm(rna, axis=1, keepdims=True)
    tables = [subsets(df, d) for d in STUDIES]
    output(
        "folds.csv",
        pd.concat(
            [
                t[
                    ["study", "key", "family", "role", "order", "fold", "context"]
                ].drop_duplicates()
                for t in tables
            ]
        ),
        check,
    )
    for frac in FRACTIONS:
        batch = []
        for t in tables:
            n = int(np.ceil((t.order.max() + 1) * frac / 100))
            tr = np.flatnonzero(t.order.between(0, n - 1))
            te = np.flatnonzero(t.order.eq(-1))
            result = np.full((len(t), len(COMP)), np.nan)
            for f in range(5):
                mask = t.fold.to_numpy()[tr] == f
                result[tr[mask]] = fit(t, tr[~mask], tr[mask], data, rna)
            result[te] = fit(t, tr, te, data, rna)
            g = t[
                KEY + ["role", "name", "family", "available", "context", "direct"]
            ].copy()
            g[COMP] = result
            batch.append(g.iloc[np.r_[tr, te]])
            print(
                frac, t.study.iloc[0], len(tr), t.iloc[tr].key.nunique(), n, flush=True
            )
        output(f"estimates_{frac}.csv.gz", pd.concat(batch), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check)
