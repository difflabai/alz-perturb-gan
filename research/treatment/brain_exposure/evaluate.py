"""Compare the locked animal forecasts to the last column of human Table S5."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import hypergeom, spearmanr

from inputs import HUMAN, words
from predict import METHODS, save, similarity, tables
from registry import HERE, registry, test_names

VISIBLE = {"Amitriptyline", "Atenolol", "Baclofen", "Bupropion"}


def clinical(path):
    page = list(words(path, HUMAN))[13]
    assert any(x > 510 and y < 115 and s == "p,uu,CSFd" for x, y, s in page)
    values = sorted((y, float(v)) for x, y, v in page if x > 510 and 115 < y < 557)
    keys = sorted(
        (y, v)
        for x, y, v in page
        if x < 116 and 115 < y < 557 and v not in {"glucuronide", "acid"}
    )
    names = test_names(path)
    rows = []
    for (y, v), (line, id_), name in zip(values, keys, names, strict=True):
        assert abs(y - line) < 5 and name.startswith(id_) and v > 0
        rows.append([name, np.log10(v)])
    data = pd.DataFrame(rows, columns=["compound", "target"])
    return data.groupby("compound", as_index=False).target.median()


def weights(test):
    graph = similarity(test.parent, test.parent) >= 0.60
    n, labels = connected_components(graph, directed=False)
    rng = np.random.default_rng(806)
    w = rng.multinomial(n, np.full(n, 1 / n), size=10000)[:, labels]
    return n, w / w.sum(axis=1, keepdims=True)


def score(block, test, subset):
    df = block.merge(test, on=["compound", "key"], validate="one_to_one")
    assert len(df) == len(block) and df.target.notna().all()
    n, w = weights(df)
    target = df.target.to_numpy()
    hit = target >= np.log10(0.30)
    estimates = np.log10(df[list(METHODS)].to_numpy())
    residual = estimates - target[:, None]
    error = np.abs(residual)
    top = {
        m: df.sort_values([m, "key"], ascending=[False, True]).head(5).index.to_numpy()
        for m in METHODS
    }
    rows = []
    for i, m in enumerate(METHODS):
        chosen = top[m]
        count = hit[chosen].sum()
        delta = error[:, i] - error[:, -1]
        lo, hi = np.quantile(w @ delta, [0.025, 0.975])
        rho = (
            spearmanr(estimates[:, i], target).statistic
            if np.ptp(estimates[:, i])
            else np.nan
        )
        rows.append(
            {
                "subset": subset,
                "method": m,
                "train_n": int(df.train_n.iloc[0]),
                "n": len(df),
                "clusters": n,
                "mae_log10": error[:, i].mean(),
                "bias_log10": residual[:, i].mean(),
                "within3": (error[:, i] <= np.log10(3)).mean(),
                "rho": rho,
                "total_hits": hit.sum(),
                "top5_hits": count,
                "uniform_p": hypergeom.sf(count - 1, len(hit), hit.sum(), 5),
                "same_picks": len(set(top["ridge"]) & set(chosen)),
                "gain_ridge": delta.mean(),
                "gain_low": lo,
                "gain_high": hi,
            }
        )
    return pd.DataFrame(rows)


def evaluate(folder):
    save(tables(folder), False)
    _, test = registry(folder)
    test = test.merge(
        clinical(folder / "kphuman.pdf"), on="compound", validate="one_to_one"
    )
    assert len(test) == 32
    forecasts = pd.read_csv(HERE / "forecasts.csv")
    lists = pd.read_csv(HERE / "lists.csv")
    rows = []
    for name, block in forecasts.groupby("subset", sort=False):
        rows.append(score(block, test, name))
        if name == "all":
            rows.append(
                score(block[~block.compound.isin(VISIBLE)], test, "omit_visible")
            )
        if not name.startswith("sample"):
            for m in METHODS:
                frozen = lists[lists.subset.eq(name) & lists.method.eq(m)].key.tolist()
                assert (
                    frozen
                    == block.sort_values([m, "key"], ascending=[False, True])
                    .head(5)
                    .key.tolist()
                )
    frame = pd.concat(rows, ignore_index=True)
    results = frame[~frame.subset.str.startswith("sample")].copy()
    summary = results[results.subset.eq("all")].set_index("method")
    controls = summary.loc[list(METHODS[:-1])]
    passes = bool(
        (controls.gain_ridge >= 0.10).all()
        and (controls.gain_low > 0).all()
        and summary.loc["ridge", "within3"] >= 0.80
        and summary.loc["ridge", "top5_hits"] >= controls.top5_hits.max()
    )
    learning = frame[
        frame.subset.str.startswith("sample") | frame.subset.eq("all")
    ].copy()
    learning["fraction"] = (
        learning.subset.str.extract(r"sample(\d+)")[0].fillna(100).astype(int) / 100
    )
    curves = learning.groupby(["fraction", "method"], as_index=False).agg(
        train_n=("train_n", "first"),
        fits=("mae_log10", "size"),
        mae_log10=("mae_log10", "mean"),
        mae_sd=("mae_log10", "std"),
        within3=("within3", "mean"),
        rho=("rho", "mean"),
        hits=("top5_hits", "mean"),
    )
    scored = forecasts[forecasts.subset.eq("all")].merge(
        test, on=["compound", "key"], validate="one_to_one"
    )
    detail = scored[["compound", "key", "max_tc"]].copy()
    detail["observed_ge_030"] = scored.target >= np.log10(0.30)
    for m in METHODS:
        detail[m + "_within3"] = (
            np.log10(scored[m]) - scored.target
        ).abs() <= np.log10(3)
    detail["ridge_error_log10"] = (np.log10(scored.ridge) - scored.target).abs()
    print("Criterion met", passes)
    print(summary.round(3).T)
    return {"comparison": results, "learning": curves, "by_drug": detail}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    save(evaluate(args.folder), args.write)
