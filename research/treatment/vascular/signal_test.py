"""Check an immune-to-endothelial association and its alternatives within people."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from vascular_model import GENES, JOIN, TRANSPORT, inputs, save

TARGET = "PLA2G7"
REF = ["HPRT1", "TBP"]


def programming(x):
    return pd.DataFrame(
        {
            "combined": x[JOIN + TRANSPORT].mean(axis=1),
            "junction": x[JOIN].mean(axis=1),
            "transport": x[TRANSPORT].mean(axis=1),
        }
    )


def covariates(meta, both):
    names = ["microglia_n", "microglia_depth"]
    if both:
        names.extend(["endothelium_n", "endothelium_depth"])
    q = np.column_stack(
        [
            np.ones(len(meta)),
            meta[["case", "female", "age", "top"]].to_numpy(dtype=float),
            np.log(meta[names].to_numpy()),
        ]
    )
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite covariates")
    return q


def resample(labels, n=5000):
    rng = np.random.default_rng(731)
    groups = [np.flatnonzero(labels == k) for k in (0, 1)]
    return np.hstack([rng.choice(ids, (n, len(ids)), replace=True) for ids in groups])


def pair_corr(a, b, z=None):
    n = a.shape[1]
    x = np.column_stack([a, b]).astype(float)
    if z is not None:
        x = x - z @ np.linalg.lstsq(z, x, rcond=None)[0]
    x -= x.mean(axis=0)
    den = np.linalg.norm(x, axis=0)
    x = np.divide(x, den, out=np.full_like(x, np.nan), where=den > 1e-10)
    return x[:, :n].T @ x[:, n:]


def describe(meta, x, boot):
    rows = []
    case = meta.case.to_numpy() == 1
    for cell, frame in x.items():
        values = frame[GENES].copy()
        if cell == "endothelium":
            values = values.join(programming(frame))
        for name in values:
            col = values[name].to_numpy()
            m = col[case].mean()
            c = col[~case].mean()
            b = col[boot]
            k = (~case).sum()
            pct = np.quantile(
                b[:, k:].mean(axis=1) - b[:, :k].mean(axis=1), [0.025, 0.975]
            )
            rows.append(
                {
                    "cell": cell,
                    "gene": name,
                    "control": c,
                    "case": m,
                    "delta": m - c,
                    "low": pct[0],
                    "high": pct[1],
                    "fraction_control": (col[~case] > 0).mean(),
                    "fraction_case": (col[case] > 0).mean(),
                }
            )
    return pd.DataFrame(rows)


def associations(meta, x, boot):
    a = x["microglia"][[TARGET, *REF]]
    b = programming(x["endothelium"])
    p, q = a.to_numpy(), b.to_numpy()
    design = covariates(meta, True)
    y = meta.case.to_numpy()
    v = {"raw": pair_corr(p, q), "adjusted": pair_corr(p, q, design)}
    for k, name in enumerate(("control", "case")):
        ix = np.flatnonzero(y == k)
        v[name] = pair_corr(p[ix], q[ix], design[ix])
    draws = np.stack([pair_corr(p[ix], q[ix], design[ix]) for ix in boot])
    v["low"], v["high"] = np.nanquantile(draws, [0.025, 0.975], axis=0)
    v["valid_draws"] = np.isfinite(draws).sum(axis=0)
    return pd.DataFrame(
        [
            {
                "predictor": i,
                "index": j,
                **{name: value[k, h] for name, value in v.items()},
            }
            for k, i in enumerate(a.columns)
            for h, j in enumerate(b.columns)
        ]
    )


def assess(stats, links):
    p = stats[stats.cell.eq("microglia") & stats.gene.eq(TARGET)].iloc[0]
    selected = links[links.predictor.eq(TARGET)]
    item = selected[selected["index"].eq("combined")].iloc[0]
    return {
        "detected": bool(min(p.fraction_control, p.fraction_case) >= 0.2),
        "size": bool(item.adjusted <= -0.15),
        "uncertainty": bool(item.high < 0 and item.valid_draws == 5000),
        "groups": bool((item.case < 0) and (item.control < 0)),
        "subsets": bool(selected.adjusted.lt(0).all()),
    }


def study(folder, write):
    meta, x = inputs(folder)
    boot = resample(meta.case.to_numpy())
    stats = describe(meta, x, boot)
    links = associations(meta, x, boot)
    decision = assess(stats, links)
    save("expression.csv", stats, write)
    save("association.csv", links, write)
    save("assessment.json", decision, write)
    print(
        stats[stats.gene.isin([TARGET, "combined", "ABCB1"])]
        .round(4)
        .to_string(index=False)
    )
    print(links.round(4).to_string(index=False))
    print(decision)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    study(args.folder, args.write)
