"""Predict late change from pretrained representations without using a relative as an example."""

import argparse
import hashlib
import sys

import numpy as np
import pandas as pd
from scipy.linalg import solve

from panels import (
    CODE,
    GROUP,
    INDEX,
    ROOT,
    VIEWS,
    clean,
    decode,
    dump,
    read,
    verify,
)

SIZES = ["tune", "25", "50", "75", "100"]
MORE = VIEWS + ["Measured mix"]


def inputs():
    z = read("representatives.csv.gz")
    dev = read("development.csv.gz")
    early = read("early.csv.gz")
    a = z.merge(
        pd.concat([dev, early], ignore_index=True),
        on=INDEX,
        validate="1:1",
        suffixes=("", "_x"),
    )
    w = a[["key", "family", "role", "order", "fold", "spid", "level", "band"]].copy()
    w["log_level"] = np.log10(w.level)
    p = decode(a, [8, 16])
    for col in p:
        w[col] = clean(p[col])
    q = decode(a, [32, 40])
    for ch in CODE:
        w["target_" + ch] = (clean(q[ch + "_32"]) + clean(q[ch + "_40"])) * 0.5
    if w.duplicated(GROUP).any() or len(w) != len(z):
        raise ValueError("roster")
    if w.loc[w.role.eq("listed"), ["target_" + k for k in CODE]].notna().any().any():
        raise ValueError("mask")
    if set(w.role) != {"listed", "development"}:
        raise ValueError("unexpected role")
    return w.sort_values(GROUP, ignore_index=True)


def from_values(x):
    y = inputs()
    cols = GROUP + [ch + "_" + v for ch in CODE for v in MORE]
    z = y.merge(x[cols], on=GROUP, validate="1:1")
    if len(z) != len(x):
        raise ValueError("stack rows")
    return z


def task(x, code):
    cols = [code + "_" + v for v in MORE]
    sel = x[
        [
            v
            for v in x.columns
            if not any(v.startswith(k + "_") for k in CODE)
            and not v.startswith("target_")
        ]
    ].copy()
    sel["target"] = x["target_" + code]
    for name, column in zip(MORE, cols, strict=True):
        sel[name] = x[column]
    for k in CODE:
        for t in [8, 16]:
            field = f"{k}_{t}"
            sel[field] = x[field]
    return sel


def data(keys):
    sys.path.insert(0, str(ROOT / "growth_transfer"))
    from model import vector_data

    return vector_data(keys)


def blocks(w, size):
    dev = w.role.eq("development")
    n = int(dev.groupby(w.family).max().sum())
    if n != 180:
        raise ValueError("families")
    if size == "tune":
        base = w.fold.between(0, 2)
        folds = range(3)
        external = ~base
    else:
        base = dev & w.order.lt(n * int(size) // 100)
        folds = range(5)
        external = ~dev
    for f in folds:
        inside = base & w.fold.eq(f)
        yield base & ~inside, inside
    yield base, external


def calc(z, train, query):
    if len(train) == 0 or len(query) == 0:
        raise ValueError("unfilled")
    if set(train.family) & set(query.family):
        raise ValueError("related")
    from model import kernels

    k = kernels(z, np.sort(train.idx.unique()))
    k.append(np.mean(k[:5], axis=0))
    out = np.full((len(query), len(k), len(CODE)), np.nan)
    for band, ii in query.groupby("band").indices.items():
        t = train[train.band.eq(band)]
        if not len(t):
            raise ValueError("missing band")
        u = t.idx.to_numpy()
        v = query.idx.iloc[ii].to_numpy()
        y = t[["target_" + n for n in CODE]].to_numpy()
        center = y.mean(0)
        for j, a in enumerate(k):
            fit = solve(a[np.ix_(u, u)] + np.eye(len(u)), y - center, assume_a="pos")
            out[ii, j, :] = center + a[np.ix_(v, u)] @ fit
    if not np.isfinite(out).all():
        raise ValueError("nonfinite")
    # order the columns by outcome and then representation
    return pd.DataFrame(
        out.transpose(0, 2, 1).reshape(len(query), -1),
        index=query.index,
        columns=[c + "_" + v for c in CODE for v in MORE],
    )


def evaluate(w, z, size):
    folds = []
    record = []
    for i, (tr, te) in enumerate(blocks(w, size)):
        a = w[tr]
        b = w[te]
        folds.append(calc(z, a, b))
        record.append(
            {
                "version": size,
                "fold": i,
                "training": a.key.nunique(),
                "families": a.family.nunique(),
                "evaluated": b.key.nunique(),
                "new_families": b.family.nunique(),
                "held": (b.role == "listed").groupby(b.key).max().sum(),
            }
        )
    q = pd.concat(folds).sort_index()
    if q.index.duplicated().any():
        raise ValueError("double test")
    t = w.loc[q.index, GROUP]
    x = pd.concat([t, q], axis=1)
    return x.reset_index(drop=True), record


def digestframe(x):
    return hashlib.sha256(
        x.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    ).hexdigest()


def run(check):
    verify()
    w = inputs()
    keys = pd.Index(sorted(w.key.unique()))
    w["idx"] = keys.get_indexer(w.key)
    z = data(keys)
    results = []
    for size in SIZES:
        x, r = evaluate(w, z, size)
        h = digestframe(x)
        results.extend(dict(**j, sha256=h) for j in r)
        dump("components_" + size + ".csv.gz", x, check)
        print(size, x.shape, h[:12], flush=True)
    dump("folds.csv", pd.DataFrame(results), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
