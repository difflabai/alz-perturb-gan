"""Score the locked comparisons by drug. Use the same family bootstrap draws."""

import argparse

import numpy as np
import pandas as pd

from panels import (
    CODE,
    HERE,
    TIMES,
    clean,
    decode,
    dump,
    mass,
    read,
    sha,
    verify,
)

SEED = 1708
B = 5000
BASIC = [
    "Carry 16",
    "Ridge same line",
    "Ridge early",
    "Ridge measured",
    "Ridge all",
    "Tree early",
    "Tree measured",
    "Tree all",
    "Carry 24",
]
GEN = ["tune ParticleGAN 1200 (22)", "tune ParticleGAN 1200 (251)"]


def check():
    verify()
    for item in (HERE / "PREDICTIONS.sha256").read_text().splitlines():
        h, k = item.split("  ")
        if sha(k) != h:
            raise ValueError("modified " + k)


def series():
    t = read("early.csv.gz")
    b = read("late.csv.gz")
    v = t.merge(b, validate="1:1")
    if len(v) != 7305 or len(v) != len(t) or len(v) != len(b):
        raise ValueError("incomplete")
    z = v[list(read("series.csv.gz").columns)]
    return pd.concat([z, decode(v, TIMES)], axis=1)


def common():
    t = series()
    ids = read("representatives.csv.gz")
    x = t.merge(ids, validate="1:1")
    u = read("../outside_growth/cohorts.csv")
    z = x.merge(
        u[["key", "free_peak_min_uM", "free_peak_max_uM"]], on="key", validate="m:1"
    )
    if (
        len(z) != 3946
        or z.key.nunique() != 282
        or z.family.nunique() != 233
        or not z.role.eq("listed").all()
    ):
        raise ValueError("held")
    return z.sort_values(["key", "band"], ignore_index=True)


def load(z, code, files):
    x = z[["key", "name", "level", "band", "spid", "family", "free_peak_min_uM"]].copy()
    a = z[[code + "_" + str(t) for t in TIMES]].to_numpy()
    x["target"] = clean(a[:, -2:]).mean(axis=1)
    x["eligible"] = a[:, :2].max(1) < 30
    x["warning"] = a[:, -2:].min(1) >= 30
    x["in_range"] = x.level.le(x.free_peak_min_uM)
    x["Carry 24"] = clean(a[:, 2])
    methods = ["Carry 24"]
    for s, f in files.items():
        d = f[f.endpoint.eq(code)].sort_values(["key", "band"], ignore_index=True)
        base = ["key", "level", "band", "spid", "family"]
        if not d[base].equals(x[base]):
            raise ValueError("ordering")
        cols = [c for c in d if c not in [*base, "endpoint", "size"]]
        ns = [("" if s == "100" else s + " ") + c for c in cols]
        methods.extend(ns)
        x = pd.concat(
            [x, d[cols].rename(columns=dict(zip(cols, ns, strict=True)))], axis=1
        )
    if not np.isfinite(x[methods].to_numpy()).all() or len(set(methods)) != len(
        methods
    ):
        raise ValueError("predictions")
    np.testing.assert_array_equal(x["Carry 16"], clean(a[:, 1]))
    return x, methods


def bootstrap(a, w):
    codes, names = pd.factorize(a.family, sort=True)
    if a.key.nunique() != len(a):
        raise ValueError("repeated drug")
    n = len(names)
    counts = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=B)
    mat = counts[:, codes]
    return (mat @ w) / mat.sum(axis=1, keepdims=True)


def metrics(t, methods, meta):
    e = t[methods].to_numpy() - t.target.to_numpy()[:, None]
    q = mass(t)
    mae = np.average(abs(e), axis=0, weights=q)
    mse = np.average(e**2, axis=0, weights=q)
    out = pd.DataFrame(
        dict(
            **meta,
            method=methods,
            drugs=t.key.nunique(),
            levels=len(t),
            families=t.family.nunique(),
            mse=mse,
            mae=mae,
            rmse_points=100 * np.sqrt(mse),
        )
    )
    return out


def intervals(t, methods, code):
    e = t[methods].to_numpy() - t.target.to_numpy()[:, None]
    g = pd.DataFrame(e**2, columns=methods).groupby(t.key).mean()
    fam = t.groupby("key").family.first().reindex(g.index)
    block = pd.DataFrame({"key": g.index, "family": fam.to_numpy()})
    values = bootstrap(block, g.to_numpy())
    means = g.mean()
    rows = []
    for b in BASIC:
        j = methods.index(b)
        diff = values - values[:, j : j + 1]
        q = np.percentile(diff, [2.5, 97.5], axis=0)
        for i, m in enumerate(methods):
            rows.append(
                {
                    "endpoint": code,
                    "method": m,
                    "reference": b,
                    "mse": means[m],
                    "other": means[b],
                    "change": means[m] - means[b],
                    "low": q[0, i],
                    "high": q[1, i],
                    "resamples": len(diff),
                }
            )
    return rows


def rank(t, methods, code):
    out = []
    for label, inside in [("all", True), ("blood", t.in_range)]:
        v = t[t.eligible & inside]
        v = v.sort_values(["key", "band"]).drop_duplicates("key", keep="last")
        n = v.warning.sum()
        if len(v) < 20:
            continue
        for m in methods:
            a = v.sort_values([m, "key"], ascending=[False, True]).head(10)
            out.append(
                {
                    "endpoint": code,
                    "scope": label,
                    "method": m,
                    "drugs": len(v),
                    "warnings": n,
                    "picked": len(a),
                    "hits": int(a.warning.sum()),
                    "expected": 10 * n / len(v),
                    "keys": "|".join(a.key),
                    "levels": "|".join(map(str, a.level)),
                    "found": "|".join(a[a.warning].key),
                }
            )
    return out


def run(compare):
    check()
    z = common()
    files = {
        s: read("predictions_" + s + ".csv.gz")
        for s in ["100", "tune", "25", "50", "75"]
    }
    rankings = []
    scores = []
    uncertainty = []
    selected = []
    for code in CODE:
        t, methods = load(z, code, files)
        for scope, v in [
            ("all", t),
            ("blood", t[t.in_range]),
            ("3.1 uM", t[t.band.eq(3.1)]),
        ]:
            scores.append(metrics(v, methods, {"scope": scope, "endpoint": code}))
        for b, g in t.groupby("band"):
            scores.append(
                metrics(g, methods, {"scope": "band " + str(b), "endpoint": code})
            )
        uncertainty.extend(intervals(t, methods, code))
        rankings.extend(rank(t, methods, code))
        selected.append(
            t[
                [
                    "key",
                    "level",
                    "band",
                    "spid",
                    "family",
                    "in_range",
                    "target",
                    "eligible",
                    "warning",
                    "Carry 24",
                ]
            ].assign(endpoint=code)
        )
    for f, v in [
        ("scores.csv.gz", pd.concat(scores, ignore_index=True)),
        ("contrasts.csv.gz", pd.DataFrame(uncertainty)),
        ("rankings.csv.gz", pd.DataFrame(rankings)),
        ("targets.csv.gz", pd.concat(selected, ignore_index=True)),
    ]:
        dump(f, v, compare)
    print(len(methods), len(uncertainty), len(rankings), len(z))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
