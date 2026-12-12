"""Check the neuronal RNA contrast under overlapping age, sex and count distributions."""

import argparse
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from lock import MODELS, save
from proteins import panels
from source import normalize, sheets
from specificity import diagnostics, groups, references, scaled


def extract(folder):
    sys.path.insert(0, str(MODELS))
    try:
        from inputs import categorical, donors
    finally:
        sys.path.pop(0)
    x, y, sex, _ = donors(folder)
    with h5py.File(folder / "psychad-neurons.h5ad") as f:
        keys = categorical(f["obs/donor_id"])
        age = categorical(f["obs/development_stage"])
        raw = f["X/data"][:]
        offset = f["X/indptr"][:].astype(np.int64)
        assert np.diff(offset).min() > 0
        depth = np.add.reduceat(raw, offset[:-1], dtype=float)
    _, first, inv, n = np.unique(
        keys, return_index=True, return_inverse=True, return_counts=True
    )
    assert (age[first][inv] == age).all()
    d = np.bincount(inv, weights=depth) / n
    year = np.array([int(re.match(r"^(\d+)", s)[1]) for s in age[first]]).clip(max=80)
    stats = pd.DataFrame(
        {"sex": sex, "age": year, "band": year // 5, "dx": y, "depth": np.log(d)}
    )
    assert len(stats) == len(x) and np.isfinite(stats.depth).all()
    return x, stats


def blocks(meta, minimum=1, depth=False):
    a = meta[meta.age >= 60].copy()
    cols = ["band", "sex"]
    if depth:
        a["larger"] = a.depth > a.groupby(cols).depth.transform("median")
        cols.append("larger")
    kept = []
    for _, part in a.groupby(cols):
        counts = part.dx.value_counts().reindex([0, 1], fill_value=0).to_numpy()
        if counts.min() >= minimum:
            kept.append(part.index.to_numpy())
    return kept


def contrasts(y, parts):
    a = np.zeros((len(parts), len(y)))
    w = []
    for j, k in enumerate(parts):
        n = np.bincount(y[k], minlength=2)
        assert min(n) > 0
        w.append(n[0] * n[1] / n.sum())
        a[j, k] = np.where(y[k] == 1, 1.0 / n[1], -1.0 / n[0])
    w = np.array(w) / sum(w)
    out = w @ a
    np.testing.assert_allclose([out[y == 1].sum(), out[y == 0].sum()], [1, -1])
    return out


def aging(meta):
    a = meta.loc[meta.dx == 0]
    centered = a.age - a.groupby("sex").age.transform("mean")
    w = np.zeros(len(meta))
    w[a.index] = centered / (centered @ centered)
    return w


def summarize(meta, key, idx, c):
    rows = []
    for label in (0, 1):
        w = abs(c) * (meta.dx.to_numpy() == label)
        rows.append(
            {
                "model": key,
                "class": label,
                "blocks": len(idx),
                "retained": np.count_nonzero(w),
                "effective": 1 / (w @ w),
                "age80": w @ meta.age,
                "under60": w @ (meta.age < 60),
                "top_coded": w @ (meta.age == 80),
                "female": w @ meta.sex.eq("female"),
                "log_counts": w @ meta.depth,
            }
        )
    return rows


def reassign(weights, idx, n, rng):
    # A weight takes one of just two values within each exchangeability block.
    draws = np.broadcast_to(weights, (n, len(weights))).copy()
    for g in idx:
        draws[:, g] = weights[g][rng.random((n, len(g))).argsort(1)]
    return draws


def permute(weights, idx, matrix, views):
    observed = scaled(weights @ matrix)
    rng = np.random.default_rng(974)
    store = {}
    for name, x in views.items():
        d, r, _ = groups(x)
        store[name] = (
            np.column_stack([scaled(d), scaled(r), x.iloc[:, :9].values]),
            np.zeros(4),
        )
    for _ in range(50):
        vectors = scaled(reassign(weights, idx, 200, rng) @ matrix)
        for q, counts in store.values():
            projection = vectors @ q
            d, r = (projection[:, :2] >= observed @ q[:, :2] - 1e-12).T
            s = projection[:, 5:8].min(1) > np.column_stack(
                [projection[:, 2:5], projection[:, 8:11]]
            ).max(1)
            counts += [d.sum(), r.sum(), (d & r).sum(), s.sum()]
    return pd.DataFrame(
        [
            {
                "normalization": k,
                "n": 10000,
                "disease_ge": t[0],
                "reversal_ge": t[1],
                "joint_ge": t[2],
                "separates": t[3],
            }
            for k, (_, t) in store.items()
        ]
    )


def run(folder, protein, air, bone):
    rna, meta = extract(folder)
    ref = panels()["expanded"].direct
    y = meta.dx.to_numpy()
    full = [np.arange(len(y))]
    raw = contrasts(y, full)
    np.testing.assert_allclose(
        raw @ rna.to_numpy(), ref.loc[rna.columns], rtol=1e-8, atol=1e-9
    )
    _, (q, _) = next(sheets(protein))
    q = q[q.X.gt(0)]
    ix = q.index.intersection(rna.columns)
    for repo, key in [(air, "airway"), (bone, "bone")]:
        ix = ix.intersection(references(repo, key).index)
    assert len(ix) == 1412
    main = blocks(meta)
    settings = {
        "full": full,
        "matched": main,
        "at_least_three": blocks(meta, 3),
        "depth": blocks(meta, depth=True),
    }
    vectors = {"aging": aging(meta)}
    stats = []
    for name, v in settings.items():
        c = contrasts(y, v)
        vectors[name] = c
        stats.extend(summarize(meta, name, v, c))
    for i in range(len(main)):
        vectors[f"exclude_{i + 1}"] = contrasts(y, main[:i] + main[i + 1 :])
    ww = pd.DataFrame(
        {k: w @ rna.loc[:, ix].to_numpy() for k, w in vectors.items()}, index=ix
    )
    comparison = []
    views = {}
    for mode in ["median", "quantile"]:
        x = normalize(q, mode).loc[ix]
        views[mode] = x
        for use in [ix, ix.drop(["MAPT", "HSPB1"])]:
            for name, w in ww.loc[use].items():
                comparison.append(
                    {
                        "model": name,
                        "normalization": mode,
                        **diagnostics(x.loc[use], w.to_numpy()),
                    }
                )
    table = pd.DataFrame(comparison)
    shuffled = permute(vectors["matched"], main, rna.loc[:, ix].to_numpy(), views)
    checked = []
    for (m, n), f in table.groupby(["normalization", "genes"]):
        age = f.loc[f.model == "aging", "reversal"].item()
        within = f[~f.model.isin(["aging", "full"])]
        size = shuffled.loc[shuffled.normalization == m, "reversal_ge"].item()
        checked.append(
            {
                "normalization": m,
                "genes": n,
                "all_separate": within.separates.all(),
                "worst_disease": within.disease.min(),
                "worst_reversal": within.reversal.min(),
                "age_reversal": age,
                "worst_vs_age": within.reversal.min() - age,
                "main_permuted_ge": size,
                "passes": within.separates.all()
                and within.disease.min() > 0
                and within.reversal.min() > max(0.0, age)
                and size <= 500,
            }
        )
    return {
        "demographics": pd.DataFrame(stats),
        "age_checks": table,
        "reassignment": shuffled,
        "donor_test": pd.DataFrame(checked),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["folder", "protein", "air", "bone"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = run(args.folder, args.protein, args.air, args.bone)
    for k, t in data.items():
        save(k + ".csv", t, args.write)
        if k != "age_checks":
            print(t.round(4).to_string(index=False))
