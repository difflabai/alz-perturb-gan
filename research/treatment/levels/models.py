"""Estimate low-dose RNA opposition from separately measured high and other-cell responses."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from extract import HERE, LINES

from measurements import load_panel  # isort: skip
from predictors import cosine, tanimoto, unpack  # isort: skip

ARCHIVE = HERE.parent / "repurpose"
ROUND = HERE.parents[1] / "rounds" / "2026-12-15-levels"
NAMES = [
    "Mean",
    "Copy 10 µM",
    "Dose trend",
    "Other cells",
    "PC3",
    "MCF7",
    "Change in other cells",
    "Regression",
    "Trees",
    "Fingerprint",
    "ChemBERTa",
    "Assay networks",
    "CellGemma drug",
    "CellGemma measured",
    "CellGemma generated",
    "Combined neighbors",
]
PRIMARY = "ParticleGAN"
REPEAT = "ParticleGAN repeat"
BEST = "Best component"
RIDGE = "Ridge stack"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs():
    u = load_panel(ARCHIVE)
    t = pd.read_csv(HERE / "inputs.csv.gz", float_precision="round_trip")
    row = u.set_index("key").loc[t.key].reset_index()
    if not t.family.equals(row.family) or not t.role.replace(
        {"query": "listed"}
    ).equals(row.role):
        raise ValueError("Wrong family or role")
    if (
        not t.train_y.notna().equals(t.role.eq("fit"))
        or not t.level.between(0.01, 5).all()
        or t.duplicated(["key", "level"]).any()
    ):
        raise ValueError("Training mask")
    t["i"] = pd.Index(u.key).get_indexer(t.key)
    return u, t


def features(bridge, u, study):
    root = HERE.parent / "mechanisms"
    info = json.loads((root / "arrays.json").read_text())
    z = {}
    with np.load(bridge / (study + "-chemical.npz"), allow_pickle=False) as f:
        np.testing.assert_array_equal(u.key, f["keys"])
        for k in ("chemberta", "fingerprint", "assay"):
            v = f[k]
            if (
                sha256(v.tobytes()).hexdigest() != info[k]["sha256"]
                or not np.isfinite(v).all()
            ):
                raise ValueError("Chemical features")
            z[k] = v.astype(float)
    with np.load(root / "states.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["keys"], ["blank", *u.key])
        for k in ("prefix", "direct", "separate"):
            v = unpack(f[k])
            if v.shape != (len(u) + 1, 2560) or not np.isfinite(v).all():
                raise ValueError("CellGemma features")
            z[k] = v[1:] - v[0]
    return z


def weights(t):
    return 1 / t.groupby("key").key.transform("size").to_numpy()


def averages(v):
    n = np.isfinite(v).sum(1)
    return np.divide(np.nansum(v, axis=1), n, out=np.full(len(v), np.nan), where=n > 0)


def signals(t):
    main = t.main.to_numpy()
    d = np.log10(t.level.to_numpy() / 10)
    trend = np.column_stack([main, d, d * d, main * d, main * d * d])
    lower = t[list(LINES)].to_numpy()
    upper = t[[x + "_main" for x in LINES]].to_numpy()
    change = lower - upper
    avg, shift = averages(lower), averages(change)
    aux = np.column_stack([lower, upper, change, avg, averages(upper), shift])
    return (
        trend,
        np.column_stack([trend, np.nan_to_num(aux), np.isfinite(aux)]),
        avg,
        shift,
    )


def ridge(x, y, w, xt):
    scale = StandardScaler().fit(x, sample_weight=w)
    model = Ridge(alpha=10).fit(scale.transform(x), y, sample_weight=w)
    return model.predict(scale.transform(x)), model.predict(scale.transform(xt))


def neighbors(z, train, query, err):
    ids, back = np.unique(train.i, return_inverse=True)
    target = np.bincount(back, weights=err) / np.bincount(back)
    # Center only on training compounds, omit all drugs without training outcomes.
    all_ids = np.r_[ids, np.unique(query.i)]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Training and prediction drugs overlap")
    n = len(ids)

    def kernel(v):
        return cosine(v[all_ids], np.arange(n))[n:, :n]

    v = [
        tanimoto(z["fingerprint"][all_ids])[n:, :n],
        kernel(z["chemberta"]),
        np.mean([kernel(a) for a in z["assay"]], axis=0),
        *[kernel(z[k]) for k in ("prefix", "direct", "separate")],
    ]
    indices = np.searchsorted(all_ids[n:], query.i)
    for sim in [*v, np.mean(v, axis=0)]:
        top = np.argsort(-sim, axis=1, kind="stable")[:, :5]
        yield 0.5 * target[top].mean(1)[indices]


def fit(t, train, test, z=None):
    a, b = t.iloc[train], t.iloc[test]
    y = a.train_y.to_numpy()
    if not np.isfinite(y).all() or set(a.family) & set(b.family):
        raise ValueError("Family leakage")
    w = weights(a)
    mean = np.full(len(test), np.average(y, weights=w))
    main = b.main.to_numpy()
    trend, x, avg, shift = signals(t)
    yh, base = ridge(trend[train], y, w, trend[test])
    _, linear = ridge(x[train], y, w, x[test])
    tree = HistGradientBoostingRegressor(
        max_leaf_nodes=7,
        min_samples_leaf=20,
        max_iter=80,
        early_stopping=False,
        random_state=22,
    ).fit(x[train], y, sample_weight=w)

    def fill(values):
        return np.where(np.isfinite(values), values, mean)

    pred = [
        mean,
        main,
        base,
        fill(avg[test]),
        fill(b.PC3),
        fill(b.MCF7),
        main + np.nan_to_num(shift[test]),
        linear,
        tree.predict(x[test]),
    ]
    if z is not None:
        pred.extend(base + delta for delta in neighbors(z, a, b, y - yh))
    result = np.column_stack(pred)
    if not np.isfinite(result).all():
        raise ValueError("Missing estimates")
    return result


def develop(t, z):
    tr = np.flatnonzero(t.role == "fit")
    test = np.flatnonzero(t.role != "fit")
    dev = t.iloc[tr]
    curve = []
    oof = np.empty((len(dev), len(NAMES)))
    for fold, (a, b) in enumerate(GroupKFold(5).split(dev, groups=dev.family)):
        group = dev.family.to_numpy()
        families = sorted(
            set(group[a]), key=lambda k: sha256(("levels|" + k).encode()).digest()
        )
        for frac in (0.25, 0.5, 1):
            subset = families[: int(np.ceil(frac * len(families)))]
            ix = a[np.isin(group[a], subset)]
            pred = fit(t, tr[ix], tr[b], z if frac == 1 else None)
            if frac == 1:
                oof[b] = pred
            for j in (0, 1, 2, 3, 7, 8):
                val = dev.iloc[b]
                err = np.average(abs(val.train_y - pred[:, j]), weights=weights(val))
                curve.append(
                    {
                        "fold": fold,
                        "fraction": frac,
                        "method": NAMES[j],
                        "train_families": len(subset),
                        "train_drugs": dev.iloc[ix].key.nunique(),
                        "validation_drugs": val.key.nunique(),
                        "mae": err,
                    }
                )
    return (
        dev,
        t.iloc[test].reset_index(drop=True),
        oof,
        fit(t, tr, test, z),
        pd.DataFrame(curve),
    )


def one_per_drug(t):
    return (
        t[t.role == "listed"]
        .assign(distance=lambda a: np.abs(np.log(a.level)))
        .sort_values(["key", "distance", "level"])
        .drop_duplicates("key")
        .drop(columns="distance")
    )
