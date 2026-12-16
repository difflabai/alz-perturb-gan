"""Fit 16 warning predictors. The only outcome file used for fitting is development.csv."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

ROOT = Path(os.environ["LUNG"]) / "research/treatment"
sys.path.insert(0, str(ROOT / "repurpose"))
from predictors import tanimoto, unpack

from assemble import FIELDS, KEY, PRISM, output, read
from locked import digest, verify_inputs

COMP = [
    "Prevalence",
    "Concentration",
    "Concentration and source",
    "Median",
    "Fraction low",
    "Distribution",
    "Curve",
    "Trees",
    "Ridge",
    "Fingerprint",
    "ChemBERTa",
    "Assay networks",
    "CellGemma drug",
    "CellGemma measured",
    "CellGemma generated",
    "All representations",
]
FRACTIONS = (25, 50, 75, 100)
CKPTS = (300, 750, 1200)
SEEDS = (22, 251)
STATES = {
    "copd": "fe51f8a374ef72efc33016c5a1265598c7dc3a12956a8afb92f604493df64f7e",
    "osteo": "78690aa28e37165cca2b34c4af1015cc7c0bd4889edb4d9166a06ea69a5c132a",
    "alz": "bdde0a89a4d0611109a2936cbf7f91c3770bee3031baeba134bbcd139325e7af",
}


def sample_weights(t):
    return 1 / t.groupby("key").key.transform("size").to_numpy(float)


def getdata():
    train = read(Path("development.csv"))
    if (
        not set(train.role) == {"development"}
        or not train.warning.eq(train.ptc < 80).all()
    ):
        raise ValueError("Training responses")
    queries = []
    for src, f in [("NCI and CTRP", "holdout.csv"), ("Sanger", "sanger.csv")]:
        a = read(Path(f))
        if set(a.role) != {"listed"} or list(a) != [
            "key",
            "name",
            "family",
            "role",
            "sites",
            "source",
            "level",
            "prism_level",
        ]:
            raise ValueError("Masked schema")
        if set(train.family) & set(a.family):
            raise ValueError("Leaked medicine or relative")
        queries.append(a.assign(test=src))
    t = pd.concat([train.assign(test="dev"), *queries], ignore_index=True)
    if t.duplicated(KEY).any():
        raise ValueError("Duplicate query")
    families = sorted(
        train.family.unique(),
        key=lambda s: hashlib.sha256(("transfer-20261216|" + s).encode()).hexdigest(),
    )
    t["order"] = (
        t.family.map({f: i for i, f in enumerate(families)}).fillna(-1).astype(int)
    )
    t["cv"] = np.where(t.order >= 0, t.order % 5, -1)
    if not t.cv.eq(-1).equals(t.warning.isna()):
        raise ValueError("Crossed boundary")
    return t


def vector_data(keys):
    values = {}
    present = {}
    for name, env in zip(
        ("copd", "osteo", "alz"), ("LUNG", "BONE", "NEURON"), strict=True
    ):
        root = Path(os.environ[env]) / "research/treatment"
        q = pd.read_csv(root / "repurpose/universe.csv")
        ii = np.flatnonzero(q.key.isin(keys))
        jj = keys.get_indexer(q.key.iloc[ii])
        present[name] = jj
        baseline = json.loads((root / "mechanisms/arrays.json").read_text())
        with np.load(
            Path(os.environ["BRIDGE"]) / (name + "-chemical.npz"), allow_pickle=False
        ) as a:
            np.testing.assert_array_equal(a["keys"], q.key)
            for field in ["fingerprint", "assay", "chemberta"]:
                x = a[field]
                if hashlib.sha256(x.tobytes()).hexdigest() != baseline[field]["sha256"]:
                    raise ValueError("Chemical representation")
                x = x.transpose(1, 0, 2) if field == "assay" else x
                # Use the earliest available copy per parent, in the fixed study order above.
                z = values.setdefault(field, np.full((len(keys), *x.shape[1:]), np.nan))
                mask = np.isnan(z[jj].reshape(len(jj), -1)[:, 0])
                if field == "fingerprint" and not np.array_equal(
                    z[jj[~mask]], x[ii[~mask]]
                ):
                    raise ValueError("Different fingerprints")
                z[jj[mask]] = x[ii[mask]]
        f = root / "mechanisms/states.npz"
        if digest(f) != STATES[name]:
            raise ValueError("CellGemma input")
        with np.load(f, allow_pickle=False) as a:
            np.testing.assert_array_equal(a["keys"], ["blank", *q.key])
            for field in ["prefix", "direct", "separate"]:
                vectors = unpack(a[field])
                if vectors.shape != (len(q) + 1, 2560):
                    raise ValueError("CellGemma shape")
                values[(name, field)] = vectors[ii + 1] - vectors[0]
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Nonfinite archived features")
    if set(np.concatenate(list(present.values()))) != set(range(len(keys))):
        raise ValueError("Missing context")
    return values, present


def unit(x, training):
    centered = x - x[training].mean(axis=0)
    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-14)


def kernels(data, train):
    z, available = data

    def similarity(x):
        u = unit(x, train)
        return u @ u.T

    fp = tanimoto(z["fingerprint"])
    chem = similarity(z["chemberta"])
    assay = np.mean([similarity(x) for x in z["assay"].transpose(1, 0, 2)], axis=0)
    context = []
    for field in ["prefix", "direct", "separate"]:
        k = np.zeros_like(fp)
        n = np.zeros(len(k))
        for site, ids in available.items():
            active = np.isin(ids, train)
            if active.sum() < 2:
                continue
            v = unit(z[(site, field)], active)
            n[ids] += 1
            k[np.ix_(ids, ids)] += v @ v.T
        # Equivalent to dot products between normalized, concatenated context blocks.
        scale = np.sqrt(np.maximum(n, 1))
        context.append(k / scale[:, None] / scale[None, :])
    all6 = [fp, chem, assay, *context]
    return [*all6, np.mean(all6, axis=0)]


def tabular(t):
    a = read(Path("prism_features.csv.gz"))
    vals = a.set_index(["key", "prism_level"])[FIELDS]
    core = vals.loc[pd.MultiIndex.from_frame(t[["key", "prism_level"]])].reset_index(
        drop=True
    )
    if core["median"].lt(80).any():
        raise ValueError("Ineligible anchor")
    flags = t.source.where(~t.source.str.startswith("GDSC"), "CTRP")
    if not set(flags) <= {"legacy", "HTS384", "CTRP"}:
        raise ValueError("Unknown source")
    f = pd.DataFrame(
        {
            "log": np.log10(t.level),
            "displacement": np.log2(t.level / t.prism_level),
            "legacy": flags.eq("legacy").astype(int),
            "next": flags.eq("HTS384").astype(int),
        }
    )
    if f.displacement.abs().max() > 1 + 1e-12:
        raise ValueError("Coverage")
    x = pd.concat([f, core], axis=1)
    x["lung_missing"] = x.lung.isna().astype(int)
    same = list(x)
    for label in ("median", "below80", "lung"):
        v = (
            a.pivot(index="key", columns="prism_level", values=label)
            .reindex(index=t.key, columns=PRISM)
            .to_numpy()
        )
        for j in range(len(PRISM)):
            x[f"{label}_{j}"] = v[:, j]
            x[f"{label}_{j}_missing"] = np.isnan(v[:, j]).astype(int)
    return x, same


def standardize(x, train, w):
    obs = np.isfinite(x[train])
    total = (w[:, None] * obs).sum(axis=0)
    m = (w[:, None] * np.where(obs, x[train], 0)).sum(axis=0) / np.maximum(total, 1e-10)
    xc = np.where(np.isfinite(x), x - m, 0)
    sd = np.sqrt((w[:, None] * xc[train] ** 2).sum(axis=0) / np.maximum(total, 1e-10))
    xc[:, sd < 1e-8] = 0.0
    return xc / np.maximum(sd, 1e-8)


def krr(k, tr, te, y, w):
    # Weighted kernel ridge with an unpenalized constant.
    mat = k[np.ix_(tr, tr)] + np.diag(0.25 / w)
    yy, ones = solve(
        mat, np.column_stack([y, np.ones(len(y))]), assume_a="pos", check_finite=False
    ).T
    b = yy.sum() / ones.sum()
    return b + k[np.ix_(te, tr)] @ (yy - b * ones)


def fit(t, tr, te, z, ix, x, same):
    if (
        set(t.family.iloc[tr]) & set(t.family.iloc[te])
        or not t.role.iloc[tr].eq("development").all()
    ):
        raise ValueError("Family leak")
    w = sample_weights(t.iloc[tr])
    y = t.warning.to_numpy()[tr]
    features = standardize(x.to_numpy(), tr, w)
    pred = [np.full(len(te), np.average(y, weights=w))]
    for cols in [
        ["log"],
        ["log", "displacement", "legacy", "next"],
        ["median"],
        ["below80"],
        same,
        list(x),
    ]:
        design = features[:, x.columns.get_indexer(cols)]
        reg = LogisticRegression(C=1.0, max_iter=1500, solver="lbfgs", tol=1e-7)
        reg.fit(design[tr], y, sample_weight=w)
        pred.append(reg.predict_proba(design[te])[:, 1])
    tree = HistGradientBoostingClassifier(
        max_iter=70,
        learning_rate=0.05,
        max_leaf_nodes=7,
        l2_regularization=1,
        min_samples_leaf=12,
        early_stopping=False,
        random_state=22,
    )
    tree.fit(features[tr], y, sample_weight=w)
    pred.append(tree.predict_proba(features[te])[:, 1])
    used = np.r_[tr, te]
    a = np.arange(len(tr))
    b = np.arange(len(tr), len(used))
    base = features[used] @ features[used].T / features.shape[1]
    pred.append(krr(base, a, b, y, w))
    log = x.log.to_numpy()[used]
    condition = 1 + np.exp(-0.5 * (log[:, None] - log[None, :]) ** 2)
    for k in kernels(z, np.unique(ix[tr])):
        pred.append(krr(base + k[np.ix_(ix[used], ix[used])] * condition, a, b, y, w))
    out = np.clip(np.stack(pred, axis=1), 0, 1)
    if not np.isfinite(out).all() or out.shape != (len(te), 16):
        raise ValueError("Bad predictions")
    return out


def components(check):
    verify_inputs()
    t = getdata()
    key = pd.Index(sorted(t.key.unique()))
    z = vector_data(key)
    ix = key.get_indexer(t.key)
    x, cols = tabular(t)
    output(
        "folds.csv",
        t[["key", "name", "family", "role", "order", "cv"]].drop_duplicates("key"),
        check,
    )
    dev = t[t.cv >= 0].family.nunique()
    test = np.flatnonzero(t.cv < 0)
    for frac in FRACTIONS:
        train = np.flatnonzero((t.cv >= 0) & (t.order < round(dev * frac / 100)))
        union = np.r_[train, test]
        results = np.full((len(t), len(COMP)), np.nan)
        for fold in range(5):
            mask = t.cv.to_numpy()[train] == fold
            tr, te = train[~mask], train[mask]
            results[te] = fit(t, tr, te, z, ix, x, cols)
        results[test] = fit(t, train, test, z, ix, x, cols)
        if not np.isfinite(results[union]).all():
            raise ValueError("Incomplete predictions")
        frame = t[["test", *KEY]].copy()
        frame[COMP] = results
        output("components_" + str(frac) + ".csv.gz", frame.iloc[union], check)
        print(frac, len(train), t.iloc[train].key.nunique(), "drugs", flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check", action="store_true")
    components(args.parse_args().check)
