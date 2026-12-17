"""Cross-fit RNA, prior growth and chemistry views without listed count labels."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from image_common import HERE, KEY, MODS, ROOT, digest, load_panel, read, save

OTHER = {
    "copd": "508f3275f3347f48cc3274878750af1d62eff5a0b353eca1a4ea65f03b6ca8f6",
    "osteo": "5f763e84fb6b81ffcaa767a9388bc27b472adeacb7eb274cccc09c1950608d4c",
    "alz": "e1100bae9a9a8c94f579d02e3f696863c254e3508c25f2ce07ef796dec38f54b",
}
PRISM = "9a351c9ac619a3c40d7e3e8d218f45b03a3e49153b92f69bfe57b7a84552d19c"
LINES = ("PC3", "MCF7")


def other_cells(keys):
    files = Path(os.environ["PRODUCTS"])
    profiles = [np.full((len(keys), 978), np.nan) for _ in LINES]
    for d, expected in OTHER.items():
        with np.load(files / d / "other.npz", allow_pickle=False) as raw:
            if (
                hashlib.sha256(raw["PC3"].tobytes() + raw["MCF7"].tobytes()).hexdigest()
                != expected
            ):
                raise ValueError("Different source profile")
            base = (
                Path(os.environ[{"copd": "LUNG", "osteo": "BONE", "alz": "NEURON"}[d]])
                / "research/treatment"
            )
            np.testing.assert_array_equal(
                raw["keys"], read(base / "repurpose/universe.csv").key
            )
            idx = pd.Index(raw["keys"]).get_indexer(keys)
            for line, v in zip(LINES, profiles, strict=True):
                mat = raw[line][idx]
                choose = (
                    (idx >= 0)
                    & np.isfinite(mat).all(axis=1)
                    & ~np.isfinite(v).all(axis=1)
                )
                v[choose] = mat[choose]
    strength = [np.linalg.norm(v, axis=1) for v in profiles]
    both = np.column_stack(strength)
    similarity = np.sum(profiles[0] * profiles[1], axis=1) / np.prod(both, axis=1)
    return profiles, np.column_stack([both, similarity])


def prism(keys):
    file = ROOT / "growth_transfer/prism_features.csv.gz"
    if digest(file) != PRISM:
        raise ValueError("Changed earlier growth observations")
    a = read(file).set_index(["key", "prism_level"])
    high = [a.xs(z, level="prism_level").reindex(keys) for z in (10.0, 2.5)]
    x = np.stack(
        [
            np.column_stack([1 - t["median"] / 100, 1 - t.lung / 100, t.below80])
            for t in high
        ],
        axis=1,
    )
    # Require evidence at both levels for direct scores. Impute each missing component for the ridge fit.
    return x.min(axis=1), x.reshape(len(keys), -1), np.isfinite(x[:, :, 0]).any(axis=1)


def fill(a, tr):
    return np.where(np.isfinite(a), a, np.nanmean(a[tr], axis=0))


def standardize(x, tr):
    a = fill(x, tr)
    sd = a[tr].std(axis=0)
    return (a - a[tr].mean(axis=0)) / np.where(sd > 1e-9, sd, 1.0)


def matrix(x, tr):
    observed = np.isfinite(x).all(axis=1)
    scale = x[tr[observed[tr]]].mean(axis=0)
    z = np.where(observed[:, None], x - scale, 0.0)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-14)
    return z @ z.T


def model_set():
    a = load_panel()
    a = a[~a.role.eq("no features")][KEY].reset_index(drop=True)
    g = read(HERE / "development.csv")
    if set(g.key) != set(a.key[a.role.eq("development")]):
        raise ValueError("Unexpected label")
    high = g[g.step.le(1)]
    if high.n.min() < 2 or not high.groupby("key").size().eq(2).all():
        raise ValueError("Development observations incomplete")
    y = (1 - high.groupby("key").ratio.max()).clip(-1.0, 1.0)
    a["target"] = a.key.map(y)
    a["low"] = a.key.map(high.groupby("key").warning.min())
    if not a.fold.ge(0).equals(a.target.notna()) or not a.fold.ge(0).equals(
        a.low.notna()
    ):
        raise ValueError("Exposed outcome")
    return a


def fit(views, pr, extra, rna, profiles, x, tr, te):
    from model import kernels

    if set(x.family[tr]) & set(x.family[te]) or x.target[tr].isna().any():
        raise ValueError("Family split")
    y = x.target[tr].to_numpy()

    def ridge(k):
        a = k[np.ix_(tr, tr)] + np.eye(len(tr))
        return y.mean() + k[np.ix_(te, tr)] @ np.linalg.solve(a, y - y.mean())

    def block(inputs):
        vals = standardize(np.column_stack([inputs, ~np.isfinite(inputs)]), tr)
        return vals @ vals.T / inputs.shape[1]

    pg = block(extra)
    rmat = np.mean([matrix(q, tr) for q in profiles] + [block(rna)], axis=0)
    fp, chem, assay, drug, measured, generated, _ = kernels(views, tr)
    knn = tr[np.argsort(-fp[np.ix_(te, tr)], axis=1, kind="stable")[:, :3]]
    combined = [pg, rmat, fp, chem, assay, drug, measured]
    scores = np.column_stack(
        [
            fill(pr, tr)[te],
            ridge(pg),
            fill(rna, tr)[te],
            ridge(rmat),
            x.target.to_numpy()[knn].mean(axis=1),
            *[
                ridge(k)
                for k in (
                    fp,
                    chem,
                    assay,
                    drug,
                    measured,
                    generated,
                    np.mean([*combined, generated], axis=0),
                    np.mean(combined, axis=0),
                )
            ],
        ]
    )
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite inputs")
    return scores


def main(check):
    sys.path.insert(0, str(ROOT / "growth_transfer"))
    from model import vector_data

    x = model_set()
    keys = pd.Index(x.key)
    views = vector_data(keys)
    pr, extra, known = prism(keys)
    profiles, rna = other_cells(keys)
    x["prior"] = known
    x["rna_lines"] = np.isfinite(rna[:, :2]).sum(axis=1)
    cols = [*MODS, "Combined measured"]
    rows = []
    for size in (25, 50, 75, 100):
        y = np.full((len(x), len(cols)), np.nan)
        for fold in (-1, 0, 1, 2, 3, 4):
            eligible = x[(x.fold >= 0) & (x.fold != fold)]
            families = np.sort(eligible.order.unique())
            train = families[: int(np.ceil(len(families) * size / 100))]
            tr = eligible.index[eligible.order.isin(train)].to_numpy()
            te = x.index[x.fold.eq(fold)].to_numpy()
            y[te] = fit(views, pr, extra, rna, profiles, x, tr, te)
            rows.append(
                {
                    "size": size,
                    "fold": fold,
                    "training_drugs": len(tr),
                    "training_families": len(train),
                    "evaluation": len(te),
                }
            )
        if not np.isfinite(y).all():
            raise ValueError("Missing score")
        result = x.join(pd.DataFrame(y, columns=cols))
        save(f"inputs_{size}.csv.gz", result, check)
        print(size, len(x), flush=True)
    save("folds.csv", pd.DataFrame(rows), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    main(p.parse_args().check)
