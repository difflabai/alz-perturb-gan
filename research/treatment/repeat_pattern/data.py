"""Assemble and lock single-plate observations. The other plate is never an input."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "repeat_value"))
import learn
import roster as r

fit_line = learn.fit_line
scale = learn.scale

UNIT = r.UNIT
ID = r.ROW
STUDY = r.STUDY
BIN = UNIT + ["side"]
ORDER = BIN + ["rank", "rna_plate"]
BANKS = [
    "Mean",
    "First",
    "First and level",
    "Reference",
    "Measured only",
    "Level bin",
    "Controls and level",
    "Generated and level",
    "Profile 0.1",
    "Profile 1",
    "Profile 10",
    "Profile 100",
    "Profile 1000",
    "Clipped",
    "Signed",
    "Magnitude",
]
ALPHAS = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])
SEEDS = [22, 251]
SAVED = "Profile"
BASE = "Reference"
DIRECT = "First"
MEASURED = "Profile measured"
RIDGE = "Bridge regression"
KEY = ID + ["side"]
CACHE = Path(os.environ.get("RP", ".")) / STUDY


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(file, **kwargs):
    return r.read(HERE / file, **kwargs)


def write(file, items, check):
    r.dump(str(HERE / file), items, check)


def bin_id(rank):
    return int(rank[:8], 16) % 2


def project(scores, d):
    cols = np.isfinite(d)
    y = d[cols] - d[cols].mean()
    v = scores[:, cols]
    v = v - v.mean(axis=1, keepdims=True)
    return -(v @ y) / (np.linalg.norm(y) * np.linalg.norm(v, axis=1))


def samples(train):
    name = "wider_plates/wells.csv.gz" if train else "quality/wells.csv.gz"
    w = read(
        "../" + name, usecols=ID + ["sample_id", "rna_well", "qc_pass", "project_code"]
    )
    if w.duplicated("sample_id").any():
        raise ValueError("Repeated sample")
    return w[w.qc_pass.eq(1)].copy()


def features(inventory, train):
    source = Path(os.environ["DEV" if train else "MAT"]) / "instances.npz"
    expected = (
        "fce216d91fb687effe8f8a13945a980887ac9f736fece78465fa20cfac495c2e"
        if train
        else "2f0a16f5885ee91a48aa3ec022e746337c58c1e81a2691d4791b344fbf1b81c3"
    )
    w = samples(train).merge(inventory[ID], on=ID, how="inner", validate="m:1")
    if (
        w.groupby(ID).ngroups != len(inventory)
        or w.groupby(["rna_plate", "rna_well"])[UNIT].nunique().to_numpy().max() > 1
    ):
        raise ValueError("Bad plate roster")
    directions = read("../repurpose/contrasts.csv.gz")
    with np.load(source, allow_pickle=False) as f:
        x = f["values"]
        np.testing.assert_array_equal(f["genes"], directions.gene.to_numpy())
        if (
            x.dtype != np.float32
            or hashlib.sha256(memoryview(x)).hexdigest() != expected
            or x.shape[1] != 978
        ):
            raise ValueError("Check the locked instance archive")
        ix = pd.Index(f["ids"]).get_indexer(w.sample_id)
        if ix.min() < 0 or not w.sample_id.is_unique:
            raise ValueError("Missing ID")
        raw = pd.DataFrame(x[ix].astype(float))
    if not np.isfinite(raw.to_numpy()).all() or (raw == -666).any().any():
        raise ValueError("Bad gene data")
    group = ID + ["rna_well"]
    raw[group] = w[group]
    plate = raw.groupby(group).mean().groupby(level=ID).mean()
    z = plate.loc[pd.MultiIndex.from_frame(inventory[ID])].to_numpy()
    project_map = w.groupby("rna_plate").project_code
    if not project_map.nunique().eq(1).all():
        raise ValueError("Project code")
    if not train:
        np.testing.assert_array_equal(
            inventory.rna_plate.map(project_map.first()), inventory.project
        )
    for v in ["direct", "separate"]:
        np.testing.assert_allclose(
            project(z, directions[v].to_numpy()), inventory[v], rtol=0, atol=2e-12
        )
    return z


def roster():
    tr = r.development().drop(columns=["target", *r.VIEWS])
    te = r.testing().drop(columns=r.VIEWS)
    single = read("../equal_repeats/levels.csv.gz", usecols=UNIT + ["within", "plates"])
    single = single[single.plates.eq(1) & single.within]
    if len(single):
        x = read(
            "../equal_repeats/plates.csv.gz",
            usecols=ID
            + ["direct", "separate", "adjusted_direct", "controls", "rank", "project"],
        )
        x = x.merge(single, on=UNIT, validate="m:1")
        assert len(x) == len(single)
        x["adjusted"] = x.adjusted_direct.fillna(x.direct)
        x["log level"] = np.log10(x.pert_dose)
        _, held, fam = r.panels()
        x = x.merge(fam, on="key", validate="m:1")
        x["common"] = x.key.isin(held.key)
        if set(x) != set(te):
            raise ValueError(("single", set(x) ^ set(te)))
        te = pd.concat([te, x], ignore_index=True)
    for col in ["key", "family", "inchikey", "old_family"]:
        if set(tr[col].dropna()) & set(te[col].dropna()):
            raise ValueError("Overlap " + col)
    rows = []
    for i, df in enumerate([tr, te]):
        if (
            df.duplicated(ID).any()
            or not df.rna_plate.map(lambda s: r.digest("well-review-20261216|" + s))
            .eq(df["rank"])
            .all()
        ):
            raise ValueError("Check IDs")
        df["side"] = df["rank"].map(bin_id)
        df["available"] = df.groupby(BIN).key.transform("size")
        df["single"] = df.plates.eq(1)
        df = df[(df.available >= 2) | df.single].sort_values(ORDER, ignore_index=True)
        if df.family.isna().any() or (i == 0 and df.single.any()):
            raise ValueError("Bad data")
        rows.append(df)
    tr, te = rows
    test = te[te.common & te.pert_dose.eq(10) & ~te.single]
    assert test.key.nunique() == {"copd": 376, "osteo": 126, "alz": 153}[STUDY]
    for side in [0, 1]:
        check(tr[tr.side.ne(side)], te[te.side.eq(side)])
    return rows


def check(tr, te):
    for col in ["rna_plate", "key", "family", "inchikey"]:
        if set(tr[col]) & set(te[col]):
            raise ValueError("Overlap " + col)
    if set(tr.fold) != set(range(5)) or tr.groupby("family").fold.nunique().max() != 1:
        raise ValueError("folds")


def target(tr):
    g = tr.groupby(BIN)
    if not g.key.transform("size").eq(tr.available).all() or tr.available.min() < 2:
        raise ValueError("counterpart")
    return ((g.direct.transform("sum") - tr.direct) / (tr.available - 1)).to_numpy()


def mass(df):
    count = df.groupby("key").pert_dose.transform("nunique")
    q = 1 / (
        count
        * df.groupby(UNIT).side.transform("nunique")
        * df.groupby(BIN).key.transform("size")
    )
    np.testing.assert_allclose(q.groupby(df.key).sum(), 1)
    return q.to_numpy()


def archive(train):
    return CACHE / ("dev.npy" if train else "test.npy")


def build():
    CACHE.mkdir(parents=True, exist_ok=True)
    tr, te = roster()
    for training, df in [(True, tr), (False, te)]:
        z = features(df, training)
        np.save(archive(training), z, allow_pickle=False)
        print(
            STUDY,
            training,
            df.key.nunique(),
            len(df),
            df.single.sum(),
            file_sha(archive(training)),
        )


if __name__ == "__main__":
    build()
