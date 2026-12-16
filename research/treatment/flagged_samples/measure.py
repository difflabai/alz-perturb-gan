"""Aggregate flagged plates and write modeling inputs without any reserved response."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# isort: off
from collect import KEY, PLATE, QUALITY, REPOS, read
from project import PINS as EARLIER
from project import group, project, views
from tables import emit, frame, rank
# isort: on


PINS = {
    "instances.csv": "ce2ea09aea421c713ef912b5a1bed699253f425b053169241cb9756adad4127e",
    "controls.csv": "78ffbc4216c58ae9f4a2a1d45b43d199b942efa538a92c437ada8f322daefb15",
    "instances": "27a0bca0dee8c67e9e361bc5632c16e0ac265b81591541c92bcd9d526386b18e",
}
GROUP = ["study", "key", "family", "name", "role", "pert_dose"]


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(path)


def archive(prior, extra, kind, selected, genes):
    ids = []
    values = []
    for folder, pins in [(prior, EARLIER), (extra, PINS)]:
        if kind not in pins:
            continue
        with np.load(folder / (kind + ".npz"), allow_pickle=False) as a:
            x = a["values"]
            z = pd.Index(a["ids"])
            if (
                x.dtype != np.float32
                or not np.isfinite(x).all()
                or (x == -666).any()
                or hashlib.sha256(x.tobytes()).hexdigest() != pins[kind]
                or not z.is_unique
            ):
                raise ValueError("Changed source")
            np.testing.assert_array_equal(genes, a["genes"])
            ids.extend(z)
            values.append(x)
    j = pd.Index(ids).get_indexer(selected)
    if not selected.is_unique or j.min() < 0:
        raise ValueError("Changed sample")
    return np.concatenate(values)[j].astype(float)


def matrices(old, new):
    for f in ["instances.csv", "controls.csv"]:
        verify(new / f, PINS[f])
    w, c = (read(new / f) for f in ["instances.csv", "controls.csv"])
    if len(c.merge(w, on=["rna_plate", "rna_well"])) or set(w.sample_id) & set(
        c.sample_id
    ):
        raise ValueError("Control reused")
    if (
        not w.qc_pass.eq(0).equals(w.flagged)
        or not (
            w.overlap == (w.flagged & w.groupby(PLATE).qc_pass.transform("max").gt(0))
        ).all()
    ):
        raise ValueError("Quality flags")
    if set(w[w.role.eq("development")].family) & set(w[w.role.eq("listed")].family):
        raise ValueError("Related drugs")
    genes = frame(REPOS["copd"] / "repurpose/contrasts.csv.gz").gene
    x = archive(old, new, "instances", w.sample_id, genes)
    y = archive(old, new, "controls", c.sample_id, genes)
    if np.ptp(x, axis=1).min() == 0 or np.ptp(y, axis=1).min() == 0:
        raise ValueError("Exclude flat profile")
    return w, c, x, y, genes


def panels(data, d):
    w, c, x, y, genes = data
    u = w.study.eq(d)
    z = c.study.eq(d)
    axis = frame(REPOS[d] / "repurpose/contrasts.csv.gz")
    np.testing.assert_array_equal(genes, axis.gene)
    return w[u].reset_index(drop=True), c[z].reset_index(drop=True), x[u], y[z], axis


def passing(t, x, axis):
    # The caller subsets treatment plates BEFORE any access to response values.
    if (
        t.qc_pass.ne(1).any()
        or (t.groupby(["rna_plate", "rna_well"]).key.nunique() > 1).any()
    ):
        raise ValueError("Passing plates only")
    a, v = group(t, x, [*KEY, "rna_plate", "rna_well"])
    p, y = group(a, v, PLATE)
    series = t[PLATE + ["project_code"]].drop_duplicates()
    p = p.merge(series, how="left", on=PLATE, validate="1:1")
    p["hash"] = p.rna_plate.map(rank)
    b, z = group(p, y, KEY)
    averages = b.join(views(z, axis))
    averages["passing"] = p.groupby(KEY).size().to_numpy()
    first = p["hash"].eq(p.groupby(KEY)["hash"].transform("min"))
    if first.sum() != len(averages):
        raise ValueError("Ordering")
    q = p[first][KEY].reset_index(drop=True)
    q["initial"] = project(y[first], axis.direct.to_numpy())
    averages = averages.merge(q, on=KEY, validate="1:1")
    if not first.all():
        l, Z = group(p, y, KEY, ~first)
        l["rest"] = project(Z, axis.direct.to_numpy())
        averages = averages.merge(l, on=KEY, how="left", validate="1:1")
    else:
        averages["rest"] = np.nan
    return averages, p, y


def flagged(t, c, x, y, axis):
    v = t.flagged & ~t.overlap
    a = t[v].reset_index(drop=True)
    if a.duplicated(PLATE).any() or a.duplicated(["rna_plate", "rna_well"]).any():
        raise ValueError("Must aggregate repeated wells")
    # No such duplicates occur for flags in this release.
    f = x[v].copy()
    a = a.join(views(f, axis, "flag_"))
    ctrl, C = group(c, y, ["rna_plate", "rna_well"])
    p, U = group(ctrl, C, ["rna_plate"])
    a["controls"] = (
        a.rna_plate.map(ctrl.groupby("rna_plate").size()).fillna(0).astype(int)
    )
    ok = a.controls.ge(4)
    index = pd.Index(p.rna_plate).get_indexer(a[ok].rna_plate)
    if (index < 0).any():
        raise ValueError("Missing solvent")
    corrected = f.copy()
    corrected[ok] -= U[index]
    a["corrected"] = project(corrected, axis.direct.to_numpy())
    a["has_controls"] = ok.astype(int)
    a["row"] = a.rna_well.str[0].map(ord) - 65
    a["column"] = a.rna_well.str[1:].astype(int) - 1
    a["edge"] = a.row.isin([0, 15]) | a.column.isin([0, 23])
    q, V = group(a, f, GROUP)
    b, B = group(a, corrected, GROUP)
    pd.testing.assert_frame_equal(q, b)
    q = q.join(views(V, axis, "flag_"))
    q["corrected"] = project(B, axis.direct.to_numpy())
    q["sd"] = V.std(axis=1)
    q["log_level"] = np.log10(q.pert_dose)
    g = a.groupby(GROUP)
    q["n_flags"] = g.size().to_numpy()
    q["spread"] = (g.flag_direct.max() - g.flag_direct.min()).to_numpy()
    q["min_flag"] = g.flag_direct.min().to_numpy()
    q["max_flag"] = g.flag_direct.max().to_numpy()
    q["projects"] = g.project_code.agg(lambda u: "|".join(sorted(set(u)))).to_numpy()
    q["rep"] = q.projects.eq("REP").astype(int)
    for col in ["row", "column", "edge", "controls", "has_controls", *QUALITY]:
        q[col] = g[col].mean().to_numpy()
    return q, V, a


def arrays(old, new, check):
    data = matrices(old, new)
    feature, plate, train, x = [], [], [], []
    for d in REPOS:
        w, c, X, Y, axis = panels(data, d)
        q, Z, a = flagged(w, c, X, Y, axis)
        count = w[w.qc_pass.eq(1)].groupby(KEY).rna_plate.nunique()
        q["available"] = (
            pd.MultiIndex.from_frame(q[KEY]).map(count).fillna(0).astype(int)
        )
        tr = w.role.eq("development") & w.qc_pass.eq(1)
        y, _, _ = passing(w[tr], X[tr], axis)
        z = q[q.role.eq("development") & q.available.gt(0)][KEY + ["available"]].merge(
            y, on=KEY, validate="1:1"
        )
        if not z.available.eq(z.passing).all() or len(y) != len(z):
            raise ValueError("Training outcomes")
        feature.append(q)
        plate.append(a)
        train.append(z)
        x.append(Z)
        print(d, len(q), len(z), len(a), flush=True)
    f = pd.concat(feature, ignore_index=True)
    v = np.concatenate(x)
    if not np.isfinite(v).all() or f.duplicated(KEY).any() or len(f) != len(v):
        raise ValueError("Invalid features")
    np.save(new / "vectors.npy", v)
    emit(Path("flagged.csv.gz"), f, check)
    emit(Path("plates.csv.gz"), pd.concat(plate, ignore_index=True), check)
    emit(Path("development.csv"), pd.concat(train, ignore_index=True), check)
    print("vectors", hashlib.sha256(v.tobytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    arrays(args.previous, args.new, args.check)
