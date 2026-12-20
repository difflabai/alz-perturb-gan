"""Cache measured inputs in a private replay directory. Withhold the second reading."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import repeat_measures as fm
from retest_roster import (
    ADD,
    HERE,
    LEVEL,
    OLD,
    OUT,
    PLATE,
    D,
    P,
    digest,
    locked,
    read,
    save,
)


def build_series(t, plates, listed, wide):
    old, axes = fm.material()
    fm.frozen()
    roster = read(OUT / "allocation.csv.gz")
    series = []
    raw = []
    for src, folder in [(OLD, listed), (ADD, wide)]:
        a, x = fm.collect(roster, src, folder, old, later=True)
        by = pd.MultiIndex.from_frame(a[PLATE])
        idx = by.get_indexer(pd.MultiIndex.from_frame(plates[PLATE]))
        use = idx >= 0
        b = plates[use].copy()
        v = x[idx[use]]
        known = a.iloc[idx[use]].reset_index(drop=True)
        np.testing.assert_array_equal(b.controls, known.controls)
        if not b["rank"].eq(known["rank"].to_numpy()).all():
            raise ValueError("Different archive order")
        solvent = (
            read(folder / "solvents.csv")
            if src == OLD
            else read(ADD + "solvents.csv.gz")
        )
        c = solvent[solvent.study == D]
        names, count, centre = fm.solvent(folder, c, old.index)
        np.testing.assert_array_equal(b.controls, b.rna_plate.map(count).fillna(0))
        take = b.controls.ge(4) & b.order.eq(1)
        ctrl = pd.Index(names).get_indexer(b.rna_plate[take])
        if min(ctrl) < 0:
            raise ValueError("Missing control")
        b["adjusted"] = np.nan
        b.loc[take, "adjusted"] = fm.scores(
            v[take] - centre[ctrl], old.index, axes
        ).direct.to_numpy()
        b["status"] = known.most.to_numpy()
        series.append(b)
        raw.append(v)
    q = pd.concat(series, ignore_index=True)
    pd.testing.assert_frame_equal(
        q.loc[:, plates.columns].sort_values(["key", "order"], ignore_index=True),
        plates,
        check_exact=True,
    )
    x = np.concatenate(raw)
    first = q.order.eq(1).to_numpy()
    if (
        q.loc[first, "key"].duplicated().any()
        or set(q.loc[first, "key"]) != set(t.key)
        or not q.loc[~first].adjusted.isna().all()
    ):
        raise ValueError("First plate ambiguity")
    ix = pd.Index(q.key[first]).get_indexer(t.key)
    start = x[first][ix]
    y = q.loc[first].iloc[ix].reset_index(drop=True)
    if not y.key.equals(t.key):
        raise ValueError("Misaligned first plate")
    ref = fm.scores(start, old.index, axes)
    ref["adjusted"] = y.adjusted
    ref["status"] = y.status
    ref["key"] = t.key
    by, other = fm.group(q.loc[~first].reset_index(drop=True), x[~first], LEVEL)
    pd.testing.assert_frame_equal(by, t[LEVEL], check_exact=True)
    after = fm.scores(other, old.index, axes)
    individual = fm.scores(x, old.index, axes)
    published = read(
        OUT / "plates.csv.gz", PLATE + ["direct", "generated", "adjusted_direct"]
    )
    chk = q[PLATE].merge(published, on=PLATE, validate="1:1", how="left")
    np.testing.assert_allclose(
        chk.loc[first, "adjusted_direct"],
        y.set_index("key").adjusted.reindex(q.key[first]),
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    )
    for name in ["direct", "generated"]:
        np.testing.assert_allclose(individual[name], chk[name], rtol=0, atol=1e-12)
        after["min_" + name] = (
            individual[name].groupby(q.key).min().reindex(t.key).to_numpy()
        )
    after["key"] = t.key
    if not (q.groupby("key").size().reindex(t.key).to_numpy() == t.n).all():
        raise ValueError("Missing plate")
    return ref, after, start, old.index.to_numpy().astype(str)


def run(listed, wide, cache, check):
    t, plates = locked()
    folder = cache / D
    if folder.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Private replay directory required")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    first, response, x, genes = build_series(t, plates, listed, wide)
    for k, u in [("first", first), ("target", response)]:
        dest = folder / (k + ".csv")
        v = u.to_csv(index=False, float_format="%.17g")
        if check:
            if dest.read_text() != v:
                raise ValueError("Changed " + k)
        else:
            dest.write_text(v)
    f = folder / "first.npz"
    if check:
        with np.load(f, allow_pickle=False) as raw:
            for k, v in {
                "x": x,
                "genes": genes,
                "ids": t.key.to_numpy().astype(str),
            }.items():
                np.testing.assert_array_equal(raw[k], v)
    else:
        np.savez(f, x=x, genes=genes, ids=t.key.to_numpy().astype(str))
    meta = {
        "code": digest(HERE / "retest_reads.py"),
        "inputs": digest(P / "inputs.json"),
        "files": {
            k: digest(folder / k) for k in ["first.csv", "target.csv", "first.npz"]
        },
    }
    save("data.json", meta, check)
    print(
        D, len(t), len(plates), x.shape, int(first.adjusted.notna().sum()), flush=True
    )


def material(t, cache):
    folder = cache / D
    meta = json.loads((P / "data.json").read_text())
    if (
        meta["code"] != digest(HERE / "retest_reads.py")
        or meta["inputs"] != digest(P / "inputs.json")
        or meta["files"]
        != {k: digest(folder / k) for k in ["first.csv", "target.csv", "first.npz"]}
    ):
        raise ValueError("Changed input cache")
    with np.load(folder / "first.npz", allow_pickle=False) as raw:
        x = raw["x"]
        np.testing.assert_array_equal(raw["ids"], t.key)
    if x.shape != (len(t), 978) or not np.isfinite(x).all():
        raise ValueError("Invalid first profiles")
    direct, other = [read(folder / (k + ".csv")) for k in ["first", "target"]]
    if not direct.key.equals(t.key) or not other.key.equals(t.key):
        raise ValueError("Wrong split")
    return direct, other, x


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["listed", "wide", "cache"]:
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
