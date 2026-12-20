"""Aggregate public D-SPIN myeloid counts by well. No single-cell measurements are exported."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

import spin_screen as ss
from blood_choose import log_cpm
from spin_screen import HERE, ROOT, D, bs, load, save, stamp

MAIN = "stimulated"
VARIANTS = {
    MAIN: (1, 20, None),
    "fifty": (1, 50, None),
    "resting": (0, 20, None),
    "first": (1, 20, 0),
    "second": (1, 20, 1),
}


def aggregate(mat, groups, width, block=12000):
    """Use 64-bit pointers even when a compressed column exceeds 2^31 nonzeros."""
    rows, cols = map(int, mat.attrs["shape"])
    ptr = mat["indptr"][:].astype(np.int64)
    if (
        mat.attrs["encoding-type"] != "csr_matrix"
        or len(groups) != rows
        or len(ptr) != rows + 1
        or ptr[0]
        or np.any(np.diff(ptr) < 0)
        or ptr[-1] != len(mat["data"])
        or ptr[-1] != len(mat["indices"])
        or groups.min() < -1
        or groups.max() >= width
    ):
        raise ValueError("Bad sparse layout")
    out = np.zeros((width, cols), dtype=np.int64)
    mass = 0
    for lo in range(0, rows, block):
        hi = min(lo + block, rows)
        m = groups[lo:hi]
        ix = np.flatnonzero(m >= 0)
        if not len(ix):
            continue
        start, end = ptr[lo], ptr[hi]
        if start == end:
            continue
        val = mat["data"][start:end]
        col = mat["indices"][start:end]
        if (
            val.min() < 0
            or not np.isfinite(val).all()
            or not np.equal(val, np.trunc(val)).all()
            or col.min() < 0
            or col.max() >= cols
        ):
            raise ValueError("Expected raw counts")
        x = csr_matrix((val, col, ptr[lo : hi + 1] - start), shape=(hi - lo, cols))
        selected = x[ix].astype(np.int64)
        del val, col, x
        # Repeated genes within a row are summed. Every selected row enters one well.
        codes, index = np.unique(m[ix], return_inverse=True)
        add = csr_matrix(
            (np.ones(len(ix), np.int64), (index, np.arange(len(ix)))),
            shape=(len(codes), len(ix)),
        )
        out[codes] += (add @ selected).toarray()
        mass += int(selected.data.sum())
        if lo % (block * 10) == 0:
            print("read", hi, rows, flush=True)
    if out.sum() != mass or mass <= 0:
        raise ValueError("Lost counts")
    return out


def inputs():
    ss.frozen()
    q = json.loads((ROOT / "predict.json").read_bytes())
    if any(stamp(HERE / k) != v for k, v in q["inputs"].items()):
        raise ValueError("Changed forecast")
    return load("wells.csv")


def extract(folder):
    wells = inputs()
    with h5py.File(ss.source(folder), "r") as f:
        ref, t = ss.meta(f)
        np.testing.assert_array_equal(
            ref.astype(str).to_numpy(), wells[ref.columns].astype(str).to_numpy()
        )
        names = pd.Index(f["var"]["_index"].asstr()[:]).str.upper().to_numpy(dtype=str)
        which = t.batch.isin(ss.RUNS) & t.cell_type_coarse.eq("Myeloid")
        gids = pd.Index(wells.sample_batch).get_indexer(t.sample_batch)
        gids[~which] = -1
        if (gids[which] < 0).any():
            raise ValueError("Unknown sample")
        np.testing.assert_array_equal(
            np.bincount(gids[which], minlength=len(wells)), wells.myeloid
        )
        counts = aggregate(f["X"], gids, len(wells))
    if counts.shape != (len(wells), len(names)):
        raise ValueError("Unexpected shape")
    np.savez(
        folder / "observations.npz",
        labels=wells.sample_batch.to_numpy(str),
        counts=counts,
        genes=names,
    )


def measured(folder, check=True):
    wells = inputs()
    with np.load(folder / "observations.npz", allow_pickle=False) as a:
        z = {k: a[k] for k in a}
    np.testing.assert_array_equal(z["labels"], wells.sample_batch)
    x = z["counts"]
    genes = pd.Index(z["genes"])
    if (
        x.shape != (912, 21145)
        or len(genes) != x.shape[1]
        or x.dtype != np.int64
        or x.min() < 0
        or (x.sum(axis=1)[wells.myeloid > 0] <= 0).any()
        or x[wells.myeloid == 0].any()
    ):
        raise ValueError("Wrong data")
    valid = ~genes.duplicated(keep=False)
    ix = genes[valid].get_indexer(load("panel.csv").gene)
    if ix.min() < 0:
        raise ValueError("Wrong genes")
    columns = np.flatnonzero(valid)[ix]
    receipt = {
        "predict": stamp(ROOT / "predict.json"),
        "wells": stamp(ROOT / "wells.csv"),
        "input": ss.SOURCE,
        "code": stamp(HERE / "spin_observe.py"),
        "parts": {k: bs.digest(v) for k, v in z.items()},
        "myeloid": int(wells.myeloid.sum()),
        "genes": len(genes),
        "molecules": int(x.sum()),
    }
    save("measurements.json", receipt, check)
    return wells, x, columns


def contrast(wells, x, columns, keys, mode):
    """Pool control counts per arm, normalize using all genes, then equalize wells within drug."""
    marker, cut, half = VARIANTS[mode]
    if (
        not keys.is_unique
        or len(wells) != len(x)
        or not wells.index.equals(pd.RangeIndex(len(wells)))
        or (wells.groupby("arm")[["batch", "marker"]].nunique() > 1).any(axis=None)
    ):
        raise ValueError("Ambiguous sample, label or control group")
    same = wells.marker.eq(marker)
    ctrl = wells[wells.control & same & (True if half is None else wells.half.eq(half))]
    totals = ctrl.groupby("arm").myeloid.sum()
    groups = totals[totals >= cut].index
    if not len(groups):
        raise ValueError("No eligible controls")
    pool = np.stack([x[ctrl.index[ctrl.arm == g]].sum(axis=0) for g in groups])
    data = wells[
        (~wells.control)
        & same
        & wells.inchikey.isin(keys)
        & wells.myeloid.ge(cut)
        & wells.arm.isin(groups)
    ].copy()
    data["used_controls"] = data.arm.map(totals)
    if data.empty:
        raise ValueError("No eligible drugs")
    control = groups.get_indexer(data.arm)
    ix = keys.get_indexer(data.inchikey)
    if min(control.min(), ix.min()) < 0 or not keys.is_unique:
        raise ValueError("Mixed controls")
    delta = log_cpm(x[data.index])[:, columns] - log_cpm(pool)[control][:, columns]
    number = np.bincount(ix, minlength=len(keys))
    profile = np.zeros((len(keys), len(columns)))
    np.add.at(profile, ix, delta / number[ix, None])
    if mode == MAIN and not number.min():
        raise ValueError("Missing test compounds")
    index = np.flatnonzero(number)
    table = (
        data.groupby("inchikey")
        .agg(
            wells=("batch", "size"),
            batch=("batch", lambda z: "|".join(sorted(set(z)))),
            cells=("myeloid", "sum"),
            minimum_controls=("used_controls", "min"),
        )
        .loc[keys[index]]
        .reset_index()
    )
    table.insert(0, "condition", mode)
    return index, table, profile[index]


def run(folder, do_extract, check):
    if do_extract:
        extract(folder)
    wells, x, columns = measured(folder, check)
    keys = pd.Index(ss.frozen().inchikey)
    rows = []
    for name in VARIANTS:
        ix, t, _y = contrast(wells, x, columns, keys, name)
        rows.append(t)
        print(D, name, len(ix), t.wells.sum(), t.cells.sum(), len(columns), flush=True)
    save("samples.csv", pd.concat(rows, ignore_index=True), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.extract, a.check)
