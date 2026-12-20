"""Use only public OP3 myeloid vehicle counts to build the inference context."""

import argparse
import sys
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "donor_check"
sys.path.insert(0, str(OLD))
import design
from donor_io import BLOOD, population, read

B = HERE / "blood"
NDRUGS = 141
TEST = "test"
VEHICLE = "vehicle"
MIN = 20
GROUPS = {
    "myeloid": ("cell_type", "Myeloid cells"),
    "Tcell": ("cell_type", "T cells"),
    "original": ("cell_type_orig", "Myeloid cells"),
}


def candidates():
    wells = read("blood_wells.csv.gz")
    t = design.structures(wells)
    t = t[t.kind == TEST].copy().sort_values("inchikey", ignore_index=True)
    if len(t) != NDRUGS or t.inchikey.duplicated().any() or not t.level.eq(1).all():
        raise ValueError("Invalid compound panel")
    v = wells[wells.kind.eq(VEHICLE)].set_index("batch", verify_integrity=True)
    if not v.myeloid.ge(MIN).all() or len(v) != 48:
        raise ValueError("Missing vehicle")
    q = wells[wells.kind.eq(TEST)]
    counts = q.groupby("drug").myeloid.min()
    if (
        not q.groupby("drug").unit.nunique().eq(3).all()
        or not q.batch.isin(v.index).all()
    ):
        raise ValueError("Wrong donors")
    t["min_cells"] = t.drug.map(counts)
    t["eligible"] = t.min_cells.ge(MIN)
    if t.eligible.sum() != 121:
        raise ValueError("Changed eligibility")
    # Same full-structure join in all projects. Do not infer clinical
    # availability in one indication from a match in a different roster.
    p = population()[
        ["inchikey", "key", "name", "free_peak_min_uM", "free_peak_max_uM", "result"]
    ]
    u = t.merge(p, on="inchikey", how="left", validate="1:1")
    u["roster"] = u.key.notna()
    u["in_range"] = u.level.le(pd.to_numeric(u.free_peak_max_uM, errors="coerce"))
    return u


def external(path):
    p = path.resolve()
    if p.is_relative_to(HERE.parents[2]):
        raise ValueError("Keep individual observations outside the repository")
    p.mkdir(mode=0o700, exist_ok=True, parents=True)
    return p


def cells(source):
    p = source / BLOOD
    if not p.exists():
        p = source / ("ranges_" + BLOOD)
    obs = design.op_frame(p)
    wells = design.blood_meta(obs)
    design.save("blood_wells.csv.gz", wells, True)
    row = pd.Index(wells.id).get_indexer(
        obs.plate_name.astype(str) + "_" + obs.well.astype(str)
    )
    if (row < 0).any() or len(row) != 298087:
        raise ValueError("Misaligned wells")
    return p, obs, wells, row


def aggregate(source, folder, *, controls):
    output = external(folder) / ("vehicle.npz" if controls else "measured.npz")
    p, obs, wells, row = cells(source)
    ref = read("raw.csv").iloc[0]
    names = [*GROUPS]
    mask = (
        wells.kind.eq(VEHICLE).to_numpy()
        if controls
        else np.ones(len(wells), dtype=bool)
    )
    idx = np.cumsum(mask) - 1
    assignment = idx[row]
    target = mask[row]
    categories = np.stack(
        [obs[c].eq(label).to_numpy() & target for c, label in GROUPS.values()]
    )
    w = wells.loc[mask].reset_index(drop=True)
    with h5py.File(p, "r") as file:
        counts = file["raw/X"]
        genes = file["raw/var/_index"].asstr()[:].astype(str)
        ptr = counts["indptr"][:].astype(np.int64)
        if (
            sha256(ptr.tobytes()).hexdigest() != ref.indptr
            or sha256("\n".join(genes).encode()).hexdigest() != ref.symbols
            or len(genes) != ref.genes
            or not pd.Index(genes).is_unique
            or len(ptr) != len(row) + 1
            or ptr[0] != 0
            or np.any(np.diff(ptr) < 0)
            or tuple(counts.attrs["shape"]) != (len(row), len(genes))
            or ptr[-1] != len(counts["data"])
            or ptr[-1] != len(counts["indices"])
        ):
            raise ValueError("Invalid raw counts matrix")
        out = np.zeros((len(w) * len(names), len(genes)), dtype=np.int64)
        raw_hash, index_hash = sha256(), sha256()
        for first in range(0, len(row), 4096):
            last = min(first + 4096, len(row))
            a, b = ptr[first], ptr[last]
            values = counts["data"][a:b]
            col = counts["indices"][a:b]
            raw_hash.update(values.tobytes())
            index_hash.update(col.tobytes())
            if (
                not np.isfinite(values).all()
                or values.min() <= 0
                or not np.equal(values, values.round()).all()
                or col.min() < 0
                or col.max() >= len(genes)
            ):
                raise ValueError("Invalid integer counts")
            group, k = np.where(categories[:, first:last])
            if len(k):
                # Skip all drug rows in the vehicle-only preparation.
                z = csr_matrix(
                    (values.astype(np.int64), col, ptr[first : last + 1] - a),
                    shape=(last - first, len(genes)),
                )
                key = group * len(w) + assignment[first + k]
                select = csr_matrix(
                    (np.ones(len(k), np.int64), (key, k)),
                    shape=(len(out), last - first),
                )
                subtotal = (select @ z).tocoo()
                np.add.at(out, (subtotal.row, subtotal.col), subtotal.data)
        if (
            raw_hash.hexdigest() != ref["data"]
            or index_hash.hexdigest() != ref["indices"]
        ):
            raise ValueError("OP3 count hash mismatch")
    out = out.reshape(len(names), len(w), len(genes))
    for i, k in enumerate(names):
        n = np.bincount(assignment[categories[i]], minlength=len(w))
        np.testing.assert_array_equal(n, w[k])
        if np.any((out[i].sum(1) > 0) != (n > 0)):
            raise ValueError("Unexpected empty well")
    if not controls:
        with np.load(folder / "vehicle.npz", allow_pickle=False) as prev:
            np.testing.assert_array_equal(prev["genes"], genes)
            np.testing.assert_array_equal(
                prev["values"], out[:, w.kind.eq(VEHICLE).to_numpy()]
            )
    np.savez_compressed(
        output,
        genes=genes,
        values=out,
        ids=w.id.to_numpy(str),
        groups=np.asarray(names),
    )
    print(output.name, out.shape, "verified", flush=True)


def vehicle(folder):
    w = read("blood_wells.csv.gz")
    w = w[w.kind.eq(VEHICLE)]
    with np.load(folder / "vehicle.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(w.id.to_numpy(str), z["ids"])
        np.testing.assert_array_equal(z["groups"], list(GROUPS))
        mat = z["values"][0]
        cols = pd.Index(z["genes"]).str.upper()
    if len(w) != 48 or len(cols) != 21265 or not cols.is_unique or mat.min() < 0:
        raise ValueError("Incorrect control selection")
    return pd.DataFrame(mat, index=w.unit, columns=cols).groupby(level=0).sum()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--measure", action="store_true")
    a = p.parse_args()
    aggregate(a.source, a.folder, controls=not a.measure)
