"""Independently aggregate sci-Plex raw counts by plate, cell line and repeat."""

import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from models import HERE
from prepare import packed
from register_study import gene_map, observations

MATRIX = "7566033538f64e0b1574169b59988b1954b39955527422bab1d875389b69cf66"


def raw(cache, obs, groups, human, columns):
    order = ["plate", "cell_line", "replicate", "perturbation", "level"]
    labels = pd.MultiIndex.from_frame(obs.assign(level=obs.dose_value / 1000)[order])
    ix = pd.MultiIndex.from_frame(groups[order]).get_indexer(labels)
    n = groups.shape[0]
    lookup = np.full(799317, -1)
    lookup[obs.index] = ix
    np.testing.assert_array_equal(np.bincount(ix[ix >= 0]), groups.cells)
    gene = np.full(110984, -1, dtype=int)
    gene[np.flatnonzero(human)] = 0
    gene[columns] = np.arange(1, len(columns) + 1)
    counts = np.zeros((n, len(columns) + 1), dtype=np.int64)
    h = hashlib.sha256()
    with h5py.File(cache / "sci3full.h5ad") as f:
        p = f["X/indptr"][:].astype(np.int64)
        data, indices = f["X/data"], f["X/indices"]
        if not p[-1] == len(data) == len(indices) == 1007419688:
            raise ValueError("Matrix size")
        for start in range(0, len(p) - 1, 8192):
            end = min(start + 8192, len(p) - 1)
            a = slice(p[start], p[end])
            values = data[a]
            block = np.empty((len(values), 3), dtype="<u4")
            block[:, 0] = indices[a]
            block[:, 1] = np.repeat(np.arange(start, end), np.diff(p[start : end + 1]))
            block[:, 2] = values
            if not np.array_equal(block[:, 2], values):
                raise ValueError("Non-integral count")
            h.update(block)
            rows = lookup[block[:, 1]]
            cols = gene[block[:, 0]]
            keep = (rows >= 0) & (cols >= 0)
            counts += csr_matrix(
                (block[keep, 2].astype(np.int64), (rows[keep], cols[keep])),
                shape=counts.shape,
            ).toarray()
    if h.hexdigest() != MATRIX:
        raise ValueError("GEO counts and processed matrix differ")
    counts[:, 0] = counts.sum(1)
    return counts


def main(cache, lincs):
    obs, _ = observations(cache)
    human, g = gene_map(cache, lincs)
    groups = pd.read_csv(HERE / "plates.csv", float_precision="round_trip")
    assert list(groups.group) == list(range(len(groups)))
    assert g.to_csv(index=False) == (HERE / "genes.csv").read_text()
    counts = raw(cache, obs, groups, human, g.raw_index.to_numpy())
    df = pd.DataFrame(counts, columns=["human_total", *g.gene_symbol])
    df.insert(0, "group", groups.group)
    if (df.human_total <= 0).any():
        raise ValueError("Missing group")
    (HERE / "counts.csv.gz").write_bytes(packed(df))
    print(
        len(df),
        groups.cells.sum(),
        counts[:, 0].sum(),
        hashlib.sha256((HERE / "counts.csv.gz").read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("lincs", type=Path)
    options = p.parse_args()
    main(options.cache, options.lincs)
