"""Build the external LINCS inputs from the locked signature rows."""

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from spin_screen import ROOT, bs, frozen, lib, load, save, stamp


def roster():
    t = load("levels.csv.gz")
    return t[t.selected].sort_values("row", ignore_index=True)


def extract(folder):
    frozen()
    if not __debug__:
        raise ValueError("Do not skip file verification")
    matrix = Path(os.environ["LINCS"]) / "cp_coeff_mat.gctx"
    s = roster()
    print("Checking matrix", flush=True)
    lib.verify(matrix)
    with h5py.File(matrix, "r") as h:
        ids = h["0/META/COL/id"][:].astype(str).ravel()
        genes = h["0/META/ROW/id"][:].astype(str).ravel()
        if (len(ids), len(genes)) != (718157, 12327) or not pd.Index(genes).is_unique:
            raise ValueError("Matrix changed")
        a = h["0/DATA/0/matrix"]
        if a.shape != (len(ids), len(genes)):
            raise ValueError("Bad dimensions")
        idx = s.row.to_numpy()
        np.testing.assert_array_equal(ids[idx], s.sig_id)
        print("Reading", len(s), "signatures", flush=True)
        v = lib.select(a, idx)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite LINCS values")
    target = bs.bv.external(folder) / "profiles.npz"
    output = {"genes": genes, "signatures": ids[idx], "values": v}
    if target.is_file():
        with np.load(target, allow_pickle=False) as f:
            for k, y in output.items():
                np.testing.assert_array_equal(y, f[k])
    else:
        with target.open("xb") as f:
            np.savez(f, **output)


def profiles(folder, check=True):
    keys = frozen().inchikey
    sig = roster()
    with np.load(folder / "profiles.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in f}
    np.testing.assert_array_equal(data["signatures"], sig.sig_id)
    if (
        set(sig.inchikey) != set(keys)
        or not sig.row.is_monotonic_increasing
        or not sig.sig_id.is_unique
    ):
        raise ValueError("Wrong roster")
    register = {
        "inputs": stamp(ROOT / "source.json"),
        "reference": lib.ETAG,
        "checksums": {k: bs.digest(v) for k, v in data.items()},
    }
    save("lincs.json", register, check)
    panel = load("panel.csv")
    ix = pd.Index(data["genes"]).get_indexer(panel.gene)
    if ix.min() < 0:
        raise ValueError("Missing gene")
    print(
        len(keys), "drugs", len(sig), "signatures", len(ix), "shared genes", flush=True
    )
    return sig, panel, data["values"][:, ix]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.extract:
        extract(a.folder)
    profiles(a.folder, a.check)
