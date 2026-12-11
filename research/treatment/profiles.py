"""Rebuild two disjoint donor-average inputs from the public PsychAD microglia slice."""

import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
SOURCE_SHA = "9f0089cca6d2d9a824004e78108c57ea1d9ab9d9e6c165c49cb636c595cf01d7"


def build(path):
    with path.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == SOURCE_SHA
    with h5py.File(path) as a:
        x = a["X"]
        counts = sparse.csr_matrix(
            (x["data"][:], x["indices"][:], x["indptr"][:]), shape=x.attrs["shape"]
        )
        ids = a["obs/donor_id/codes"][:].astype(int)
        labels = a["obs/diagnosis"]
        group = labels["categories"].asstr()[:][labels["codes"][:]]
        symbols = a["var/feature_name"]
        genes = symbols["categories"].asstr()[:][symbols["codes"][:]]
    donors, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
    assert (group == group[first][inverse]).all() and min(donors) >= 0
    membership = sparse.csr_matrix((np.ones(len(ids)), (inverse, np.arange(len(ids)))))
    totals = membership @ counts
    bulk = totals.multiply(1e4 / np.asarray(totals.sum(axis=1)))
    bulk = np.log1p(bulk.toarray())
    case = bulk[group[first] == "Alzheimer"]
    control = bulk[group[first] == "control"]
    assert (len(case), len(control)) == (325, 260)
    # Use the stable order of donor codes in the pinned slice. Average each person once.
    frame = pd.DataFrame(
        {
            "AD_a": case[::2].mean(0),
            "AD_b": case[1::2].mean(0),
            "PsychAD": case.mean(0) - control.mean(0),
        },
        index=genes,
    )
    return frame.groupby(level=0).mean()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slice", type=Path)
    result = build(parser.parse_args().slice)
    result.to_csv(
        HERE / "profiles.csv.gz",
        index_label="gene",
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
