"""Cache only non-target lines for the lower-concentration search."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "repurpose"))
from measurements import metadata, read_matrix

LINES = ("PC3", "MCF7", "A375", "HA1E", "MCF10A", "HT29", "HCC515", "VCAP")


def extract(lincs, bridge, cache):
    d = metadata(lincs, bridge, cache)
    m = d[
        d.cell_iname.isin(LINES)
        & d.pert_time.eq(24)
        & d.pert_dose.gt(0)
        & d.pert_dose.le(10)
    ].sort_values("sig_id")
    assert m.sig_id.is_unique and not set(m.cell_iname) & {"A549", "THP1", "NPC"}
    genes = pd.read_csv(
        HERE.parent / "mechanisms/direction.csv", keep_default_na=False
    ).gene.to_numpy(dtype=str)
    expr = read_matrix(lincs, m.sig_id, genes)
    np.savez(
        cache / "others.npz",
        ids=m.sig_id.to_numpy(dtype=str),
        genes=genes,
        values=expr.to_numpy(),
    )
    print(
        len(m),
        hashlib.sha256(np.ascontiguousarray(expr.to_numpy()).tobytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("lincs", type=Path)
    p.add_argument("bridge", type=Path)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    extract(args.lincs, args.bridge, args.cache)
