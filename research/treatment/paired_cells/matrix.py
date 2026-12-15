"""Recover the paired-cell profiles from a single pass through the original matrix."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from register import HERE, SITES, read

sys.path.insert(0, str(HERE.parent / "repurpose"))
from measurements import read_matrix  # isort: skip


def recover(cache):
    sources = pd.concat(
        [
            read(
                Path(os.environ[var]) / "research/treatment/paired_cells/sources.csv.gz"
            )
            for var in SITES
        ]
    )
    ids = sources.sig_id.drop_duplicates().sort_values().to_numpy(str)
    genes = read(HERE.parent / "repurpose/contrasts.csv.gz").gene.to_numpy(str)
    vals = read_matrix(Path(os.environ["LINCS"]), ids, genes).to_numpy()
    if not np.isfinite(vals).all():
        raise ValueError("Incomplete reading")
    np.savez(cache / "cell-matrix.npz", ids=ids, genes=genes, values=vals)
    print(len(ids), hashlib.sha256(vals.tobytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    recover(parser.parse_args().cache)
