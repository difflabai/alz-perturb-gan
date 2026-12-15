"""Recover the measured signature matrix and PRISM data once for all three projects."""

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["LUNG"]) / "research/treatment"
sys.path[:0] = [str(ROOT / f) for f in ("repurpose", "lincs", "mechanisms")]

# isort: off
from measurements import read_matrix
from extract import verify
# isort: on


def project_folders():
    for k in ("LUNG", "BONE", "NEURON"):
        yield Path(os.environ[k]) / "research/treatment/extended"


def source():
    signatures = []
    parents = []
    for base in project_folders():
        for f, h in json.loads((base / "frozen.json").read_text()).items():
            if hashlib.sha256((base / f).read_bytes()).hexdigest() != h:
                raise ValueError(f)
        parents.append(pd.read_csv(base / "enrolled.csv")[["key", "inchikey"]])
        signatures.append(pd.read_csv(base / "signatures.csv.gz", usecols=["sig_id"]))
    q = pd.concat(parents).drop_duplicates().sort_values("key")
    s = pd.concat(signatures).sig_id.sort_values().to_numpy(str)
    assert q.key.is_unique and q.inchikey.is_unique and len(s) == len(set(s))
    return q, s


def expression(cache, ids):
    lincs = Path(os.environ["LINCS"])
    verify(lincs / "cp_coeff_mat.gctx")
    genes = pd.read_csv(
        ROOT / "mechanisms/direction.csv", keep_default_na=False
    ).gene.to_numpy(str)
    x = read_matrix(lincs, ids, genes).to_numpy()
    np.savez(cache / "all.npz", ids=ids, genes=genes, values=x)
    print(
        "Rows",
        len(x),
        "incomplete",
        int((~np.isfinite(x).all(1)).sum()),
        hashlib.sha256(x.tobytes()).hexdigest(),
        flush=True,
    )


def growth(cache, q, files):
    import dose

    dose.verify(files, False)
    anchors = dose.PRISM
    try:
        dose.PRISM = tuple(sorted(10.0 / 4**i for i in range(8)))
        links, rows = dose.prism(files, q)
    finally:
        dose.PRISM = anchors
    data = pd.DataFrame(rows)
    for name, table in (("growth", data), ("links", links)):
        new = (
            table[table.screen.eq("PRISM secondary")]
            .sort_values(list(table))
            .reset_index(drop=True)
        )
        (cache / (name + ".csv.gz")).write_bytes(
            gzip.compress(
                new.to_csv(index=False, float_format="%.17g").encode(), mtime=0
            )
        )
        print(name, len(new), new.key.nunique(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--rna", action="store_true")
    p.add_argument("--growth", type=Path)
    args = p.parse_args()
    cohort, sigs = source()
    if args.rna:
        expression(args.cache, sigs)
    if args.growth:
        growth(args.cache, cohort, args.growth)
