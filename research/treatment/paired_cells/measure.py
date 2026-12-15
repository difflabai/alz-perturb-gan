"""Compute line-specific RNA scores without mixing experimental projects."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from register import HERE, ROOT, STUDY, TARGET, read, write

sys.path.insert(0, str(ROOT / "repurpose"))
from measurements import opposition  # isort: skip
from review import growth  # isort: skip

SIG = "1ab1de7e86e91a7a66adba7ba8b70ee6bcb7369e84045f13d4028cfaf2117300"
PRISM = "209e65bd0d47009771c9a29159058c862d845e61eb5ce907b6fe2a83dd98a867"


def load(cache):
    s = read(HERE / "sources.csv.gz")
    if s.cell_iname.eq(TARGET).any() or not s.sig_id.is_unique:
        raise ValueError("Target or duplicate in source")
    contrasts = read(ROOT / "repurpose/contrasts.csv.gz")
    with np.load(cache / "cell-matrix.npz") as matrix:
        values = matrix["values"]
        assert hashlib.sha256(values.tobytes()).hexdigest() == SIG
        np.testing.assert_array_equal(matrix["genes"], contrasts.gene)
        ix = pd.Index(matrix["ids"]).get_indexer(s.sig_id)
        if ix.min() < 0:
            raise ValueError("Missing input")
        v = values[ix].astype(np.float64)
        assert np.isfinite(v).all()
    return s, v, contrasts


def score(cache, check):
    s, v, axis = load(cache)
    groups = {}
    for k, b in s.groupby(["key", "cell_iname", "pert_dose"]):
        groups[k] = list(zip(b.index, b.project, strict=True))
    matched = read(HERE / "matched.csv")
    used = set()
    to_extract = {}
    for r in matched.itertuples():
        ignore = "" if pd.isna(r.exclude) else r.exclude
        for dose in [r.high, r.low]:
            k = (r.key, r.cell_iname, dose)
            take = [i for i, p in groups[k] if p not in ignore.split("|")]
            if not take:
                raise ValueError("No reading")
            used.update(take)
            to_extract[(*k, ignore)] = take
    assert used == set(s.index)
    data = pd.DataFrame(
        list(to_extract), columns=["key", "cell_iname", "pert_dose", "exclude"]
    )
    x = np.stack([v[ix].mean(0) for ix in to_extract.values()])
    data["n_signatures"] = [len(ix) for ix in to_extract.values()]
    for k in ["direct", "separate"]:
        data[k] = opposition(x, axis[k].to_numpy())
    assert np.isfinite(data[["direct", "separate"]]).all().all()
    src = cache.parent / "ext/growth.csv.gz"
    assert hashlib.sha256(src.read_bytes()).hexdigest() == PRISM
    t = data[["key", "pert_dose"]].drop_duplicates()
    g = growth(read(src), t, STUDY == "copd")
    result = data.merge(g, on=["key", "pert_dose"], validate="m:1")
    write(HERE / "readings.csv.gz", result, check)
    print(STUDY, len(s), len(result), len(t), len(result.cell_iname.unique()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    score(a.cache, a.check)
