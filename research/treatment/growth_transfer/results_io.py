"""Check results from a single checkout, without the archive and chemical dependencies."""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["key", "source", "level", "prism_level"]


def read(file):
    return pd.read_csv(file, float_precision="round_trip", low_memory=False)


def output(name, frame, check):
    data = frame.to_csv(index=False, float_format="%.15g", lineterminator="\n").encode()
    if name.endswith(".gz"):
        data = gzip.compress(data, mtime=0)
    path = Path(name)
    if check:
        if path.read_bytes() != data:
            raise ValueError(f"Changed {path}")
    else:
        path.write_bytes(data)


def join(obs, features):
    # Reconstruct the masked matching rule from both grids and verify the original
    # identifiers in sensitivity.controls before examining other assay versions.
    x = obs.merge(features[["key", "prism_level", "median"]], on="key")
    x["fold"] = np.maximum(x.level / x.prism_level, x.prism_level / x.level)
    x = x[x.fold.le(2)]
    for left, right in [("level", "prism_level"), ("prism_level", "level")]:
        by = ["key", "source", left]
        x = x.sort_values([*by, "fold", right]).drop_duplicates(by)
    return x[x["median"].ge(80)].copy()
