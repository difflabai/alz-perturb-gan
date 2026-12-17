"""Common file formats. Scratch files never change the committed decision rules."""

import gzip
import hashlib
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SITES = ("U2", "HEP", "MCF", "T")
TEST = "test"
CONTROL = "control"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(name, **kw):
    return pd.read_csv(
        HERE / name,
        low_memory=False,
        keep_default_na=False,
        float_precision="round_trip",
        **kw,
    )


def emit(name, data, check=False):
    if isinstance(data, pd.DataFrame):
        data = data.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    raw = data.encode()
    path = HERE / name
    if path.suffix == ".gz":
        raw = gzip.compress(raw, mtime=0)
    if check:
        if raw != path.read_bytes():
            raise ValueError(path)
    else:
        path.write_bytes(raw)
