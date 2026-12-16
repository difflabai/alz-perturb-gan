"""Paths, stable file IO and endpoint scale checks for the EPA transfer test."""

import gzip
import hashlib
import os
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("CACHE", ".")).resolve()
RAW = CACHE / "parsed"
PANELS = ["common", "airway", "immune", "neural", "peripheral"]
METHODS = {
    "common": "native ATP activity",
    "airway": "log10 ratio",
    "immune": "log10 ratio",
}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_lock():
    for line in (BASE / "PREDICTIONS.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        if digest(BASE / name) != expected:
            raise ValueError("frozen " + name)


def read(s):
    return pd.read_csv(
        BASE / s,
        low_memory=False,
        float_precision="round_trip",
        keep_default_na=False,
        na_values=[""],
    )


def emit(s, f, check):
    if f.empty:
        raise ValueError("missing rows " + s)
    data = f.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    p = BASE / s
    if check:
        old = p.read_bytes()
        if (gzip.decompress(old) if s.endswith(".gz") else old) != data:
            raise ValueError("changed " + s)
    else:
        p.write_bytes(gzip.compress(data, mtime=0) if s.endswith(".gz") else data)


def connect():
    import duckdb

    con = duckdb.connect()
    con.execute(
        "set threads=4;set memory_limit='6GB';set preserve_insertion_order=false"
    )
    return con


def register(con, table, spec, observations=False):
    types = {
        c: (
            "DOUBLE"
            if c in ("level", "conc", "eb", "ep", "signal")
            else ("VARCHAR" if c in ("spid", "apid", "kind") else "BIGINT")
        )
        for c in spec.split()
    }
    p = RAW / ("values" if observations else "") / (table + ".tsv")
    frame = con.read_csv(
        str(p),
        delimiter="\t",
        quotechar="",
        escapechar="",
        na_values="NULL",
        header=False,
        columns=types,
        auto_detect=False,
    )
    frame.create_view(("signals_" if observations else "") + table)


def study():
    return read("../missing_levels/comparisons.csv").study.unique().item()


def level_rows():
    return read("assays.csv").merge(read("scale.csv"), on="aeid", validate="1:1")
