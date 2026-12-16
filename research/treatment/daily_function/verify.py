"""Optional independent validation using the alternative public SAS/Stata files."""

import csv
import hashlib
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyreadstat

from files import BASIC, HERE, MAPPING, args, layout, verify
from files import fixed as fast

with (HERE / "alternate.csv").open() as f:
    LINKS = {r["module"]: r for r in csv.DictReader(f)}


def other(raw, n, target):
    row = LINKS[n]
    ext = row["kind"]
    is_xpt = ext == ".ssp.zip"
    with (
        tempfile.TemporaryDirectory(dir=raw) as d,
        zipfile.ZipFile(raw / (n + ext)) as z,
    ):
        path = Path(d) / ("source.xpt" if is_xpt else "source.dta")
        path.write_bytes(
            z.read(
                next(
                    k
                    for k in z.namelist()
                    if k.lower().endswith(".ssp" if is_xpt else ".dta")
                )
            )
        )
        if is_xpt:
            result, _ = pyreadstat.read_xport(
                str(path), encoding="ISO-8859-1", usecols=list(target.columns)
            )
        else:
            names = pyreadstat.read_dta(str(path), metadataonly=True)[1].column_names
            result, _ = pyreadstat.read_dta(
                str(path), usecols=[k for k in names if k.upper() in target.columns]
            )
        result.columns = result.columns.str.upper()
        bad = []
        for c in target.columns:
            if c not in result or len(target) != len(result):
                bad.append(c)
                continue
            if target[c].dtype == object:
                equiv = (
                    target[c]
                    .fillna("")
                    .str.strip()
                    .eq(result[c].fillna("").str.strip())
                    .all()
                )
            else:
                equiv = np.allclose(
                    target[c], result[c], rtol=2e-6, atol=1e-6, equal_nan=True
                )
            if not equiv:
                bad.append(c)
        return bad, ext


def audit1(task, cache):
    (kind, yr), r = task
    n = r["module"]
    fmap = layout(cache, n)
    cols = {
        "panel": [
            "DUPERSID",
            "PANEL",
            *BASIC,
            "STPDIF3",
            "WLKDIF3",
            "WLKLIM3",
            "COGLIM3",
            "DFCOG2",
            "DFCOG4",
            "ADSMOK2",
            "DIABDXY1",
            "DIABDXY1_M18",
            "EDUCYR",
            "EDUYRDG",
        ],
        "variance": ["DUPERSID", "PANEL", "STRA9624", "PSU9624"],
        "purchases": [
            "PANEL",
            "DUPERSID",
            "PURCHRD",
            "RXBEGYRX",
            "PCIMPFLG",
            "RXDRGNAM" if yr >= 2013 else "RXRECIDX",
        ],
        "generic": ["DUPERSID", "RXRECIDX", "RXDRGNAM"],
        "condition": [
            "DUPERSID",
            "PANEL",
            "ICD10CDX",
            "ICD9CODX",
            "CCCODEX",
            "CCSR1X",
            "CCSR2X",
            "CCSR3X",
            "CCSR4X",
        ],
    }[kind]
    v = fast(cache, kind, yr, [k for k in cols if k in fmap])
    bad, ext = other(cache / "raw", n, v)
    if bad or ext != LINKS[n]["kind"] or v.size != int(LINKS[n]["cells"]):
        raise ValueError(f"Recheck {n}, columns {bad}")
    return v.size


def run(a):
    verify(a.cache, a.download)
    total = 0
    for k, r in MAPPING.items():
        n = r["module"]
        m = LINKS[n]
        out = a.cache / "raw" / (n + m["kind"])
        if not out.exists() and a.download:
            with urlopen(m["url"], timeout=180) as h:
                content = h.read()
            if hashlib.sha256(content).hexdigest() != m["sha256"]:
                raise ValueError("Review updated file")
            with out.open("xb") as h:
                h.write(content)
        if hashlib.sha256(out.read_bytes()).hexdigest() != m["sha256"]:
            raise ValueError("Unexpected alternate data")
        total += audit1((k, r), a.cache)
    print(total, "fields verified across", len(MAPPING), "files")


if __name__ == "__main__":
    run(args())
