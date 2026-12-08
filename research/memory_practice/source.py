"""Read the participant tables from pinned public JATS articles."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

from lxml import etree
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = ("event", "app")
SOURCES = {
    "event": (
        "PMC7174872",
        "acb4a8c14626a6b38f3514a31400a726048b7a0c75109ffe34eba52d9b26a191",
    ),
    "app": (
        "PMC11297374",
        "45f826d8d7a3a2769241e8d1c3b02512a8dc0445a17f73bfd7160f38b14428e8",
    ),
}


def csv_file(frame, name, write):
    data = frame.to_csv(index=False, float_format="%.9g", lineterminator="\n").encode()
    path = HERE / name
    if write:
        path.write_bytes(data)
    elif path.read_bytes() != data:
        raise ValueError(f"{path} differs from recomputation")


def source(study, cache):
    accession, digest = SOURCES[study]
    name = accession + ".1"
    path = cache / (accession + ".xml")
    if not path.exists():
        with urlopen(
            f"https://pmc-oa-opendata.s3.amazonaws.com/{name}/{name}.xml", timeout=60
        ) as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Unexpected source contents")
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Source digest differs for {path}")
    root = etree.parse(BytesIO(data))
    table = "T0004" if study == "event" else "table2"
    rows = [
        ["".join(c.itertext()).strip() for c in r]
        for r in root.xpath("//table-wrap[@id=$table]//tr", table=table)
    ]
    if study == "event":
        assert rows[20][0] == "Spontaneous" and rows[40][0] == "Cued"
        result = []
        for pid, (free, cued) in enumerate(zip(rows[24:39], rows[44:59]), start=1):
            assert free[0] == cued[0] == f"P{pid}"
            result.append(
                dict(
                    person=pid,
                    predictor=float(free[1]),
                    outcome=float(free[3]),
                    unpractised=float(free[7]),
                    cued_maintenance=pd.to_numeric(cued[3], errors="coerce"),
                )
            )
    else:
        assert (
            rows[1][3].startswith("Total time spent")
            and "nonstudied" in rows[1][7]
            and "studied" in rows[1][8]
        )
        result = []
        for pid, row in enumerate(rows[3:], start=1):
            assert row[0] == f"Person {pid}"
            result.append(
                dict(
                    person=pid,
                    predictor=float(row[3]),
                    outcome=float(row[8]),
                    unpractised=float(row[7]),
                    printed_difference=float(row[9]),
                )
            )
    assert len(result) == {"event": 15, "app": 20}[study]
    return pd.DataFrame(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    for study in STUDIES:
        csv_file(source(study, a.cache), study + ".csv", a.write)
