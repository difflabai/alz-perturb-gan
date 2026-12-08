"""Read posterior-weighted class risks and class prevalence from the UK derivation tables."""

import argparse
import csv
import hashlib
import io
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC12015089.1/PMC12015089.1.xml"
SHA = "943b710201195de1fdea4202ed31b64857c5130c5ce2b2f06c1bd29e7e5e4c92"
CLASSES = (
    "Good use",
    "Rising use",
    "Upward drift",
    "Downward drift",
    "Falling use",
    "No use",
)


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def save(name, rows, write):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path = ROOT / name
    if write:
        path.write_text(f.getvalue())
    else:
        assert path.read_text() == f.getvalue()


def table_rows(t, tag):
    tbl = t.find(f".//table-wrap[@id='{tag}']/table")
    return [
        [" ".join("".join(c.itertext()).split()) for c in row] for row in tbl.iter("tr")
    ]


def extract(data):
    assert hashlib.sha256(data).hexdigest() == SHA
    tree = ET.fromstring(data)
    rows = table_rows(tree, "T2")
    hdr = rows[0]
    assert hdr == ["Class name", "Night 3", "Night 7", "Night 14", "Month 1", "Month 3"]
    rates = {r[0]: r[1:] for r in rows[1:]}
    t3 = table_rows(tree, "T3")
    names = t3[0][3:]
    shares = next(r for r in t3 if r[0] == "All participants (%)")[3:]
    mix = dict(zip(names, shares, strict=True))
    assert set(mix) == set(rates) == set(CLASSES)
    return [
        {
            "class": name,
            "share_pct": mix[name],
            **dict(
                zip(
                    ("night3", "night7", "night14", "month1", "month3"),
                    rates[name],
                    strict=True,
                )
            ),
        }
        for name in CLASSES
    ]


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--xml", type=Path)
    arg.add_argument("--write", action="store_true")
    args = arg.parse_args()
    if args.xml:
        data = args.xml.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read()
    save("development.csv", extract(data), args.write)
