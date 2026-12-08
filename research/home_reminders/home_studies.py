"""Read the home crossover summary and paired laboratory measurements from the source tables."""

import argparse
import hashlib
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd
import requests
from cohort import table

HASHES = {
    "PMC12353096": "59b5d9fa25e30c3405b578b75493dc506e6b840b52d7f7780fccbcafac2e76e7",
    "PMC7854961": "f0b8c742c2b8ae16851fcba78d62ae11562ff55bb4fa93977109a478612c6c4d",
}


def rows(cache, pmc, label):
    path = cache / f"{pmc}.xml"
    if not path.exists():
        cache.mkdir(exist_ok=True, parents=True)
        version = pmc + ".1"
        r = requests.get(
            f"https://pmc-oa-opendata.s3.amazonaws.com/{version}/{version}.xml",
            timeout=30,
        )
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != HASHES[pmc]:
            raise ValueError(pmc)
        path.write_bytes(r.content)
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != HASHES[pmc]:
        raise ValueError(pmc)
    box = next(
        n for n in ET.fromstring(b).iter("table-wrap") if n.findtext("label") == label
    )
    return [
        [
            " ".join(" ".join(cell.itertext()).split())
            for cell in tr
            if cell.tag in {"td", "th"}
        ]
        for tr in box.iter("tr")
    ]


def extract(cache, write):
    lab = rows(cache, "PMC7854961", "Table 1.")
    assert lab[0][9:13] == [
        "% Accomplish (SP)",
        "Checking (SP)",
        "% Accomplish (UP)",
        "Checking (UP)",
    ]
    records = [tuple(int(row[i]) for i in [9, 11, 10, 12]) for row in lab[1:]]
    d = pd.DataFrame(
        records,
        columns=["prompt_pct", "control_pct", "prompt_checks", "control_checks"],
    )
    assert len(d) == 10
    table("laboratory_pairs.csv", d, write)
    home = rows(cache, "PMC12353096", "Table 7.")
    assert home[0][1:3] == ["Control Condition", "SP Condition"]
    measured = [
        row
        for row in home
        if row[0] in ["Task Completion", "Care-partner Burden", "Frustration"]
    ]
    assert [row[0] for row in measured] == [
        "Task Completion",
        "Care-partner Burden",
        "Task Completion",
        "Frustration",
    ]
    out = [
        (source, row[0], float(row[1]), float(row[4]), float(row[8]))
        for source, row in zip(
            [
                "care partner",
                "care partner",
                "participant diary / app log",
                "participant",
            ],
            measured,
        )
    ]
    table(
        "home_crossover.csv",
        pd.DataFrame(
            out, columns=["source", "measure", "control", "prompt", "published_p"]
        ),
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    extract(a.cache, a.write)
