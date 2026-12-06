"""Reconstruct the development snapshot from the two attributed registry commits."""

import hashlib
import json
import re
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

import pandas as pd

ROOT = Path(__file__).resolve().parent


def check_clinical_source():
    spec = json.loads((ROOT / "clinical_source.json").read_text())
    with urlopen(spec["url"], timeout=30) as response:
        xml = response.read()
    if hashlib.sha256(xml).hexdigest() != spec["sha256"]:
        raise ValueError("Published clinical source changed")
    table = ElementTree.fromstring(xml).find(f".//table-wrap[@id='{spec['table_id']}']")
    if table is None:
        raise ValueError("Published outcome table missing")
    cells = [
        [
            " ".join("".join(cell.itertext()).split())
            for cell in row
            if cell.tag in ("td", "th")
        ]
        for row in table.findall(".//tr")
    ]
    outcomes = pd.read_csv(ROOT / "vitamin_d_outcomes.csv").set_index("study")
    for study, prefix, column in spec["rows"]:
        # The first FIND row contains the randomized analysis before sensitivity exclusions.
        values = next(row[column] for row in cells if row and row[0].startswith(prefix))
        numerical = [float(x) for x in re.findall(r"[0-9]+(?:\.[0-9]+)?", values)]
        if numerical != outcomes.loc[study, ["ratio", "lower", "upper"]].tolist():
            raise ValueError(f"Published clinical interval differs for {study}")


def verify():
    tables = []
    for ref in json.loads((ROOT / "sources.json").read_text()):
        with urlopen(ref["url"], timeout=30) as response:
            blob = response.read()
        if hashlib.sha256(blob).hexdigest() != ref["sha256"]:
            raise ValueError(f"Published registry changed: {ref['url']}")
        frame = pd.read_csv(BytesIO(blob))[["drug", "trial", "effect", "se", "source"]]
        tables.append(frame.assign(project=ref["project"], role=ref["role"]))
    expected = pd.read_csv(ROOT / "development_trials.csv")
    actual = pd.concat(tables, ignore_index=True)[expected.columns]
    pd.testing.assert_frame_equal(expected, actual, rtol=1e-12, atol=1e-14)


if __name__ == "__main__":
    verify()
    check_clinical_source()
