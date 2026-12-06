"""Reconstruct the development snapshot from the two attributed registry commits."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parent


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
