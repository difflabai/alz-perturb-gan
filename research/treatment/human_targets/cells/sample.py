"""Make a matched-source astrocyte slice with the same Census selector as neurons."""

import argparse
from pathlib import Path
import sys

CORE = Path(__file__).resolve().parents[2] / "current_v17"
sys.path.insert(0, str(CORE))

import census_slice as source  # noqa: E402


def collect(data):
    assert source.CELL == "CL:4030059" and source.QUERY.count(source.CELL) == 1
    query = source.QUERY
    storage = data / "astrocytes"
    try:
        source.QUERY = query.replace(source.CELL, "CL:0000127")
        source.extract(storage)
    finally:
        source.QUERY = query
    for suffix in (".h5ad", ".json"):
        (storage / ("psychad-neurons" + suffix)).replace(
            data / ("psychad-astrocytes" + suffix)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    collect(p.parse_args().data)
