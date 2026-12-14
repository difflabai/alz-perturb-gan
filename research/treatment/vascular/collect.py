"""Retrieve two matching cell types from the pinned PsychAD release."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "current_v17"))
import census_slice as source

KINDS = {"endothelium": "CL:0000115", "microglia": "CL:0000129"}


def collect(folder, kind):
    assert source.QUERY.count(source.CELL) == 1
    folder.mkdir(parents=True, exist_ok=True)
    storage = folder / kind
    paths = [
        (storage / ("psychad-neurons" + s), folder / ("psychad-" + kind + s))
        for s in (".h5ad", ".json")
    ]
    if any(dest.exists() for _, dest in paths):
        raise ValueError("Use an empty output location")
    query = source.QUERY
    try:
        source.QUERY = query.replace(source.CELL, KINDS[kind])
        source.extract(storage)
    finally:
        source.QUERY = query
    for a, b in paths:
        a.replace(b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("kind", choices=KINDS)
    args = p.parse_args()
    collect(args.folder, args.kind)
