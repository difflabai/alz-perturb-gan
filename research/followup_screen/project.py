"""Separate the earlier screen from the held-out participant outcomes."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".inputs"
sys.path.insert(0, str(ROOT.parent / "functional_transport"))
from prepare import fetch
from records import read


def main(action):
    plan = json.loads((ROOT / "design.json").read_text())
    raw = read(fetch(plan["source"]), action)
    if (
        len(raw) != plan["participants"]
        or raw.index.has_duplicates
        or raw.index.hasnans
    ):
        raise ValueError("Unexpected cohort or source identifiers")
    raw.index = [
        hashlib.sha256(f"screen-rule-v1/{v}".encode()).hexdigest() for v in raw.index
    ]
    raw = raw.sort_index().rename_axis("key")
    raw["fold"] = np.arange(len(raw)) % 2
    CACHE.mkdir(exist_ok=True)

    def write(rows, name):
        rows.to_csv(CACHE / name, float_format="%.17g")

    if action == "inputs":
        raw.loc[raw.fold.eq(1), "outcome"] = np.nan
        write(raw, "training.csv")
    else:
        write(raw, "outcomes.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["inputs", "outcomes"])
    main(cli.parse_args().action)
