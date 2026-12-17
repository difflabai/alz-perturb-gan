"""Repeated clinical comparisons using the prespecified endpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

from analysis_core import average, chosen, read, study, write
from extract import MEASURES, extract, safety
from risk import risk_bounds


def calculate(cache):
    extract(cache)
    risk_bounds(safety(cache))
    chosen("CHEMBL121")
    all_effects = []
    summary = []
    for test in MEASURES:
        for dose in ("2 mg", "8 mg"):
            effects = [
                study(
                    r["trial"],
                    test,
                    dose,
                    *[float(r[f]) for f in ("difference", "low", "high")],
                )
                for r in read("scores.csv")
                if r["outcome"] == test and r["strength"] == dose and r["week"] == "48"
            ]
            all_effects.extend(effects)
            summary.append(average(test, effects))
    write("effects.csv", all_effects)
    write("combined.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    calculate(parser.parse_args().cache)
