"""Fit the shared two-readout ALZ model or freeze its repeat forecasts and baselines."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from research.molecular_counterscreen.model import datasets, freeze, joint

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "freeze"])
    p.add_argument("variant", nargs="?", choices=joint.FORMULATION["variants"])
    p.add_argument("seed", nargs="?", type=int, choices=joint.FORMULATION["seeds"])
    a = p.parse_args()
    if a.action == "freeze":
        freeze(ROOT)
    elif a.variant is not None and a.seed is not None:
        datasets(ROOT)
        joint.fit(a.variant, a.seed, False, study_dir=ROOT)
    else:
        p.error("fit requires a variant and seed")
