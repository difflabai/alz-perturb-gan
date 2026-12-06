"""Fit or replay a source regimen using the same trainer as the ALZ paired-outcome study."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "paired_response"))
from model import FORMULATION, run

ARMS = ("neither", "first", "second")


def fit(arm, variant, seed, replay=False):
    if arm not in ARMS:
        raise ValueError("Expected one of the three source regimens")
    return run(
        0,
        variant,
        seed,
        replay=replay,
        arms=(arm,),
        source=ROOT / f"{arm}.csv",
        directory=ROOT / "fits" / arm,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("variant", choices=FORMULATION["variants"])
    cli.add_argument("seed", choices=FORMULATION["seeds"], type=int)
    args = cli.parse_args()
    fit(args.arm, args.variant, args.seed)
