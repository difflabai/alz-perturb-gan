"""Train or reload the shared ALZ formulation on one new source regimen."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "paired_response"))
from model import FORMULATION, run

ARMS = ("neither", "first", "second")


def fit(trial, arm, setting, seed, replay=False):
    if (
        trial not in json.loads((ROOT / "design.json").read_text())["trials"]
        or arm not in ARMS
    ):
        raise ValueError("Unknown source regimen")
    return run(
        0,
        setting,
        seed,
        replay=replay,
        arms=(arm,),
        source=ROOT / trial / f"{arm}.csv",
        directory=ROOT / "fits" / trial / arm,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trial")
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("setting", choices=FORMULATION["variants"])
    cli.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = cli.parse_args()
    fit(args.trial, args.arm, args.setting, args.seed)
