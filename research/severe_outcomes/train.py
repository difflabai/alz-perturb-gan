"""Fit registered direct and conditional models with the shared ALZ trainer."""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "subgroup_transfer"))
from model import FORMULATION, run

ARMS = ("active", "control")
MODES = ("direct", "conditional")


def source():
    with (ROOT / "source.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [r["arm"] for r in rows] != list(ARMS):
        raise ValueError("Expected active and control source arms")
    parsed = {}
    for row in rows:
        n, b, s = (int(row[k]) for k in ("participants", "any_event", "specific_event"))
        if not 0 <= s <= b <= n or b < 2:
            raise ValueError("Invalid or insufficient nested counts")
        parsed[row["arm"]] = (n, b, s)
    return parsed


def prepare():
    for arm, (n, b, s) in source().items():
        for mode, denominator in [("direct", n), ("conditional", b)]:
            target = ROOT / "training" / mode / f"{arm}.csv"
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["subgroup", "arm", "events", "total"])
                writer.writerow(["all", arm, s, denominator])


def fit(mode, arm, variant, seed, replay=False):
    return run(
        variant,
        seed,
        replay,
        source=ROOT / "training" / mode / f"{arm}.csv",
        folder=ROOT / "fits" / mode / arm,
    )[("all", arm)]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="stage", required=True)
    commands.add_parser("prepare")
    target = commands.add_parser("fit")
    target.add_argument("mode", choices=MODES)
    target.add_argument("arm", choices=ARMS)
    target.add_argument("variant", choices=FORMULATION["variants"])
    target.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = cli.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        fit(args.mode, args.arm, args.variant, args.seed)
