"""Fit unweighted or event-enriched arm models with the frozen ALZ trainer."""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "subgroup_transfer"))
from model import FORMULATION, run

WEIGHTS = {"natural": 1, "enriched": 8}
ARMS = ("active", "control")
SCOPES = ("joint", *ARMS)


def prepare():
    with (ROOT / "source.csv").open() as stream:
        records = list(csv.DictReader(stream))
    if [r["arm"] for r in records] != list(ARMS):
        raise ValueError("Expected one active and one control source arm")
    for mode, weight in WEIGHTS.items():
        rows = []
        for row in records:
            events, total = int(row["events"]), int(row["total"])
            if not 0 <= events <= total or total < 2:
                raise ValueError("Invalid participant counts")
            rows.append(
                {
                    **row,
                    "events": weight * events,
                    "total": total + (weight - 1) * events,
                }
            )
        for scope in SCOPES:
            path = ROOT / "training" / mode / f"{scope}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(
                    r for r in rows if scope == "joint" or scope == r["arm"]
                )


def fit(mode, scope, variant, seed, replay=False):
    return run(
        variant,
        seed,
        replay,
        source=ROOT / "training" / mode / f"{scope}.csv",
        folder=ROOT / "fits" / mode / scope,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare")
    command = commands.add_parser("fit")
    command.add_argument("mode", choices=WEIGHTS)
    command.add_argument("scope", choices=SCOPES)
    command.add_argument("variant", choices=FORMULATION["variants"])
    command.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = cli.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        fit(args.mode, args.scope, args.variant, args.seed)
