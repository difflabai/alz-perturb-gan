"""Fit or replay the shared ALZ binary outcome model with treatment-arm conditions."""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "subgroup_transfer"))
from model import FORMULATION, run

ARMS = ("simpler", "reference")
ENDPOINTS = ("primary", "secondary")


def prepare():
    with (ROOT / "source.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    keys = [(r["endpoint"], r["arm"]) for r in rows]
    if keys != [(e, a) for e in ENDPOINTS for a in ARMS]:
        raise ValueError("Expected both source arms per endpoint in registered order")
    folder = ROOT / "training"
    folder.mkdir(exist_ok=True)
    for ep in ENDPOINTS:
        with (folder / f"{ep}.csv").open("w") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["subgroup", "arm", "events", "total"])
            for row in rows:
                if row["endpoint"] == ep:
                    y, n = int(row["events"]), int(row["total"])
                    if not 0 <= y <= n or n < 2:
                        raise ValueError("Invalid source counts")
                    writer.writerow(["all", row["arm"], y, n])


def model_rates(ep, setting, seed, replay, *, observe=None):
    return run(
        setting,
        seed,
        replay,
        source=ROOT / "training" / f"{ep}.csv",
        folder=ROOT / "fits" / ep,
        observe_replay_draws=observe,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    fit = sub.add_parser("fit")
    fit.add_argument("endpoint", choices=ENDPOINTS)
    fit.add_argument("setting", choices=FORMULATION["variants"])
    fit.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = cli.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        model_rates(args.endpoint, args.setting, args.seed, False)
