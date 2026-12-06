"""Prepare one trial at a time and freeze rates before seeing the other active arm."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "paired_response"))
from model import ARMS, FORMULATION, run


def prepare(cohort):
    source = pd.read_csv(ROOT / f"cohort{cohort}.csv").set_index(
        "arm", verify_integrity=True
    )
    if set(source.index) != set(ARMS):
        raise ValueError("Expected exactly the two randomized arms")
    for arm, row in source.iterrows():
        total, included, event = row[["randomized", "analyzed", "events"]]
        if (
            not all(isinstance(v, (int, np.integer)) for v in (total, included, event))
            or not 0 <= event <= included <= total
        ):
            raise ValueError("Invalid analysis population or event count")
        table = [
            (arm, "no", "no", total - included),
            (arm, "no", "yes", 0),
            (arm, "yes", "no", included - event),
            (arm, "yes", "yes", event),
        ]
        pd.DataFrame(table, columns=["arm", "first", "second", "people"]).to_csv(
            ROOT / f"train{cohort}-{arm}.csv", index=False
        )


def fit(cohort, arm, variant, seed, replay):
    return run(
        cohort,
        variant,
        seed,
        arms=(arm,),
        source=ROOT / f"train{cohort}-{arm}.csv",
        directory=ROOT / "fits" / f"cohort{cohort}" / arm,
        replay=replay,
    )


def freeze(cohort):
    result = []
    draws = []
    for arm in ARMS:
        table = pd.read_csv(ROOT / f"train{cohort}-{arm}.csv")
        n = table.people.sum()
        included = table.loc[table["first"].eq("yes"), "people"].sum()
        event = table.loc[table.second.eq("yes"), "people"].sum()
        result.append(
            {"arm": arm, "method": "empirical", "rate": (event + 0.5) / (included + 1)}
        )
        for variant in FORMULATION["variants"]:
            seeds = []
            for seed in FORMULATION["seeds"]:
                _, diag = fit(cohort, arm, variant, seed, True)
                cells = np.array(diag["pattern_counts"])
                seeds.append(cells / cells.sum())
                draws.append(
                    {
                        "arm": arm,
                        "method": variant,
                        "seed": seed,
                        "outside_no": cells[0],
                        "outside_event": cells[1],
                        "included_no": cells[2],
                        "included_event": cells[3],
                    }
                )
            cells = n * np.mean(seeds, axis=0)
            result.append(
                {
                    "arm": arm,
                    "method": variant,
                    "rate": (cells[3] + 0.5) / (cells[2] + cells[3] + 1),
                }
            )
    pd.DataFrame(result).to_csv(
        ROOT / f"rates{cohort}.csv", index=False, float_format="%.16g"
    )
    pd.DataFrame(draws).to_csv(ROOT / f"draws{cohort}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="command", required=True)
    for cmd in ["prepare", "freeze", "fit"]:
        pars = modes.add_parser(cmd)
        pars.add_argument("cohort", type=int, choices=(0, 1))
        if cmd == "fit":
            pars.add_argument("arm", choices=ARMS)
            pars.add_argument("variant", choices=FORMULATION["variants"])
            pars.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = p.parse_args()
    if args.command == "fit":
        fit(args.cohort, args.arm, args.variant, args.seed, False)
    elif args.command == "prepare":
        prepare(args.cohort)
    else:
        freeze(args.cohort)
