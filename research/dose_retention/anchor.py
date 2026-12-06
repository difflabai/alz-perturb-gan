"""Use only the two anchor regimens to fit and freeze a lower-dose prediction."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "paired_response"))
from model import FORMULATION, run

ANCHORS = ("comparator", "higher")


def prepare():
    table = pd.read_csv(ROOT / "anchors.csv").set_index("arm")
    if set(table.index) != set(ANCHORS) or not table.index.is_unique:
        raise ValueError("Expected exactly one row per anchor")
    for arm, row in table.iterrows():
        randomized, assessed, event = row[["randomized", "assessed", "favorable"]]
        if (
            not all(
                isinstance(v, (int, np.integer)) for v in (randomized, assessed, event)
            )
            or not 0 < event < assessed <= randomized
        ):
            raise ValueError("Invalid trial arm")
        counts = [randomized - assessed, 0, assessed - event, event]
        pd.DataFrame(
            {
                "arm": arm,
                "first": ["no", "no", "yes", "yes"],
                "second": ["no", "yes", "no", "yes"],
                "people": counts,
            }
        ).to_csv(ROOT / f"train-{arm}.csv", index=False)


def fit(arm, variant, seed, replay):
    return run(
        0,
        variant,
        seed,
        replay=replay,
        arms=(arm,),
        source=ROOT / f"train-{arm}.csv",
        directory=ROOT / "fits" / arm,
    )


def freeze():
    design = json.loads((ROOT / "design.json").read_text())
    fraction = design["lower_dose"] / design["higher_dose"]
    if not 0 < fraction < 1:
        raise ValueError("Lower dose must lie between comparator and higher dose")
    rates = {}
    diagnostics = []
    for arm in ANCHORS:
        counts = pd.read_csv(ROOT / f"train-{arm}.csv")
        assessed = counts.loc[counts["first"].eq("yes"), "people"].sum()
        event = counts.loc[counts["second"].eq("yes"), "people"].sum()
        rates[arm, "observed"] = event / assessed
        for variant in FORMULATION["variants"]:
            totals = np.zeros(4, dtype=int)
            for seed in FORMULATION["seeds"]:
                _, info = fit(arm, variant, seed, True)
                cells = info["pattern_counts"]
                if len(cells) != 4 or sum(cells) != 4096:
                    raise ValueError("Unexpected draw counts")
                totals += cells
                diagnostics.append(
                    {
                        "arm": arm,
                        "setting": variant,
                        "seed": seed,
                        "outside_no_event": cells[0],
                        "outside_with_event": cells[1],
                        "included_no_event": cells[2],
                        "included_with_event": cells[3],
                    }
                )
            if totals[2:].sum() == 0:
                raise ValueError("No included draws")
            rates[arm, variant] = totals[3] / totals[2:].sum()
    predictions = []
    for source in ["observed", *FORMULATION["variants"]]:
        c, h = (rates[a, source] for a in ANCHORS)
        predictions.extend(
            [(source, "linear", c + (h - c) * fraction), (source, "plateau", h)]
        )
        if source == "observed":
            predictions.extend(
                [
                    (
                        source,
                        "log odds",
                        expit((1 - fraction) * logit(c) + fraction * logit(h)),
                    ),
                    (source, "comparator", c),
                ]
            )
    pd.DataFrame(diagnostics).to_csv(ROOT / "draws.csv", index=False)
    pd.DataFrame(
        [(a, s, v) for (a, s), v in rates.items()], columns=["arm", "source", "rate"]
    ).to_csv(ROOT / "rates.csv", index=False, float_format="%.15g")
    pd.DataFrame(predictions, columns=["source", "assumption", "prediction"]).to_csv(
        ROOT / "frozen.csv", index=False, float_format="%.15g"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    sub.add_parser("prepare")
    sub.add_parser("freeze")
    f = sub.add_parser("fit")
    f.add_argument("arm", choices=ANCHORS)
    f.add_argument("variant", choices=FORMULATION["variants"])
    f.add_argument("seed", choices=FORMULATION["seeds"], type=int)
    args = parser.parse_args()
    if args.task == "fit":
        fit(args.arm, args.variant, args.seed, False)
    elif args.task == "prepare":
        prepare()
    else:
        freeze()
