"""Apply frozen dose-window weights and original-panel margins to the second panel."""

import argparse
import json
import sys

import numpy as np
import pandas as pd
from prefix import (
    ANCHORS,
    KEYS,
    ROOT,
    SOURCE,
    decisions_for,
    load_features,
    margin_by_method,
    measurements,
    write,
)
from score import evaluate, summarize

sys.path.insert(0, str(SOURCE))
from model import forecast_table


def freeze():
    _, forecasts = load_features()
    known = measurements(pd.read_csv(SOURCE / "reserved_outcomes.csv"))
    calibration = forecasts.merge(known, validate="one_to_one", on=KEYS)
    n, rank, margins = margin_by_method(calibration)
    write(
        pd.DataFrame(
            [
                {"method": m, "scaffolds": n, "rank": rank, "margin": q}
                for m, q in margins.items()
            ]
        ),
        ROOT / "external_margins.csv",
    )
    features = pd.read_csv(ROOT / "external_inputs.csv")[
        ["point", "scaffold", *[f"r{i}" for i in ANCHORS]]
    ]
    new = forecast_table(features)
    new["lower_flank"] = new[["lower", "upper"]].min(axis=1)
    if len(new) != 3 * len(features) or not np.isfinite(new[list(margins)]).all().all():
        raise ValueError("Invalid external forecasts")
    write(new, ROOT / "external_forecasts.csv")
    floor = json.loads((SOURCE / "design.json").read_text())["threshold"]
    write(
        decisions_for(features.set_index("point"), new, margins, floor, "external"),
        ROOT / "external_prefixes.csv",
    )


def score():
    anchors = pd.read_csv(ROOT / "external_inputs.csv").set_index(
        "point", verify_integrity=True
    )
    truth = pd.read_csv(ROOT / "external_outcomes.csv").set_index(
        "point", verify_integrity=True
    )
    forecasts = pd.read_csv(
        ROOT / "external_prefixes.csv", float_precision="round_trip"
    )
    design = json.loads((SOURCE / "design.json").read_text())
    result = evaluate(forecasts, anchors, truth, anchors.assign(focal=False), design)
    result = result.merge(
        anchors[["previous_parent", "previous_scaffold"]],
        left_on="point",
        right_index=True,
        validate="many_to_one",
    )
    write(result, ROOT / "external_evaluated.csv")
    all_methods = summarize(result).assign(panel="all")
    subgroups = [all_methods]
    if design["project"] == "alz":
        for seen, group in result.groupby("previous_scaffold"):
            subgroups.append(
                summarize(group).assign(
                    panel="seen_scaffolds" if seen else "unseen_scaffolds"
                )
            )
    write(pd.concat(subgroups, ignore_index=True), ROOT / "external_performance.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    if parser.parse_args().action == "freeze":
        freeze()
    else:
        score()
