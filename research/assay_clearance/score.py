"""Evaluate the frozen assay decisions at dose, parent and chemical scaffold levels."""

import json

import numpy as np
import pandas as pd
from prefix import HIDDEN, ROOT, SOURCE, fill_curve, prefix_end, write


def score():
    design = json.loads((SOURCE / "design.json").read_text())
    anchors = pd.read_csv(SOURCE / "reserved_inputs.csv").set_index("point")
    observed = pd.read_csv(SOURCE / "reserved_outcomes.csv").set_index("point")
    names = pd.read_csv(SOURCE / "split.csv").set_index("point")
    predictions = pd.read_csv(ROOT / "prefixes.csv", float_precision="round_trip")
    result = evaluate(predictions, anchors, observed, names, design)
    write(result, ROOT / "evaluated.csv")
    write(summarize(result), ROOT / "performance.csv")


def evaluate(predictions, anchors, observed, names, design):
    floor = design["threshold"]
    if (
        not anchors.index.equals(observed.index)
        or not np.isfinite(observed).all().all()
    ):
        raise ValueError("Mismatched or nonfinite evaluation measurements")
    records = []
    for row in predictions.itertuples(index=False):
        actual = observed.loc[row.point, [f"r{i}" for i in HIDDEN]].to_numpy()
        curve = fill_curve(anchors.loc[row.point], actual)
        end = prefix_end(curve, floor)
        bounds = [getattr(row, f"bound{i}") for i in HIDDEN]
        if row.prefix_end != prefix_end(
            fill_curve(anchors.loc[row.point], bounds), floor
        ):
            raise ValueError("Frozen decision does not match the supplied bounds")
        skipped = np.array(HIDDEN) <= row.prefix_end
        records.append(
            {
                "point": row.point,
                "name": names.at[row.point, "name"],
                "focal": names.at[row.point, "focal"],
                "scaffold": row.scaffold,
                "fold": row.fold,
                "method": row.method,
                "policy": row.policy,
                "prefix_end": row.prefix_end,
                "actual_end": end,
                "last_supported_uM": design["doses_uM"][row.prefix_end]
                if row.prefix_end >= 0
                else None,
                "last_observed_prefix_uM": design["doses_uM"][end]
                if end >= 0
                else None,
                "skipped": int(sum(skipped)),
                "incorrect": int(sum(skipped & (actual <= floor))),
                "overextended": row.prefix_end > end,
                "covered": bool(np.all(bounds <= actual)),
            }
        )
    return pd.DataFrame(records)


def summarize(result):
    summaries = []
    for (method, policy), group in result.groupby(["method", "policy"], sort=True):
        scaffold = group.groupby("scaffold")
        summaries.append(
            {
                "method": method,
                "policy": policy,
                "parents": len(group),
                "scaffolds": len(scaffold),
                "interior_doses": 3 * len(group),
                "skipped": group.skipped.sum(),
                "below_floor_skipped": group.incorrect.sum(),
                "overextended_parents": group.overextended.sum(),
                "overextended_scaffolds": scaffold.overextended.any().sum(),
                "covered_scaffolds": scaffold.covered.all().sum(),
                "largest_scaffold": scaffold.size().max(),
            }
        )
    return pd.DataFrame(summaries)


if __name__ == "__main__":
    score()
