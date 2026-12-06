"""Replay scaffold-calibrated lower bounds for a contiguous seven-dose assay grid."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "dose_window"
HIDDEN = (1, 3, 5)
ANCHORS = (0, 2, 4, 6)
METHODS = ("primary", "challenger", "linear", "pchip", "ridge", "lower_flank")
KEYS = ["point", "index"]


def assign_folds(scaffolds):
    def key(scaffold):
        return hashlib.sha256(("dose-prefix-20261206/" + scaffold).encode()).digest()

    return {s: i % 3 for i, s in enumerate(sorted(set(scaffolds), key=key))}


def write(frame, path):
    frame.to_csv(path, index=False, lineterminator="\n")


def load_features():
    anchors = pd.read_csv(SOURCE / "reserved_inputs.csv").set_index(
        "point", verify_integrity=True
    )
    forecasts = pd.read_csv(SOURCE / "forecasts.csv")
    forecasts["lower_flank"] = forecasts[["lower", "upper"]].min(axis=1)
    if forecasts.duplicated(KEYS).any() or set(forecasts["point"]) != set(
        anchors.index
    ):
        raise ValueError("Unexpected forecast identities")
    expected = {(p, i) for p in anchors.index for i in HIDDEN}
    if set(map(tuple, forecasts[KEYS].to_numpy())) != expected:
        raise ValueError("Expected three hidden doses per parent")
    if not forecasts["point"].map(anchors.scaffold).equals(forecasts.scaffold):
        raise ValueError("A parent changed scaffold")
    if (
        not np.isfinite(forecasts[list(METHODS)]).all().all()
        or not np.isfinite(anchors[[f"r{i}" for i in ANCHORS]]).all().all()
    ):
        raise ValueError("Nonfinite assay features")
    return anchors, forecasts


def partition():
    anchors, _ = load_features()
    outcomes = pd.read_csv(SOURCE / "reserved_outcomes.csv").set_index(
        "point", verify_integrity=True
    )
    if (
        set(anchors.index) != set(outcomes.index)
        or not np.isfinite(outcomes).all().all()
    ):
        raise ValueError("Unexpected hidden measurements")
    folds = anchors.scaffold.map(assign_folds(anchors.scaffold))
    for fold in range(3):
        # These separate files also support freeze in a workspace with no test outcomes.
        write(
            outcomes.loc[folds[folds != fold].index].reset_index(),
            ROOT / f"calibration_{fold}.csv",
        )


def margin_by_method(calibration):
    maxima = (
        calibration[list(METHODS)]
        .sub(calibration.observed, axis=0)
        .groupby(calibration.scaffold)
        .max()
    )
    n = len(maxima)
    rank = (9 * (n + 1) + 9) // 10
    return (
        n,
        rank,
        {
            method: max(0.0, sorted(maxima[method])[rank - 1])
            if rank <= n
            else math.inf
            for method in METHODS
        },
    )


def measurements(wide):
    long = wide.melt(
        id_vars="point",
        value_vars=[f"r{i}" for i in HIDDEN],
        var_name="index",
        value_name="observed",
    )
    long["index"] = long["index"].str[1:].astype(int)
    return long


def prefix_end(curve, floor):
    return next(
        (i - 1 for i, value in enumerate(curve) if value <= floor), len(curve) - 1
    )


def fill_curve(anchor, middle):
    curve = np.empty(7)
    curve[list(ANCHORS)] = [anchor[f"r{i}"] for i in ANCHORS]
    curve[list(HIDDEN)] = middle
    return curve


def freeze_fold(fold, anchors, forecasts, calibration, floor):
    folds = assign_folds(anchors.scaffold)
    fitting = forecasts.scaffold.map(folds) != fold
    if calibration.point.duplicated().any() or set(calibration.point) != set(
        forecasts.loc[fitting, "point"]
    ):
        raise ValueError(
            "Calibration membership differs from the complete non-test scaffolds"
        )
    data = forecasts.loc[fitting].merge(
        measurements(calibration), on=KEYS, validate="one_to_one"
    )
    if not np.isfinite(data.observed).all():
        raise ValueError("Missing calibration measurements")
    n, rank, margins = margin_by_method(data)
    offsets = [
        {
            "fold": fold,
            "method": m,
            "calibration_scaffolds": n,
            "rank": rank,
            "adjustment": q,
        }
        for m, q in margins.items()
    ]
    return pd.DataFrame(offsets), decisions_for(
        anchors, forecasts.loc[~fitting], margins, floor, fold
    )


def decisions_for(anchors, forecasts, margins, floor, fold):
    decisions = []

    def record(point, method, policy, bounds):
        curve = fill_curve(anchors.loc[point], bounds)
        decisions.append(
            dict(
                point=point,
                scaffold=anchors.at[point, "scaffold"],
                fold=fold,
                method=method,
                policy=policy,
                prefix_end=prefix_end(curve, floor),
                **{f"bound{i}": b for i, b in zip(HIDDEN, bounds, strict=True)},
            )
        )

    for point, group in forecasts.groupby("point", sort=True):
        group = group.set_index("index").loc[list(HIDDEN)]
        record(point, "measure", "measured_only", [-math.inf] * 3)
        for method in METHODS:
            for policy, penalty in [("point", 0.0), ("adjusted", margins[method])]:
                record(point, method, policy, group[method].to_numpy() - penalty)
    return pd.DataFrame(decisions)


def run(action):
    import json

    if action == "partition":
        partition()
        return
    design = json.loads((SOURCE / "design.json").read_text())
    anchors, forecasts = load_features()
    parts = [
        freeze_fold(
            fold,
            anchors,
            forecasts,
            pd.read_csv(ROOT / f"calibration_{fold}.csv"),
            design["threshold"],
        )
        for fold in range(3)
    ]
    for i, filename in enumerate(["margins.csv", "prefixes.csv"]):
        write(
            pd.concat([part[i] for part in parts], ignore_index=True), ROOT / filename
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["partition", "freeze"])
    run(parser.parse_args().action)
