"""Score the range check by program and retain each clinical study's measurement."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "vitamin_d_transfer"


def write(rows, filename):
    rows.to_csv(ROOT / filename, index=False, float_format="%.10f")


def outcomes():
    local = pd.read_csv(
        OLD / "holdout.csv", usecols=["key", "observed"]
    ).drop_duplicates()
    local = local.assign(panel="holdout", study=local.key)
    supplement = pd.read_csv(OLD / "vitamin_d_outcomes.csv").query(
        "primary_analysis == 1"
    )
    if len(supplement) != 1 or len(local) != 4 or local.key.duplicated().any():
        raise ValueError(
            "Expected four drug programs and one primary supplement target"
        )
    supplement = supplement.assign(panel="supplement", effect=-np.log(supplement.ratio))
    clinical = pd.read_csv(ROOT / "outcomes.csv")
    (anchor,) = pd.read_csv(ROOT / "anchor.csv").itertuples()
    if set(clinical.key) != {anchor.key} or clinical.study.duplicated().any():
        raise ValueError("Expected unique validation studies for the new treatment")
    effect = (
        clinical.estimate if anchor.scale == "points" else -np.log(clinical.estimate)
    )
    clinical = clinical.assign(panel="clinical", effect=effect)
    return pd.concat([local, supplement, clinical], ignore_index=True)


def main():
    frozen = pd.read_csv(ROOT / "forecasts.csv")
    evidence = outcomes()
    rows = evidence[["key", "panel", "study", "observed", "effect"]].merge(
        frozen, on=["key", "panel"], how="left", validate="many_to_many"
    )
    if rows.method.isna().any() or rows.duplicated(["panel", "study", "method"]).any():
        raise ValueError("Missing or duplicate forecast for a scored study")
    rows["observed"] = rows.observed.fillna(rows.effect / rows.unit)
    if not np.isfinite(rows.observed).all():
        raise ValueError("Missing observed effect")
    clinical = rows.loc[rows.panel == "clinical"].copy()
    (anchor,) = pd.read_csv(ROOT / "anchor.csv").itertuples()
    clinical["observed_native"] = clinical.effect
    clinical["audit_native"] = clinical.audit_prediction * clinical.unit
    clinical["returned_native"] = clinical.returned_prediction * clinical.unit
    for field in ["observed_native", "audit_native", "returned_native"]:
        if anchor.scale == "ratio":
            clinical[field] = np.exp(-clinical[field])
    write(
        clinical[
            [
                "key",
                "study",
                "method",
                "eligible",
                "observed_native",
                "audit_native",
                "returned_native",
            ]
        ],
        "clinical.csv",
    )

    rows["audit_error"] = (rows.audit_prediction - rows.observed).abs()
    rows["returned_error"] = (rows.returned_prediction - rows.observed).abs()
    rows["fallback_error"] = (
        rows.returned_prediction.fillna(rows.x) - rows.observed
    ).abs()
    write(
        rows[
            [
                "panel",
                "key",
                "study",
                "method",
                "observed",
                "eligible",
                "audit_error",
                "returned_error",
                "fallback_error",
            ]
        ],
        "scores.csv",
    )

    rows["panel"] = rows.panel.replace(
        {"holdout": "historical", "supplement": "historical"}
    )
    programs = rows.groupby(["panel", "key", "method"], as_index=False).agg(
        eligible=("eligible", "first"),
        raw=("audit_error", "mean"),
        accepted=("returned_error", "mean"),
        fallback=("fallback_error", "mean"),
    )
    summary = programs.groupby(["panel", "method"], as_index=False).agg(
        programs=("key", "size"),
        accepted_programs=("eligible", "sum"),
        unrestricted_mae=("raw", "mean"),
        accepted_mae=("accepted", "mean"),
        fallback_mae=("fallback", "mean"),
    )
    write(summary, "coverage.csv")


if __name__ == "__main__":
    main()
