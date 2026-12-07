"""Score frozen forecasts on unseen human plasma-binding assay scaffolds."""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEYS = ["partition", "parent", "drug"]
METHODS = ["median", "ridge", "forest", "neighbors", "primary", "challenger"]
LIMIT = -np.log10(0.0005)


def verify_or_write(name, frame, write):
    path = HERE / name
    result = frame.to_csv(index=False, float_format="%.8f", lineterminator="\n")
    if write:
        path.write_text(result)
    elif path.read_text() != result:
        raise ValueError(f"{name} differs from the frozen result")


def predictions():
    def read(name):
        return (
            pd.read_csv(HERE / name, keep_default_na=False)
            .set_index(KEYS, verify_integrity=True)
            .sort_index()
        )

    scores = read("comparators.csv")
    for variant in ["primary", "challenger"]:
        members = [read(f"{variant}_{seed}.csv") for seed in [22, 251]]
        if any(not scores.index.equals(member.index) for member in members):
            raise ValueError("Different query compounds across fits")
        scores[variant] = (members[0][variant] + members[1][variant]) / 2
    if not np.isfinite(scores[METHODS]).all().all():
        raise ValueError("Forecasts must be finite")
    return scores.clip(0, LIMIT).reset_index()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    all_predictions = predictions()
    structures = pd.read_csv(args.work / "structures.csv")
    datasets = {}
    for partition in ["calibrate", "test"]:
        query = all_predictions.query("partition == @partition")
        actual = pd.read_csv(args.work / f"{partition}.csv").merge(
            structures.loc[structures.partition == partition, ["parent", "scaffold"]],
            on="parent",
            validate="one_to_one",
        )
        if set(actual.parent) != set(query.parent):
            raise ValueError("Incomplete coverage of assay parents")
        datasets[partition] = actual.merge(query, on="parent", validate="one_to_one")
    cal, test = datasets["calibrate"], datasets["test"]
    if set(cal.scaffold) & set(test.scaffold):
        raise ValueError("Calibration and test scaffolds overlap")
    groups = test.groupby("scaffold", sort=True)
    abs_errors = test[METHODS].sub(test.binding, axis=0).abs()
    group_errors = abs_errors.groupby(test.scaffold, sort=True).mean()
    indices = np.random.default_rng(80037).integers(
        len(groups), size=(9999, len(groups))
    )
    clinical = all_predictions[all_predictions.partition == "case"]
    out, subsets, clinical_results = [], [], []
    for method in METHODS:
        cal_max = (
            (cal[method] - cal.binding).abs().groupby(cal.scaffold).max().sort_values()
        )
        q = cal_max.iloc[math.ceil(0.90 * (len(cal_max) + 1)) - 1]
        err = abs_errors[method]
        delta = (group_errors[method] - group_errors["forest"]).to_numpy()
        lo, hi = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
        lower = (test[method] - q).clip(lower=0)
        upper = (test[method] + q).clip(upper=LIMIT)
        covered = (err <= q).groupby(test.scaffold).all()
        out.append(
            {
                "method": method,
                "test_parents": len(test),
                "test_scaffolds": len(groups),
                "mae_log10": group_errors[method].mean(),
                "within_factor_two": (err <= np.log10(2)).mean(),
                "delta_vs_forest": delta.mean(),
                "delta_low": lo,
                "delta_high": hi,
                "calibration_scaffolds": len(cal_max),
                "radius_log10": q,
                "covered_scaffolds": covered.sum(),
                "coverage": covered.mean(),
                "median_interval_fold_width": np.median(10 ** (upper - lower)),
            }
        )
        for name, mask in [
            ("fu_le_0.02", test.binding >= -np.log10(0.02) - 1e-10),
            ("below_binding_ceiling", test.binding < LIMIT - 1e-8),
        ]:
            e = err[mask]
            subsets.append(
                {
                    "method": method,
                    "subset": name,
                    "parents": len(e),
                    "scaffolds": test.scaffold[mask].nunique(),
                    "scaffold_mae_log10": e.groupby(test.scaffold[mask]).mean().mean(),
                    "within_factor_two": (e <= np.log10(2)).mean(),
                }
            )
        for row in clinical.itertuples():
            p = getattr(row, method)
            clinical_results.append(
                {
                    "drug": row.drug,
                    "method": method,
                    "predicted_fu": 10 ** (-p),
                    "lower_fu": 10 ** (-min(LIMIT, p + q)),
                    "upper_fu": 10 ** (-max(0, p - q)),
                }
            )
    for name, rows in [
        ("performance.csv", out),
        ("subsets.csv", subsets),
        ("case_estimates.csv", clinical_results),
    ]:
        verify_or_write(name, pd.DataFrame(rows), args.write)


if __name__ == "__main__":
    main()
