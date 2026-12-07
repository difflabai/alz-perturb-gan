"""Evaluate frozen plasma-to-medium projections against external observations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ALBUMIN_RATIO = 338 / 600
BASELINES = ["median", "ridge", "forest", "neighbors"]
SETTINGS = ["primary", "challenger"]


def dilute(fu, serum, protein_ratio=ALBUMIN_RATIO):
    return 1 / (1 + serum * protein_ratio * (1 / fu - 1))


def checked_table(name, frame, write):
    value = frame.to_csv(index=False, float_format="%.9f", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(value)
    elif path.read_text() != value:
        raise ValueError(f"{name} differs from the saved result")


def forecasts():
    def frame(name):
        return (
            pd.read_csv(HERE / name)
            .set_index(["drug", "scaffold"], verify_integrity=True)
            .sort_index()
        )

    all_methods = frame("comparators.csv")
    for setting in SETTINGS:
        a, b = [frame(f"{setting}_{seed}.csv") for seed in [22, 251]]
        if not (all_methods.index.equals(a.index) and a.index.equals(b.index)):
            raise ValueError("Forecasts cover different structures")
        all_methods[setting] = (a[setting] + b[setting]) / 2
    return (10 ** (-all_methods.clip(0, -np.log10(0.0005)))).reset_index()


def projected(work, source, fu):
    measured = pd.read_csv(work / "outcomes.csv")
    if (
        measured.duplicated(["drug", "medium"]).any()
        or not (measured.observed > 0).all()
    ):
        raise ValueError("Invalid external assay outcome")
    chosen = measured.merge(fu, on="drug", validate="many_to_one")
    if len(chosen) != len(measured):
        raise ValueError("Missing external forecast")
    q = pd.read_csv(work / "queries.csv")[["drug", "parent"]]
    labels = pd.concat(
        [pd.read_csv(source / f"{name}.csv") for name in ("train", "calibrate", "test")]
    )
    exact = q.merge(labels, on="parent", validate="one_to_one")
    chosen["assayed_plasma"] = chosen.drug.map(
        exact.set_index("drug").binding.map(lambda v: 10**-v)
    )
    out = chosen[
        ["drug", "medium", "serum_fraction", "scaffold", "table_row", "observed"]
    ].copy()
    out["always_free"] = 1.0
    out["armitage"] = pd.to_numeric(chosen.armitage, errors="coerce")
    for m in [*BASELINES, *SETTINGS, "assayed_plasma"]:
        out[f"{m}_albumin"] = dilute(chosen[m], chosen.serum_fraction)
    out["primary_undiluted"] = chosen.primary
    out["primary_serum"] = dilute(chosen.primary, chosen.serum_fraction, 1)
    return out


def group_scores(frame, method):
    error = np.log10(frame[method] / frame.observed)
    if not np.isfinite(error).all():
        raise ValueError("Invalid ratio in eligible rows")
    grouped = pd.DataFrame(
        {
            "drug": frame.drug,
            "scaffold": frame.scaffold,
            "mae": error.abs(),
            "bias": error,
            "within2": error.abs() <= np.log10(2),
        }
    )
    return grouped.groupby(["scaffold", "drug"]).mean()


def paired_interval(delta):
    # Ratio estimator preserves compound weighting while resampling whole scaffolds.
    groups = delta.groupby(level="scaffold").agg(["sum", "count"])
    ix = np.random.default_rng(43177).integers(len(groups), size=(9999, len(groups)))
    draw = groups["sum"].to_numpy()[ix].sum(axis=1) / groups["count"].to_numpy()[
        ix
    ].sum(axis=1)
    return np.quantile(draw, [0.025, 0.975])


def summaries(out):
    serum = out.serum_fraction > 0
    nicol = out.medium.isin(["HepG2", "HepRG", "MCF7"])
    # The publication assigned 0.95 and 0.005 to its <10% and >99% bound data.
    midpoint = nicol & (
        np.isclose(out.observed, 0.95) | np.isclose(out.observed, 0.005)
    )
    sets = {
        "positive_serum": out[serum],
        "no_serum": out[~serum],
        "positive_exclude_midpoints": out[serum & ~midpoint],
        "positive_observed_le_quarter_exploratory": out[serum & (out.observed <= 0.25)],
    }
    sets.update(dict(tuple(out.groupby("medium"))))
    methods = list(out.columns[out.columns.get_loc("always_free") :])
    rows = []
    for subset, data in sets.items():
        for m in methods:
            both = data.dropna(subset=[m, "primary_albumin"])
            if both.empty:
                continue
            scores = group_scores(both, m)
            delta = group_scores(both, "primary_albumin").mae - scores.mae
            low, high = paired_interval(delta)
            rows.append(
                {
                    "subset": subset,
                    "method": m,
                    "rows": len(both),
                    "compounds": len(scores),
                    "scaffolds": scores.index.get_level_values("scaffold").nunique(),
                    "mae_log10": scores.mae.mean(),
                    "bias_log10": scores.bias.mean(),
                    "within_twofold": scores.within2.mean(),
                    "primary_minus_method": delta.mean(),
                    "delta_low": low,
                    "delta_high": high,
                }
            )
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    fu = forecasts()
    out = projected(args.work, args.source, fu)
    checked_table("predicted_plasma.csv", fu, args.write)
    checked_table("medium_results.csv", out, args.write)
    checked_table("performance.csv", summaries(out), args.write)


if __name__ == "__main__":
    main()
