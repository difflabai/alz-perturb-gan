"""Post-run diagnostic of the locked simulations, without changing any selections."""

import argparse

import levels
import numpy as np
import pandas as pd
import screen as s

STEPS = ["small", "particles", "large"]
CONTROLS = ["mean", "projection", "reverse"]


def pair_counts(higher, lower):
    """Each model must move closer at both levels. Match the fold AND the seed."""
    keys = ["key", "fold", "seed"]
    hi, lo = [
        table.set_index(keys, verify_integrity=True)[STEPS].sort_index()
        for table in (higher, lower)
    ]
    if not hi.index.equals(lo.index):
        raise ValueError("Cannot pair the same drug and fit")
    if any(not np.isfinite(frame.to_numpy()).all() for frame in (hi, lo)):
        raise ValueError("Missing signs")
    return (hi.gt(0) & lo.gt(0)).groupby(level="key").sum().add_suffix("_fits")


def analyze(check):
    root = levels.ROOT
    runs, ranks, models = [], [], []
    for side in ("high", "low"):
        levels.verify(side)
        runs.append(s.read(root / side / "runs.csv.gz"))
        ranks.append(
            s.read(root / side / "ranks.csv").set_index("key", verify_integrity=True)
        )
        models.append(
            s.read(root / side / "models.csv").set_index(
                ["fold", "seed"], verify_integrity=True
            )
        )
    if not models[0].equals(models[1]) or len(models[0]) != 6:
        raise ValueError("Different model receipts")
    pairs = pair_counts(*runs)
    data = s.read(root / "paired.csv").set_index("key", verify_integrity=True)
    if not (
        set(pairs.index)
        == set(data.index)
        == set(ranks[0].index)
        == set(ranks[1].index)
    ):
        raise ValueError("Incomplete medicine panel")
    expected = set(models[0].index)
    for table in runs:
        for _, frame in table.groupby("key"):
            if set(zip(frame.fold, frame.seed, strict=True)) != expected:
                raise ValueError("Wrong fits")
    scores = data[["name", "inchikey", "growth_check", "rna_agreement"]].join(pairs)
    reference = data.closer_both
    results = []
    for method in STEPS + CONTROLS:
        a, b = [t.loc[scores.index, method] for t in ranks]
        if method in STEPS:
            np.testing.assert_array_equal(a, data["high_" + method])
            np.testing.assert_array_equal(b, data["low_" + method])
        else:
            scores["high_" + method] = a
            scores["low_" + method] = b
        closer = (a > 0) & (b > 0)
        scores[method + "_both"] = closer
        results.append(
            {
                "method": method,
                "panel": len(scores),
                "higher": a.gt(0).sum(),
                "lower": b.gt(0).sum(),
                "both": closer.sum(),
                "overlap_planned": (closer & reference).sum(),
                "external_agreement": (closer & data.rna_agreement).sum(),
                "warnings": (closer & data.growth_check.eq("warning")).sum(),
                "missing_growth": (closer & data.growth_check.eq("unknown")).sum(),
            }
        )
    np.testing.assert_array_equal(scores.particles_both, reference)
    s.save(root / "consistency.csv", scores.reset_index(), check)
    s.save(root / "controls.csv", pd.DataFrame(results), check)
    fields = ["name", "particles_fits", "mean_both", "projection_both", "growth_check"]
    print(scores.loc[reference, fields].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    analyze(parser.parse_args().check)
