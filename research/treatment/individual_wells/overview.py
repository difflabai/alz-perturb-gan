"""Build the shared figure source. Each separate study counts once."""

import argparse
import os
from pathlib import Path

import pandas as pd

from recheck import MISSING
from tables import emit, frame


def summarize(folder, d):
    a = frame(folder / "agreement.csv")
    b = frame(folder / "review.csv")
    x = b[b.original.eq(MISSING)]
    cutoff = frame(folder / "cutoffs.csv").set_index("view").loc["direct"]
    use = a[a.contrast.eq("direct")].set_index("subset")
    raw = use.loc["all"]
    low = use.loc["within"]
    y = frame(folder / "open_levels.csv")
    new = y[y.added.eq(1)]
    if len(new) != x.added.sum() or not new.plates.eq(1).all():
        raise ValueError("Review recovered measurements")
    return {
        "study": d,
        "questions": len(x),
        "recovered_levels": len(new),
        "medicines": new.key.nunique(),
        "pairs": int(x.paired.sum()),
        "above_threshold": int(new.passes.sum()),
        "two_levels_above": int(x.any_aggregate_pair.sum()),
        "any_pair_repeated": int(
            (x.paired.eq(1) & ~x.plates.isin(["single", "missing"])).sum()
        ),
        "solvents": int(cutoff.solvents),
        "solvent_hits": int(cutoff.solvent_hits),
        "tested_levels": int(raw.levels),
        "above_first": int(raw.first_above),
        "repeated": int(raw.both),
        "other_only": int(raw.missed),
        "in_range": int(low.levels),
        "above_first_in_range": int(low.first_above),
        "repeated_in_range": int(low.both),
        "other_only_in_range": int(low.missed),
    }


def collect(check):
    sites = {
        d: Path(os.environ[k]) / "research/treatment/individual_wells"
        for d, k in zip(
            ["copd", "osteo", "alz"], ["LUNG", "BONE", "NEURON"], strict=True
        )
    }
    df = pd.DataFrame([summarize(path, site) for site, path in sites.items()])
    print(df.to_string(index=False))
    for path in sites.values():
        emit(path / "overview.csv", df, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    collect(cli.parse_args().check)
