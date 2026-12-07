"""Refit the frozen ALZ recipe after excluding external query scaffolds."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from models import comparators, run_gan, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="AstraZeneca partitions prepared by compounds.py"
    )
    parser.add_argument(
        "work", type=Path, help="External structures prepared by dataset.py"
    )
    parser.add_argument("method", choices=["primary", "challenger", "comparators"])
    parser.add_argument("--seed", type=int, choices=[22, 251])
    parser.add_argument("--check-pypi", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    query = pd.read_csv(args.work / "queries.csv")
    structures = pd.read_csv(args.source / "structures.csv")
    original = structures[structures.partition == "train"]
    train = original[~original.scaffold.isin(query.scaffold)].merge(
        pd.read_csv(args.source / "train.csv"), on="parent", validate="one_to_one"
    )
    if len(original) != 986 or set(train.scaffold) & set(query.scaffold):
        raise ValueError("Unexpected training set")
    if args.method == "comparators":
        fits = comparators(train, query)
        filename = "comparators.csv"
    else:
        if args.seed is None:
            parser.error("Specify an ALZ seed")
        fits = {
            args.method: run_gan(train, query, args.method, args.seed, args.check_pypi)
        }
        filename = f"{args.method}_{args.seed}.csv"
    if not np.isfinite(list(fits.values())).all():
        raise ValueError("Nonfinite prediction")
    rows = [
        [r.drug, r.scaffold, *[f"{float(v[i]):.9f}" for v in fits.values()]]
        for i, r in enumerate(query.itertuples())
    ]
    table(HERE / filename, ["drug", "scaffold", *fits], rows, args.write)
    print(
        f"{len(train)} training parents, {train.scaffold.nunique()} scaffolds, {len(query)} external queries"
    )


if __name__ == "__main__":
    main()
