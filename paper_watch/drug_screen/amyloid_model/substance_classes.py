"""Find exact-name FDA registry records for mixtures and polymers used in the two panels."""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
from registry_overlap import HERE, norm, tsv


def classify(archives):
    sources = pd.read_csv(HERE.parent / "amyloid/primary.csv")
    names = {
        (norm(n), "assay", 0) for n in sources.loc[~sources.vehicle, "screen_name"]
    }
    market = pd.read_csv(HERE / "marketed_predictions.csv")
    for row in market.itertuples():
        names.update((norm(n), "market", row.rank) for n in row.ingredient.split(" | "))
    wanted = {n for n, _, _ in names}
    records = defaultdict(set)
    for row in tsv(archives / "UNIIs_20260804.zip", "UNII_Names_"):
        name = norm(row["NAME"])
        if name in wanted:
            records[name].add(row["UNII"])
    identifiers = set().union(*records.values())
    classes = {
        row["UNII"]: row["SUBSTANCE_TYPE"]
        for row in tsv(archives / "UNII_Data_20260804.zip", "UNII_Records_")
        if row["UNII"] in identifiers
    }
    results = []
    for name, panel, rank in sorted(names):
        codes = sorted(records[name])
        types = {classes.get(c, "") for c in codes}
        if types and types.issubset({"mixture", "polymer"}):
            results.append(
                (panel, rank, name, " | ".join(codes), " | ".join(sorted(types)))
            )
    return pd.DataFrame(
        results, columns=["panel", "original_rank", "name", "unii", "substance_type"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument(
        "--output", type=Path, default=HERE / "registry_nonchemicals.csv"
    )
    args = parser.parse_args()
    classify(args.archives).to_csv(args.output, index=False)
