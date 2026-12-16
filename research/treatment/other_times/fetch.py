"""Fetch only the named wells, using the original pinned L1000 indices."""

import argparse
from pathlib import Path

from time_roster import REPOS, read


def fetch(cache, workers):
    from download import LINCS, check, extract

    check(LINCS / "geneinfo_beta.txt")
    g = read(LINCS / "geneinfo_beta.txt", sep="\t")
    symbols = read(REPOS["copd"] / "mechanisms/direction.csv").gene.to_list()
    g = g[g.feature_space.eq("landmark")].set_index("gene_symbol").loc[symbols]
    if len(g) != 978 or not g.gene_id.is_unique:
        raise ValueError("gene mapping")
    for data, file in [("controls", "solvents.csv"), ("instances", "wells.csv")]:
        records = read(cache / file)
        if not records.sample_id.is_unique or not records.qc_pass.eq(1).all():
            raise ValueError("roster")
        extract(
            cache,
            data,
            sorted(records.sample_id),
            symbols,
            g.gene_id.astype(str).to_list(),
            workers,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    fetch(args.cache, args.workers)
