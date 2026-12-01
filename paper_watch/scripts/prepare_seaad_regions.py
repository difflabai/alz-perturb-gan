"""Prepare the SEA-AD AnG and LEC annotation tables from the Allen release."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import pandas as pd


def prepare(directory: Path) -> None:
    keys = {}
    regions = ("AnG", "LEC")
    for region in regions:
        with h5py.File(directory / f"{region}-10X-log2.h5ad") as source:
            labels = source["obs/cell_label"].asstr()[:]
        keys[region] = set(labels)
        if len(keys[region]) != len(labels):
            raise ValueError(f"Duplicate expression barcodes in {region}")

    sources = {
        "cells": ("cell_metadata.csv", ["cell_label", "cell_barcode", "barcoded_cell_sample_label", "donor_label"]),
        "clusters": ("cell_to_cluster_membership.csv", ["cell_label", "label"]),
    }
    with TemporaryDirectory(dir=directory) as temporary:
        staged = Path(temporary)
        for kind, (filename, columns) in sources.items():
            seen = {region: set() for region in regions}
            for frame in pd.read_csv(directory / filename, usecols=columns, chunksize=200_000):
                for region in regions:
                    rows = frame[frame["cell_label"].isin(keys[region])]
                    if rows.empty:
                        continue
                    identifiers = rows["cell_label"]
                    if identifiers.duplicated().any() or seen[region].intersection(identifiers):
                        raise ValueError(f"Duplicate {region} cell_label in {filename}")
                    rows.to_csv(staged / f"{region.lower()}_{kind}.csv", index=False,
                                header=not seen[region], mode="a")
                    seen[region].update(identifiers)
            for region in regions:
                if seen[region] != keys[region]:
                    raise ValueError(f"{filename} is missing {len(keys[region] - seen[region])} {region} cells")

        terms = pd.read_csv(directory / "cluster_annotation_term.csv")
        terms = terms.loc[terms["cluster_annotation_term_set_name"] == "Supertype",
                          ["label", "parent_term_name"]]
        if terms.empty or terms.isna().any().any() or not terms["label"].is_unique:
            raise ValueError("Expected one subclass for every supertype")
        terms.rename(columns={"label": "cluster_label", "parent_term_name": "subclass"}).to_csv(
            staged / "cluster_terms.csv", index=False)
        for path in staged.iterdir():
            path.replace(directory / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with both H5ADs and release metadata")
    prepare(parser.parse_args().directory)
