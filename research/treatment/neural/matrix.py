"""Check the GEO count file against the registered samples and gene dictionary."""

import argparse
import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd

from enroll import HERE, INPUTS, check_inputs, digest, save

RAW = "3ba686d09890f84a9834a3c72db36b7f6466c788cf8a5bd837e3d9cd38d52991"


def dictionary():
    a = pd.read_csv(HERE / INPUTS[0], keep_default_na=False)
    b = pd.read_csv(
        HERE / INPUTS[1],
        float_precision="round_trip",
        keep_default_na=False,
        na_values={"direct": [""], "separate": [""]},
    )
    table = a.merge(b, left_on="gene_symbol", right_on="gene", validate="1:1")
    if len(table) != 978 or not table.ensembl_id.is_unique:
        raise ValueError("Gene identity")
    return table.dropna(subset=["direct", "separate"]).set_index("ensembl_id")[
        ["direct", "separate"]
    ]


def select(totals, metadata):
    if len(totals.index.difference(metadata.well)) != 8 or not set(
        metadata.well
    ) <= set(totals.index):
        raise ValueError("Unexpected set of wells")
    frame = (
        totals.rename("total")
        .rename_axis("well")
        .reset_index()
        .merge(metadata, how="left", on="well", validate="1:1")
    )
    frame["reason"] = np.select(
        [frame.gsm.isna(), frame.total < 30000],
        ["no exact sample ID", "fewer than 30,000 counts"],
        "retained",
    )
    return frame


def extract(data, check):
    check_inputs()
    raw = data / "counts.gz"
    if digest(raw) != RAW:
        raise ValueError("GEO checksum")
    genes = dictionary()
    samples = pd.read_csv(HERE / "plates.csv", float_precision="round_trip")
    frame = pd.read_csv(
        raw,
        sep="\t",
        dtype={"sample_name": "category", "gene_id": "category", "count": "int64"},
    )
    if len(frame) != 8879947 or frame.isna().any().any() or frame["count"].min() < 1:
        raise ValueError("Unexpected counts")
    frame["gene_id"] = frame.gene_id.cat.rename_categories(
        lambda s: s.partition(".")[0]
    )
    if frame.duplicated(["sample_name", "gene_id"]).any():
        raise ValueError("Gene repeated")
    totals = frame.groupby("sample_name", observed=True)["count"].sum().sort_index()
    totals.index = totals.index.astype(object)
    audit = select(totals, samples)
    save("coverage.csv", audit, check)
    valid = audit.loc[audit.reason == "retained", "well"]
    # Use all metadata-linked wells when deciding whether a gene was ever detected.
    part = frame.loc[
        frame.gene_id.isin(genes.index) & frame.sample_name.isin(samples.well)
    ]
    matrix = (
        part.pivot(index="sample_name", columns="gene_id", values="count")
        .fillna(0)
        .astype("int64")
    )
    # Preserve the whole count denominator including genes outside this subset.
    out = matrix.loc[valid].reindex(columns=genes.index.intersection(matrix.columns))
    if out.shape[1] < 750 or out.isna().any().any():
        raise ValueError("Missing gene matrix")
    payload = out.to_csv(index_label="well", lineterminator="\n").encode()
    path = HERE / "counts.csv.gz"
    if check:
        if gzip.decompress(path.read_bytes()) != payload:
            raise ValueError("Count mismatch")
    else:
        stream = io.BytesIO()
        with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as gz:
            gz.write(payload)
        path.write_bytes(stream.getvalue())
    print(
        audit.groupby(["reason"], dropna=False).size().to_dict(), out.shape, flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    extract(args.data, args.check)
