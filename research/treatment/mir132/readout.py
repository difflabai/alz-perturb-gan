"""Rebuild the miR-132 endpoint using GEO raw counts and the paper's QC membership."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = "c3e5215e2d641a86073c912e73e70ad9064959e1667b437d8f1ba8d295bd05d2"
PROCESSED = "7b1ce1b828b07c50559eda49946c78d33edf409e0e20a326fac9311747c157c7"
TARGET = "hsa-miR-132-3p"


def workbook(file, sha):
    if hashlib.sha256(file.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected workbook {file}")
    return openpyxl.load_workbook(file, read_only=True, data_only=True)


def uncorrected(file):
    book = workbook(file, RAW)
    counts = []
    try:
        for sheet in book.worksheets:
            rows = sheet.iter_rows(values_only=True)
            h = next(rows)
            assert h[:3] == ("library name", "title", "total miR count")
            col = h.index(TARGET)
            for r in rows:
                if r[0] is None:
                    continue
                assert r[2] > 0 and sum(v or 0 for v in r[3:]) == r[2], r[0]
                counts.append(
                    {
                        "code": r[0],
                        "total": r[2],
                        "target": r[col] or 0,
                        "source_batch": sheet.title,
                    }
                )
    finally:
        book.close()
    return pd.DataFrame(counts)


def corrected(file):
    book = workbook(file, PROCESSED)
    try:
        rows = book["Table 3 - miRNA after ComBat"].iter_rows(values_only=True)
        h = next(rows)
        assert h[1] == "library name"
        col = h.index(TARGET)
        out = [
            {
                "code": r[1],
                "reported_name": r[3],
                "published": float(r[col]),
                "batch_id": r[h.index("Batch")],
            }
            for r in rows
            if r[1]
        ]
    finally:
        book.close()
    return pd.DataFrame(out)


def relative(data, all_controls=False):
    negative = data.loc[data.drug.eq("DMSO")]
    if not all_controls:
        negative = negative.loc[negative.published.notna()]
    ctl = negative.groupby("batch").cpm.agg(["median", "max", "count"])
    assert (ctl["median"] > 0).all() and len(ctl) == 6
    med = data.batch.map(ctl["median"])
    cutoff = data.batch.map(ctl["max"])
    folds = data.cpm / med
    hit = (folds >= 1.5) & (data.cpm > cutoff)
    return folds, hit


def readout(counts, paper):
    registry = pd.read_csv(HERE / "registry.csv", keep_default_na=False)
    data = (
        registry[["code", "batch", "drug", "status"]]
        .merge(counts, on="code", how="outer", validate="one_to_one")
        .merge(paper, on="code", how="outer", validate="one_to_one")
    )
    assert (
        len(data) == 1441
        and data.total.notna().all()
        and data.source_batch.nunique() == 6
    )
    assert (data.groupby("batch").source_batch.nunique() == 1).all()
    assert (data.groupby("batch").batch_id.nunique() == 1).all()
    assert data.published.notna().sum() == 1437
    data["cpm"] = data.target * 1e6 / data.total
    data["fold"], data["signal"] = relative(data)
    data["all_controls_fold"], data["all_controls_signal"] = relative(data, True)
    valid = data.published.notna()
    data.loc[~valid, ["fold", "signal"]] = np.nan
    data["published_percentile"] = data.published.rank(pct=True)
    print("Absent from processed table", data[~valid].drug.value_counts().to_dict())
    print(
        data.loc[valid & data.status.eq("control")]
        .groupby(["drug", "batch"])
        .signal.agg(["sum", "size"])
    )
    print(
        data.loc[valid & data.status.eq("control")]
        .groupby("drug")
        .signal.agg(["sum", "size"])
    )
    return data.drop(columns=["batch_id", "source_batch"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", type=Path)
    ap.add_argument("processed", type=Path)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    result = readout(uncorrected(args.raw), corrected(args.processed))
    dst = HERE / "responses.csv"
    if args.write:
        result.to_csv(dst, index=False, float_format="%.12g")
    else:
        pd.testing.assert_frame_equal(
            result,
            pd.read_csv(dst, keep_default_na=False, na_values=[""]),
            check_dtype=False,
            rtol=1e-7,
            atol=1e-8,
        )
