"""Read released supplementary Table S8 without using ratios to the single treated control."""

import hashlib
import io
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata

URL = "https://ars.els-cdn.com/content/image/1-s2.0-S0896627324008006-mmc2.zip"
OUTER = "faa42fcd36fc09ee32d964c58484459e5dabd11768a4e45956b8654f7f9e46a9"
INNER = "f1c17ab3c432973c5831fc38abb95af9007e7a43bcec2c31cea622ffe591369f"
MAIN = [f"{g}{i}" for g in "CAL" for i in range(1, 4)]
CHANNEL = dict(
    zip(
        [
            f"{s}_{i}"
            for s in ("2G11_Control_DMSO", "SI8_AD_Abeta42", "SI8_AD_Abeta42_Losma")
            for i in range(1, 4)
        ],
        MAIN,
        strict=True,
    )
)
CHANNEL["2G11_Losma"] = "X"
MAP = {"Abundances (Grouped): " + k: v for k, v in CHANNEL.items()}
GENE = "Gene Symbol"
SCORE = "Score Sequest HT: Sequest HT"
SUBSET = [
    "Protein FDR Confidence: Combined",
    "Master",
    "Accession",
    "Coverage [%]",
    SCORE,
    GENE,
    "Modifications",
    *MAP,
]


def sheets(folder):
    path = folder / "mmc2.zip"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != OUTER:
        raise ValueError(f"Expected {URL} as {path} with SHA256 {OUTER}")
    with ZipFile(path) as source:
        raw = source.read("Supplementary Tables 2024_10_24/Table S8.xlsx")
    if hashlib.sha256(raw).hexdigest() != INNER:
        raise ValueError("Unexpected workbook")
    with pd.ExcelFile(io.BytesIO(raw), engine="openpyxl") as book:
        for sheet, n, code in [
            ("Proteins 5AA", 6210, "5AA"),
            ("Proteins 6 AA", 6085, "6AA"),
        ]:
            x = book.parse(sheet, usecols=SUBSET, keep_default_na=False, na_values=[""])
            assert len(x) == n and set(x) == set(SUBSET)
            yield code, select(x)


def select(x):
    x = x.rename(columns=MAP).copy()
    counts = {"total": len(x)}
    x = x[
        x.Master.eq("Master Protein")
        & x["Protein FDR Confidence: Combined"].eq("High")
        & (x["Coverage [%]"] >= 2)
        & (x[SCORE] >= 1)
        & x.Modifications.str.contains("Phospho", na=False)
    ].copy()
    counts["confident"] = len(x)
    x = x[x[GENE].notna() & x[GENE].str.strip().ne("")].copy()
    x[GENE] = x[GENE].str.strip()
    counts["assigned"] = len(x)
    x = x[np.isfinite(x[MAIN]).all(axis=1) & x[MAIN].gt(0).all(axis=1)]
    counts["complete"] = len(x)
    x = x.sort_values(
        [SCORE, "Accession"], ascending=[False, True], kind="stable"
    ).drop_duplicates(GENE)
    x = x.set_index(GENE).sort_index()[MAIN + ["X"]].rename_axis("gene")
    counts["symbols"] = len(x)
    counts["positive_treated_control"] = int(x.X.gt(0).sum())
    assert x.index.is_unique
    return x, counts


def quantile(x):
    """Column ranks map to a shared mean order statistic. Average exact ties."""
    a = np.asarray(x, dtype=float)
    assert np.isfinite(a).all() and a.ndim == 2
    target = np.sort(a, axis=0).mean(axis=1)
    ends = np.cumsum(np.r_[0, target])
    lo = rankdata(a, axis=0, method="min") - 1
    hi = rankdata(a, axis=0, method="max")
    return pd.DataFrame(
        (ends[hi] - ends[lo]) / (hi - lo), index=x.index, columns=x.columns
    )


def normalize(x, kind):
    z = np.log2(x)
    if kind == "median":
        return z - z.median()
    if kind == "quantile":
        return quantile(z)
    if kind == "log":
        return z
    raise ValueError(kind)
