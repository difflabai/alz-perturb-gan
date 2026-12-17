"""Apply exact human gene identifiers and check recorded neuron sample assignments."""

import csv
import gzip

import numpy as np
import pandas as pd

from tissue import stamp

PINS = {
    "hgnc_complete_set.txt": "806c55f9a3527fe220c9d99846677181534529f1231c76e97c015eaa51b96eed",
    "GSE182761_series_matrix.txt.gz": "8312c99371f818558ea10ce635070e7fb1d84dcd2acc41121298b4364dabbeda",
    "GSE182761_subread.featureCounts_Bumetanide6H.txt.gz": "738e3c1d5763192d221960f47843f3e302f6ecdf77b5988d69a67098ee60841c",
    "GSE254742_raw_counts.xlsx": "fda6b6668bfe4dd4d46f206481683e411a22194fc2a0c10bfd3ef92edc788991",
    "GSE254742_series_matrix.txt.gz": "d7ce528a54996347e08e78e4d7f42b6058f1a9cf7d22558756c343158eab22a8",
}
DOSES = [10, 25, 50, 75, 100]


def header(folder, k):
    with gzip.open(folder / (k + "_series_matrix.txt.gz"), "rt", encoding="utf-8") as f:
        data = list(csv.reader(f, delimiter="\t"))

    def take(field, start=""):
        choices = [
            r[1:]
            for r in data
            if r and r[0] == "!Sample_" + field and r[1].startswith(start)
        ]
        if len(choices) != 1:
            raise ValueError("Unknown sample label")
        return choices[0]

    return take


def clean(x, lookup, unit):
    a = x.to_numpy(float)
    if (
        not np.isfinite(a).all()
        or (a < 0).any()
        or not (a.sum(0) > 0).all()
        or not x.index.is_unique
    ):
        raise ValueError("Bad input")
    labels = x.index.astype(str).map(lookup)
    data = pd.DataFrame(np.log1p(a * unit / a.sum(0)), index=labels)
    t = data.groupby(level=0).mean().T
    return t


def lookup(h, field):
    a = h[h.status.eq("Approved") & h[field].ne("")].copy()
    a = a[~a.duplicated(field, keep=False)]
    return a.set_index(field).symbol


def datasets(folder):
    for name, digest in PINS.items():
        if stamp(folder / name) != digest:
            raise ValueError(name)
    h = pd.read_csv(
        folder / "hgnc_complete_set.txt", sep="\t", dtype=str, keep_default_na=False
    )
    b = pd.read_csv(
        folder / "GSE182761_subread.featureCounts_Bumetanide6H.txt.gz",
        sep="\t",
        index_col="Geneid",
    ).iloc[:, 5:]
    meta = header(folder, "GSE182761")
    v = [
        f"iPSC {label} {i} RNA-seq"
        for label in ("Bumetanide Treated", "Untreated", "DMSO Treated")
        for i in [1, 2, 3]
    ]
    if v != meta("title") or b.columns.tolist() != [
        f"{name}.{i}" for name in ("bumex", "untr", "dmso") for i in [1, 2, 3]
    ]:
        raise ValueError("Sample mismatch")
    if meta("characteristics_ch1", "treatment:") != [
        "treatment: " + s
        for s in ("Treated with 10 uM Bumetanide", "Untreated", "Treated with DMSO")
        for _ in range(3)
    ]:
        raise ValueError("Treatment mismatch")
    s = pd.read_excel(
        folder / "GSE254742_raw_counts.xlsx",
        sheet_name="raw_counts",
        index_col="Entrez Gene ID",
    )
    m = header(folder, "GSE254742")
    if (
        s.columns.tolist() != m("description")
        or m("characteristics_ch1", "treatment:")
        != [
            "treatment: " + drug
            for drug in ["DMSO", *[f"sildenafil {n} uM" for n in DOSES]]
        ]
        * 2
        or m("characteristics_ch1", "time:") != ["time: Day 5"] * 12
    ):
        raise ValueError("Series mismatch")
    for scale, unit in [("original", 10000), ("million", 1000000)]:
        v = clean(b, lookup(h, "ensembl_gene_id"), unit)
        for label, control in [("vehicle", 6), ("untreated", 3)]:
            y = v.iloc[[0, 1, 2, control, control + 1, control + 2]]
            yield (
                f"bumetanide_{label}",
                "GSE182761",
                "bumetanide",
                "culture",
                scale,
                y,
                [1, 1, 1, 0, 0, 0],
                {
                    "sample": "derived neurons",
                    "reference": label,
                    "hours": 6,
                    "level": 10,
                    "paired_sets": 0,
                    "blood_reference": 0.000823,
                },
            )
        u = clean(s, lookup(h, "entrez_id"), unit)
        for i, d in enumerate(DOSES, 1):
            y = u.iloc[[i, i + 6, 0, 6]]
            yield (
                f"sildenafil_{d}",
                "GSE254742",
                "sildenafil",
                "culture",
                scale,
                y,
                [1, 1, 0, 0],
                {
                    "sample": "derived neurons",
                    "reference": "vehicle",
                    "hours": 120,
                    "level": d,
                    "paired_sets": 2,
                    "blood_reference": 0.062696,
                },
            )
