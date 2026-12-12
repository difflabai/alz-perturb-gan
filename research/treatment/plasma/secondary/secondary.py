"""Match reserved compounds at parent level. Export only predictions, audits and aggregates."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import outcomes
from forecast import CLINICAL, DIGEST, molecule, verify
from rdkit import Chem

__all__ = ["library", "molecule", "outcomes", "publish", "verify"]

SOURCE = list(range(9)) + [21, 23, 27]
FIELDS = [
    "drug_id",
    "name",
    "match",
    "source_key",
    "assay_id",
    "assay",
    "label",
    "op",
    "ac50",
    "mechanism",
    "source_free",
    "preferred",
]


def publish(tables, write):
    for name, tab in tables.items():
        p = HERE / (name + ".csv")
        if write:
            tab.to_csv(p, index=False, float_format="%.10g")
        else:
            pd.testing.assert_frame_equal(
                tab.reset_index(drop=True),
                pd.read_csv(p, keep_default_na=False, na_values=[""]),
                check_dtype=False,
                rtol=1e-7,
                atol=1e-8,
            )


def library():
    a = pd.read_csv(HERE.parent / "panel.csv")
    g = pd.read_csv(HERE.parents[1] / "glia" / "registry.csv")
    g = g.loc[g.key.notna() & g.parent.notna()].copy()
    g["full"] = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in g.parent]
    assert (g.full.str[:14] == g.key).all()
    g["disease"] = "Alzheimer"
    g["panel"] = "glia"
    g["name"] = g.drug.fillna(g.code)
    g["basis"] = "culture"
    g["nominal_nM"] = 1000.0
    return pd.concat([a, g[a.columns]], ignore_index=True)


def workbook(folder):
    path = verify(folder / CLINICAL, DIGEST)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        data = wb["S Data 2"]
        ids = pd.DataFrame(
            data.iter_rows(min_row=4, max_col=5, values_only=True),
            columns=["drug_id", "clinical", "prodrug", "workbook_key", "smiles"],
        )
        ids["row"] = np.arange(4, len(ids) + 4)
        s = wb["S Data 1"]
        assert (s.max_row, s.max_column) == (121100, 29)
        rows = [
            [r[j] for j in SOURCE] for r in s.iter_rows(min_row=4, values_only=True)
        ]
        obs = pd.DataFrame(rows, columns=FIELDS)
    finally:
        wb.close()
    return ids, obs


def check_inputs(folder):
    ids, d = workbook(folder)
    print(
        len(ids),
        len(d),
        "unique IDs",
        ids.drug_id.nunique(),
        ids.workbook_key.nunique(),
        flush=True,
    )
    print(
        "categorical coding",
        ids.prodrug.value_counts(dropna=False).to_dict(),
        d.mechanism.value_counts(dropna=False).to_dict(),
        d.op.value_counts(dropna=False).to_dict(),
    )
    print("exact preferred", len(d.loc[d.match.eq("exact") & d.preferred.eq(True)]))
    print(
        "assays",
        d.assay.nunique(),
        d.label.nunique(),
        d.groupby("assay").label.nunique().max(),
    )
    print(
        "repeated exact (source,assay)",
        d.loc[d.match.eq("exact") & d.preferred.eq(True)]
        .duplicated(["source_key", "assay"])
        .sum(),
    )
    print("unique pairs", ids.duplicated(["drug_id", "workbook_key"]).sum())
    a = library()
    print("held", a.key.nunique(), a.full.nunique())
    # Audited, local extraction of relevant columns. Do not commit these working files.
    for name, frame in [("agents", ids), ("assays", d)]:
        path = folder / ("sutherland_" + name + ".csv.gz")
        frame.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
        print(name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    check_inputs(args.folder)
