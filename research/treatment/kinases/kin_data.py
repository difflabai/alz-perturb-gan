"""Compile tool compounds and off-target profiles while reserving both clinical endpoints."""

import argparse
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import numpy as np
import openpyxl
import pandas as pd
from rdkit import Chem, rdBase

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from brain_exposure.inputs import parent

LIMITS = {"FYN": 10.0, "SRC": 100.0}
FAMILY = ["LCK", "LYN", "HCK", "YES1"]
KNOWN = {"Saracatinib", "Dasatinib"}
TOOL_ID = "41589_2023_1459_MOESM2_ESM.xlsx"
TOOL_K = "41589_2023_1459_MOESM3_ESM.xlsx"
CLINICAL = "aan4368_Table_S2.xlsx"
HASHES = {
    TOOL_ID: "9c13b2c95e2cd31de46b74fc9ecc25a2f3c72e0b101d0720bd6e917c3cecf5bb",
    TOOL_K: "aa62105218abe10c6c1eb3584a13a87769c4dd1d96cd9cc496cf6c2743d36606",
    CLINICAL: "d28b91e62e78e5e011b60da27672875621fef5cdabbea793ac9cce4b98db2c32",
}


def checked(folder, name):
    path = folder / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError("Check the workbook for " + name)
    return path


def clinical_rows(folder):
    book = openpyxl.load_workbook(
        checked(folder, CLINICAL), read_only=True, data_only=True
    )
    try:
        rows = book["Kinobeads"].values
        headers = next(rows)
        assert [headers[i] for i in [0, 3, 22, 25]] == [
            "Drug",
            "Gene Name",
            "Apparent Kd",
            "Target Classification",
        ]
        yield from rows
    finally:
        book.close()


def clinical_features(folder):
    names = set()
    rows = []
    for row in clinical_rows(folder):
        name, gene = row[0], row[3]
        names.add(name)
        if gene in LIMITS:
            continue
        rows.append((name, gene, row[22]))
    assert len(names) == 229
    tab = pd.DataFrame(rows, columns=["name", "gene", "kd"])
    tab["kd"] = pd.to_numeric(tab.kd.replace("NA", np.nan), errors="raise")
    wide = tab.pivot(index="name", columns="gene", values="kd").reindex(sorted(names))
    assert set(wide.columns).isdisjoint(LIMITS) and (wide.stack() > 0).all()
    return wide


def query_url(name):
    return (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        + quote(name, safe="")
        + "/property/IsomericSMILES,InChIKey,Title,MolecularFormula/JSON"
    )


def identities(folder, names):
    rows = []
    for name in names:
        file = folder / "klinids" / (quote(name, safe="") + ".json")
        props = (
            json.loads(file.read_text())["PropertyTable"]["Properties"]
            if file.is_file()
            else []
        )
        record = {
            "name": name,
            "status": "unresolved",
            "cid": 0,
            "title": "",
            "key": "",
            "parent": "",
        }
        if len(props) > 1:
            record["status"] = "multiple"
        elif len(props) == 1:
            obj = props[0]
            key, smiles = parent(obj["SMILES"])
            record.update(
                {"cid": obj["CID"], "title": obj["Title"], "key": key, "parent": smiles}
            )
            if key:
                record["status"] = "resolved"
        rows.append(record)
    return pd.DataFrame(rows)


def from_inchi(text):
    with rdBase.BlockLogs():
        mol = Chem.MolFromInchi(text) if isinstance(text, str) else None
        if mol is None:
            return ""
        return parent(Chem.MolToSmiles(mol))[0]


@lru_cache(maxsize=1)
def tool_drugs(folder):
    base = pd.read_excel(
        checked(folder, TOOL_ID), sheet_name="Tool compounds", keep_default_na=False
    )
    names = base.Compound
    assert len(base) == 1183 and names.is_unique
    with rdBase.BlockLogs():
        ids = pd.DataFrame([parent(s) for s in base.SMILES], columns=["key", "parent"])
        ids["source_key"] = base.InChI.map(from_inchi)
    ids["name"] = names
    ids["status"] = np.select(
        [ids.key.eq("") | ids.source_key.eq(""), ids.key.ne(ids.source_key)],
        ["unresolved", "conflict"],
        default="resolved",
    )
    values = pd.read_excel(
        checked(folder, TOOL_K), sheet_name="Kinobeads Drugmatrix - all 2", index_col=0
    )
    # Only the KCGS entry PFE-PKIS_3 lacks the underscore in the drug matrix.
    assert set(names) - set(values.index) == {"PFE-PKIS_3"}
    assert set(values.index) - set(names) == {"PFE-PKIS3"}
    values.rename(index={"PFE-PKIS3": "PFE-PKIS_3"}, inplace=True)
    assert values.index.is_unique and set(names) == set(values.index)
    assert values.shape == (1183, 318) and (values.stack() >= 0).all()
    assert int(values.eq(0).sum().sum()) == 22
    assert not values[list(LIMITS)].eq(0).any().any()
    # The 22 zero estimates cannot be log transformed. None is a training
    # outcome. Retain no quantitative signal for these other targets.
    values = values.mask(values.eq(0))
    return ids, values


def signal(x):
    return np.log10(3000 / x).clip(lower=0).fillna(0)


def group(ids, affinity):
    keep = ids[ids.status.eq("resolved")].set_index("name").sort_index()
    data = signal(affinity.loc[keep.index]).groupby(keep.key).median()
    labels = (
        keep.reset_index()
        .drop_duplicates("key")
        .set_index("key")
        .loc[data.index, ["name", "parent"]]
    )
    assert labels.index.is_unique and np.isfinite(data).all().all()
    return labels, data


def matrices(folder):
    clinical = clinical_features(folder)
    screen = pd.read_csv(HERE / "pubchem.csv", keep_default_na=False)
    assert list(screen.name) == list(clinical.index)
    for r in screen[screen.status.eq("resolved")].itertuples():
        assert parent(r.parent)[0] == r.key
    tool, training = tool_drugs(folder)
    tool = tool.copy()
    tool.loc[tool.key.ne("") & tool.key.isin(screen.key), "status"] = "clinical overlap"
    features = sorted(
        set(training.columns).intersection(clinical.columns) - set(LIMITS)
    )
    assert len(features) > 200 and set(FAMILY) <= set(features)
    ids_a, a = group(tool, training)
    ids_b, b = group(screen, clinical)
    assert set(a.index).isdisjoint(b.index) and KNOWN <= set(ids_b.name)
    return (
        ids_a,
        a[features],
        a[list(LIMITS)],
        ids_b,
        b[features],
        tool.drop(columns="parent"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument(
        "--refresh",
        action="store_true",
        help="Regenerate PubChem IDs from local query cache only",
    )
    args = ap.parse_args()
    if args.refresh:
        identities(args.folder, clinical_features(args.folder).index).to_csv(
            HERE / "pubchem.csv", index=False
        )
    train, x, y, test, z, audit = matrices(args.folder)
    print("train", x.shape, "test", z.shape)
    print("clinical", pd.read_csv(HERE / "pubchem.csv").status.value_counts().to_dict())
    print("tool", audit.status.value_counts().to_dict())
    print(
        "training hits",
        {k: int((y[k] >= np.log10(3000 / t)).sum()) for k, t in LIMITS.items()},
    )
