"""Predict from an alphabetized list, without accessing numerical claims columns."""

import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import quote

import numpy as np
import openpyxl
import pandas as pd
import requests
from rdkit import Chem

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mir132"))
from rank import ASSAY, NOVEL, REPEAT, parent_structure, replay, structure_groups

ZIP = "41593_2026_2472_MOESM9_ESM.zip"
CHECK = "4ab9727d25a5d235e51ecbb4fb2e64d85c7a36e417483949a760900d79890c68"
IGNORED = [
    "DIPTHERIA",
    "COLLAGENASE",
    "ENOXAPARIN",
    "FLUORIDE",
    "SUCRALFATE",
    "NEOMYCIN",
]
PREVIEW = ["TRAZODONE", "BACLOFEN", "AMLODIPINE", "APIXABAN"]


def source(folder):
    path = folder / ZIP
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CHECK
    with zipfile.ZipFile(path) as f:
        data = io.BytesIO(f.read("SourceData_Fig6_Cheng.xlsx"))
    return openpyxl.load_workbook(data, read_only=True, data_only=True)


def parent(s):
    mol = Chem.MolFromSmiles(s)
    assert mol
    return Chem.MolToInchiKey(mol).split("-")[0]


def build(names, folder):
    session = requests.Session()
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        row = {"ingredient": name, "known": name in PREVIEW}
        if name in IGNORED:
            yield {**row, "status": "no single parent used"}
            continue
        path = folder / (name + ".json")
        if not path.exists():
            url = (
                "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
                + quote(name, safe="")
                + "/property/IsomericSMILES,InChIKey,Title,MolecularWeight,MolecularFormula/JSON"
            )
            r = session.get(url, timeout=30)
            r.raise_for_status()
            path.write_text(r.text)
            time.sleep(0.4)
        prop = json.loads(path.read_text())["PropertyTable"]["Properties"]
        if len(prop) != 1:
            yield {**row, "status": "multiple matches"}
            continue
        entry = prop[0]
        smi = entry["SMILES"]
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(smi)) == entry["InChIKey"]
        root = parent_structure(smi)
        assert root
        yield {
            **row,
            "status": "mapped",
            "pubchem": str(entry["CID"]),
            "title": entry["Title"],
            "smiles": smi,
            "inchikey": entry["InChIKey"],
            "parent": root,
            "connectivity": parent(root),
        }


def output(frame, name, write):
    path = HERE / (name + ".csv")
    data = frame.to_csv(index=False, float_format="%.9g")
    if write:
        path.write_text(data)
    elif path.read_text() != data:
        raise ValueError("Different output for " + name)


def subsets(frame):
    unknown = frame.loc[~frame.known]
    return [
        ("masked", unknown, NOVEL),
        ("unseen", unknown.loc[~unknown.in_assay], NOVEL),
        ("repeat", unknown.loc[unknown.measured.notna()], REPEAT),
        ("all", frame, NOVEL),
    ]


def choose(frame):
    rows = []
    for scope, part, methods in subsets(frame):
        for m in methods:
            top = part.sort_values([m, "ingredient"], ascending=[False, True]).head(10)
            assert top[m].notna().all()
            rows.append(
                top[["ingredient", "connectivity"]].assign(
                    scope=scope,
                    method=m,
                    position=np.arange(len(top)) + 1,
                    score=top[m],
                )
            )
    return pd.concat(rows, ignore_index=True)


def main(folder, write):
    book = source(folder)
    names = sorted(
        row[0]
        for row in book["Fig6b"].iter_rows(min_row=2, max_col=1, values_only=True)
    )
    assert len(names) == len(set(names)) == 117
    if write:
        registry = pd.DataFrame(build(names, folder / "ids"))
        output(registry, "registry", True)
    registry = pd.read_csv(HERE / "registry.csv", keep_default_na=False)
    assert registry.ingredient.tolist() == names
    valid = registry.loc[registry.status == "mapped"].copy()
    # Exclude both labels in each stereo family so neither can stand in for the other.
    overlaps = valid.connectivity.duplicated(keep=False)
    assert set(valid.loc[overlaps, "ingredient"]) == {
        "DEXAMETHASONE",
        "BETAMETHASONE",
        "LEVOFLOXACIN",
        "OFLOXACIN",
    }
    valid = valid.loc[~overlaps]
    assert valid.connectivity.is_unique and valid.known.sum() == 4
    for r in valid.itertuples():
        assert parent_structure(r.smiles) == r.parent
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(r.smiles)) == r.inchikey
        assert parent(r.parent) == r.connectivity
    train = pd.read_csv(ASSAY / "results/held_out_predictions.csv")
    archive = train[
        [
            "parent",
            "network",
            "neighbor",
            "ridge",
            "worst_tau",
            "worst_viability",
            "hit",
        ]
    ].rename(
        columns={
            "network": "held_network",
            "neighbor": "held_neighbor",
            "ridge": "held_ridge",
        }
    )
    archive["measured"] = np.minimum(
        -2 - archive.worst_tau, 1 + archive.worst_viability
    )
    table = replay(
        valid[["ingredient", "known", "parent", "connectivity", "smiles"]].copy(), train
    )
    table["in_assay"] = table.connectivity.isin(set(train.parent.map(parent)))
    table["family"] = structure_groups(list(table.parent))[2]
    data = table.merge(archive, on="parent", how="left", validate="1:1")
    output(data.drop(columns=["smiles", "parent"]), "predictions", write)
    table = pd.read_csv(HERE / "predictions.csv")
    output(choose(table), "picks", write)
    print([(scope, len(t), t.family.nunique()) for scope, t, _ in subsets(table)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    main(a.folder, a.write)
