"""Resolve drug names and exclude any clinical chemical from the animal fit."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from inputs import HERE, HUMAN, animal, parent, words

SOURCES = HERE.parents[2] / "paper_watch/drug_screen"
ALIASES = {
    "aricept/donepezil": "Donepezil",
    "Salicylicacid": "Salicylic acid",
    "N-desmethyl-venlafaxine": "N-Desmethylvenlafaxine",
    "Ethyl-2-phenylmalonamide": "2-Ethyl-2-phenylmalonamide",
}
UNVERIFIED = {"E2074", "EAB515", "FRM-1", "FRM-2"}
ISSUES = {"Mesoridazine", "Selegiline"}


def test_names(path):
    page = list(words(path, HUMAN))[13]
    tokens = [
        t for _, t in sorted((y, t) for x, y, t in page if x < 116 and 115 < y < 557)
    ]
    entries = (
        " ".join(tokens)
        .replace("- glucuronide", "-glucuronide")
        .replace("Salicylic acid", "Salicylic_acid")
    )
    seq = [x.replace("_", " ") for x in entries.split(" ")]
    assert len(seq) == 33 and seq.count("Moxalactam") == 2 and len(set(seq)) == 32
    return seq


def term(name):
    return ALIASES.get(name, name.split("/")[0])


def lookup(folder, query):
    if query in UNVERIFIED:
        return {"cid": 0, "pubchem_key": "", "pubchem_parent": ""}
    path = folder / "kpids" / (query + ".json")
    props = json.loads(path.read_text())["PropertyTable"]["Properties"]
    assert len(props) == 1
    row = props[0]
    key, smi = parent(row["SMILES"])
    assert key
    return {"cid": row["CID"], "pubchem_key": key, "pubchem_parent": smi}


def query_url(query):
    return (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        + quote(query, safe="")
        + "/property/IsomericSMILES,InChIKey,Title,MolecularWeight,MolecularFormula/JSON"
    )


def registry(folder, refresh=False):
    data = animal(folder / "kp2.PDF")
    names = test_names(folder / "kphuman.pdf")
    test = pd.DataFrame({"compound": list(dict.fromkeys(names))})
    data["query"] = data.compound.map(term)
    test["query"] = test.compound
    combined = sorted(set(data["query"]) | set(test["query"]))
    if refresh:
        snapshot = pd.DataFrame([{"query": q, **lookup(folder, q)} for q in combined])
        snapshot.to_csv(HERE / "pubchem.csv", index=False)
    snapshot = pd.read_csv(HERE / "pubchem.csv", keep_default_na=False)
    assert snapshot["query"].tolist() == combined
    assert set(snapshot.loc[snapshot.cid.eq(0), "query"]) == UNVERIFIED
    for r in snapshot.itertuples():
        if r.cid:
            assert parent(r.pubchem_parent)[0] == r.pubchem_key
    data = data.merge(snapshot, on="query", how="left", validate="many_to_one")
    test = test.merge(snapshot, on="query", how="left", validate="one_to_one")
    test = test.rename(columns={"pubchem_key": "key", "pubchem_parent": "parent"}).drop(
        columns="query"
    )
    assert len(test) == 32 and test.key.is_unique and test.key.str.len().eq(14).all()
    valid = data.key.eq(data.pubchem_key)
    mismatch = set(data.loc[~valid & data.cid.gt(0), "compound"])
    assert mismatch == ISSUES and data.key.ne("").all()
    data["identity"] = np.select(
        [valid, data.cid.eq(0)], ["matched", "unresolved"], default="conflict"
    )
    data["clinical_overlap"] = data.key.isin(test.key)
    data["reason"] = np.select(
        [
            ~valid,
            data.species.eq("Human"),
            data.reference.eq("3"),
            data.clinical_overlap,
        ],
        [data.identity, "human", "reference 3", "held chemical"],
        default="train",
    )
    data["log_ratio"] = np.log10(data.kp)
    return data, test


def hypotheses():
    panel = pd.DataFrame(
        json.loads((HERE.parent / "current_v17/panel.json").read_text())
    )
    panel = panel.rename(columns={"smiles": "parent"})[["parent", "name", "um"]].assign(
        source="prompt"
    )
    panel["um"] = panel.um.astype(float)
    amy = pd.read_csv(SOURCES / "amyloid/parent_results.csv")
    a = (
        amy[amy.primary_pass][
            [
                "parent",
                "screen_name",
                "ab42",
                "ratio",
                "survival",
                "retest_ab42",
                "retest_ratio",
                "retest_status",
                "repeated",
            ]
        ]
        .rename(columns={"screen_name": "name"})
        .assign(source="amyloid", um=2.0)
    )
    tau = pd.read_csv(SOURCES / "results/held_out_predictions.csv")
    t = tau[tau.hit][["parent", "name", "worst_tau", "worst_viability"]].assign(
        source="tau", um=5.0
    )
    assert [len(v) for v in (panel, a, t)] == [15, 18, 13]
    full = pd.concat([panel, a, t], ignore_index=True)
    full[["key", "parent"]] = [parent(x) for x in full.parent]
    assert full.key.str.len().eq(14).all()
    full["retest_um"] = np.where(full.retest_ab42.notna(), 1.0, np.nan)
    return full


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument(
        "--refresh",
        action="store_true",
        help="Rebuild ID table from cached public JSON responses",
    )
    args = ap.parse_args()
    data, test = registry(args.folder, args.refresh)
    print(data.reason.value_counts())
    print("test", len(test), "projections", len(hypotheses()))
