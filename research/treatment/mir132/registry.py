"""Freeze the case-sensitive PubChem assignments for GSE216991 without reading outcomes."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from rdkit import Chem

HERE = Path(__file__).resolve().parent
ASSAY = HERE.parents[2] / "paper_watch" / "drug_screen"
sys.path.insert(0, str(ASSAY))
from structures import parent_structure

GEO_HASH = "ae384f7608ed6bf2c54c1a1c9a923a5074fd85952bcfa0464c9d61ef1363e946"
KNOWN = r"digoxin|ouabain|digitoxin|oleandrin|proscillaridin|lanatoside|deslanoside|bix[ -]?02188"
CONTROLS = ("DMSO", "Forskolin")


def metadata(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != GEO_HASH:
        raise ValueError("Unexpected GEO manifest")
    with gzip.open(path, "rt") as f:
        rows = [
            r
            for r in csv.reader(f, delimiter="\t")
            if r and r[0].startswith("!Sample_")
        ]
    cols = {r[0]: r[1:] for r in rows if not r[0].startswith("!Sample_character")}
    drugs = next(r[1:] for r in rows if r[1].startswith("treatment:"))
    for title, drug, gsm in zip(
        cols["!Sample_title"], drugs, cols["!Sample_geo_accession"], strict=True
    ):
        code = title.split()[0]
        yield {
            "gsm": gsm,
            "code": code,
            "batch": code.split("-")[0],
            "drug": drug.removeprefix("treatment: "),
        }


def lookup(name):
    return re.sub(r"\s+\((?:[A-Z]+[- ]?)?[A-Z]*-?\d+[A-Z]*\)$", "", name.strip())


def fetch(query, session):
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        + quote(query, safe="")
        + "/property/IsomericSMILES,InChIKey,Title,MolecularWeight,MolecularFormula/JSON"
    )
    response = session.get(url, timeout=30)
    time.sleep(
        12
        if response.status_code == 429
        or "red" in response.headers.get("X-Throttling-Control", "").lower()
        else 0.35
    )
    if response.status_code != 404:
        response.raise_for_status()
    return response.json()


def get_registry(path, cache):
    cache.mkdir(exist_ok=True, parents=True)
    rows = []
    session = requests.Session()
    for r in metadata(path):
        rows.append(r)
        drug = r["drug"]
        if drug in CONTROLS:
            r["status"] = "control"
            continue
        r["term"] = lookup(drug)
        if "?" in r["term"]:
            r["status"] = "garbled"
            continue
        entry = cache / (r["gsm"] + ".json")
        if not entry.exists():
            entry.write_text(
                json.dumps(
                    {
                        "gsm": r["gsm"],
                        "drug": drug,
                        "term": r["term"],
                        "data": fetch(r["term"], session),
                    }
                )
            )
        result = json.loads(entry.read_text())
        assert all(result[key] == r[key] for key in ("gsm", "drug", "term"))
        props = result["data"].get("PropertyTable", {}).get("Properties", [])
        if len(props) != 1:
            r["status"] = "multiple" if props else "unresolved"
            continue
        f = props[0]
        r.update(
            cid=str(f["CID"]),
            inchikey=f["InChIKey"],
            smiles=f["SMILES"],
            title=f.get("Title", ""),
        )
        mol = Chem.MolFromSmiles(r["smiles"])
        if mol is None or Chem.MolToInchiKey(mol) != r["inchikey"]:
            r["status"] = "structure mismatch"
            continue
        parent = parent_structure(r["smiles"])
        if not parent:
            r["status"] = "no unique parent"
            continue
        r["parent"] = parent
        r["connectivity"] = Chem.MolToInchiKey(Chem.MolFromSmiles(parent))[:14]
        r["status"] = "eligible"
    table = pd.DataFrame(rows)
    assert len(table) == 1441 and table.gsm.is_unique and table.code.is_unique
    assert table.status.eq("control").sum() == 71
    table.loc[
        table.connectivity.notna() & table.connectivity.duplicated(keep=False), "status"
    ] = "duplicate connectivity"
    exclude = table.drug.str.contains(KNOWN, case=False)
    table.loc[exclude & table.status.eq("eligible"), "status"] = "known example"
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = get_registry(args.matrix, args.cache)
    filename = HERE / "registry.csv"
    if args.write:
        result.to_csv(filename, index=False)
    else:
        pd.testing.assert_frame_equal(
            result.fillna(""), pd.read_csv(filename, dtype=str, keep_default_na=False)
        )
    print(result.status.value_counts())
