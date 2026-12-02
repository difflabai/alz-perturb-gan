"""Resolve the published screen's registry numbers and prepare structure-only inputs."""

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from openpyxl import load_workbook
from rdkit import Chem, DataStructs
from rdkit.Chem import SaltRemover, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

S1_SHA256 = "e25bb0b017425aa4ab087d7f8da90fceb59cbc335bf07545b270b812b79152a1"
BATCHES = ["tau1", "tau2", "viability1", "viability2"]
FP_SIZE = 2048
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE)
SALTS = SaltRemover.SaltRemover()
UNCHARGER = rdMolStandardize.Uncharger()


def workbook_rows(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != S1_SHA256:
        raise ValueError("Expected van der Kant et al. Table S1 (mmc2.xlsx)")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        return list(book.active.iter_rows(min_row=4, values_only=True))
    finally:
        book.close()


def registry_number(raw):
    """Repair unambiguous formatting only, then verify the CAS check digit."""
    if isinstance(raw, float) and raw.is_integer():
        raw = int(raw)
    key = str(raw).strip().rstrip(",").removesuffix(" (HCl)")
    if key.isdigit() and len(key) >= 5:
        key = f"{key[:-3]}-{key[-3:-1]}-{key[-1]}"
    if not re.fullmatch(r"[1-9]\d{1,6}-\d{2}-\d", key):
        return ""
    digits = key.replace("-", "")
    check = sum(i * int(x) for i, x in enumerate(reversed(digits[:-1]), 1))
    return key if check % 10 == int(digits[-1]) else ""


def compound_properties(session, query):
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        + quote(query, safe="")
        + "/property/SMILES,InChIKey/JSON"
    )
    for attempt in range(4):
        time.sleep(0.35 * 2**attempt)
        try:
            response = session.get(url, timeout=30)
            if response.status_code in (400, 404):
                return []
            response.raise_for_status()
            return response.json()["PropertyTable"]["Properties"]
        except (requests.RequestException, ValueError, KeyError):
            if attempt == 3:
                raise


def catalog(workbook, cache, output):
    """Use exact CAS-as-name PubChem requests. Unknown and ambiguous hits are retained."""
    cache.mkdir(parents=True, exist_ok=True)
    numbers = sorted({registry_number(r[0]) for r in workbook_rows(workbook)} - {""})
    records = []
    with requests.Session() as session:
        for number in numbers:
            path = cache / f"{number}.json"
            if not path.exists():
                properties = compound_properties(session, number)
                path.write_text(json.dumps(properties))
            properties = json.loads(path.read_text())
            prop = properties[0] if len(properties) == 1 else {}
            records.append(
                (number, len(properties), prop.get("CID", ""), prop.get("SMILES", ""))
            )
    with output.open("w", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(["cas", "n_matches", "cid", "smiles"])
        writer.writerows(records)


def parent_structure(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    stripped = SALTS.StripMol(mol, dontRemoveEverything=True)
    fragments = Chem.GetMolFrags(stripped, asMols=True)
    organic = {
        Chem.MolToSmiles(f)
        for f in fragments
        if any(a.GetAtomicNum() == 6 for a in f.GetAtoms())
    }
    if len(organic) != 1:
        return ""
    parent = UNCHARGER.uncharge(Chem.MolFromSmiles(organic.pop()))
    return Chem.MolToSmiles(parent)


def load_panel(workbook, snapshot):
    lookup = pd.read_csv(snapshot, dtype=str, keep_default_na=False).set_index("cas")
    assert lookup.index.is_unique
    records, dropped = [], Counter()
    raw_hits, retained_hits = 0, 0
    for raw_id, _, raw_name, *raw_assays in workbook_rows(workbook):
        if any(v is None for v in raw_assays):
            dropped["missing assay"] += 1
            continue
        a, b, v, w = raw_assays
        hit = max(a, b) < -2 and min(v, w) >= -1
        raw_hits += hit
        number = registry_number(raw_id)
        if not number:
            dropped["invalid registry number"] += 1
            continue
        entry = lookup.loc[number]
        if entry.n_matches != "1" or not entry.smiles:
            dropped["missing or ambiguous PubChem structure"] += 1
            continue
        parent = parent_structure(entry.smiles)
        if not parent:
            dropped["no single organic parent"] += 1
            continue
        retained_hits += hit
        name = str(raw_name or number).splitlines()[0].strip()
        records.append([parent, number, name, a, b, v, w])
    rows = pd.DataFrame(records, columns=["parent", "cas", "name", *BATCHES])
    groups = rows.groupby("parent", sort=True)
    table = groups[BATCHES].median().join(groups[["cas", "name"]].first())
    table["source_rows"] = groups.size()
    return table, {
        "excluded_rows": dict(dropped),
        "retained_rows": len(rows),
        "raw_hit_rows": raw_hits,
        "retained_hit_rows": retained_hits,
        "collapsed_rows": len(rows) - len(table),
    }


def structure_groups(parents):
    mols = [Chem.MolFromSmiles(s) for s in parents]
    fps = [FINGERPRINT.GetFingerprint(mol) for mol in mols]
    features = np.array(
        [FINGERPRINT.GetFingerprintAsNumPy(mol) for mol in mols], dtype=np.float32
    )
    similarities = np.array([DataStructs.BulkTanimotoSimilarity(fp, fps) for fp in fps])
    edges = similarities >= 0.65
    first = {}
    for i, mol in enumerate(mols):
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        connectivity = Chem.MolToSmiles(mol, isomericSmiles=False)
        for key in (("parent", connectivity), ("scaffold", scaffold)):
            if not key[1]:
                continue
            j = first.setdefault(key, i)
            edges[i, j] = edges[j, i] = True
    count, labels = connected_components(csr_matrix(edges), directed=False)
    members = [np.flatnonzero(labels == g) for g in range(count)]

    def order(ix):
        signature = "\n".join(sorted(parents[i] for i in ix))
        return -len(ix), hashlib.sha256(signature.encode()).digest()

    fold = np.zeros(len(parents), dtype=int)
    sizes = np.zeros(5, dtype=int)
    for ix in sorted(members, key=order):
        f = int(sizes.argmin())
        fold[ix] = f
        sizes[f] += len(ix)
    return features, similarities, labels, fold


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("workbook", "cache", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    catalog(args.workbook, args.cache, args.output)
