"""Independent reference compounds and chemistry for the transfer experiment."""

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from rdkit import Chem

HERE = Path(__file__).resolve().parent
SHARED = Path(os.environ["LUNG"]).resolve() / "research/treatment"
sys.path[:0] = [str(SHARED / "trial_effects"), str(SHARED / "cell_state")]
from registry import PROJECTS, read, therapy
from trial_rank import SMALL, structures

ANCHORS = {
    "copd": ["CHEMBL1256786", "CHEMBL1621597"],
    "osteo": ["CHEMBL870", "CHEMBL81"],
    "alz": ["CHEMBL502", "CHEMBL636"],
}


def folder(s):
    return therapy(s).parent / "transfer"


def cache():
    return Path(os.environ["MEDROOT"]).resolve()


@lru_cache(maxsize=1)
def chemistry():
    x = read(
        "drug_molecule",
        ["id", "parentId", "name", "drugType", "canonicalSmiles", "inchiKey"],
    )
    if not x.id.is_unique:
        raise ValueError("Drug IDs")
    x["parent"] = x.parentId.fillna(x.id)
    return x.set_index("id")


def held(s):
    raw = json.loads((therapy(s) / "panel.json").read_text())
    trial = pd.DataFrame(raw)
    if len(raw) != SMALL[s] or raw != structures(
        trial.rename(columns={"key": "parent"}), chemistry()
    ):
        raise ValueError("Incorrect locked molecules")
    anchors = structures(pd.DataFrame({"parent": ANCHORS[s]}), chemistry())
    result = pd.DataFrame([*raw, *anchors])
    result["anchor"] = result.key.isin(ANCHORS[s])
    if (
        result.anchor.sum() != 2
        or not result.key.is_unique
        or not result.name.is_unique
        or not result.inchikey.str[:14].is_unique
    ):
        raise ValueError("Anchor overlaps comparison")
    return result


def all_trials():
    data = pd.concat([held(s).assign(project=s) for s in PROJECTS], ignore_index=True)
    if not data.key.is_unique or not data.inchikey.str[:14].is_unique:
        raise ValueError("Duplicate molecule")
    return data


def connectivity(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError("Invalid structure")
    return Chem.MolToInchiKey(m).split("-")[0]
