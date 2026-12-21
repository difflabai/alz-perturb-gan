"""Resolve exact molecules, the eight stereoisomers and two archived controls."""

import argparse
import json
import os
import sqlite3
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from iteration_scope import local_imports, require_local

with local_imports():
    import active_release as active
    import synapse_infer as inf
    from synapse_infer import HERE, STATES, bf, f, publish, read, stamp
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers

require_local(inf, active, f, bf)
P = HERE / "vitamin"
SET = P / "inputs.json"
PLAN = HERE / "VITAMIN_PLAN.md"
MOL = P / "molecules.csv"
E = "alpha-tocopherol"
A = "alpha-tocopheryl acetate"
M = "memantine"
IDS = {"CHEMBL47": E, "CHEMBL3989859": A, "CHEMBL807": M}
EXPECTED = {
    E: "GVJHHUAWPYXKBD-IEOSBIPESA-N",
    A: "ZAKOWWREFLAJOT-ADUHFSDSSA-N",
    M: "BUGYDGFZZOZRHP-UHFFFAOYSA-N",
}
FORMULAS = {E: "C29H50O2", A: "C31H52O3", M: "C12H21N"}
CSF = {E: 29, M: 350}
CHECKS = {"blank": "blank", "CHEMBL807_1000_named": "CHEMBL807"}
INPUTS = [
    PLAN,
    HERE / "vitamin_panel.py",
    MOL,
    HERE / "active_models.csv",
    HERE / "active_release.py",
    HERE / "context_forward.py",
    inf.P / "panel.csv",
    inf.P / "lock.json",
]


def resolve():
    uri = Path(os.environ["CHDC"]).resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as con:
        return pd.read_sql_query(
            """select chembl_id as key,pref_name as name,standard_inchi_key as inchikey,canonical_smiles as smiles from molecule_dictionary join compound_structures using(molregno) where chembl_id in (?,?,?) order by chembl_id""",
            con,
            params=list(IDS),
        )


def forms(row):
    mol = Chem.MolFromSmiles(row.smiles)
    name = IDS[row.key]
    if (
        not mol
        or Chem.MolToInchiKey(mol) != row.inchikey
        or row.inchikey != EXPECTED[name]
        or rdMolDescriptors.CalcMolFormula(mol) != FORMULAS[name]
    ):
        raise ValueError("Different parent structure")
    if name == M:
        yield "base", mol
        return
    Chem.RemoveStereochemistry(mol)
    rings = set().union(*mol.GetRingInfo().AtomRings())
    iso = {}
    for v in EnumerateStereoisomers(mol):
        centers = Chem.FindMolChiralCenters(
            v, includeUnassigned=True, useLegacyImplementation=False
        )
        if len(centers) != 3 or not all(s in "RS" for _, s in centers):
            raise ValueError("Bad stereochemistry")
        (c,) = [i for i, _ in centers if i in rings]
        tag = "".join(
            s
            for i, s in sorted(
                centers,
                key=lambda p: len(Chem.GetShortestPath(v, c, p[0])) if p[0] != c else 0,
            )
        )
        iso[tag] = v
    if len(iso) != 8 or (name == E and Chem.MolToInchiKey(iso["RRR"]) != EXPECTED[E]):
        raise ValueError("Missing isomer")
    yield from sorted(iso.items())


def panel(t):
    if set(t.key) != set(IDS) or not t.key.is_unique:
        raise ValueError("Missing drugs")
    rows = []
    for r in t.itertuples():
        molecule = IDS[r.key]
        for form, mol in forms(r):
            smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
            ik = Chem.MolToInchiKey(mol)
            if Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)) != ik:
                raise ValueError("Round-trip failure")
            ident = r.key if molecule == M else r.key + "_" + form
            for level in sorted({1000, CSF.get(molecule, 1000)}):
                for label in ["named", "neutral"]:
                    rows.append(
                        {
                            "key": f"{ident}_{level}_{label}",
                            "molecule": molecule,
                            "id": ident,
                            "form": form,
                            "inchikey": ik,
                            "smiles": smiles,
                            "mass": Descriptors.MolWt(mol),
                            "label": label,
                            "name": molecule if label == "named" else "compound",
                            "nm": level,
                            "um": level / 1000,
                        }
                    )
    out = pd.DataFrame(rows)
    if (
        not out.key.is_unique
        or len(out) != 52
        or out.inchikey.nunique() != 17
        or out.duplicated(["name", "smiles", "um"]).any()
    ):
        raise ValueError("Changed panel")
    return out


def prompt_table(model, v):
    cf = f.f.cf
    old = read(inf.P / "diagnostics.csv").set_index(
        ["state", "key"], verify_integrity=True
    )
    prompts = list(cf.prompts(v, f.cd.OUT, model))
    keys = ["blank", *v.key]
    if [(s, k) for s, k, h, t in prompts] != [
        (s, k) for s in STATES for k in keys
    ] or len({h for s, k, h, t in prompts}) != 212:
        raise ValueError("Wrong prompts")
    for s, k, h, t in prompts:
        if k in CHECKS and old.loc[(s, CHECKS[k]), "prompt_hash"] != h:
            raise ValueError("Archived prompt differs " + k)
    return prompts


def receipt():
    return {
        "files": inf.fingerprints([*INPUTS, P / "panel.csv"]),
        "template": stamp(HERE.parent / "generate.py"),
        "release": active.RELEASE,
        "wheel": active.WHEEL_SHA256,
        "source": "ChEMBL 37 compound_structures",
    }


def frozen():
    if json.loads(SET.read_bytes()) != receipt():
        raise ValueError("Panel changed")
    out = panel(read(MOL))
    publish(P / "panel.csv", out, True)
    return out


def run(model, check, refresh):
    active.configuration()
    if refresh:
        publish(MOL, resolve(), check)
    out = panel(read(MOL))
    publish(P / "panel.csv", out, check)
    publish(SET, receipt(), check)
    a = frozen()
    if model:
        print(len(prompt_table(model, a)), "prompts")
    print(a.groupby("molecule").size())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--refresh", action="store_true")
    run(**vars(p.parse_args()))
