"""Resolve exact molecules, exposure checks and the two archived controls."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from iteration_scope import local_imports, require_local

with local_imports():
    import active_release as active
    import synapse_infer as inf
    from synapse_infer import HERE, STATES, bf, f, publish, read, stamp
with local_imports():
    import everyday_screen as source
require_local(inf, active, f, bf, source)
P = HERE / "memory_pressure"
SET = P / "inputs.json"
PLAN = HERE / "MEMORY_PRESSURE_PLAN.md"
MOL = P / "molecules.csv"
IDS = {
    "CHEMBL1016": "candesartan",
    "CHEMBL1014": "candesartan cilexetil",
    "CHEMBL1237": "lisinopril",
    "CHEMBL191": "losartan",
    "CHEMBL1017": "telmisartan",
    "CHEMBL1168": "ramipril",
    "CHEMBL1201365": "ramiprilat",
}
ACTIVE = "losartan carboxylic acid"
METABOLITE = "ZEUXAIYYDDCIRX-UHFFFAOYSA-N"
METASMILES = "CCCCC1=NC(=C(N1CC2=CC=C(C=C2)C3=CC=CC=C3C4=NNN=N4)C(=O)O)Cl"
PEAK = {"candesartan": 5, "lisinopril": 200, "losartan": 7, ACTIVE: 1}
TEL = "RMMXLENWKUUMAY-UHFFFAOYSA-N"
CHECKS = {"blank": "blank", "CHEMBL1017_1000_named": TEL}
INPUTS = [
    PLAN,
    HERE / "memory_panel.py",
    MOL,
    HERE / "active_models.csv",
    HERE / "active_release.py",
    HERE / "context_forward.py",
    inf.P / "panel.csv",
    inf.P / "lock.json",
    HERE / "first" / "panel.csv",
]


def resolve():
    source.frozen()
    with local_imports():
        sys.path.insert(0, str(source.COMMON / "trial_effects"))
        import trial_rank as tr

        inv, _, _ = tr.inventory()
    parents = pd.DataFrame({"parent": list(IDS), "drug": list(IDS.values())})
    g = source.eligible_structures(parents, inv)
    if len(g) != len(IDS) or any(
        not r.name.startswith(IDS[r.key]) for r in g.itertuples()
    ):
        raise ValueError("Changed parent name")
    return g


def panel(t):
    v = t[["key", "smiles", "inchikey"]].copy()
    if set(v.key) != set(IDS) or not v.key.is_unique:
        raise ValueError("Missing drugs")
    v["molecule"] = v.key.map(IDS)
    v.loc[len(v)] = ["CID108185", METASMILES, METABOLITE, ACTIVE]
    if not v.inchikey.is_unique:
        raise ValueError("Repeated structure")
    first = read(HERE / "first" / "panel.csv")
    old = first.loc[first.name.str.contains("CANDESARTAN", case=False), "key"]
    if list(old) != list(v.loc[v.molecule.eq("candesartan"), "inchikey"]):
        raise ValueError("Different earlier key")
    rows = []
    for r in v.itertuples():
        mol = Chem.MolFromSmiles(r.smiles)
        if not mol or Chem.MolToInchiKey(mol) != r.inchikey:
            raise ValueError("Structure mismatch")
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        levels = {1000}
        if r.molecule in PEAK:
            levels |= {5, PEAK[r.molecule]}
        for level in sorted(levels):
            for label in ["named", "neutral"] if r.molecule in PEAK else ["named"]:
                rows.append(
                    {
                        "key": f"{r.key}_{level}_{label}",
                        "molecule": r.molecule,
                        "id": r.key,
                        "inchikey": r.inchikey,
                        "smiles": smiles,
                        "mass": Descriptors.MolWt(mol),
                        "label": label,
                        "name": r.molecule if label == "named" else "compound",
                        "nm": level,
                        "um": level / 1000,
                    }
                )
    out = pd.DataFrame(rows)
    if (
        not out.key.is_unique
        or len(out) != 26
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
    ] or len({h for s, k, h, t in prompts}) != 108:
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
        "source": "https://pubchem.ncbi.nlm.nih.gov/compound/108185",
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
