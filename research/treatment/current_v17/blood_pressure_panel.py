"""Resolve a shared panel of blood pressure medicines without survey outcomes."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import active_release as active
    import everyday_screen as screen
    from context_data import publish
    from everyday_screen import HERE, stamp
require_local(screen, active)
D = screen.D
P = HERE / "blood_pressure"
PLAN = HERE / "BLOOD_PRESSURE_PLAN.md"
IDS = {
    "CHEMBL1491": "amlodipine",
    "CHEMBL1016": "candesartan",
    "CHEMBL1014": "candesartan cilexetil",
    "CHEMBL1055": "chlorthalidone",
    "CHEMBL435": "hydrochlorothiazide",
    "CHEMBL406": "indapamide",
    "CHEMBL578": "enalapril",
    "CHEMBL1237": "lisinopril",
    "CHEMBL191": "losartan",
    "CHEMBL1017": "telmisartan",
    "CHEMBL1069": "valsartan",
    "CHEMBL24": "atenolol",
}
SURVEY = (
    "amlodipine",
    "chlorthalidone",
    "hydrochlorothiazide",
    "lisinopril",
    "losartan",
    "valsartan",
)
PRIOR = "chlorthalidone" if D == "osteo" else "losartan"
LEVELS = (1000, 100, 10)
TAGS = ("named", "neutral")
KEYS = ("key", "name", "smiles", "um", "inchikey", "weight", "kind")
RECEIPT = P / "inputs.json"


def molecules():
    screen.frozen()
    with local_imports():
        sys.path.insert(0, str(screen.COMMON / "trial_effects"))
        import trial_rank as tr

        inv, _, _ = tr.inventory()
    parents = pd.DataFrame({"parent": list(IDS), "drug": list(IDS.values())})
    v = screen.eligible_structures(parents, inv)
    if (
        tuple(v) != KEYS
        or dict(zip(v.key, v.name.str.removesuffix(" anhydrous"), strict=True)) != IDS
    ):
        raise ValueError("Unexpected drug form")
    if (
        not v.um.eq(1).all()
        or not v.inchikey.is_unique
        or len(set(v.smiles)) != len(IDS)
        or not set(SURVEY) <= set(IDS.values())
    ):
        raise ValueError("Panel coverage")
    return v


def expand(mol):
    rows = []
    for drug in mol.itertuples():
        for level in LEVELS:
            for tag in TAGS:
                rows.append(
                    {
                        "key": f"{drug.key}_{level}_{tag}",
                        "parent": drug.key,
                        "drug": IDS[drug.key],
                        "name": drug.name if tag == "named" else "Compound",
                        "smiles": drug.smiles,
                        "um": level / 1000,
                        "level": level,
                        "tag": tag,
                    }
                )
    v = pd.DataFrame(rows)
    if (
        len(v) != 72
        or not v.key.is_unique
        or v.duplicated(["name", "smiles", "um"]).any()
    ):
        raise ValueError("Duplicate exposure")
    return v


def data(check=True):
    active.configuration()
    mol = molecules()
    panel = expand(mol)
    publish(P / "molecules.csv", mol, check)
    publish(P / "panel.csv", panel, check)
    inputs = [
        Path(__file__),
        PLAN,
        P / "molecules.csv",
        P / "panel.csv",
        HERE / "everyday_screen.py",
        HERE / "context_forward.py",
        HERE / "active_models.csv",
        HERE / "second_gene/receipts.json",
    ]
    publish(
        RECEIPT,
        {
            "project": D,
            "release": active.WHEEL_SHA256,
            "files": {str(p.relative_to(HERE)): stamp(p) for p in inputs},
        },
        check,
    )
    return panel


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    opt = cli.parse_args()
    print(D, len(data(opt.check)), "prompts per tissue state plus a blank")
