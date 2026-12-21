"""Prepare the same molecular inputs for the two independent neuronal screens."""

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from iteration_scope import local_imports, require_local

with local_imports():
    import second_gene as f
    from second_gene import HERE, publish, read, stamp
require_local(f)
ROOT = HERE.parents[2]
D = ROOT / "paper_watch/drug_screen"
B = D / "amyloid_check"
I = D / "injury_screen"
P = HERE / "synapse"
PLAN = "f39aab28178d059826f48356871c1758449d6f22"
with local_imports():
    sys.path.insert(0, str(ROOT))
    from paper_watch.drug_screen import structures as chem
    from paper_watch.drug_screen.injury_screen import identity
if (
    Path(chem.__file__).parent != D
    or Path(identity.__file__).parent != I
    or f.D != "alz"
):
    raise ValueError("Incorrect project")
EXTRA = HERE / "synapse_tro.json"
BAS = "Bassil"
GREE = "Greenberg"
RES = "LUKBXSAWLPMMSZ-OWOJBTEDSA-N"
IONS = {
    "PD 0332991 isethionate": "O=S(=O)(O)CCO",
    "SU 11248": "O=C(O)C[C@H](O)C(=O)O",
    "ketorolac": "NC(CO)(CO)CO",
}
NAMES = {
    "PD 0332991 isethionate": "pd 0332991",
    "Sodium butyrate": "butyric acid",
    "Kynurenic Acid Sodium Salt": "kynurenic acid",
    "Sodium valporate": "valproic acid",
    "TRO 19622": "tro 19622",
    "Saracatinib (AZD0530)": "saracatinib",
    "Bongkrekic acid solution": "bongkrekic acid",
    "Cannabidiol (CBD)*": "cannabidiol",
    "Carbamazepine (5uM)": "carbamazepine",
    "ISR Inhibitor, ISRIB": "isrib",
}
EXCLUDE = {
    "BAX Inhibiting Peptide V5": "peptide",
    "Clusterin Protein": "protein",
    "combined antioxidant": "mixture",
    "lithium": "inorganic",
    "sgsh": "protein",
    "surfen": "ambiguous",
}
PEPTIDE = Chem.MolFromSmarts("[N]-[C;X4]-[C](=[O])-[N]-[C;X4]-[CH](=[O])")
EXCEPTIONS = {"metformin", "memantine"}
FILES = ["links.csv", "panel.csv"]
SOURCES = [
    HERE / "SYNAPSE_PLAN.md",
    HERE / "SYNAPSE_IDENTITIES.md",
    HERE / "synapse_panel.py",
    EXTRA,
    D / "structures.py",
    B / "bassil_library.csv",
    B / "pubchem.csv",
    I / "identity.py",
    I / "identity.csv",
    f.P / "receipts.json",
]


def parent(name, smiles):
    if name in IONS:
        other = Chem.MolToSmiles(Chem.MolFromSmiles(IONS[name]))
        fragments = [
            Chem.MolToSmiles(m)
            for m in Chem.GetMolFrags(Chem.MolFromSmiles(smiles), asMols=True)
        ]
        if len(fragments) != 2 or fragments.count(other) != 1:
            raise ValueError("Counterion not unique")
        fragments.remove(other)
        smiles = fragments[0]
    value = chem.parent_structure(smiles)
    if not value:
        raise ValueError("Unidentified parent for " + name)
    return value


def alias(label):
    return NAMES.get(label, re.sub(r" (?:di|tri)?hydrochloride$", "", label.lower()))


def entries():
    lookup = read(B / "pubchem.csv").set_index("chemical", verify_integrity=True)
    (tro,) = json.loads(EXTRA.read_bytes())["PropertyTable"]["Properties"]
    for item in read(B / "bassil_library.csv").itertuples():
        tag = item.chemical
        rec = lookup.loc[tag]
        cid, form = rec.cid, rec.smiles
        if tag == "TRO 19622":
            if (str(item.catalog), tro["CID"], tro["InChIKey"]) != (
                "2906",
                76971721,
                "QNTASHOAVRSLMD-GYKMGIIDSA-N",
            ):
                raise ValueError("Unexpected TRO material")
            form, cid = tro["SMILES"], tro["CID"]
            if Chem.MolToInchiKey(Chem.MolFromSmiles(form)) != tro["InChIKey"]:
                raise ValueError("TRO mismatch")
        elif tag not in EXCLUDE and rec.n_compounds != 1:
            raise ValueError("Multiple structures")
        yield {
            "source": BAS,
            "label": tag,
            "condition": tag,
            "material": item.vendor + " " + str(item.catalog),
            "cid": cid,
            "form": form,
            "recorded_parent": "",
            "dose_um": "",
            "schedule": "reported in outcomes",
            "market": "",
        }
    for r in read(I / "identity.csv").itertuples():
        if r.condition != identity.condition_key(r.source_name):
            raise ValueError("Condition label")
        if r.condition not in EXCLUDE and str(r.n_compounds) != "1":
            raise ValueError("Unresolved structure for " + r.condition)
        yield {
            "source": GREE,
            "label": r.source_name,
            "condition": r.condition,
            "material": r.query,
            "cid": r.cid,
            "form": r.smiles,
            "recorded_parent": r.parent,
            "dose_um": r.dose_um,
            "schedule": r.schedule,
            "market": r.market_ingredients,
        }


def data():
    prior = f.inputs()[0].set_index("inchikey", verify_integrity=True)
    results = []
    panel = {}
    for entry in entries():
        rec = entry.copy()
        tag = rec["condition"]
        rec.update(
            excluded=EXCLUDE.get(tag, ""), parent="", inchikey="", key="", primary=False
        )
        results.append(rec)
        if rec["excluded"]:
            continue
        s = parent(tag, rec["form"])
        if rec["recorded_parent"] and s != rec["recorded_parent"]:
            raise ValueError("Parent mismatch")
        mol = Chem.MolFromSmiles(s)
        key = Chem.MolToInchiKey(mol)
        if not key:
            raise ValueError("Unrecognized structure")
        rec.update(parent=s, inchikey=key)
        if mol.HasSubstructMatch(PEPTIDE):
            rec["excluded"] = "peptide aldehyde"
        elif tag in {"Guggulsterone", "TRO 19622"}:
            rec["excluded"] = "stereoisomer mixture"
        elif (
            any(
                z.specified == Chem.StereoSpecified.Unspecified
                for z in Chem.FindPotentialStereo(mol)
            )
            and tag not in EXCEPTIONS
        ):
            rec["excluded"] = "unspecified stereochemistry"
        if rec["excluded"]:
            continue
        if key not in panel:
            name = alias(rec["label"])
            label = key
            smiles = s
            known = key in prior.index
            if known:
                old = prior.loc[key]
                if parent("__previous", old.smiles) != s:
                    raise ValueError("Clinical identity mismatch")
                label, name, smiles = old.key, old["name"], old.smiles
            panel[key] = {
                "key": label,
                "name": name,
                "smiles": smiles,
                "um": 1,
                "inchikey": key,
                "weight": Descriptors.MolWt(mol),
                "parent": s,
                "earlier": known,
            }
        if panel[key]["parent"] != s:
            raise ValueError("Two isomeric parents")
        rec.update(
            parent=s,
            inchikey=key,
            key=panel[key]["key"],
            primary=(tag != "carbamazepine"),
        )
    t = pd.DataFrame(results)
    q = pd.DataFrame(panel.values()).sort_values("inchikey").reset_index(drop=True)
    if (len(t), len(t[t.source == BAS]), len(q)) != (134, 70, 102):
        raise ValueError(("Panel coverage", len(t), len(q)))
    main = t[t.primary]
    if (
        main.duplicated(["source", "key"]).any()
        or not main.excluded.eq("").all()
        or main.groupby("source").size().to_dict() != {BAS: 52, GREE: 52}
    ):
        raise ValueError("Wrong number of comparisons")
    if not q.key.is_unique or not q.parent.is_unique or not q.name.is_unique:
        raise ValueError("Duplicate structure")
    r = main[main.inchikey == RES]
    if (
        len(r) != 2
        or not r.key.eq("CHEMBL165").all()
        or not r.cid.astype(float).eq(445154).all()
    ):
        raise ValueError("Resveratrol mismatch")
    if t.excluded.eq("peptide aldehyde").sum() != 4:
        raise ValueError("Peptide assignment")
    return t, q


def receipt():
    return {
        "plan": PLAN,
        "inputs": {
            str(z.relative_to(ROOT)): stamp(z)
            for z in [*SOURCES, *[P / n for n in FILES]]
        },
    }


def frozen():
    if json.loads((P / "panel.json").read_bytes()) != receipt():
        raise ValueError("Changed drug panel")
    return [read(P / n) for n in FILES]


def run(check):
    links, panel = data()
    for k, t in zip(FILES, [links, panel], strict=True):
        publish(P / k, t, check)
    publish(P / "panel.json", receipt(), check)
    frozen()
    print(
        links.groupby(["source", "primary"]).size().to_dict(),
        len(panel),
        panel[panel.earlier].name.tolist(),
    )
    main = links[links.primary]
    print("In both", main[main.key.duplicated(keep=False)].label.to_list())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
