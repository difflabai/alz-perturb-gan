"""Freeze exact molecular identities and Week 52 exposures before prediction."""

import argparse
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from iteration_scope import local_imports, require_local

with local_imports():
    import active_release as active
    import synapse_infer as inf
    from synapse_infer import HERE, STATES, bf, f, publish, read, stamp
require_local(inf, active, f, bf)
P = HERE / "resveratrol"
STRUCT = P / "structures.json"
FORM = ["parent", "3G", "4G", "3S"]
CID = [445154, 5273285, 5273284, 25113755, 56665631]
NAMES = dict(
    zip(
        FORM,
        [
            "resveratrol",
            "resveratrol 3-O-beta-D-glucuronide",
            "resveratrol 4'-O-beta-D-glucuronide",
            "resveratrol 3-O-sulfate",
        ],
        strict=True,
    )
)
# Turner et al., supplemental table e-1, mean and standard error (ng/mL).
SOURCE = "https://pmc-oa-opendata.s3.amazonaws.com/PMC4626244.1/supp_WNL.0000000000002035_Tables.pdf"
PDF = "395c988f0470ab89eecde3acdb225e470060c55dc41ec2696ff108790c16cbab"
MASS = np.array([228.247, 404.371, 404.371, 308.311, 330.293])
CSF = np.array([[0.45, 0.14], [8.3, 1.3], [11.2, 1.7], [12.6, 1.6]])
PLASMA = np.array([[13, 3], [2204, 397], [3167, 501], [4109, 586]])
PEAK = np.array([[85, 53], [6157, 1978], [7855, 3241], [9307, 1273]])
LEVELS = {"2nM": 0.002, "10nM": 0.01, "20nM": 0.02, "40nM": 0.04, "model": 1.0}
MAIN = ["csf", "10nM"]
VARIANTS = ["original", "neutral", "equivalent", "zeros"]
CHECKS = ["blank", "parent_model_original"]
INPUTS = [
    HERE / "RESVERATROL_PLAN.md",
    HERE / "resveratrol_panel.py",
    STRUCT,
    inf.P / "panel.csv",
    inf.P / "lock.json",
    HERE / "active_models.csv",
    HERE / "active_release.py",
    HERE / "context_forward.py",
    HERE.parent / "generate.py",
]
SET = P / "panel.json"
LOCK = "4ccc6d6907526437dc5506aaa34c05eb515cc42a"


def molecules():
    rows = json.loads(STRUCT.read_bytes())
    if (
        stamp(STRUCT)
        != "3868ff1c0753581d70172403667447b75bfa3d162e4921aa1a8666d4d8df4cdd"
        or [r["CID"] for r in rows] != CID
    ):
        raise ValueError("Different structure inputs")
    for i, row in enumerate(rows):
        m = Chem.MolFromSmiles(row["SMILES"])
        if (
            Chem.MolToInchiKey(m) != row["InChIKey"]
            or abs(Descriptors.MolWt(m) - MASS[i]) > 1e-8
            or rdMolDescriptors.CalcMolFormula(m) != row["MolecularFormula"]
            or any(
                s.specified != Chem.StereoSpecified.Specified
                for s in Chem.FindPotentialStereo(m)
            )
        ):
            raise ValueError("Mass, formula or isomer mismatch")
        row["canonical"] = Chem.MolToSmiles(m)
        verify(row["canonical"], row)
    # The sodium mass is a conversion sensitivity only.
    if inf.prep.chem.parent_structure(rows[4]["SMILES"]) != rows[3]["canonical"]:
        raise ValueError("Wrong sulfate salt")
    old = read(inf.P / "panel.csv").set_index("key").loc["CHEMBL165"]
    if (
        old.smiles != rows[0]["canonical"]
        or old["name"] != NAMES["parent"]
        or old.um != 1
    ):
        raise ValueError("Changed parent prompt")
    return rows


def verify(smiles, molecule):
    if Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)) != molecule["InChIKey"]:
        raise ValueError("Wrong stereochemistry")


def concentration(text, variant):
    if variant == "zeros":
        value = text + ("00" if "." in text else ".00")
        if value == text or Decimal(value) != Decimal(text):
            raise ValueError("Dose must be identical")
        return value
    return text


def exposure():
    mol = molecules()
    rows = []
    panel = []
    for i, t in enumerate(FORM):
        molecule = mol[i]
        a, b = CSF[i] / MASS[i]
        doses = dict(LEVELS, csf=a, low=a - b, high=a + b)
        if t == "parent":
            doses["culture"] = 12.5
        if t == "3S":
            doses["sodium"] = CSF[i, 0] / MASS[-1]
        rows.append(
            {
                "form": t,
                "cid": CID[i],
                "weight": MASS[i],
                "csf_ng_ml": CSF[i, 0],
                "csf_se": CSF[i, 1],
                "csf_nm": a * 1000,
                "se_nm": b * 1000,
                "plasma_ng_ml": PLASMA[i, 0],
                "plasma_se": PLASMA[i, 1],
                "substudy_max_ng_ml": PEAK[i, 0],
                "substudy_se": PEAK[i, 1],
            }
        )
        for label, v in doses.items():
            variants = (VARIANTS if label in MAIN else ["original"]).copy()
            if label == "10nM" and t in ["parent", "3G"]:
                variants.append("conflict")
            for change in variants:
                smiles = (
                    molecule["SMILES"]
                    if change == "equivalent"
                    else molecule["canonical"]
                )
                verify(smiles, molecule)
                if change == "equivalent" and smiles == molecule["canonical"]:
                    raise ValueError("Same SMILES")
                name = NAMES[t]
                if change == "neutral":
                    name = "compound"
                if change == "conflict":
                    name = NAMES["3G" if t == "parent" else "parent"]
                dose = concentration(f"{v:g}", change)
                panel.append(
                    {
                        "key": f"{t}_{label}_{change}",
                        "form": t,
                        "cid": CID[i],
                        "setting": label,
                        "variant": change,
                        "um": v,
                        "reported_um": dose + " uM",
                        "name": name,
                        "smiles": smiles,
                        "inchikey": molecule["InChIKey"],
                    }
                )
    out = pd.DataFrame(panel)
    if (
        not out.key.is_unique
        or len(out) != 60
        or out.duplicated(["name", "smiles", "reported_um"]).any()
    ):
        raise ValueError("Unexpected prompt panel")
    return pd.DataFrame(rows), out


def prompt_table(model, panel):
    old = read(inf.P / "diagnostics.csv").set_index(
        ["state", "key"], verify_integrity=True
    )
    cf = f.f.cf
    prompts = []
    for s, k, h, text in cf.prompts(panel, f.cd.OUT, model):
        if k != "blank":
            item = panel[panel.key.eq(k)].iloc[0]
            before = f"Concentration: {item.um:g} uM"
            if text.count(before) != 1:
                raise ValueError("Unexpected concentration")
            text = text.replace(before, "Concentration: " + item.reported_um)
            h = cf.digest(text)
        if (
            k in CHECKS
            and old.loc[(s, "blank" if k == "blank" else "CHEMBL165"), "prompt_hash"]
            != h
        ):
            raise ValueError("Prompt changed")
        prompts.append((s, k, h, text))
    keys = ["blank", *panel.key]
    if [(s, k) for s, k, h, t in prompts] != [
        (s, k) for s in STATES for k in keys
    ] or len({h for s, k, h, t in prompts}) != 244:
        raise ValueError("Incomplete set")
    return prompts


def receipt():
    return {
        "source": SOURCE,
        "sha256": PDF,
        "plan": LOCK,
        "files": inf.fingerprints(
            [
                *filter(lambda x: x.is_relative_to(HERE), INPUTS),
                P / "exposure.csv",
                P / "panel.csv",
            ]
        ),
        "template": stamp(HERE.parent / "generate.py"),
        "release": active.RELEASE,
        "wheel": active.WHEEL_SHA256,
    }


def frozen():
    if json.loads(SET.read_bytes()) != receipt():
        raise ValueError("Panel changed")
    e, p = exposure()
    publish(P / "exposure.csv", e, True)
    publish(P / "panel.csv", p, True)
    return p


def run(check, model, pdf):
    active.configuration()
    if pdf and stamp(pdf) != PDF:
        raise ValueError("Different Table e-1 source")
    e, v = exposure()
    publish(P / "exposure.csv", e, check)
    publish(P / "panel.csv", v, check)
    publish(SET, receipt(), check)
    frozen()
    if model:
        print(len(prompt_table(model, v)), "prompts")
    print(e[["form", "csf_nm", "se_nm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--model", type=Path)
    cli.add_argument("--pdf", type=Path)
    run(**vars(cli.parse_args()))
