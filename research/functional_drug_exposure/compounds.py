"""Prepare reproducible, scaffold-separated human plasma binding data."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
URL = "https://dataverse.harvard.edu/api/access/datafile/6413140"
DIGEST = "54c9520f4b6e04419b18bab7335583c3865d86fc53db40f74c2cff1577c8ec1b"
FEATURES = [
    "mass",
    "logp",
    "polar_surface",
    "donors",
    "acceptors",
    "rotors",
    "aromatic_rings",
    "fraction_sp3",
]


def describe(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Unparseable source structure")
    mol = rdMolStandardize.Uncharger().uncharge(rdMolStandardize.FragmentParent(mol))
    Chem.SanitizeMol(mol)
    parent = Chem.MolToSmiles(mol)
    scaffold = (
        MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        or "ACYCLIC"
    )
    values = [
        Descriptors.MolWt(mol),
        Crippen.MolLogP(mol),
        rdMolDescriptors.CalcTPSA(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        Lipinski.NumRotatableBonds(mol),
        Lipinski.NumAromaticRings(mol),
        rdMolDescriptors.CalcFractionCSP3(mol),
    ]
    return {
        "parent": parent,
        "scaffold": scaffold,
        **dict(zip(FEATURES, values, strict=True)),
    }


def partition(scaffold, case_scaffolds):
    if scaffold in case_scaffolds:
        return "test"
    value = (
        int.from_bytes(
            hashlib.sha256(("binding-transfer-v1|" + scaffold).encode()).digest()[:8],
            "big",
        )
        % 100
    )
    return "train" if value < 60 else ("calibrate" if value < 80 else "test")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--source", type=Path)
    args = cli.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    path = args.source or args.work / "ppbr.tab"
    if not path.exists():
        with urlopen(URL, timeout=60) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != DIGEST:
            raise ValueError("Unexpected download")
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected source checksum")
    if rdBase.rdkitVersion != "2024.09.6":
        raise ValueError(
            "Use RDKit 2024.09.6 for identical parent and descriptor assignments"
        )
    drugs = pd.read_csv(HERE / "case_structures.csv")
    cases = pd.DataFrame(
        [{"drug": r.drug, **describe(r.smiles)} for r in drugs.itertuples()]
    )
    raw = pd.read_csv(path, sep="\t").query('Species=="Homo sapiens"')
    if len(raw) != 1614 or not raw.Y.between(0, 99.95).all():
        raise ValueError("Unexpected assay range or size")
    rows = [
        {**describe(r.Drug), "binding": -np.log10(1 - r.Y / 100)}
        for r in raw.itertuples()
    ]
    frame = (
        pd.DataFrame(rows)
        .groupby("parent", as_index=False, sort=True)
        .agg({**dict.fromkeys(["scaffold", *FEATURES], "first"), "binding": "median"})
    )
    frame["partition"] = frame.scaffold.map(lambda s: partition(s, set(cases.scaffold)))
    frame[["parent", "scaffold", "partition", *FEATURES]].to_csv(
        args.work / "structures.csv", index=False
    )
    for key, group in frame.groupby("partition"):
        group[["parent", "binding"]].to_csv(args.work / f"{key}.csv", index=False)
    cases.to_csv(args.work / "cases.csv", index=False)


if __name__ == "__main__":
    main()
