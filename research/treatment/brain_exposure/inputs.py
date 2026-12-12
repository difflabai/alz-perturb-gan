"""Extract the animal measurements without reading the clinical endpoint."""

import argparse
import hashlib
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

HERE = Path(__file__).resolve().parent
ANIMAL = "f28cd2a4ee69365775ed3372fa56ae059f8a6f5f3429ade25d2f79e080d7722c"
HUMAN = "374da4daa8bca8cd1714c2eacdc86e684d9270da25829e344c72ff4450ed57e6"


def words(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Check the source PDF")
    root = ET.fromstring(
        subprocess.check_output(["pdftotext", "-bbox", str(path), "-"])
    )
    for page in root.findall(".//{*}page"):
        yield [
            (float(n.get("xMin")), float(n.get("yMin")), n.text or "")
            for n in page.findall(".//{*}word")
        ]


def parent(smiles):
    with rdBase.BlockLogs():
        m = Chem.MolFromSmiles(smiles)
        if not m:
            return "", ""
        try:
            m = rdMolStandardize.FragmentParent(m)
            m = rdMolStandardize.Uncharger().uncharge(m)
            Chem.SanitizeMol(m)
            key = Chem.MolToInchiKey(m)
            assert len(key) == 27
            return key[:14], Chem.MolToSmiles(m)
        except (ValueError, RuntimeError):
            return "", ""


def animal(path):
    rows = []
    for page, entries in enumerate(words(path, ANIMAL), 1):
        if page > 8:
            break
        axis = sorted(
            (y, t) for x, y, t in entries if t in {"Rat", "Mice", "Monkey", "Human"}
        )
        for k, (y, species) in enumerate(axis):
            lines = sorted(
                (y1, x, t)
                for x, y1, t in entries
                if min(range(len(axis)), key=lambda j: abs(y1 - axis[j][0])) == k
                and (page > 1 or y1 >= 80)
                and (page != 8 or y1 < 433)
            )

            def field(left, right, lines=lines):
                return "".join(t for y1, x, t in lines if left <= x < right)

            ref = field(55, 95)
            name = field(95, 215)
            text = field(215, 540)
            # The last line of the three-line ergotamine structure is slightly
            # closer to the following row. Assign the ring closure to its source.
            if name == "Ergotamine":
                assert text.endswith("O[C@@]")
                text += "21O"
            if name == "Ethosuximide":
                assert text.startswith("21OO=")
                text = text[3:]
            method = field(540, 590)
            ratio = field(590, 640).removesuffix(species)
            refined = field(688, 810)
            assert method in {"MD", "Slice", "Homog"} and refined in {"YES", "NO"}, (
                page,
                k,
                name,
                lines,
            )
            assert ref.startswith("[") and ref.endswith("]"), (page, k, name, ref)
            key, smiles = parent(text)
            rows.append(
                {
                    "page": page,
                    "reference": ref[1:-1],
                    "compound": name,
                    "method": method,
                    "kp": float(ratio.replace(",", ".")),
                    "species": species,
                    "refined": refined == "YES",
                    "source_smiles": text,
                    "key": key,
                    "parent": smiles,
                }
            )
    data = pd.DataFrame(rows)
    assert len(data) == 157 and data.kp.gt(0).all()
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf", type=Path)
    a = ap.parse_args()
    x = animal(a.pdf)
    print(x.groupby(["species", "method"]).size())
    print(
        x.loc[x.key.eq(""), ["compound", "source_smiles"]].to_string(
            index=False, max_colwidth=70
        )
    )
    print(x.compound.tolist()[:7])
