"""Check close conflicts in the name lookup and screen for tautomer leakage."""

import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

from kin_data import HERE, TOOL_ID, checked, parent, tool_drugs


def check(folder):
    te = rdMolStandardize.TautomerEnumerator()

    def taut(s):
        with rdBase.BlockLogs():
            m = Chem.MolFromSmiles(s)
            Chem.RemoveStereochemistry(m)
            return Chem.MolToInchiKey(te.Canonicalize(m))[:14]

    source = pd.read_excel(checked(folder, TOOL_ID), sheet_name="Clinical KIs")
    screen = (
        pd.read_csv(HERE / "pubchem.csv").query("status=='resolved'").set_index("name")
    )
    rows = source[source.Drug.isin(screen.index)]
    assert len(rows) == 47
    different = []
    for row in rows.itertuples():
        key, smiles = parent(row.SMILES)
        if key != screen.loc[row.Drug, "key"]:
            different.append(row.Drug)
            assert taut(smiles) == taut(screen.loc[row.Drug, "parent"])
    assert set(different) == {"Copanlisib", "Nintedanib"}
    train, _ = tool_drugs(folder)
    train = train[train.status.eq("resolved") & ~train.key.isin(screen.key)]
    u, v = train.parent.map(taut), screen.parent.map(taut)
    assert v.is_unique and set(u).isdisjoint(v)
    print("Checked 47 names, 2 tautomer differences. No additional test overlaps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
