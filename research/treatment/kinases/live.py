"""Match the clinical series to whole-cell NanoBRET by parent structure."""

import argparse
import hashlib
from pathlib import Path

import openpyxl
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from kin_data import HERE, LIMITS, parent
from predict import verify

DIGESTS = {
    "jm5c02916_si_002.csv": "07b958ca2b5018cec6705fba82267dd9b1916eadf47935e8dc13fb9f91ebee45",
    "jm5c02916_si_003.xlsx": "c9a37f4c3f6ddae4fed76c7302e32254165936b969b0a1eef5d9e43659109daa",
    "jm5c02916_si_004.xlsx": "92d5d94a58337fa31ff493ad8418adfb89acd4c71abf141c45e356f419816776",
    "jm5c02916_si_005.csv": "e4880c916e0346440b35f2fc4df80c26fc1a2addb39d26e77edf9598966e39d6",
}


def compare(folder, write):
    for file, digest in DIGESTS.items():
        if hashlib.sha256((folder / file).read_bytes()).hexdigest() != digest:
            raise ValueError("Source changed in " + file)
    identity, cellfree, live, reporter = [folder / f for f in DIGESTS]
    keys = (
        pd.read_csv(HERE / "pubchem.csv").query("status=='resolved'").set_index("key")
    )
    ids = pd.read_csv(identity).set_index("Compound name")
    probe = pd.read_csv(reporter).set_index("Kinase name")
    lysate = pd.read_csv(HERE / "selectivity.csv").set_index("name")
    output = []
    with_cell = openpyxl.load_workbook(live, read_only=True, data_only=True)
    no_cell = openpyxl.load_workbook(cellfree, read_only=True, data_only=True)
    try:
        for sheet in with_cell:
            if not sheet.title.endswith(" DR"):
                continue
            compound, panel, _ = sheet.title.split()
            key, _ = parent(ids.loc[compound, "SMILES"])
            if key not in keys.index:
                continue
            assert compound == keys.loc[key, "name"]
            assert ids.loc[compound, panel + " data"] == "Y"
            free = compound + " Ambit Kds"
            kd = (
                {r[0]: r[1] for r in no_cell[free].values if r[0] in LIMITS}
                if free in no_cell.sheetnames
                else {}
            )
            data = {r[0]: r for r in sheet.values if r[0] in LIMITS}
            assert set(data) == set(LIMITS)
            for gene, row in data.items():
                if panel == "K240":
                    assert row[2] == 2
                    val = row[1]
                    # Preserve the 10 uM sentinel in the sorafenib worksheet.
                    flag = "at panel limit" if val == 10000 else "reported"
                else:
                    assert panel == "K300"
                    val = row[3]
                    flag = (
                        "upper range exceeded"
                        if str(val).startswith(">")
                        else "reported"
                    )
                output.append(
                    {
                        "drug": compound,
                        "target": gene,
                        "panel": panel,
                        "lysate_kd_nm": lysate.reindex([compound])[gene].iloc[0],
                        "ambit_kd_nm": float(kd[gene])
                        if kd.get(gene) is not None
                        else None,
                        "live_ic50_nm": val,
                        "flag": flag,
                        "tracer": probe.loc[gene, "Tracer"],
                        "tracer_nm": probe.loc[gene, "Tracer concentration (nM)"],
                    }
                )
    finally:
        with_cell.close()
        no_cell.close()
    out = pd.DataFrame(output).sort_values(["drug", "target"])
    assert (
        set(out.drug) == {"Dasatinib", "Sorafenib", "Ponatinib", "Foretinib"}
        and len(out) == 8
    )
    verify("live.csv", out, write)
    # Aggregate maximum from Gonzales and colleagues, Nat Med 2023.
    # 1 ng/mL = 1 microgram/L. This is an assay comparison, NOT occupancy.
    drug = keys[keys.name == "Dasatinib"].parent.iloc[0]
    mass = Descriptors.MolWt(Chem.MolFromSmiles(drug))
    csf = 0.536 * 1000 / mass
    cell = out[(out.drug == "Dasatinib") & (out.target == "FYN")].live_ic50_nm.iloc[0]
    print(
        f"Parent MW {mass:.3f}, highest sampled CSF {csf:.3f} nM, FYN whole-cell IC50 {cell / csf:.2f} times larger"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    compare(args.folder, args.write)
