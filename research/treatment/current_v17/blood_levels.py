"""Human comparisons kept separate from both locked blood registries and the assay."""

import argparse

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

import context_data as cd
from blood_data import B

# Sources and exact table or figure references in BLOOD_LEVELS.md. Separate quantity
# (total/free), times and compartments. None can update an original peak field.
DATA = [
    (
        "Prednisolone",
        "OIGNJSKKLXVSLS-VWUMJDOOSA-N",
        "serum ultrafiltrate",
        "free",
        "mean maximum",
        401,
        "ng/mL",
        1,
        19,
        "PMID 23783167",
    ),
    (
        "GSK256066",
        "JFHROPTYMMSOLG-UHFFFAOYSA-N",
        "plasma",
        "total",
        "day 27 median maximum",
        26.27,
        "pg/mL",
        1,
        31,
        "IPC101939 p8",
    ),
    (
        "GSK256066",
        "JFHROPTYMMSOLG-UHFFFAOYSA-N",
        "plasma",
        "total",
        "day 27 highest observed maximum",
        72.32,
        "pg/mL",
        1,
        31,
        "IPC101939 p8",
    ),
    (
        "Pitavastatin Calcium",
        "VGYFMXBACGZSIL-MCBHFWOFSA-N",
        "plasma",
        "total",
        "mean maximum",
        232.91,
        "ng/mL",
        1,
        11,
        "PMID 26082816",
    ),
    (
        "Pitavastatin Calcium",
        "VGYFMXBACGZSIL-MCBHFWOFSA-N",
        "plasma",
        "upper estimate of free",
        "mean maximum x 0.01",
        232.91,
        "ng/mL",
        0.01,
        11,
        "PMID 26082816 and LIVALO 12.3",
    ),
    (
        "Saracatinib",
        "OUKYUETWWIPKQR-UHFFFAOYSA-N",
        "plasma",
        "free",
        "mean weeks 13-52",
        36,
        "nM",
        1,
        None,
        "PMC6646979",
    ),
    (
        "Saracatinib",
        "OUKYUETWWIPKQR-UHFFFAOYSA-N",
        "CSF",
        "reported",
        "mean week 52",
        4.3,
        "nM",
        1,
        13,
        "PMC6646979",
    ),
    (
        "Lamivudine",
        "JTEGQNOMFQHVDC-NKWVEPMBSA-N",
        "CSF",
        "reported",
        "conservative upper gridline above all visible post values",
        200,
        "ng/mL",
        1,
        9,
        "PMC11917871 supplementary Fig. 1b",
    ),
]


def calculate(c):
    d = c.set_index("inchikey", verify_integrity=True)
    rows = []
    for name, key, tissue, quantity, summary, value, unit, scale, n, source in DATA:
        a = d.loc[key]
        m = Chem.MolFromSmiles(a.SMILES)
        if Chem.MolToInchiKey(m) != key or a.drug != name or a.level != 1:
            raise ValueError("Incorrect recorded identity")
        mass = round(Descriptors.MolWt(m), 3)
        factor = {"ng/mL": 1 / mass, "pg/mL": 0.001 / mass, "nM": 0.001}[unit]
        amount = value * factor * scale
        rows.append(
            {
                "drug": name,
                "inchikey": key,
                "source": source,
                "compartment": tissue,
                "quantity": quantity,
                "summary": summary,
                "people": n,
                "value": value,
                "unit": unit,
                "factor": scale,
                "grams_per_mole": mass,
                "human_uM": amount,
                "nominal_uM": a.level,
                "lab_over_reference": a.level / amount,
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    cd.publish(
        B / "level_examples.csv", calculate(cd.read(B / "compounds.csv")), a.check
    )
