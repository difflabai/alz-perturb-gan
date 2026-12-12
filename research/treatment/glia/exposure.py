"""Exposure scale and leave-one-plate checks for the eight culture hits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from plates import HERE, MINIMUM, NAMES, plate_effects, registry, verify, wells

# Means of parent Cmax in ng/mL, in the exact label settings below.
SOURCE = {
    "CHEMBL385517": (
        "Saxagliptin",
        "Onglyza",
        "5 mg single oral",
        24.0,
        "d45fc842-2563-4421-86af-a55b3191e19b",
    ),
    "CHEMBL709": (
        "Alfuzosin",
        "Uroxatral ER",
        "10 mg repeated oral fed",
        13.6,
        "0fb9f3ab-45d1-405e-a14e-4cb4b1a28c55",
    ),
    "CHEMBL717": (
        "Medroxyprogesterone Acetate",
        "Provera",
        "10 mg oral day 7",
        0.71,
        "a586be28-96af-4fed-a13f-9b94fd4c7405",
    ),
}


def concentrations(hits):
    assert set(hits.index[hits.oral_match.ne("")]) == set(SOURCE)
    out = []
    for code, (name, product, context, cmax, key) in SOURCE.items():
        assert hits.at[code, "drug"] == name
        parent = Chem.MolFromSmiles(hits.at[code, "parent"])
        mw = Descriptors.MolWt(parent)
        # ng per mL = micrograms per litre. Compare total plasma with nominal
        # culture, with no assumptions on unbound brain or media concentrations.
        peak = cmax / mw * 1000
        out.append(
            {
                "code": code,
                "name": name,
                "product": product,
                "measurement": context,
                "parent_peak_ng_ml": cmax,
                "parent_g_mol": mw,
                "total_peak_nm": peak,
                "nominal_screen_nm": 1000,
                "screen_over_total_peak": 1000 / peak,
                "source": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid="
                + key,
            }
        )
    return pd.DataFrame(out)


def stress(plates):
    records = []
    for (repeat, code), tab in plates.groupby(["repeat", "code"]):
        values = tab[NAMES].to_numpy()
        avg = values.mean(axis=0)
        passes = np.min(avg - MINIMUM) >= 0
        delete = (
            (values.sum(axis=0) - values) / (len(values) - 1)
            if len(values) > 1
            else None
        )
        stable = passes and delete is not None and np.all(delete >= MINIMUM)
        records.append(
            {
                "repeat": repeat,
                "code": code,
                "passes": passes,
                "stable_after_each_plate": bool(stable),
                "at_least_two_plates": len(values) >= 2 and passes,
                "glia_at_90": passes and np.all(avg[2:] >= 0.90),
                "retention_50": passes and avg[0] >= 0.50,
            }
        )
    return (
        pd.DataFrame(records)
        .groupby("code")
        .sum(numeric_only=True)
        .drop(columns="repeat")
    )


def main(folder, write):
    drugs = registry(folder)
    confirmed = pd.read_csv(HERE / "confirmation.csv", index_col="code")
    hits = drugs.loc[confirmed.confirmed]
    selected, _ = plate_effects(wells(folder, [2, 3, 4], drugs))
    checks = stress(selected).loc[hits.index]
    assert np.array_equal(checks.passes, confirmed.loc[hits.index, "n_pass"])
    report = hits[["drug", "oral_match"]].join(checks).reset_index()
    exposures = concentrations(hits)
    verify("exposure.csv", exposures, write)
    verify("stability.csv", report, write)
    print(report.drop(columns=["oral_match", "drug"]).to_string(index=False))
    print(
        exposures[["name", "total_peak_nm", "screen_over_total_peak"]]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    main(a.folder, a.write)
