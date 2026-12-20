"""Inventory only. The external sheet has names without structure identifiers."""

import argparse
from pathlib import Path

import openpyxl
import pandas as pd

from survival_base import P, save, stamp, table

SHA = "a53066ea91a3158d2cbc8677244fae01b7d9ff0d33d6f9003aecc6a2106e8d81"
ALTERNATIVES = {
    "Acriflavinium Cl": "ACRIFLAVINIUM HYDROCHLORIDE",
    "Amiodarone": "AMIODARONE HYDROCHLORIDE",
    "B-Estradiol": "17ß-Estradiol",
    "D-(-)-Salicin": "Salicin",
    "Neostigmine": "NEOSTIGMINE BROMIDE",
    "Quinidine": "QUINIDINE GLUCONATE",
    "Thiomersal": "THIMEROSAL",
}
SKIP = {
    "Gentian Violet": "Colorant identity uncertain",
    "Benzalkonium Cl": "Mixture",
    "Erythromycin Esolate": "Ambiguous ester",
    "Quinine Sulfate": "No match for parent",
    "Thyroxin": "No match for parent",
    "Triptolide": "Names differ between sheets",
}


def sheet(path):
    if stamp(path) != SHA:
        raise ValueError("Changed source")
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    return wb, wb["Supp Table 4"]


def match(old, raw):
    label = raw.strip()
    alias = ALTERNATIVES.get(
        label,
        label.removesuffix(" Cl") + " chloride" if label.endswith(" Cl") else label,
    )
    a = old.loc[old.name.str.casefold().eq(alias.casefold())]
    if label in SKIP or len(a) != 1:
        return {"reason": SKIP.get(label, "No unique name in panel")}
    u = a.iloc[0]
    return {
        "key": u.key,
        "name": u["name"],
        "reason": "variant" if label in ALTERNATIVES else "direct",
    }


def run(path, check):
    old = table(P / "alerts.csv")
    wb, s = sheet(path)
    a = pd.DataFrame(
        [
            dict(row=i, source=row[0].strip(), **match(old, row[0]))
            for i, row in enumerate(
                s.iter_rows(min_row=5, max_col=1, values_only=True), 5
            )
        ]
    )
    wb.close()
    keys = a.key.dropna()
    if keys.duplicated().any() or a.source.duplicated().any() or len(a) != 43:
        raise ValueError("Not one to one")
    save(P / "external_names.csv", a, check)
    print(a.reason.value_counts().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
