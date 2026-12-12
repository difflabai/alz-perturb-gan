"""Reconstruct aggregate outcomes and cross-check the published ITT rows.

Source DOI 10.1371/journal.pone.0182123.s001. Never export patient rows.
"""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

SHA = "179dda913c150c589a62bd6da45c0a22b8e2f68179936fbd917ce5ba46423ae2"
SCORES = ["ADAScog", "KMMSE", "FAB", "ADCSADL", "CGANPI", "CDRSB", "MiniZarit"]
NAMES = ["ADAS-Cog", "MMSE", "FAB", "ADCS-ADL", "CGA-NPI", "CDR-SB", "Mini-Zarit"]
PUBLISHED = ["ADAS-Cog", "MMSE", "FAB", "CGA-NPI", "CDR-SB", "ADCS-ADL", "Mini-Zarit"]
# Rows in Table 2. Group 1 then 2, baseline mean (SD), change mean (SD).
T2 = np.array(
    [
        [[22.73, 7.84, -0.62, 5.70], [23.40, 7.27, -0.23, 5.98]],
        [[19.63, 4.03, 0.70, 2.70], [19.95, 4.10, 0.26, 2.87]],
        [[10.15, 3.47, 0.63, 2.80], [10.08, 3.44, -0.16, 2.62]],
        [[59.32, 12.39, 1.01, 8.89], [59.24, 11.97, -0.44, 10.09]],
        [[10.51, 12.57, -1.89, 10.64], [8.89, 11.48, -2.21, 8.49]],
        [[3.89, 2.21, -0.13, 0.92], [4.17, 2.26, -0.15, 1.47]],
        [[18.93, 14.83, 0.34, 12.46], [17.79, 13.36, 0.95, 12.39]],
    ]
)
# Table 3, in order of NAMES.
T3 = np.array([[42, 46, 43, 40, 41, 47, 31], [16, 20, 13, 16, 20, 21, 11]])
DIRECTION = dict(zip(SCORES, [-1, 1, 1, 1, -1, -1, -1], strict=True))
HISTORY = [
    "Hypertension",
    "Diabetesmellitus",
    "Hyperlipidemia",
    "HeartDisease",
    "Hypothyroidims",
    "Depresion",
    "Otherdisease",
]
FEATURES = ["Group", "Age", "Sex", "Education level", *SCORES, *HISTORY]
BASE = Path(__file__).resolve().parent


def read(path):
    if sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("S1 digest mismatch")
    x = pd.read_excel(path, sheet_name="Sheet1", engine="openpyxl")
    if (
        x.shape != (198, 65)
        or x.SubjectID.nunique() != 198
        or x.SubjectID.str[:2].nunique() != 20
    ):
        raise ValueError("Unexpected subject or block structure")
    if (
        x.Group.value_counts().to_dict() != {1: 136, 2: 62}
        or x[FEATURES].isna().any().any()
        or not x[HISTORY].isin([0, 1]).all().all()
    ):
        raise ValueError("Unexpected baseline data")
    return x


def verify(x):
    rows = []
    for i, k in enumerate(SCORES):
        if not x[k + "_A"].sub(x[k]).eq(x[k + "_B"]).all():
            raise ValueError("Unreconciled delta " + k)
        preserved = DIRECTION[k] * x[k + "_B"] >= 0
        if not x[k + "_G"].eq(preserved).all():
            raise ValueError("Unreconciled direction " + k)
        for g, b in x.groupby("Group"):
            delta = b[k + "_B"]
            reported = T2[i, g - 1]
            observed = np.array([b[k].mean(), b[k].std(), delta.mean(), delta.std()])
            # Accommodate authors' rounding including half units in last place.
            if max(abs(reported - observed)) > 0.005001:
                raise ValueError("Table 2 mismatch " + k)
            count = int(preserved.loc[b.index][b.KMMSE < 20].sum())
            if count != T3[g - 1, i]:
                raise ValueError("Table 3 mismatch " + k)
            rows.append(
                {
                    "field": k,
                    "table1_and_3": NAMES[i],
                    "matching_table2_row": PUBLISHED[i],
                    "group": g,
                    "n": len(b),
                    "baseline": observed[0],
                    "sd_baseline": observed[1],
                    "delta": observed[2],
                    "sd_delta": observed[3],
                    "table2_delta": reported[2],
                    "n_preserved_under20": count,
                }
            )
    return pd.DataFrame(rows)


def recorded(x):
    # Both sets identify the same people with any recorded event. Several
    # separate itching occurrences can belong to the same person.
    text = x.filter(regex="^Adverse event").apply(lambda c: c.str.lower().str.strip())
    flags = x.loc[:, "Absc":"Zost"]
    any_event = text.notna().any(axis=1)
    if not flags.isin([0, 1]).all().all() or not any_event.eq(flags.any(axis=1)).all():
        raise ValueError("Event presence does not reconcile")
    audit = []
    for name, flag, count in [
        ("itching", "Itch", 34),
        ("rash", "Rash", 23),
        ("nausea", "Naus", 10),
        ("vomiting", "Vomi", 6),
    ]:
        term = text.eq(name)
        n = term.any(axis=1).sum()
        audit.append(
            {
                "name": name,
                "field": flag,
                "raw_mentions": term.sum().sum(),
                "raw_people": n,
                "flag_people": flags[flag].sum(),
                "table4_people": count,
            }
        )
    return any_event, pd.DataFrame(audit)


def joint(x):
    return (x.ADAScog_B <= 0) & (x.ADCSADL_B >= 0)


def describe(x, ae):
    rows = []
    for g, enrolled in [(0, 300), (1, 206), (2, 94)]:
        b = x if g == 0 else x[x.Group == g]
        a = -b.ADAScog_B
        d = b.ADCSADL_B
        both = joint(b)
        n = both.sum()
        f = ae.loc[b.index]
        rows.append(
            {
                "group": g or "all",
                "enrolled": enrolled,
                "released": len(b),
                "unavailable": enrolled - len(b),
                "cog_held": (a >= 0).sum(),
                "adl_held": (d >= 0).sum(),
                "both": n,
                "only_cog": ((a >= 0) & (d < 0)).sum(),
                "only_adl": ((a < 0) & (d >= 0)).sum(),
                "neither": ((a < 0) & (d < 0)).sum(),
                "cog_ties": (a == 0).sum(),
                "adl_ties": (d == 0).sum(),
                "both_ties": ((a == 0) & (d == 0)).sum(),
                "both_strict": ((a > 0) & (d > 0)).sum(),
                "any_ae": f.sum(),
                "both_no_ae_record": (both & ~f).sum(),
                "observed_fraction": n / len(b),
                "min_fraction": n / enrolled,
                "max_fraction": (n + enrolled - len(b)) / enrolled,
                "cog_delta": -a.mean(),
                "cog_sd": a.std(),
                "adl_delta": d.mean(),
                "adl_sd": d.std(),
            }
        )
    return pd.DataFrame(rows)


def save(name, df, write):
    out = BASE / (name + ".csv")
    s = df.to_csv(index=False, float_format="%.6f", lineterminator="\n")
    if write:
        out.write_text(s)
    elif s != out.read_text():
        raise ValueError(f"{out.name} differs")
    print(out.name, len(df))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("s1", type=Path)
    p.add_argument("--write", action="store_true")
    return p.parse_args()


def main():
    args = cli()
    x = read(args.s1)
    rows = verify(x)
    ae, terms = recorded(x)
    save("row_audit", rows, args.write)
    save("event_audit", terms, args.write)
    save("outcomes", describe(x, ae), args.write)


if __name__ == "__main__":
    main()
