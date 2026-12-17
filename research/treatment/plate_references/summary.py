"""Show the four populations and paired uncertainty for the public report."""

import argparse

import pandas as pd

from catalog import read, save
from judge import LEVELS, PICKS


def make(check):
    a = read("plate_references/agreement.csv")
    b = read("plate_references/ranges.csv")
    c = read("plate_references/reach.csv")
    labels = dict(
        zip(
            LEVELS,
            [
                "High level",
                "Lower levels",
                "Within blood estimates",
                "Blood and growth checks",
            ],
        )
    )
    methods = [
        "Raw",
        "Solvent",
        "Reference",
        "Both",
        "Technical ridge",
        "Full ridge",
        "Measured ridge",
        "Other cells",
        "CellGemma measured",
        "CellGemma generated",
        *PICKS,
    ]
    q = a[(a.outcome == "original") & a.scope.isin(labels) & a.method.isin(methods)]
    rows = []
    for r in q.itertuples():
        v = b[
            (b.outcome == "original")
            & b.scope.eq(r.scope)
            & b.method.eq(r.method)
            & b.against.eq("chance")
        ]
        x = c[(c.kind == "unpaired") & c.scope.eq(r.scope)].iloc[0]
        row = {
            "group": labels[r.scope],
            "drugs": r.drugs,
            "chemical_families": r.families,
            "distinct_pairs": r.pairs,
            "comparisons_at_level": r.pairs_at_level,
            "hidden_plates": r.targets,
            "method": r.method,
            "percent_correct": round(r.correct * 100, 2),
            "enough_for_main_check": r.enough,
            "pairs_without_shared_plate": x.pairs,
        }
        for k in ["family", "target", "all plates"]:
            xx = v[v.axis.eq(k)]
            for field in ["low", "high"]:
                row[k.replace(" ", "_") + "_" + field] = (
                    round(100 * (0.5 + xx.iloc[0][field]), 2) if len(xx) else ""
                )
        rows.append(row)
    save("comparison.csv", pd.DataFrame(rows).astype(str), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    make(p.parse_args().check)
