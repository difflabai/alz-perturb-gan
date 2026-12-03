"""Join all published external rows to the complete Kondo parent table."""

import json
from pathlib import Path

import pandas as pd

from paper_watch.drug_screen.structures import parent_structure

HERE = Path(__file__).resolve().parent


def structural_conditions(readouts):
    valid = readouts.loc[readouts.dose_uM.eq(12.5)].copy()
    # CUX2 was measured in double cultures only. Other structural endpoints
    # are required in both configurations.
    complete = valid[["map2", "synapses", "b3t"]].notna().all(axis=1) & (
        valid.culture.eq("triple") | valid.cux2.notna()
    )
    valid["passes"] = (
        (
            valid.map2.ge(30)
            & valid.synapses.ge(30)
            & valid.b3t.ge(0)
            & (valid.cux2.isna() | valid.cux2.ge(0))
        )
        .astype("boolean")
        .where(complete)
    )
    return valid.pivot(index="chemical", columns="culture", values="passes").reindex(
        columns=["double", "triple"]
    )


def secretion_viability_gate(nishioka):
    return (
        (
            nishioka.ab40_first.le(0.80)
            & nishioka.ab40_second.le(0.50)
            & nishioka.viability_second.ge(0.90)
        )
        .astype("boolean")
        .mask(
            nishioka[["ab40_first", "ab40_second", "viability_second"]]
            .isna()
            .any(axis=1)
        )
    )


def score():
    identity = pd.read_csv(HERE / "pubchem.csv", keep_default_na=False).set_index(
        "chemical", verify_integrity=True
    )
    parents = identity.smiles.map(lambda s: parent_structure(s) if s else "")
    kondo = pd.read_csv(HERE.parent / "amyloid/parent_results.csv").set_index(
        "parent", verify_integrity=True
    )
    nishioka = pd.read_csv(HERE / "nishioka_s1.csv").set_index("chemical")
    bassil = pd.read_csv(HERE / "bassil_library.csv").set_index("chemical")
    readouts = pd.read_csv(HERE / "bassil_readouts.csv")
    by_culture = structural_conditions(readouts)
    nishioka["adjusted_ab40_viability_pass"] = secretion_viability_gate(nishioka)
    bassil = bassil.join(
        by_culture.rename(columns={"double": "double_pass", "triple": "triple_pass"})
    )
    minima = readouts.groupby("chemical").agg(
        worst_reported_neuron_marker=("cux2", "min"),
        worst_reported_axon_marker=("b3t", "min"),
    )
    bassil = bassil.join(minima)
    both_reported = bassil.double_pass.notna() & bassil.triple_pass.notna()
    double = bassil.double_pass.eq(True)
    triple = bassil.triple_pass.eq(True)
    summary = {
        "kondo_resolved_parents": len(kondo),
        "nishioka_primary_screen_size": 2408,
        "nishioka_reported_with_secondary_viability": int(
            nishioka.viability_second.notna().sum()
        ),
        "nishioka_secondary_passing": int(nishioka.adjusted_ab40_viability_pass.sum()),
        "bassil_published_conditions": len(readouts),
        "bassil_drugs_reported_12_5_in_both_cultures": int(both_reported.sum()),
        "bassil_drugs_passing_double_12_5": int(double.sum()),
        "bassil_drugs_reported_double_12_5": int(bassil.double_pass.notna().sum()),
        "bassil_drugs_passing_triple_12_5": int(triple.sum()),
        "bassil_drugs_reported_triple_12_5": int(bassil.triple_pass.notna().sum()),
        "bassil_drugs_passing_both_12_5": int((double & triple).sum()),
    }
    outcomes = []
    for name, table in [("nishioka", nishioka), ("bassil", bassil)]:
        table = table.join(parents.rename("parent"))
        if table.parent.isna().any():
            raise ValueError("External compound missing from identity snapshot")
        matched = table.join(
            kondo[
                [
                    "screen_name",
                    "source_rows",
                    "ab42",
                    "ratio",
                    "survival",
                    "primary_pass",
                    "repeated",
                ]
            ],
            on="parent",
            how="inner",
            validate="many_to_one",
        )
        summary[name + "_published_named"] = len(table)
        summary[name + "_resolved_unique_parents"] = table.loc[
            table.parent.ne(""), "parent"
        ].nunique()
        summary[name + "_matched_kondo_parents"] = matched.parent.nunique()
        summary[name + "_matched_primary_passes"] = int(matched.primary_pass.sum())
        summary[name + "_matched_repeated"] = int(matched.repeated.sum())
        matched.insert(0, "source", name)
        outcomes.append(matched)
    result = pd.concat(outcomes, sort=False).drop(
        columns=["catalog", "vendor", "lookup_name"]
    )
    result.to_csv(HERE / "matched.csv", float_format="%.9g", index_label="chemical")
    (HERE / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(score(), indent=2, sort_keys=True))
