"""Check original and identity-reviewed model ranks against the published external assays."""

import json

import pandas as pd

from paper_watch.drug_screen.amyloid_check.crosscheck import (
    HERE,
    secretion_viability_gate,
    structural_conditions,
)
from paper_watch.drug_screen.injury_screen.identity import condition_key
from paper_watch.drug_screen.structures import parent_structure


def source_parents():
    rows = pd.read_csv(HERE / "pubchem.csv", keep_default_na=False).set_index(
        "chemical", verify_integrity=True
    )
    parents = rows.smiles.map(lambda s: parent_structure(s) if s else "")
    # These catalog salts have two organic components. Verify the precise named
    # counterion before comparing the remaining molecule to any marketed structure.
    for chemical, counterion in {
        "PD 0332991 isethionate": "OCCS(=O)(=O)O",
        "SU 11248": "OC(=O)C[C@H](O)C(=O)O",
    }.items():
        fragments = [
            parent_structure(x) for x in rows.at[chemical, "smiles"].split(".")
        ]
        if len(fragments) != 2 or not all(fragments):
            raise ValueError(f"Unexpected components for {chemical}")
        fragments.remove(parent_structure(counterion))
        parents.at[chemical] = fragments[0]
    return parents.rename("parent")


def source_tables():
    parents = source_parents()
    nishioka = pd.read_csv(HERE / "nishioka_s1.csv").set_index("chemical")
    nishioka["passes"] = secretion_viability_gate(nishioka)
    bassil = pd.read_csv(HERE / "bassil_library.csv").set_index("chemical")
    readouts = pd.read_csv(HERE / "bassil_readouts.csv")
    bassil = bassil.join(structural_conditions(readouts))
    # A discordant or absent observation in one configuration must stay distinguishable.
    bassil["both"] = (bassil.double.eq(True) & bassil.triple.eq(True)).astype("boolean")
    bassil.loc[bassil[["double", "triple"]].isna().any(axis=1), "both"] = pd.NA
    injury_dir = HERE.parent / "injury_screen"
    injury = pd.read_csv(injury_dir / "phenotypes.csv")
    injury["label"] = injury.condition.map(condition_key)
    identity = pd.read_csv(injury_dir / "identity.csv")
    injury = injury.merge(
        identity[["condition", "parent"]].rename(columns={"condition": "label"}),
        on="label",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not injury._merge.eq("both").all():
        raise ValueError("A Greenberg dose label lacks an identity record")
    return nishioka.join(parents), bassil.join(parents), readouts, injury


def coverage(queue, nishioka, bassil, injury):
    def within(frame):
        return frame.loc[frame.parent.isin(queue.parent)]

    n, b, g = (within(frame) for frame in (nishioka, bassil, injury))
    return {
        "queue_parents": len(queue),
        "nishioka_named": n.parent.nunique(),
        "nishioka_evaluable": n.loc[n.passes.notna(), "parent"].nunique(),
        "nishioka_pass": n.loc[n.passes.eq(True), "parent"].nunique(),
        "bassil_named": b.parent.nunique(),
        "bassil_double_evaluable": b.loc[b.double.notna(), "parent"].nunique(),
        "bassil_triple_evaluable": b.loc[b.triple.notna(), "parent"].nunique(),
        "bassil_both_evaluable": b.loc[b.both.notna(), "parent"].nunique(),
        "bassil_both_pass": b.loc[b.both.eq(True), "parent"].nunique(),
        "greenberg_named": g.parent.nunique(),
        "greenberg_complete": g.loc[g.complete, "parent"].nunique(),
        "greenberg_phenotype_pass": g.loc[g.phenotype_gate, "parent"].nunique(),
        "greenberg_market_pass": g.loc[g.market_pass, "parent"].nunique(),
    }


def audit():
    model = HERE.parent / "amyloid_model"
    original = pd.read_csv(model / "marketed_predictions.csv").rename(
        columns={"rank": "original_rank"}
    )
    checked = pd.read_csv(model / "identity_checked_market.csv")
    original = original.sort_values("original_rank")
    checked = checked.sort_values("reviewed_rank")
    if not original.original_rank.eq(range(1, len(original) + 1)).all():
        raise ValueError("Original ranks must be consecutive")
    if not checked.reviewed_rank.eq(range(1, len(checked) + 1)).all():
        raise ValueError("Reviewed ranks must be consecutive")
    check_ranks = checked.merge(
        original[["parent", "original_rank"]],
        on="parent",
        how="left",
        validate="one_to_one",
    )
    if not check_ranks.original_rank_x.eq(check_ranks.original_rank_y).all():
        raise ValueError("Reviewed parents or original ranks changed")
    n, b, readouts, g = source_tables()
    result = {
        "coverage": {},
        "greenberg_all_passing_conditions": g.loc[
            g.phenotype_gate, "condition"
        ].tolist(),
        "greenberg_source_complete_conditions": int(g.complete.sum()),
        "greenberg_all_market_passers": g.loc[g.market_pass, "condition"].tolist(),
    }
    for label, queue in [("original", original), ("reviewed", checked)]:
        result["coverage"][label] = {
            scope: coverage(rows, n, b, g)
            for scope, rows in [
                ("first_five", queue.head(5)),
                ("first_ten", queue.head(10)),
                ("all", queue),
            ]
        }
    ranks = original[["parent", "ingredient", "original_rank"]].merge(
        checked[["parent", "reviewed_rank"]],
        on="parent",
        how="left",
        validate="one_to_one",
    )
    ranks["reviewed_rank"] = ranks.reviewed_rank.astype("Int64")
    results = {}
    for name, frame in [
        ("nishioka", n.reset_index().drop(columns="lookup_name")),
        ("bassil", b.reset_index().drop(columns=["catalog", "vendor"])),
        (
            "greenberg",
            g[
                [
                    "condition",
                    "parent",
                    "dose_um",
                    "complete",
                    "neurons_score",
                    "astrocytes_score",
                    "impedance_score",
                    "weakest_half",
                    "least_favorable_plate_score",
                    "phenotype_gate",
                    "market_pass",
                ]
            ],
        ),
    ]:
        hits = frame.merge(ranks, on="parent", validate="many_to_one").sort_values(
            "original_rank"
        )
        results[name] = json.loads(hits.to_json(orient="records"))
    for hit in results["bassil"]:
        rows = readouts.loc[readouts.chemical.eq(hit["chemical"])].drop(
            columns="chemical"
        )
        hit["reported_measurements"] = json.loads(rows.to_json(orient="records"))
    for name, hits in results.items():
        result[name + "_matches"] = hits
    return result


if __name__ == "__main__":
    (HERE / "ranked_queue.json").write_text(
        json.dumps(audit(), indent=2, allow_nan=False) + "\n"
    )
