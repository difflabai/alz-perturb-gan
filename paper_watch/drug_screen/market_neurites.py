"""Audit a frozen market ranking against the three archived neuronal hit tables."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from neurites import SOURCES, assay_rows
from structures import parent_structure

BASE = Path(__file__).resolve().parent
PRIMARY = "unseen, no direct family link"
EFFECTS = [effect for effect, _ in SOURCES.values()]


def load_outcomes(workbooks, snapshot):
    rows = assay_rows(workbooks)  # Verifies each original workbook's SHA-256.
    sheets = {effect: f"S{number}" for number, (effect, _) in SOURCES.items()}
    rows["source_table"] = rows.effect.map(sheets)
    rows["source_row"] = rows.groupby("effect", sort=False).cumcount() + 2
    identities = pd.read_csv(snapshot, keep_default_na=False)
    joined = rows.merge(
        identities, on="external_name", how="left", validate="many_to_one"
    )
    if joined.n_matches.isna().any():
        raise ValueError("The identity snapshot does not cover every source name")
    unique_smiles = joined.loc[
        joined.n_matches.eq(1) & joined.smiles.ne(""), "smiles"
    ].unique()
    parents = {s: parent_structure(s) for s in unique_smiles}
    joined["parent"] = joined.smiles.map(parents).fillna("")
    return joined


def counts(candidates, matches):
    found = matches[matches.parent.isin(candidates.parent)]
    n = found.parent.nunique()
    return {
        "ranked_parents": len(candidates),
        "with_reported_outcome": n,
        "without_reported_outcome": len(candidates) - n,
        "distinct_parents_by_effect": {
            effect: found.loc[found.effect.eq(effect), "parent"].nunique()
            for effect in EFFECTS
        },
        "parents_with_multiple_effect_categories": int(
            found.groupby("parent").effect.nunique().gt(1).sum()
        ),
        "matched_source_rows": len(found),
    }


def run(workbooks, predictions_path, output):
    snapshot = BASE / "neurite_pubchem.csv"
    training_file = BASE / "results/held_out_predictions.csv"
    predictions = pd.read_csv(
        predictions_path, usecols=["parent", "ingredient", "group", "within_group_rank"]
    )
    if predictions.parent.duplicated().any() or predictions.isna().any().any():
        raise ValueError("Frozen predictions require one complete row per parent")
    for group, frame in predictions.groupby("group"):
        if sorted(frame.within_group_rank) != list(range(1, len(frame) + 1)):
            raise ValueError(f"Frozen predictions have incomplete ranks in {group}")
    panel = set(pd.read_csv(training_file, usecols=["parent"]).parent)
    if panel.intersection(predictions.parent):
        raise ValueError("An exact training parent appeared in unseen predictions")

    source = load_outcomes(workbooks, snapshot)
    resolved = source[source.parent.ne("")]
    outside_training = resolved[~resolved.parent.isin(panel)]
    predictions["primary_top_five"] = predictions.group.eq(
        PRIMARY
    ) & predictions.within_group_rank.le(5)
    matches = predictions.merge(resolved, on="parent", validate="one_to_many")
    output_cols = [
        "group",
        "within_group_rank",
        "primary_top_five",
        "ingredient",
        "parent",
        "external_name",
        "effect",
        "nominal_uM",
        "source_table",
        "source_row",
    ]
    output.mkdir(exist_ok=True, parents=True)
    matches[output_cols].to_csv(output / "neurite_matches.csv", index=False)
    primary = predictions[predictions.primary_top_five].sort_values("within_group_rank")
    summary = {
        "scope": "Exact standardized parent matches to selected published morphology and cytotoxicity outcomes. Missing means unknown.",
        "source_coverage": {
            "reported_rows": len(source),
            "distinct_source_names": source.external_name.nunique(),
            "resolved_rows": len(resolved),
            "source_names_with_unique_parent": resolved.external_name.nunique(),
            "unresolved_source_names": source.loc[
                source.parent.eq(""), "external_name"
            ].nunique(),
            "all_mapped_outcome_parents": resolved.parent.nunique(),
            "exact_training_panel_parents": len(panel),
            "mapped_outcome_parents_outside_exact_training_panel": outside_training.parent.nunique(),
            "reported_rows_outside_exact_training_panel": len(outside_training),
        },
        "all_ranked": counts(predictions, matches),
        "by_stratum": {
            group: counts(frame, matches)
            for group, frame in predictions.groupby("group")
        },
        "primary_top_five": counts(primary, matches),
        "primary_top_five_outcomes": [
            {
                "rank": int(row.within_group_rank),
                "ingredient": row.ingredient,
                "reported_outcomes": sorted(
                    matches.loc[matches.parent.eq(row.parent), "effect"].unique()
                ),
            }
            for row in primary.itertuples()
        ],
        "input_sha256": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (predictions_path, snapshot, training_file)
        },
        "workbook_sha256": {
            f"neurite-S{number}.xlsx": digest for number, (_, digest) in SOURCES.items()
        },
    }
    (output / "neurite_audit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "workbooks",
        type=Path,
        help="Directory holding the three original neurite workbooks",
    )
    parser.add_argument(
        "--predictions", type=Path, default=BASE / "market/predictions.csv"
    )
    parser.add_argument("--output", type=Path, default=BASE / "market")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.workbooks, args.predictions, args.output)["primary_top_five"]
        )
    )
