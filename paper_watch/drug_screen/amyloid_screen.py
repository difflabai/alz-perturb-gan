"""Analyze the full neuronal amyloid screen and audit the earlier frozen predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from market_neurites import load_outcomes
from scipy.stats import hypergeom, spearmanr
from structures import parent_structure

BASE = Path(__file__).resolve().parent
PRIMARY_GROUP = "unseen, no direct family link"


def primary_gate(rows, survival=0.90):
    return (rows.ab42 <= 0.80) & (rows.ratio <= 1.0) & (rows.survival >= survival)


def unique_names(series):
    return " | ".join(sorted(set(series)))


def normalize_id(value):
    return str(int(value)) if value.isdecimal() else value


def join_retests(rows, retest, identities):
    """Require the same library ID and verified name or parent, even across concentrations."""
    retest = retest.copy()
    retest["id"] = retest.library_id.map(normalize_id)
    singles = retest.loc[~retest.id.duplicated(keep=False)].set_index("id")
    rows = rows.copy()
    rows["id"] = rows.library_id.map(normalize_id)
    rows["parent"] = rows.screen_name.map(identities).fillna("")
    rows["primary_pass"] = primary_gate(rows)
    assert rows.loc[rows.id.ne(""), "id"].is_unique
    second_name = rows.id.map(singles.screen_name)
    second_parent = second_name.map(identities)
    verified = rows.screen_name.eq(second_name) | (
        rows.parent.ne("") & rows.parent.eq(second_parent)
    )
    for col in ("source_row", "ab40", "ab42", "ratio"):
        rows["retest_" + col] = rows.id.map(singles[col]).where(verified)
    rows["retest_pass"] = (rows.retest_ab42 <= 0.90) & (rows.retest_ratio <= 1.0)
    rows.loc[rows.retest_ab42.isna(), "retest_pass"] = pd.NA
    return rows


def parents_table(rows):
    known = rows[rows.parent.ne("")]
    grouped = known.groupby("parent", sort=True)
    table = grouped.agg(
        screen_name=("screen_name", unique_names),
        source_rows=("source_row", "count"),
        primary_pass=("primary_pass", "all"),
        ab42=("ab42", "max"),
        ratio=("ratio", "max"),
        survival=("survival", "min"),
        retest_count=("retest_ab42", "count"),
        retest_ab42=("retest_ab42", "max"),
        retest_ratio=("retest_ratio", "max"),
    )
    table["retest_status"] = "unmeasured"
    retested = table.retest_count > 0
    passed = (table.retest_ab42 <= 0.90) & (table.retest_ratio <= 1)
    table.loc[retested & passed, "retest_status"] = "pass"
    table.loc[retested & ~passed, "retest_status"] = "miss"
    table["repeated"] = table.primary_pass & table.retest_status.eq("pass")
    return table


def transfer(table, predictions):
    both = predictions.join(
        table[["ab42", "ratio", "survival", "primary_pass"]], how="inner"
    )
    both = both.sort_index().sort_values(
        "network_margin", ascending=False, kind="stable"
    )
    hits = int(both.primary_pass.sum())
    selections = {}
    for limit in (5, 10):
        top = both.head(limit)
        observed = int(top.primary_pass.sum())
        selections[str(limit)] = {
            "n": len(top),
            "hits": observed,
            "random_expected": len(top) * hits / len(both),
            "hypergeometric_upper_p": float(
                hypergeom.sf(observed - 1, len(both), hits, len(top))
            ),
        }
    both["overlap_rank"] = np.arange(1, len(both) + 1)
    original = predictions[
        (predictions.group == PRIMARY_GROUP) & (predictions.within_group_rank <= 5)
    ]
    original = original[["ingredient", "within_group_rank"]].join(
        table[["ab42", "ratio", "survival", "primary_pass"]]
    )
    summary = {
        "eligible_overlap": len(both),
        "eligible_hits": hits,
        "top_n": selections,
        "spearman_with_lower_ab42": float(
            spearmanr(both.network_margin, -both.ab42).statistic
        ),
        "original_five_measured": int(original.ab42.notna().sum()),
        "original_five_hits": int(original.primary_pass.eq(True).sum()),
    }
    return both, original.sort_values("within_group_rank"), summary


def main(directory, morphology_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    primary = pd.read_csv(
        directory / "primary.csv", dtype={"library_id": str}, keep_default_na=False
    )
    retest = pd.read_csv(
        directory / "retest.csv", dtype={"library_id": str}, keep_default_na=False
    )
    identities = pd.read_csv(directory / "identities.csv", keep_default_na=False)
    identities = identities[
        identities.n_compounds.eq(1) & identities.smiles.ne("")
    ].set_index("name")
    assert identities.index.is_unique
    structures = identities.smiles.map(parent_structure)
    rows = join_retests(primary[~primary.vehicle], retest, structures)
    table = parents_table(rows)
    registry = pd.read_csv(BASE / "market/identity_audit.csv", keep_default_na=False)
    market = (
        registry[registry.status.eq("included")]
        .groupby("parent")
        .ingredient.agg(unique_names)
    )
    table = table.join(market)
    tau = pd.read_csv(BASE / "results/held_out_predictions.csv").set_index("parent")
    table = table.join(
        tau[["worst_tau", "worst_viability", "hit"]].rename(
            columns={"hit": "tau_atp_pass"}
        )
    )
    morph = load_outcomes(morphology_dir, BASE / "neurite_pubchem.csv")
    morph = morph[morph.parent.ne("")].copy()
    morph["outcome"] = morph.effect + " (" + morph.nominal_uM + " µM)"
    table = table.join(
        morph.groupby("parent").outcome.agg(unique_names).rename("reported_morphology")
    )
    predicted = pd.read_csv(BASE / "market/predictions.csv").set_index("parent")
    both, five, model = transfer(table, predicted)
    table = table.sort_values(
        ["repeated", "primary_pass", "retest_ab42", "ab42", "ingredient"],
        ascending=[False, False, True, True, True],
        kind="stable",
    )
    marketed = table[table.ingredient.notna()]
    shortlist = marketed[marketed.primary_pass]
    rows.drop(columns="id").to_csv(output / "sample_results.csv", index=False)
    table.to_csv(output / "parent_results.csv")
    shortlist.to_csv(output / "market_results.csv")
    both[
        [
            "ingredient",
            "group",
            "within_group_rank",
            "overlap_rank",
            "network_margin",
            "ab42",
            "ratio",
            "survival",
            "primary_pass",
        ]
    ].to_csv(output / "transfer.csv")
    five.to_csv(output / "original_five.csv")
    lowered = rows.ab42 <= 0.80
    controls = primary[primary.vehicle]
    summary = {
        "source_library_rows": len(rows),
        "vehicle_rows": len(controls),
        "vehicle_survival_below_90_percent": int((controls.survival < 0.90).sum()),
        "vehicle_joint_pass": int(primary_gate(controls).sum()),
        "vehicle_medians": controls[["ab42", "ratio", "survival"]].median().to_dict(),
        "ab42_at_most_80_percent": int(lowered.sum()),
        "low_ab42_and_survival_below_90_percent": int(
            (lowered & (rows.survival < 0.90)).sum()
        ),
        "primary_counts_by_survival_floor": {
            str(s): int(primary_gate(rows, s).sum()) for s in [0.80, 0.90, 0.95]
        },
        "verified_primary_retest_pairs": int(rows.retest_ab42.notna().sum()),
        "primary_pass_rows_with_retest": int(
            (rows.primary_pass & rows.retest_ab42.notna()).sum()
        ),
        "repeated_rows": int((rows.primary_pass & rows.retest_pass.eq(True)).sum()),
        "structure_mapped_rows": int(rows.parent.ne("").sum()),
        "distinct_mapped_parents": len(table),
        "mapped_primary_parents": int(table.primary_pass.sum()),
        "mapped_repeated_parents": int(table.repeated.sum()),
        "distinct_market_parents": len(marketed),
        "market_primary_pass": len(shortlist),
        "market_primary_retest_status": shortlist.retest_status.value_counts().to_dict(),
        "tau_network_transfer": model,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("morphology_directory", type=Path)
    parser.add_argument("--inputs", type=Path, default=BASE / "amyloid")
    parser.add_argument("--output", type=Path, default=BASE / "amyloid")
    args = parser.parse_args()
    main(args.inputs, args.morphology_directory, args.output)
