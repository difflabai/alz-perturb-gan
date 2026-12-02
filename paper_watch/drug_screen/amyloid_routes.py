"""Extend the same measurement screen to single-ingredient products marketed by other routes."""

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from market_registry import STATUS, resolver
from market_screen import describe_marketed

BASE = Path(__file__).resolve().parent
OUT = BASE / "amyloid"


def snapshot(archive, cache, output):
    old = json.loads((BASE / "market/registry.json").read_text())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != old["archive_sha256"]:
        raise ValueError("Use the same Orange Book archive as the frozen oral screen")
    with ZipFile(archive) as z, z.open(z.namelist()[0]) as f:
        records = json.load(f)["results"]
    ingredients = defaultdict(set)
    for record in records:
        for item in record["products"]:
            names = item.get("active_ingredients", [])
            if len(names) == 1 and item.get("marketing_status") in STATUS:
                ingredients[names[0]["name"].strip()].add(
                    (
                        item["route"],
                        item["application_type"],
                        item["application_number"],
                    )
                )
    extra = {
        name: products
        for name, products in ingredients.items()
        if not any(x[0] == "ORAL" for x in products)
    }
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        entries = list(pool.map(resolver(cache), sorted(extra)))
    for row in entries:
        products = extra[row["name"]]
        row["routes"] = " | ".join(sorted({x[0] for x in products}))
        _, kind, number = min(products)
        row["example_application"] = {"N": "NDA", "A": "ANDA"}[kind] + number
    pd.DataFrame(entries).to_csv(output / "additional_ingredients.csv", index=False)


def formulation_matches(source, additional):
    """Exact complete PubChem CIDs can identify the same salt even if a parent is unavailable."""
    oral = pd.read_csv(BASE / "market/ingredients.csv", keep_default_na=False).assign(
        routes="ORAL"
    )
    registry = pd.concat([oral, additional], ignore_index=True)
    registry = registry[registry.n_compounds.eq(1) & registry.cid.ne("")].copy()
    registry["cid"] = registry.cid.astype(str)
    aliases = registry.groupby("cid").agg(
        registry_names=("name", lambda x: " | ".join(sorted(set(x)))),
        recorded_routes=("routes", lambda x: " | ".join(sorted(set(x)))),
    )
    ids = pd.read_csv(source / "identities.csv", keep_default_na=False)
    ids = ids[ids.n_compounds.eq(1) & ids.cid.ne("")].set_index("name")
    rows = pd.read_csv(source / "sample_results.csv", keep_default_na=False)
    rows["cid"] = rows.screen_name.map(ids.cid).fillna("").astype(str)
    return rows.join(aliases, on="cid", how="inner")


def run(source, output):
    ingredients = pd.read_csv(
        source / "additional_ingredients.csv", keep_default_na=False
    )
    _, audit = describe_marketed(ingredients)
    audit = audit.merge(
        ingredients[["name", "routes", "example_application"]],
        left_on="ingredient",
        right_on="name",
        validate="one_to_one",
    ).drop(columns="name")
    oral = pd.read_csv(BASE / "market/identity_audit.csv", keep_default_na=False)
    known = set(oral.loc[oral.status.eq("included"), "parent"])
    extra = audit[audit.status.eq("included") & ~audit.parent.isin(known)]
    names = extra.groupby("parent").agg(
        other_route_ingredients=("ingredient", lambda s: " | ".join(sorted(set(s)))),
        marketed_routes=(
            "routes",
            lambda s: " | ".join(sorted({x for v in s for x in v.split(" | ")})),
        ),
    )
    panel = pd.read_csv(source / "parent_results.csv").set_index("parent")
    joined = panel.join(names, how="inner")
    hits = joined[joined.primary_pass]
    hits.drop(columns="ingredient").to_csv(output / "additional_market_results.csv")
    # The historical structure predictor had a mass cap. The measured assay also covers larger molecules.
    all_identified = pd.concat([oral.assign(routes="ORAL"), audit], ignore_index=True)
    large = all_identified.loc[all_identified.status.eq("parent above 900 Da")]
    large_names = large.groupby("parent").agg(
        fda_ingredient=("ingredient", lambda v: " | ".join(sorted(set(v)))),
        observed_marketed_routes=("routes", lambda v: " | ".join(sorted(set(v)))),
    )
    large_panel = panel.join(large_names, how="inner")
    large_panel.drop(columns="ingredient").to_csv(output / "large_measured_drugs.csv")
    audit.to_csv(output / "additional_identity_audit.csv", index=False)
    exact_formulations = formulation_matches(source, ingredients)
    extra_evidence = exact_formulations[exact_formulations.primary_pass]
    extra_evidence.to_csv(output / "formulation_passes.csv", index=False)
    receipt = {
        "all_route_exact_formulation_primary_rows": len(extra_evidence),
        "all_route_exact_formulation_screen_rows": len(exact_formulations),
        "additional_ingredient_names": len(audit),
        "identity_status": audit.status.value_counts().to_dict(),
        "additional_unique_parents": len(names),
        "measured_additional_parents": len(joined),
        "additional_primary_pass": len(hits),
        "measured_parents_above_mass_cap": len(large_panel),
        "primary_pass_above_mass_cap": int(large_panel.primary_pass.sum()),
        "repeated_above_mass_cap": int(large_panel.repeated.sum()),
        "additional_primary_retest_status": hits.retest_status.value_counts().to_dict(),
    }
    (output / "additional_routes.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", nargs=2, metavar=("ARCHIVE", "CACHE"), type=Path)
    parser.add_argument("--inputs", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.snapshot:
        snapshot(*args.snapshot, args.output)
    else:
        run(args.inputs, args.output)
