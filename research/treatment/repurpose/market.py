"""Identify listed single-ingredient products without reading response measurements."""

import argparse
import csv
import io
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
FILES = {
    "us.zip": "8c29dc2fb576b08f17412981159757736c46dcd72f96463d6bf0614d0f0ee922",
    "ca.zip": "505409bc9b8addebc5f4d8fb68bdc2c11dfd22fcddafcd469a0fa2c0d646bbaf",
}
DATE = "20261215"
SALTS = re.compile(
    r" (?:HYDROCHLORIDE|DIHYDROCHLORIDE|HYDROBROMIDE|HCL|SODIUM|POTASSIUM|"
    r"CALCIUM|MESYLATE|MALEATE|FUMARATE|TARTRATE|BITARTRATE|BESYLATE|"
    r"MONOHYDRATE|DIHYDRATE|TRIHYDRATE|ANHYDROUS|SULFATE|SULPHATE|"
    r"CITRATE|HYDRATE)$"
)


def norm(s):
    return " ".join(s.upper().strip().split())


def match(ingredient, names):
    """Allow common counterions on a listed ingredient, never a fuzzy or partial stem."""
    original = norm(ingredient)
    if original in names:
        return original, "literal"
    # Some labels give a different ester, prodrug or complex in parentheses.
    if re.search(
        r"(?:PALMITATE|PHOSPHATE|ESTER|DIPROPIONATE|VALERATE|DECANOATE|GLYCOLATE|DIVALPROEX)",
        original[len(original.split(" (")[0]) :],
    ):
        return "", ""
    text = re.sub(r" \([^()]*\)$", "", original)
    for _ in range(3):
        if text in names:
            return text, "parent label"
        text = SALTS.sub("", text)
    return "", ""


def active(row):
    return bool(row.get("marketing_start_date")) and row[
        "marketing_start_date"
    ] <= DATE < (row.get("marketing_end_date") or "99999999")


def usa(archive):
    with archive.open(archive.namelist()[0]) as f:
        rows = json.load(f)["results"]
    for row in rows:
        ingredients = row.get("active_ingredients") or []
        if (
            len(ingredients) != 1
            or row.get("product_type")
            not in {"HUMAN OTC DRUG", "HUMAN PRESCRIPTION DRUG"}
            or row.get("marketing_category")
            not in {
                "NDA",
                "ANDA",
                "NDA AUTHORIZED GENERIC",
                "BLA",
                "OTC MONOGRAPH DRUG",
            }
            or not active(row)
            or (row.get("listing_expiration_date") or "") < DATE
            or not any(
                active(p) and p.get("sample") is False for p in row.get("packaging", [])
            )
        ):
            continue
        yield (
            "US",
            row["product_ndc"],
            ingredients[0]["name"],
            "|".join(sorted(row.get("route", []))),
        )


def canada(archive):
    def table(name):
        with archive.open(name + ".txt") as f:
            yield from csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))

    marketed = {r[0] for r in table("status") if r[1:3] == ["Y", "MARKETED"]}
    ingredients, routes = defaultdict(list), defaultdict(set)
    for row in table("ingred"):
        ingredients[row[0]].append(row[2])
    for row in table("route"):
        routes[row[0]].add(row[2])
    for row in table("drug"):
        code = row[0]
        if (
            row[2] == "Human"
            and code in marketed
            and len(ingredients[code]) == 1
            and row[8] == "1"
        ):
            yield "CA", row[3], ingredients[code][0], "|".join(sorted(routes[code]))


def listing(files, panel):
    names = panel["name"].map(norm)
    lookup = dict(
        zip(
            names[~names.duplicated(keep=False)],
            panel.key[~names.duplicated(keep=False)],
        )
    )
    rows = []
    for path, source in zip(FILES, (usa, canada), strict=True):
        data = files / path
        if sha256(data.read_bytes()).hexdigest() != FILES[path]:
            raise ValueError(
                "This snapshot differs from the one used to make the shortlist"
            )
        with ZipFile(data) as archive:
            for country, product, ingredient, route in source(archive):
                name, how = match(ingredient, lookup)
                if name:
                    rows.append(
                        (lookup[name], country, how, ingredient, route, product)
                    )
    t = pd.DataFrame(
        rows, columns=["key", "country", "match", "ingredient", "route", "example_id"]
    )
    return t.sort_values(list(t)).drop_duplicates(list(t)[:-1]).reset_index(drop=True)


def enrol(panel, products, stage):
    cohort = panel[
        ["key", "name", "family", "inchikey", "prior_rna", "prior_tau"]
    ].copy()
    if not cohort.key.is_unique or not cohort.inchikey.is_unique:
        raise ValueError("Repeated parent")
    info = stage.set_index("id").loc[cohort.key]
    if list(info.key) != list(cohort.inchikey) or list(info.name.map(norm)) != list(
        cohort.name.map(norm)
    ):
        raise ValueError("Structure changed")
    cohort["stage"] = list(info.maximumClinicalStage)
    countries = products.groupby("key").country.agg(lambda z: "|".join(sorted(set(z))))
    cohort["listing"] = cohort.key.map(countries).fillna("")
    reserved = cohort.listing.ne("") | cohort.stage.eq("APPROVAL")
    cohort["role"] = "fit"
    cohort.loc[cohort.family.isin(cohort.loc[reserved, "family"]), "role"] = "relative"
    cohort.loc[reserved, "role"] = "history"
    cohort.loc[cohort.listing.ne(""), "role"] = "listed"
    return cohort


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("eligible", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    panel = pd.read_csv(ROOT.parent / "mechanisms/panel.csv")
    matches = listing(args.archives, panel)
    t = enrol(panel, matches, pd.read_csv(args.eligible))
    args.output.mkdir(exist_ok=True, parents=True)
    matches.to_csv(args.output / "products.csv", index=False)
    t.to_csv(args.output / "universe.csv", index=False)
    print(t.role.value_counts().to_dict(), t.listing.value_counts().to_dict())
