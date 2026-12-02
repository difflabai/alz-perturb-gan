"""Join reported chemical identities to the frozen oral market without using outcome values.

The query and exposure columns in identity.csv were transcribed from Supplementary
Table 7, the workbook labels and the article's drug-screen methods (PMC13590601,
https://doi.org/10.1038/s41467-026-76837-1). Queries use PubChem PUG REST
name/property/SMILES/JSON. Structures were retrieved on 2026-12-02 UTC.
Use load_identities() for an offline lookup. Run this module from the repository
root to check the original identity decisions against both registry snapshots.
"""

import argparse
import csv
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "identity.csv"
MARKET = HERE.parent / "market"

# Workbook spellings, including names in the supplementary time-series headers.
ALIASES = {
    "amitryptyline": "amitriptyline",
    "amitriptylline": "amitriptyline",
    "cannabidiol": "cbd",
    "cannabidiol (cbd)*": "cbd",
    "carbamazepine (5um)": "carbamazepine (5 um)",
    "fingamold": "fingolimod",
    "hydroxycholroquine": "hydroxychloroquine",
    "lithium chloride": "lithium",
    "montekulast": "montelukast",
    "picratam": "piracetam",
    "quecertin": "quercetin",
    "sodium valporate": "sodium valproate",
}
# Only named links to excluded registry entries or distinct stereoisomers. These
# explain an exclusion without converting it into a match.
RELATED = {
    "acetyl-d-leucine": "The registry's levacetylleucine is the L enantiomer. The reagent was N-acetyl-D-leucine (Sigma A0876).",
    "ketorolac": "The paper specifies ketorolac tromethamine (Sigma PHR1140). The frozen registry excludes that salt as having no single organic parent.",
    "arimoclomol": "The reagent was arimoclomol maleate (Sigma SML3015). The frozen registry excludes arimoclomol citrate as having no single organic parent.",
    "lithium": "The reagent was lithium chloride (Sigma L9650), an inorganic salt. Other lithium salts have distinct counterions.",
    "parthenolide": "The methods specify dimethylaminoparthenolide (Focus 10-2825, CAS 870677-05-7).",
}
SPECIAL = {
    "sgsh": (
        "protein",
        "The authors identify this reagent as an SGSH enzyme supplied by JCR Pharmaceuticals.",
    ),
    "combined antioxidant": (
        "mixture",
        "This condition combines seven separately named antioxidants.",
    ),
}


def condition_key(label):
    raw = unicodedata.normalize("NFKC", label).casefold().strip().lstrip("+").strip()
    key = " ".join(raw.replace("β", "beta").replace("μ", "u").split())
    return ALIASES.get(key, key)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_identities(path=SOURCE):
    rows = read_rows(Path(path))
    by_key = {r["condition"]: r for r in rows}
    if len(by_key) != len(rows) or any(condition_key(k) != k for k in by_key):
        raise ValueError("Expected one row per normalized treatment and dose condition")
    return by_key


def replay(rows, market_dir=MARKET):
    from paper_watch.drug_screen.structures import parent_structure

    ingredients = {r["name"]: r for r in read_rows(market_dir / "ingredients.csv")}
    audit = read_rows(market_dir / "identity_audit.csv")
    if set(ingredients) != {r["ingredient"] for r in audit}:
        raise ValueError("Mismatched market ingredient and identity snapshots")
    by_parent = defaultdict(list)
    for entry in audit:
        if entry["parent"]:
            by_parent[entry["parent"]].append(entry)

    for source in rows:
        row = dict(source)
        key = row["condition"]
        parent, names = "", []
        if key in SPECIAL:
            status, reason = SPECIAL[key]
        elif row["n_compounds"] != "1" or not row["smiles"]:
            status, reason = "unresolved", "PubChem query returned no unique structure."
        else:
            parent = parent_structure(row["smiles"])
            entries = by_parent[parent]
            names = sorted(
                e["ingredient"] for e in entries if e["status"] == "included"
            )
            if names:
                status, reason = (
                    "matched",
                    "Exact isomeric parent in the frozen oral market.",
                )
            elif entries:
                status = "registry exclusion"
                reason = "Frozen registry decision: " + " | ".join(
                    sorted({e["ingredient"] + ": " + e["status"] for e in entries})
                )
            elif not parent:
                status, reason = (
                    "no single organic parent",
                    "The frozen parent standardization returned no unique organic molecule.",
                )
            else:
                status, reason = (
                    "outside frozen market",
                    "No isomeric parent match among included oral ingredients.",
                )
            if key in RELATED:
                reason = f"{reason} {RELATED[key]}"
        row.update(
            parent=parent,
            status=status,
            market_ingredients=" | ".join(names),
            reason=reason,
        )
        yield row


def refresh_pubchem(rows, cache):
    from concurrent.futures import ThreadPoolExecutor

    from paper_watch.drug_screen.market_registry import resolver

    cache.mkdir(parents=True, exist_ok=True)
    queries = sorted({r["query"] for r in rows if r["query"]})
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = {r["name"]: r for r in pool.map(resolver(cache), queries)}
    for row in rows:
        if row["query"]:
            entry = results[row["query"]]
            row.update(
                {key: str(entry[key]) for key in ("n_compounds", "cid", "smiles")}
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=SOURCE,
        help="Frozen independent PubChem name resolutions",
    )
    parser.add_argument(
        "--output", type=Path, help="Write replayed identity decisions to a new CSV"
    )
    parser.add_argument(
        "--refresh-pubchem",
        type=Path,
        metavar="CACHE",
        help="Retrieve the source queries again before writing a separate snapshot",
    )
    args = parser.parse_args()
    if args.refresh_pubchem and (
        not args.output or args.output.resolve() == args.input.resolve()
    ):
        parser.error("--refresh-pubchem requires a separate --output file")
    rows = list(load_identities(args.input).values())
    if args.refresh_pubchem:
        refresh_pubchem(rows, args.refresh_pubchem)
    derived = list(replay(rows))
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(derived)
    elif derived != rows:
        raise ValueError("Recomputed parent matches differ from snapshot")


if __name__ == "__main__":
    main()
