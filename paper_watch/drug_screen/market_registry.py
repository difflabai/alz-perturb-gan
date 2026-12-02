"""Record the market universe and exact-name chemical identity independently of any scores."""

import argparse
import csv
import hashlib
import json
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

import requests

ORANGE_BOOK = "https://download.open.fda.gov/drug/orangebook/drug-orangebook-0001-of-0001.json.zip"
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
MARKET = Path(__file__).with_name("market")
STATUS = {"HUMAN PRESCRIPTION DRUG", "HUMAN OTC DRUG"}


def eligible_products(records):
    products = defaultdict(list)
    for record in records:
        for p in record["products"]:
            actives = p.get("active_ingredients", [])
            if (
                p.get("route") != "ORAL"
                or p.get("marketing_status") not in STATUS
                or len(actives) != 1
            ):
                continue
            name = actives[0]["name"].strip()
            products[name].append(
                (
                    p["application_type"],
                    p["application_number"],
                    record["product_number"],
                    p["brand_name"],
                )
            )
    return products


def resolver(cache):
    lock = threading.Lock()
    next_request = 0.0

    def resolve(name):
        nonlocal next_request
        path = cache / (hashlib.sha256(name.encode()).hexdigest() + ".json")
        if path.exists():
            return json.loads(path.read_text())
        for attempt in range(5):
            with lock:
                wait = next_request - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                next_request = time.monotonic() + 0.30
            try:
                if "/" in name:
                    # Encoded slashes in a path can be rejected before PubChem sees the name.
                    response = requests.get(
                        PUBCHEM + "property/SMILES/JSON",
                        params={"name": name},
                        timeout=25,
                    )
                else:
                    response = requests.get(
                        PUBCHEM + quote(name, safe="") + "/property/SMILES/JSON",
                        timeout=25,
                    )
                if (
                    response.status_code == 404
                    and response.json().get("Fault", {}).get("Code")
                    == "PUGREST.NotFound"
                ):
                    props = []
                else:
                    response.raise_for_status()
                    props = response.json()["PropertyTable"]["Properties"]
                entry = {
                    "name": name,
                    "n_compounds": len(props),
                    "cid": "",
                    "smiles": "",
                }
                if len(props) == 1:
                    entry.update(cid=props[0]["CID"], smiles=props[0].get("SMILES", ""))
                path.write_text(json.dumps(entry))
                return entry
            except (requests.RequestException, ValueError, KeyError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    return resolve


def main(archive, cache, output):
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z, z.open(z.namelist()[0]) as stream:
        data = json.load(stream)
    products = eligible_products(data["results"])
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(resolver(cache), sorted(products)))
    for row in rows:
        items = products[row["name"]]
        kind, number, product, brand = min(items, key=lambda p: (p[0] != "N", p))
        row.update(
            product_count=len(items),
            example_application={"A": "ANDA", "N": "NDA"}[kind] + number,
            example_product=product,
            example_brand=brand,
        )
    with (output / "ingredients.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    provenance = {
        "orange_book_url": ORANGE_BOOK,
        "orange_book_last_updated": data["meta"]["last_updated"],
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "records": len(data["results"]),
        "eligible_products": sum(map(len, products.values())),
        "distinct_ingredients": len(rows),
        "ingredients_sha256": hashlib.sha256(
            (output / "ingredients.csv").read_bytes()
        ).hexdigest(),
    }
    (output / "registry.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, default=MARKET)
    args = parser.parse_args()
    main(args.archive, args.cache, args.output)
