"""Match pharmacy prices, listed packages and approvals. Aggregate English dispensing separately."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

from registry import HERE, check, read_csv, save_csv, session

DAY = "20261224"


def file_hash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(dst, download):
    dst.mkdir(exist_ok=True, parents=True)
    for row in read_csv(HERE / "markets.csv"):
        p = dst / row["file"]
        if download and not p.exists():
            with session().get(row["url"], stream=True, timeout=(20, 120)) as r:
                r.raise_for_status()
                tmp = p.with_suffix(p.suffix + ".part")
                with tmp.open("wb") as f:
                    for block in r.iter_content(chunk_size=2**20):
                        f.write(block)
                check(
                    file_hash(tmp) == row["sha256"],
                    f"{p.name} update. Require the dated extract.",
                )
                tmp.replace(p)
        check(
            file_hash(p) == row["sha256"],
            f"Incorrect {p.name}. Require the dated extract.",
        )


def records(root, name):
    import ijson

    with ZipFile(root / (name + ".zip")) as z:
        check(len(z.namelist()) == 1, "Unexpected archive")
        with z.open(z.namelist()[0]) as f:
            yield from ijson.items(f, "results.item")


def normalize(ndc):
    """Only pad a segmented three-part package code, preserving leading zeros."""
    if not re.fullmatch(r"\d+-\d+-\d+", ndc):
        return None
    pieces = ndc.split("-")
    if tuple(map(len, pieces)) not in {(4, 4, 2), (5, 3, 2), (5, 4, 1), (5, 4, 2)}:
        return None
    return "".join(x.zfill(n) for x, n in zip(pieces, (5, 4, 2), strict=True))


def active(row):
    return (
        row.get("marketing_start_date", "")
        <= DAY
        < row.get("marketing_end_date", "99999999")
        and row.get("listing_expiration_date", "99999999") >= DAY
        and not row.get("sample")
    )


def price_rows(root, forms):
    products = {
        (r["us_description"], r["category"]): r["id"]
        for r in forms
        if r["us_description"]
    }
    data = {}
    with (root / "nadac.csv").open(newline="", encoding="latin1") as f:
        for r in csv.DictReader(f):
            if r["As of Date"] != "12/23/2026":
                continue
            key = (r["NDC Description"], r["Classification for Rate Setting"])
            if key in products:
                code = r["NDC"]
                check(
                    code.isdigit() and len(code) == 11 and code not in data,
                    "Duplicate or missing code",
                )
                data[code] = {
                    "id": products[key],
                    "ndc11": code,
                    "usd": r["NADAC Per Unit"],
                    "unit": r["Pricing Unit"],
                    "effective": r["Effective Date"],
                }
    check(set(products.values()) == {x["id"] for x in data.values()}, "Missing price")
    return data


def us(root, forms):
    wanted = price_rows(root, forms)
    alerts = {
        normalize(r.get("package_ndc", "")): r["status"]
        for r in records(root, "shortages")
        if r["status"] != "Resolved"
    }
    packages = defaultdict(list)
    for item in records(root, "ndc"):
        if (
            not active(item)
            or not item.get("finished")
            or len(item.get("active_ingredients", [])) != 1
        ):
            continue
        for pack in item.get("packaging", []):
            raw = pack["package_ndc"]
            code = normalize(raw)
            if code not in wanted or not active(pack):
                continue
            app = item.get("application_number", "")
            if not app or not item.get("openfda", {}).get("spl_set_id"):
                continue
            packages[app].append((code, item, raw))
    found = defaultdict(list)
    for entry in records(root, "drugsfda"):
        app = entry["application_number"]
        if app not in packages:
            continue
        choices = [
            p
            for p in entry.get("products", [])
            if p.get("marketing_status") == "Prescription"
            and len(p["active_ingredients"]) == 1
        ]
        if not choices or not any(
            v["submission_status"] == "AP" for v in entry.get("submissions", [])
        ):
            continue
        for code, item, raw in packages[app]:
            if raw not in entry.get("openfda", {}).get("package_ndc", []):
                continue
            value = wanted[code]
            a = item["active_ingredients"][0]
            label = item["openfda"]["spl_set_id"][0]
            evidence = dict(
                **value,
                package=raw,
                application=app,
                labeler=item["labeler_name"],
                moiety=a["name"],
                strength=a["strength"],
                dosage_form=item["dosage_form"],
                route="|".join(item["route"]),
                approved_strengths="|".join(
                    sorted(
                        {
                            p["active_ingredients"][0].get("strength", "")
                            for p in choices
                        }
                    )
                ),
                package_alert=alerts.get(code, ""),
                label_set=label,
                unii="|".join(item["openfda"].get("unii", [])),
            )
            found[value["id"]].append(evidence)
    matched = []
    for f in forms:
        if not f["us_description"]:
            continue
        k = f["id"]
        group = [r for r in wanted.values() if r["id"] == k]
        distinct = {(r["unit"], r["usd"]) for r in group}
        check(len(distinct) == 1, f"Multiple prices {k}")
        choices = sorted(
            found[k],
            key=lambda a: (bool(a["package_alert"]), a["ndc11"], a["application"]),
        )
        check(choices, f"No linked FDA application for {k}")
        row = choices[0]
        check(not row["package_alert"], f"Unresolved package status {k}")
        matched.append(
            dict(
                **row,
                priced_ndcs=len(group),
                linked_ndcs=len({r["ndc11"] for r in choices}),
            )
        )
    return matched


def england(root, forms):
    names = {r["england_code"]: r["id"] for r in forms if r["england_code"]}
    totals = defaultdict(lambda: [0, Decimal(0), Decimal(0)])
    with (root / "pca.csv").open(newline="", encoding="latin1") as f:
        for r in csv.DictReader(f):
            key = r["GENERIC_BNF_EQUIVALENT_CODE"]
            if key in names:
                check(r["YEAR_MONTH"] == "202610", "Unexpected prescription month")
                out = totals[
                    key, r["GENERIC_BNF_EQUIVALENT_NAME"], r["UNIT_OF_MEASURE"]
                ]
                out[0] += int(r["ITEMS"])
                out[1] += Decimal(r["TOTAL_QUANTITY"])
                out[2] += Decimal(r["NIC"])
    check(
        len(totals) == len(names) and {k for k, _, _ in totals} == set(names),
        "Missing code or mixed products",
    )
    rows = []
    for (k, name, unit), (items, qty, amount) in totals.items():
        check(items > 0 and qty > 0 and amount > 0, "No observed dispensing")
        rows.append(
            {
                "id": names[k],
                "bnf_code": k,
                "name": name,
                "unit": unit,
                "items": items,
                "quantity": qty,
                "nic_gbp": amount,
                "gbp_per_unit": f"{amount / qty:.6f}",
            }
        )
    return sorted(rows, key=lambda x: x["id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--tables", type=Path)
    p.add_argument(
        "--extension", action="store_true", help="Use the supplementary presentations"
    )
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    prepare(a.source, a.download)
    forms = read_csv(HERE / ("extension/forms.csv" if a.extension else "forms.csv"))
    out = (
        a.tables
        if a.tables is not None
        else HERE / ("extension" if a.extension else "tables")
    )
    save_csv(out / "us.csv", us(a.source, forms))
    save_csv(out / "england.csv", england(a.source, forms))
