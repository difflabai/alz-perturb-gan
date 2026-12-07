"""Verify the registered numeric inputs against the public primary tables."""

import json
from pathlib import Path
from xml.etree import ElementTree

import requests

ROOT = Path(__file__).resolve().parent


def passages(pmc):
    url = f"https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmc}/unicode"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()[0]["documents"][0]["passages"]


def table(pmc, table_id):
    record = next(
        p
        for p in passages(pmc)
        if p["infons"].get("id") == table_id and p["infons"].get("type") == "table"
    )
    return [
        [" ".join(" ".join(cell.itertext()).split()) for cell in row]
        for row in ElementTree.fromstring(record["infons"]["xml"]).iter("tr")
    ]


def verify(early, followup):
    rows = table("PMC5700828", "tbl3")
    for arm, events, total in early["arms"]:
        # This table also reports session exposure later, under repeated arm names.
        row = next(row for row in rows if row[0].lower() == arm)
        if [int(row[1].split()[0]), int(row[2].split()[0])] != [total - events, events]:
            raise ValueError(f"Earlier dementia classification differs for {arm}")
    rows = table("PMC12884427", "trc270197-tbl-0002")
    for arm, counts in followup["arms"].items():
        row = next(
            row
            for row in rows
            if (row[0] == "Control arm" and arm == "control") or row[1].lower() == arm
        )
        if list(map(int, row[2].split()[0].split("/"))) != counts:
            raise ValueError(f"Full-sample claims counts differ for {arm}")


if __name__ == "__main__":
    verify(
        json.loads((ROOT / "early.json").read_text()),
        json.loads((ROOT / "followup.json").read_text()),
    )
    print("Trial inputs match the public sources")
