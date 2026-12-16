"""Optional lookup of ChEMBL 37 records. Search hits alone never update a limit."""

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from cohort import read, save

C = None
base = "https://www.ebi.ac.uk/chembl/api/data/"


def getfile(kind, items, more, cols=()):
    n = ",".join(items)
    files = []
    key = hashlib.sha256((kind + "_" + n + str(more) + str(cols)).encode()).hexdigest()[
        :12
    ]
    offset = 0
    while True:
        path = C / (kind + "_" + key + "_" + str(offset) + ".json")
        if not path.exists():
            for attempt in range(5):
                try:
                    params = {
                        kind + "_chembl_id__in"
                        if kind != "activity"
                        else "parent_molecule_chembl_id__in": n,
                        **more,
                        "limit": 700,
                        "offset": offset,
                    }
                    if cols:
                        params["only"] = ",".join(cols)
                    reply = requests.get(
                        base + kind + ".json", params=params, timeout=55
                    )
                    reply.raise_for_status()
                    result = reply.json()
                    if "page_meta" not in result:
                        raise ValueError("Response")
                    path.write_bytes(reply.content)
                    time.sleep(0.24)
                    break
                except Exception as err:
                    if attempt == 4:
                        print("failed", path, str(err)[:132], flush=True)
                        raise
                    time.sleep(2**attempt)
        result = json.loads(path.read_bytes())
        records = result["activities" if kind == "activity" else kind + "s"]
        field = (
            "parent_molecule_chembl_id" if kind == "activity" else kind + "_chembl_id"
        )
        if any(i.get(field) not in items for i in records):
            raise ValueError("Unexpected parent")
        files.extend(records)
        if not result["page_meta"]["next"]:
            if len(files) != result["page_meta"]["total_count"]:
                raise ValueError("Page count")
            break
        if not records:
            raise ValueError("No records")
        offset += len(records)
    print(kind, key, len(files), flush=True)
    return files


def many(k, items, flags, partial=(), group=10, jobs=3):
    chunks = [items[i : i + group] for i in range(0, len(items), group)]
    with ThreadPoolExecutor(jobs) as ex:
        return [
            v
            for block in ex.map(lambda a: getfile(k, a, flags, partial), chunks)
            for v in block
        ]


TYPES = {"Cmax", "fCmax", "Fu", "PPB", "logFu", "Free"}
FIELDS = [
    "activity_id",
    "assay_chembl_id",
    "assay_description",
    "assay_type",
    "data_validity_comment",
    "document_chembl_id",
    "molecule_chembl_id",
    "parent_molecule_chembl_id",
    "potential_duplicate",
    "src_id",
    "standard_relation",
    "standard_type",
    "standard_units",
    "standard_value",
    "target_organism",
    "type",
    "units",
    "value",
    "relation",
]


def disposition(r):
    n = r["activity_id"]
    if n in (15449863, 15458500):
        return "check different analyte or precursor"
    if n == 2948262:
        return "albumin only"
    if n in (110783, 110784, 456047, 18529256, 446859, 117387, 117388, 459788):
        return "unconfirmed species or tissue"
    if (r["target_organism"] or "Homo sapiens") != "Homo sapiens" or re.search(
        r"\b(rat|mouse|mice|dog|monkey|guinea pig|rabbit)\b",
        r["assay_description"],
        re.IGNORECASE,
    ):
        return "nonhuman"
    if r["data_validity_comment"] or r["standard_value"] in ("", None):
        return "no usable quantity"
    if n in {
        24719298,
        18228958,
        14760473,
        5079949,
        5080291,
        14763083,
        14767856,
        2994729,
        5080738,
        5080505,
        5080676,
        15640567,
        14760471,
    }:
        return "check against study or binding"
    if n in {17805888, 26023195}:
        return "check reported unit"
    return "search lead only"


def run(check):
    ids = sorted(r["key"] for r in read("scope.csv"))
    out = many("activity", ids, {"assay_type": "A"}, FIELDS, group=5)
    count = Counter(r["parent_molecule_chembl_id"] for r in out)
    if (
        len({r["activity_id"] for r in out}) != len(out)
        or len(out) != 7820
        or any(r["assay_type"] != "A" for r in out)
    ):
        raise ValueError("ADME catalogue")
    subset = [r for r in out if r["standard_type"] in TYPES]
    counts = Counter(r["parent_molecule_chembl_id"] for r in subset)
    docs = {
        d["document_chembl_id"]: d
        for d in many(
            "document", sorted({r["document_chembl_id"] for r in subset}), {}, group=13
        )
    }
    if (len(count), len(subset), len(counts), len(docs)) != (105, 145, 41, 64):
        raise ValueError("Release")
    rows = []
    for r in sorted(
        subset, key=lambda x: (x["parent_molecule_chembl_id"], x["activity_id"])
    ):
        d = docs[r["document_chembl_id"]]
        rows.append(
            {
                "key": r["parent_molecule_chembl_id"],
                "review": disposition(r),
                **{
                    k: r[k]
                    for k in FIELDS
                    if k
                    not in {
                        "parent_molecule_chembl_id",
                        "assay_description",
                        "assay_type",
                        "src_id",
                        "potential_duplicate",
                    }
                },
                "doi": d["doi"],
                "pubmed": d["pubmed_id"],
            }
        )
    save("activities.csv", rows, check)
    save(
        "search.csv",
        [{"key": k, "adme": count[k], "selected": counts[k]} for k in ids],
        check,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    C = a.directory
    C.mkdir(parents=True, exist_ok=True)
    if (
        not list(C.glob("activity_*.json"))
        and requests.get(base + "status.json", timeout=20).json()["chembl_db_version"]
        != "ChEMBL_37"
    ):
        raise ValueError("This check needs the release 37 archive")
    run(not a.write)
