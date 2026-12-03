"""Refresh the compact PubChem evidence for non-unique or unresolved assay names."""

import csv
import re
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
# Strip explicit counterion or formulation suffixes only; leave ester names and stereodescriptors intact.
SUFFIX = re.compile(
    r"\s+(?:HYDROCHLORIDE|DIHYDROCHLORIDE|HYDROBROMIDE|HEMISULFATE|HYDROGEN TARTRATE|HCL|SULFATE|MESYLATE|CITRATE|PHOSPHATE|TRIHYDRATE|MONOHYDRATE|SODIUM|POTASSIUM|TARTRATE)$"
)


def variants(name):
    q = re.sub(r"\s*\(\s*\+\s*/\s*-\s*\)\s*$", "", name).strip()
    q = re.sub(r"\s*\([^)]* IS SHOWN\)\s*$", "", q)
    q = SUFFIX.sub("", q)
    return list(dict.fromkeys([name, q]))


def lookup(name):
    url = BASE + quote(name, safe="") + "/property/SMILES/JSON"
    for i in range(7):
        time.sleep(0.36 if i == 0 else min(2**i, 18))
        try:
            resp = requests.get(url, timeout=18)
            if (
                resp.status_code == 404
                and resp.json().get("Fault", {}).get("Code") == "PUGREST.NotFound"
            ):
                return []
            resp.raise_for_status()
            return resp.json()["PropertyTable"]["Properties"]
        except (requests.RequestException, ValueError, KeyError):
            if i == 6:
                raise


def main():
    ids = pd.read_csv(HERE.parent / "amyloid/identities.csv", keep_default_na=False)
    names = set(pd.read_csv(HERE.parent / "amyloid/primary.csv").screen_name)
    result = []
    for row in ids[ids.name.isin(names) & (ids.n_compounds != 1)].itertuples():
        for q in variants(row.name):
            if row.n_compounds == 0 and q == row.name:
                result.append([row.name, q, "source_snapshot_no_record", "", ""])
                continue
            members = lookup(q)
            if not members:
                result.append([row.name, q, "no_record", "", ""])
            for m in members:
                result.append([row.name, q, "found", m["CID"], m["SMILES"]])
    with (HERE / "alternative_identities.csv").open("w") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["screen_name", "query", "status", "cid", "smiles"])
        writer.writerows(result)


if __name__ == "__main__":
    main()
