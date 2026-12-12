"""Fetch the public ChEMBL 37 human EPHX2 assay slice and the fixed reference identities."""

import argparse
import json
import time
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://www.ebi.ac.uk/chembl/api/data/"
TARGET = "CHEMBL2409"
PARENTS = ["EC5026", "GSK2256294", "AR9281", "TPPU"]
FIELDS = "activity_id,assay_chembl_id,assay_description,assay_type,assay_variant_accession,bao_label,canonical_smiles,document_chembl_id,document_year,molecule_chembl_id,standard_relation,standard_type,standard_units,standard_value,potential_duplicate,data_validity_comment,target_chembl_id"


def collect(root):
    s = requests.Session()
    s.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=3, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504]
            )
        ),
    )
    folder = root / "epids"
    folder.mkdir(parents=True, exist_ok=True)
    for n in PARENTS:
        path = folder / (n + ".json")
        if not path.exists():
            url = (
                "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
                + quote(n, safe="")
                + "/property/IsomericSMILES,InChIKey,Title,MolecularWeight,MolecularFormula/JSON"
            )
            r = s.get(url, timeout=35)
            r.raise_for_status()
            path.write_text(r.text)
            time.sleep(0.4)
    i = 0
    ids = set()
    while True:
        f = folder / f"activity_{i:06d}.json"
        if not f.exists():
            r = s.get(
                BASE + "activity.json",
                params={
                    "target_chembl_id": TARGET,
                    "standard_type": "IC50",
                    "standard_units": "nM",
                    "assay_type": "B",
                    "only": FIELDS,
                    "order_by": "activity_id",
                    "limit": 1000,
                    "offset": i,
                },
                timeout=(15, 80),
            )
            r.raise_for_status()
            f.write_text(r.text)
            time.sleep(0.5)
        obj = json.loads(f.read_bytes())
        a = obj["activities"]
        assert a and all(r["target_chembl_id"] == TARGET for r in a)
        ids.update(r["activity_id"] for r in a)
        i += len(a)
        assert len(ids) == i
        print(i, obj["page_meta"]["total_count"], flush=True)
        if i >= obj["page_meta"]["total_count"]:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    collect(p.parse_args().folder)
