"""Verify the exact package, application and dated US prescribing information."""

import argparse
import json
import time
from pathlib import Path

from registry import HERE, canonical, check, digest, read_csv, save_csv, session


def verify(row, label):
    x = label.get("openfda", {})
    check(row["label_set"] == label["set_id"], "Label mismatch")
    check(row["application"] in x.get("application_number", []), "Approval mismatch")
    check(row["package"] in x.get("package_ndc", []), "Package mismatch")
    check(
        "indications_and_usage" in label and "adverse_reactions" in label,
        "Insufficient label data",
    )


def fetch(cache, tables, *, download=True):
    cache.mkdir(exist_ok=True, parents=True)
    rows = []
    s = session() if download else None
    for row in read_csv(tables / "us.csv"):
        code = row["label_set"]
        path = cache / (code + ".json")
        url = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=" + code
        if not path.exists():
            check(s is not None, f"No local record for {code}")
            r = s.get(
                "https://api.fda.gov/drug/label.json",
                params={"search": f'set_id:"{code}"', "limit": "1"},
                timeout=(15, 70),
            )
            r.raise_for_status()
            path.write_bytes(canonical(r.json()["results"][0]))
            time.sleep(0.45)
        label = json.loads(path.read_bytes())
        verify(row, label)
        rows.append(
            {
                "id": row["id"],
                "updated": label["effective_time"],
                "version": label["version"],
                "boxed": int("boxed_warning" in label),
                "sha256": digest(label),
                "link": url,
            }
        )
        print(row["id"], label["effective_time"], flush=True)
    save_csv(tables / "labels.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--tables", type=Path, default=HERE / "tables")
    a = p.parse_args()
    fetch(a.cache, a.tables)
