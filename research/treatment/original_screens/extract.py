"""Preserve all original submitted fields for each recorded assay match."""

import argparse
import csv
import gzip
import json

from match import BASE, PANEL, STUDY, e


def read(folder, aid, rows):
    remaining = {(r["row"], r["sid"], r["cid"]): r for r in rows}
    if len(rows) != len(remaining):
        raise ValueError("duplicate tag")
    with gzip.open(folder / f"{aid}.csv.gz", "rt", encoding="utf8", newline="") as f:
        it = csv.reader(f)
        header = next(it)
        if header[:6] != [
            "PUBCHEM_RESULT_TAG",
            "PUBCHEM_SID",
            "PUBCHEM_CID",
            "PUBCHEM_EXT_DATASOURCE_SMILES",
            "PUBCHEM_ACTIVITY_OUTCOME",
            "PUBCHEM_ACTIVITY_SCORE",
        ]:
            raise ValueError("unexpected columns")
        data = []
        stats = {}
        for row in it:
            if not row or not row[0].isdigit():
                continue
            label = row[4]
            stats[label] = stats.get(label, 0) + 1
            ident = tuple(row[:3])
            if ident in remaining:
                m = remaining.pop(ident)
                if m["smiles"] != row[3] or len(row) != len(header):
                    raise ValueError("different submission")
                data.append(row[:3] + row[4:])
    if remaining:
        raise ValueError("not all materials recovered")
    return {"columns": header[:3] + header[4:], "records": data, "source_counts": stats}


def extract(folder, check):
    rows = e.rows(BASE / "materials.csv")
    info = {int(r["aid"]): r for r in e.rows(BASE / "files.csv")}
    result = {}
    for i in PANEL[STUDY]:
        if e.digest(folder / f"{i}.csv.gz") != info[i]["sha256"]:
            raise ValueError(i)
        entry = read(folder, i, [r for r in rows if int(r["aid"]) == i])
        if sum(entry["source_counts"].values()) != int(info[i]["rows"]):
            raise ValueError("rows")
        result[str(i)] = entry
    payload = json.dumps(
        result, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    e.store(BASE / "readings.json.gz", gzip.compress(payload, mtime=0), check)
    return result


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    extract(a.folder, not a.write)
