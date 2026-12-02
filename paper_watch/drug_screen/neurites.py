"""Join three selected neurite-screen workbooks to measured tau outcomes by structure."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
import requests
from openpyxl import load_workbook

from structures import compound_properties, parent_structure

SOURCES = {
    2: (
        "cytotoxic",
        "abf3283096ffacbe67ab85e87fd1e7df74b58b00c38367cb8f6c3555ec627111",
    ),
    3: (
        "growth_promoting",
        "0daa7b25dd2b84b1f299f1516ca5f636e8d0e6de80cb01c24c7bbb27968cdafb",
    ),
    4: (
        "growth_inhibiting",
        "4fa0c2b3fdcd295889e464bd08d2d9124ba28f76ad8b22b9c4e4ae7138c38f95",
    ),
}


def assay_rows(source):
    entries = []
    for n, (effect, digest) in SOURCES.items():
        file = source / f"neurite-S{n}.xlsx"
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected supplementary Table S{n}")
        book = load_workbook(file, read_only=True, data_only=True)
        name = None
        for row in book.active.iter_rows(min_row=2, values_only=True):
            if row[0]:
                name = str(row[0]).strip()
            assert name and row[3] is not None
            entries.append((name, effect, str(row[3])))
        book.close()
    return pd.DataFrame(entries, columns=["external_name", "effect", "nominal_uM"])


def snapshot_from_cache(source, cache, output):
    cache.mkdir(exist_ok=True, parents=True)
    changes = str.maketrans(
        {"ß": "beta", "β": "beta", "α": "alpha", "–": "-", "−": "-"}
    )
    with requests.Session() as session, output.open("w", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(["external_name", "n_matches", "cid", "smiles"])
        for name in sorted(assay_rows(source).external_name.unique()):
            path = cache / (hashlib.sha256(name.encode()).hexdigest() + ".json")
            if not path.exists():
                records = compound_properties(session, name.translate(changes))
                path.write_text(
                    json.dumps(
                        {"name": name, "properties": records}, ensure_ascii=False
                    )
                )
            entry = json.loads(path.read_text())
            assert entry["name"] == name
            matches = entry["properties"]
            p = matches[0] if len(matches) == 1 else {}
            writer.writerow([name, len(matches), p.get("CID", ""), p.get("SMILES", "")])


def run(source, snapshot, output):
    rows = assay_rows(source)
    identity = pd.read_csv(snapshot, keep_default_na=False)
    anno = rows.merge(identity, on="external_name", validate="many_to_one")
    parents = {
        s: parent_structure(s)
        for s in anno.loc[anno.n_matches.eq(1), "smiles"].unique()
        if s
    }
    anno["parent"] = anno.smiles.map(parents)
    held = pd.read_csv(output / "held_out_predictions.csv", keep_default_na=False)
    merged = anno.loc[anno.parent.fillna("").ne("")].merge(
        held, on="parent", validate="many_to_one"
    )
    keep = [
        "external_name",
        "effect",
        "nominal_uM",
        "name",
        "cas",
        "parent",
        "hit",
        "network_selected",
        "neighbor_selected",
        "ridge_selected",
    ]
    merged[keep].drop_duplicates().to_csv(output / "neurite_overlap.csv", index=False)
    summary = {
        "external_names": int(anno.external_name.nunique()),
        "external_names_single_parent": int(
            anno.loc[anno.parent.fillna("").ne(""), "external_name"].nunique()
        ),
        "overlapping_parents": int(merged.parent.nunique()),
        "sets": {},
    }
    for name in (
        "all_mapped",
        "hit",
        "network_selected",
        "neighbor_selected",
        "ridge_selected",
    ):
        sub = merged if name == "all_mapped" else merged.loc[merged[name]]
        summary["sets"][name] = {
            "parents": int(sub.parent.nunique()),
            "by_effect": {
                effect: sorted(sub.loc[sub.effect == effect, "name"].unique().tolist())
                for effect, _ in SOURCES.values()
            },
        }
    (output / "neurites.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps({k: v for k, v in summary.items() if k != "sets"})
        + "\n"
        + json.dumps(summary["sets"]["hit"])
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--cache",
        type=Path,
        help="Rebuild the name snapshot from PubChem JSON responses",
    )
    a = p.parse_args()
    if a.cache:
        snapshot_from_cache(a.source, a.cache, a.snapshot)
    run(a.source, a.snapshot, a.output)
