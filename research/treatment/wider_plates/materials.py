"""Verify the full parent of every additional material, including rare lots."""

import argparse
import csv
import gzip
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "available_peaks"))
import history
import identity as ref
import roster as r


def current(ids, compound):
    from rdkit import rdBase

    history.verify(compound, ref.HASH)
    cards = {}
    fields = {}
    with compound.open(encoding="utf-8", newline="") as fp, rdBase.BlockLogs():
        for i, x in enumerate(csv.DictReader(fp, delimiter="\t"), 2):
            id = x["pert_id"]
            if id not in ids:
                continue
            s = x["canonical_smiles"]
            raw, parent = ref.recalc(s)
            posted = x["inchi_key"]
            prior = parent if not posted or re.search(r"[.+\-]", s) else posted
            if prior != ids[id]:
                raise ValueError("different key")
            item = {
                "posted": posted,
                "calculated": raw,
                "parent": parent,
                "original": prior,
            }
            if id in cards and cards[id] != item:
                raise ValueError("different card")
            cards[id] = item
            fields[id] = s
    if set(ids) != set(cards):
        raise ValueError("Missing material")
    return cards, fields


def older(cards, fields, folder):
    from rdkit import rdBase

    prior = defaultdict(list)
    for filename, pin in history.FILES.items():
        path = folder / filename
        history.verify(path, pin)
        with (
            gzip.open(path, "rt", encoding="utf-8", newline="") as fp,
            rdBase.BlockLogs(),
        ):
            for i, x in enumerate(csv.DictReader(fp, delimiter="\t"), 2):
                id = x["pert_id"]
                if (
                    x["pert_type"] != "trt_cp"
                    or id not in cards
                    or history.status(cards[id], [], cards[id]["original"])
                    == "consistent"
                ):
                    continue
                s = x["canonical_smiles"]
                raw, parent = ref.recalc(s)
                delta = (
                    "unchanged"
                    if s == fields[id]
                    else (
                        "backslashes lost"
                        if s.replace("\\", "") == fields[id]
                        else "other"
                    )
                )
                prior[id].append(
                    {
                        "archive": filename.split("_")[0],
                        "row": i,
                        "pert_id": id,
                        "delta": delta,
                        "posted": x["inchi_key"],
                        "calculated": raw,
                        "parent": parent,
                    }
                )
    return prior


def records(source, folder, check):
    data = {
        x["key"]: x
        for x in r.read("extended/enrolled.csv")
        if x["group"] in {"history", "other"}
    }
    wells = r.read(HERE / "wells.csv.gz")
    match = r.grouped(wells, "pert_id")
    if {x["key"] for x in wells} != set(data):
        raise ValueError("Missed drug")
    ids = {}
    for id, group in match.items():
        keys = {w["key"] for w in group}
        if len(keys) != 1:
            raise ValueError("ambiguous id")
        ids[id] = data[next(iter(keys))]["inchikey"]
    cards, fields = current(ids, source)
    prior = older(cards, fields, folder)
    audit = []
    for id in sorted(match):
        group = match[id]
        k = group[0]["key"]
        verdict = history.status(cards[id], prior[id], ids[id])
        audit.append(
            {
                "key": k,
                "name": data[k]["name"],
                "pert_id": id,
                **cards[id],
                "decision": verdict,
                "detections": len(group),
                "passing": sum(int(x["qc_pass"]) for x in group),
                "accepted": sum(int(x["accepted_profile"]) for x in group),
                "old_parents": r.ordered(x["parent"] for x in prior[id]),
            }
        )
    r.save(HERE / "materials.csv.gz", audit, check)
    r.save(HERE / "history.csv", [x for id in sorted(prior) for x in prior[id]], check)
    print(
        r.STUDY,
        len(audit),
        len(prior),
        sum(
            x["decision"] not in {"consistent", "supported by earlier structure"}
            for x in audit
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("compound", type=Path)
    p.add_argument("legacy", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    records(args.compound, args.legacy, args.check)
