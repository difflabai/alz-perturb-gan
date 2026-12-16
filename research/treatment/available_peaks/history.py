"""Trace a BRD ID back to older structure files without altering any assay score."""

import argparse
import csv
import gzip
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from identity import HASH, listed_wells, recalc
from roster import cohort, grouped, index, ordered, read, save

FILES = {
    "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz": "000171e8ce17cb00a3e80a907d97f0bc4218077eb4cb2ac03f4e0f9f4f2e5493",
    "GSE92742_Broad_LINCS_pert_info.txt.gz": "b1945b3fde51021865b12269929cc78ccf2665be27f53a4da9336e4ddcf4b42f",
}
DEPOT = "available_peaks/"


def verify(path, pin):
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("Unexpected source " + path.name)


def condensed():
    byid = grouped(read(DEPOT + "structures.csv.gz"), "pert_id")
    for id, rows in byid.items():
        for col in ("original", "posted", "parent", "calculated"):
            if len({x[col] for x in rows}) != 1:
                raise ValueError("Conflicting compound " + id)
    return {id: rows[0] for id, rows in byid.items()}


def batches():
    raw = listed_wells()
    counts = defaultdict(Counter)
    current, _ = cohort()
    for r in read("extended/signatures.csv.gz"):
        if r["key"] in current:
            counts[r["key"], r["pert_id"]]["profiles"] += 1
    for r in raw:
        if r["key"] not in current:
            raise ValueError("Unexpected well")
        c = counts[r["key"], r["pert_id"]]
        c["wells"] += 1
        c["passing"] += int(r["qc_pass"])
    return counts


def oldrows(folder, source):
    from rdkit import rdBase

    verify(source, HASH)
    cards = condensed()
    with source.open(encoding="utf-8", newline="") as fp:
        smiles = {
            r["pert_id"]: r["canonical_smiles"]
            for r in csv.DictReader(fp, delimiter="\t")
            if r["pert_id"] in cards
        }
    used = {id for k, id in batches()}
    for file, pin in FILES.items():
        path = folder / file
        verify(path, pin)
        with (
            gzip.open(path, "rt", encoding="utf-8", newline="") as fp,
            rdBase.BlockLogs(),
        ):
            for i, r in enumerate(csv.DictReader(fp, delimiter="\t"), 2):
                id = r["pert_id"]
                if r["pert_type"] != "trt_cp" or id not in cards:
                    continue
                fresh = cards[id]
                if (
                    id not in used
                    and fresh["posted"]
                    and fresh["posted"] == fresh["calculated"]
                ):
                    continue
                s = r["canonical_smiles"]
                raw, parent = recalc(s)
                delta = (
                    "unchanged"
                    if s == smiles[id]
                    else (
                        "backslashes lost"
                        if s.replace("\\", "") == smiles[id]
                        else "other"
                    )
                )
                yield {
                    "archive": file.split("_")[0],
                    "row": i,
                    "pert_id": id,
                    "delta": delta,
                    "posted": r["inchi_key"],
                    "calculated": raw,
                    "parent": parent,
                }


def status(new, earlier, expected):
    # Test the actual parent even when a salt forced the old lookup down its
    # recomputation path. A different complete form must remain separate.
    if new["original"] != expected:
        raise ValueError("Different enrollment")
    if (
        new["calculated"] == new["posted"]
        and new["parent"] == expected
        and new["posted"]
    ):
        return "consistent"
    if not earlier:
        return "missing cross-check"
    exact = all(
        t["delta"] == "backslashes lost"
        and t["calculated"] == t["posted"] == new["posted"]
        and t["parent"]
        for t in earlier
    )
    if not exact or len({t["parent"] for t in earlier}) != 1:
        return "unresolved fields"
    if earlier[0]["parent"] != expected:
        return "different form"
    return "supported by earlier structure"


def check():
    cards = condensed()
    prior = read(DEPOT + "historical.csv")
    index(prior, "pert_id", "archive")
    grouped_old = grouped(prior, "pert_id")
    cur, archive = cohort()
    keys = {archive[k]["inchikey"]: k for k in cur}
    for old in prior:
        id = old["pert_id"]
        if old["parent"] in keys and old["parent"] != cards[id]["original"]:
            raise ValueError("Possible new identity. Inspect before using " + id)
    for (key, id), counts in sorted(batches().items()):
        item = cur[key]
        t = cards[id]
        expected = archive[key]["inchikey"]
        older = grouped_old[id]
        decision = status(t, older, expected)
        yield {
            "key": key,
            "name": item["name"],
            "pert_id": id,
            "expected": expected,
            "posted": t["posted"],
            "calculated": t["calculated"],
            "parent": t["parent"],
            "checked_in": ordered(x["archive"] for x in older),
            "earlier_parent": ordered(x["parent"] for x in older),
            "decision": decision,
            "profiles": counts["profiles"],
            "wells": counts["wells"],
            "passing_wells": counts["passing"],
            "prior": item["result"],
        }


def exact(record):
    return record["decision"] in {"consistent", "supported by earlier structure"}


def effects(records):
    current, _ = cohort()
    prof = grouped(read("extended/signatures.csv.gz"))
    bykey = grouped(records)
    if set(current) != set(bykey):
        raise ValueError("Incomplete material audit")
    for k, row in sorted(current.items(), key=lambda item: item[1]["name"]):
        items = bykey[k]
        ids = {x["pert_id"] for x in items if exact(x)}
        remove = [x for x in items if not exact(x) and int(x["profiles"])]
        kept = {float(t["pert_dose"]) for t in prof[k] if t["pert_id"] in ids}
        mixed = kept & {
            float(t["pert_dose"]) for t in prof[k] if t["pert_id"] not in ids
        }
        lower = float(row["free_peak_min_uM"] or 0)
        enough = sorted(d for d in kept if d <= lower)
        # No frozen concentration is recalculated from a subset of its inputs.
        if remove and (enough or row["growth_for_follow_up"] != "0"):
            raise ValueError("Re-adjudicate the remaining evidence for " + k)
        reason = "material check" if remove else ""
        result = "Too little data" if remove else row["result"]
        yield {
            "name": row["name"],
            "key": k,
            "old": row["result"],
            "current": result,
            "changed": int(result != row["result"]),
            "review": reason,
            "set_aside": ordered(x["pert_id"] for x in remove),
            "set_aside_wells": ordered(
                x["pert_id"] for x in items if not exact(x) and int(x["passing_wells"])
            ),
            "historical_support": ordered(
                x["pert_id"]
                for x in items
                if x["decision"] == "supported by earlier structure"
            ),
            "profiles_removed": sum(int(x["profiles"]) for x in remove),
            "mixed_levels": len(mixed),
            "levels_unaffected": len(kept - mixed),
            "prior_in_range": row["levels_in_range"],
            "in_range_unaffected": len(set(enough) - mixed) if lower else "",
        }


def run(check_only):
    records = list(check())
    effects_all = list(effects(records))
    save("material.csv", records, check_only)
    save("adjustments.csv", effects_all, check_only)
    print(
        Counter(x["decision"] for x in records),
        Counter(x["current"] for x in effects_all),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source", type=Path)
    a.add_argument("--legacy", type=Path)
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    if bool(args.legacy) != bool(args.source):
        a.error("Use both inputs together")
    if args.legacy:
        save("historical.csv", list(oldrows(args.legacy, args.source)), args.check)
    run(args.check)
