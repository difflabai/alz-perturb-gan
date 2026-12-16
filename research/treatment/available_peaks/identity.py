"""Check structure identity without imputing stereochemistry from a name."""

import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

from roster import cohort, grouped, index, ordered, positive, read, save

HASH = "a71fca6de41dcc46a5063858be7e04155f3c09832c8b3fb35814f03db8d9fdff"


def normal(x):
    return re.sub("[^a-z0-9]+", " ", x.lower()).strip()


def recalc(smiles):
    # Same rule as the original lung catalogue.py. Return the full source
    # structure key separately to check for a conflict in the drug record.
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    m = Chem.MolFromSmiles(smiles)
    if m is None or not m.GetNumAtoms():
        return "", ""
    raw = Chem.MolToInchiKey(m)
    pieces = Chem.GetMolFrags(m, asMols=True)
    if len(pieces) > 1:
        large = [
            p for p in pieces if sum(a.GetAtomicNum() == 6 for a in p.GetAtoms()) >= 4
        ]
        if len(large) != 1:
            return raw, ""
        m = large[0]
    clean = rdMolStandardize.Uncharger().uncharge(m)
    return raw, Chem.MolToInchiKey(clean)


def listed_wells():
    return [
        r for r in read("individual_wells/well_scores.csv.gz") if r["role"] == "listed"
    ]


def recompute(src):
    from rdkit import rdBase

    if hashlib.sha256(src.read_bytes()).hexdigest() != HASH:
        raise ValueError("Different compound archive")
    ids = {
        r["pert_id"]
        for kind in ["signatures", "excluded"]
        for r in read("extended/" + kind + ".csv.gz")
    }
    ids.update(row["pert_id"] for row in listed_wells())
    with src.open(encoding="utf8", newline="") as fp, rdBase.BlockLogs():
        for num, r in enumerate(csv.DictReader(fp, delimiter="\t"), start=2):
            if r["pert_id"] not in ids:
                continue
            s = r["canonical_smiles"]
            raw, parent = recalc(s)
            reported = r["inchi_key"]
            original = parent if (not reported or re.search(r"[.+\-]", s)) else reported
            yield {
                "row": num,
                "pert_id": r["pert_id"],
                "cmap_name": r["cmap_name"],
                "alias": r["compound_aliases"],
                "posted": reported,
                "calculated": raw,
                "parent": parent,
                "original": original,
            }


def reason(candidate, correct):
    if not candidate:
        return "missing structure"
    if candidate == correct:
        return "full key"
    if candidate.split("-")[0] != correct.split("-")[0]:
        return "different connectivity"
    if candidate.split("-")[1] == "UHFFFAOYSA":
        return "unspecified form"
    if correct.split("-")[1] == "UHFFFAOYSA":
        return "reference unspecified"
    return "other full key"


def check_ids():
    current, archive = cohort()
    structures = grouped(read("available_peaks/structures.csv.gz"), "pert_id")
    profiles = read("extended/signatures.csv.gz")
    omitted = read("extended/excluded.csv.gz")
    if len(index(profiles + omitted, "sig_id")) != len(profiles) + len(omitted):
        raise ValueError("Missing ID")
    sigs = grouped(profiles + omitted, "pert_id")
    if sigs.keys() | {r["pert_id"] for r in listed_wells()} != structures.keys():
        raise ValueError("Source ID mismatch")
    bykey = {archive[k]["inchikey"]: k for k in current}
    text = defaultdict(set)
    same = defaultdict(set)
    fragments = defaultdict(set)
    for k, r in current.items():
        text[normal(r["name"])].add(k)
        same[r["name"]].add(k)
        fragments[archive[k]["inchikey"][:14]].add(k)
    terms = defaultdict(set)
    for alias in read("other_trials/aliases.csv"):
        terms[alias["term"]].add(alias["key"])
    stats = Counter()
    links = []
    affected = []
    for id in sorted(sigs):
        rows = sigs[id]
        head = rows[0]
        src = structures[id]
        deposited = {r["original"] for r in src}
        computed = {r["parent"] for r in src}
        conflicts = any(r["posted"] and r["posted"] != r["calculated"] for r in src)
        original = {r.get("inchikey", "") for r in rows}
        known = bool(head.get("inchikey"))
        if len(original) != 1 or (known and original != deposited):
            raise ValueError((id, original, deposited))
        if (
            not known
            and len(deposited) == 1
            and re.fullmatch("[A-Z]{14}-[A-Z]{10}-[A-Z]", next(iter(deposited)))
        ):
            raise ValueError("Previous exclusion unexplained " + id)
        origin = head.get("key", "")
        name = head.get("name", "")
        acceptable = known and not conflicts and original == computed
        eligible = origin in current
        stats["included" if known else "excluded"] += 1
        if eligible:
            stats["listed"] += 1
        if conflicts:
            stats["key_conflict"] += 1
        if not acceptable and eligible:
            affected.append((id, origin, ordered(computed), len(rows), conflicts))
        options = defaultdict(set)
        if name:
            for k in same[name]:
                options[k].add("name")
        for s in src:
            for label in [name, s["cmap_name"], s["alias"]]:
                if not label:
                    continue
                w = normal(label)
                if not w:
                    continue
                for k in text[w]:
                    options[k].add("normalized name")
                for k in terms[w]:
                    options[k].add("alias")
            for candidate in [s["parent"], s["original"]]:
                if candidate in bykey:
                    options[bykey[candidate]].add("full key")
                for k in fragments[candidate[:14]]:
                    options[k].add("connectivity")
        for k, signals in sorted(options.items()):
            if k == origin and acceptable:
                continue
            r = current[k]
            real = archive[k]["inchikey"]
            if eligible and origin == k:
                action = "audit current"
            elif (
                not eligible
                and not conflicts
                and computed == {real}
                and deposited == {real}
            ):
                raise ValueError("Full parent requires separate recovery " + id)
            else:
                action = "do not add"
            for d in sorted({positive(t["pert_dose"]) for t in rows}):
                links.append(
                    {
                        "key": k,
                        "name": r["name"],
                        "prior": r["result"],
                        "gap": r["gap"],
                        "expected": real,
                        "found_by": ordered(signals),
                        "found_key": origin,
                        "found_name": name,
                        "pert_id": id,
                        "found_structure": ordered(original),
                        "recomputed": ordered(computed),
                        "relation": ordered(reason(value, real) for value in computed),
                        "conflicting_fields": int(conflicts),
                        "signatures": sum(float(t["pert_dose"]) == d for t in rows),
                        "level": d,
                        "action": action,
                    }
                )
    print(stats, len(links), "rows", len(affected), "audit")
    return links


def false_coverage(links):
    current, _ = cohort()
    original = grouped(read("extended/concentrations.csv.gz"))
    keyed = grouped(links)
    for k, r in sorted(current.items(), key=lambda z: z[1]["name"]):
        lo = float(r["free_peak_min_uM"] or 0)
        old = {float(x["pert_dose"]) for x in original[k]}
        first = {d for d in old if d <= lo}

        def pair(xs):
            return int(bool(xs) and min(xs) * 2 <= max(xs))

        rec = {
            "key": k,
            "name": r["name"],
            "prior": r["result"],
            "earlier_levels": len(old),
            "lower_peak": r["free_peak_min_uM"],
            "old_in_range": len(first),
            "old_pair": pair(first),
        }
        for mode in ["name", "connectivity", "all"]:
            extras = [
                x
                for x in keyed[k]
                if x["action"] == "do not add"
                and (mode == "all" or mode in x["found_by"].split("|"))
            ]
            levels = {x["level"] for x in extras} - old
            kept = {d for d in levels if d <= lo}
            rec.update(
                {
                    mode + "_ids": len({x["pert_id"] for x in extras}),
                    mode + "_extra": len(levels),
                    mode + "_in_range": len(kept),
                    mode + "_new_pair": pair(first | kept) - pair(first),
                }
            )
        yield rec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="LINCS 2020 compoundinfo_beta.txt")
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    if a.source:
        save("structures.csv.gz", list(recompute(a.source)), a.check)
    links = check_ids()
    save("identity_checks.csv", links, a.check)
    save("false_coverage.csv", list(false_coverage(links)), a.check)
