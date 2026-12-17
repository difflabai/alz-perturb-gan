"""Rebuild coverage from the fixed review set. The unit is a trial, never a paper."""

import argparse
import re
from collections import Counter

from registry import emit, read, replay

USE = {"function", "outcome", "symptom", "density"}
OTHER = {"outside", "mixture", "marker", "different", "uncertain", "missing", "partial"}
MODEL = {
    "ParticleGAN",
    "ParticleGAN repeat",
    "CellGemma generated",
    "CellGemma measured",
    "CellGemma drug",
}


def single(rows, field):
    a = {r[field]: r for r in rows}
    if len(a) != len(rows):
        raise ValueError(f"Duplicate {field}")
    return a


def classification(n, name, review):
    if n == "NCT00303277" and name == "atorvastatin":
        return "different"
    return review["classification"]


def wanted(r, bone):
    return (
        r["planned"] == "1"
        or r["unresolved_list_difference"] == "True"
        or (
            r["name"] != "donepezil" and bool(MODEL.intersection(r["lists"].split("|")))
        )
        or r["name"] in {"bisoprolol", "metoprolol", "carvedilol", "atenolol"}
        or (
            bone
            and r["name"]
            in {
                "melatonin",
                "gliclazide",
                "levothyroxine",
                "valsartan",
                "raltegravir",
                "emtricitabine",
            }
        )
    )


def summarize(check=False):
    matches = read("matches.csv")
    drugs = single(read("../active_comparisons/medicines.csv"), "key")
    diff = single(read("differences.csv"), "key")
    if diff.keys() - drugs.keys():
        raise ValueError("Unknown list difference")
    review = read("review_set.csv")
    bone = read("../common_levels/measurements.csv")[0]["study"] == "osteo"
    expected = [{f: str(r[f]) for f in review[0]} for r in matches if wanted(r, bone)]
    if expected != review:
        raise ValueError("Review set changed")
    why = single(read("adjudication.csv"), "trial")
    if set(why) != {r["trial"] for r in review}:
        raise ValueError("Review incomplete")
    if set(why) & {r["trial"] for r in read("../active_comparisons/trials.csv")}:
        raise ValueError("Repeated trial")
    links = read("links.csv")
    papers = {(r["trial"], r["url"]) for r in links}
    trials = []
    for n, t in sorted(why.items()):
        cls = t["classification"]
        m = [r for r in matches if r["trial"] == n and wanted(r, bone)]
        sources = set(t["sources"].split("|")) - {""}
        if cls not in USE | OTHER or (cls in USE and not sources):
            raise ValueError(n)
        if any(not re.match(r"^https://", s) for s in sources):
            raise ValueError(n)
        md = m[0]
        trials.append(
            dict(
                trial=n,
                used=int(cls in USE),
                medicines="|".join(
                    r["name"]
                    for r in m
                    if classification(n, r["name"], t) != "different"
                )
                or "No confirmed ingredient",
                **{k: v for k, v in t.items() if k != "trial"},
                registry_n=md["registry_n"],
                mask=md["mask"],
                design=md["design"],
                registry="https://clinicaltrials.gov/study/" + n,
                any_article=int(any(x == n for x, _ in papers)),
                source_linked=int(any((n, s) in papers for s in sources)),
            )
        )
    audit = []
    for k, r in drugs.items():
        m = [x for x in matches if x["key"] == k]
        rr = {
            x["trial"]: classification(x["trial"], r["name"], why[x["trial"]])
            for x in m
            if wanted(x, bone)
        }
        count = Counter(rr.values())
        ids = sorted(n for n, c in rr.items() if c in USE)
        old = int(r["earlier"]) + int(r["reviewed"])
        audit.append(
            dict(
                key=k,
                name=r["name"],
                lab=r["lab"],
                lists=r["lists"],
                planned=r["kept_plans"],
                unresolved_list_difference=int(k in diff),
                prior_main=old,
                prior_including_narrow=int(r["earlier_with_narrow_domains"])
                + int(r["reviewed"]),
                name_matches=len(m),
                reviewed=len(rr),
                usable=len(ids),
                first_main=int(bool(ids) and old == 0),
                **{c: count[c] for c in sorted(USE)},
                trial_ids="|".join(ids),
                decisions="|".join(n + "=" + c for n, c in sorted(rr.items())),
            )
        )
    emit("trials.csv", trials, check)
    emit("medicines.csv", audit, check)
    lists = []
    for l in sorted(MODEL | {"ALL", "PLANNED", "DISPUTED"}):
        a = [
            r
            for r in audit
            if l == "ALL"
            or l in r["lists"].split("|")
            or (l == "PLANNED" and int(r["planned"]))
            or (l == "DISPUTED" and r["unresolved_list_difference"])
        ]
        first = [r for r in a if r["first_main"]]
        b = [r for r in a if r["usable"]]
        lists.append(
            {
                "group": l,
                "medicines": len(a),
                "prior_main": sum(bool(r["prior_main"]) for r in a),
                "name_match": sum(bool(r["name_matches"]) for r in a),
                "reviewed": sum(bool(r["reviewed"]) for r in a),
                "comparison": len(b),
                "first_main": len(first),
                "after_main": sum(bool(r["prior_main"] or r["usable"]) for r in a),
                "usable_names": "|".join(sorted(r["name"] for r in b)),
                "first_names": "|".join(sorted(r["name"] for r in first)),
            }
        )
    emit("coverage.csv", lists, check)
    print(
        len(trials),
        "records",
        sum(t["used"] for t in trials),
        "usable",
        sum(t["used"] * (1 - t["source_linked"]) for t in trials),
        "manual links",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    opt = p.parse_args()
    replay(opt.check)
    summarize(opt.check)
