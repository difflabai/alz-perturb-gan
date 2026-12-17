"""Retain historical decisions and show what depends on an uncertain exposure."""

import argparse
import itertools
import json
from collections import defaultdict

from forms import HERE, read, save
from measure import GAP, assessment, menu, readings, scale


def audit(meds):
    refs = read("parent_sources.csv")
    names = {x["name"] for x in refs}
    keys = {k for k, x in meds.items() if x["name"] in names}
    levels = readings(keys)
    checks = []
    for k in sorted(keys):
        x = meds[k]
        recs = [r for r in refs if r["name"] == x["name"]]
        for r in recs:
            flag = r["status"]
            row = {
                "key": k,
                "name": x["name"],
                "code": r["code"],
                "previous": x["result"],
                "earlier": x["free_peak_max_uM"],
                "review": flag,
            }
            exposure = scale(
                {**r, "unit": "ng/mL", "method": "peak" if r["low"] else "missing"}
            )
            row.update(exposure)
            for view in ("profile", "plates"):
                seq = levels[k, view]
                need = next((v for v, (h, l) in menu(seq, 0, 10) if l != ""), "")
                row[view + "_needed"] = need
                study = []
                if exposure["usable"]:
                    study = [
                        assessment(seq, a)
                        for v, a in menu(
                            seq, exposure["free_min"], exposure["free_max"]
                        )
                    ]
                row[view + "_pairs"] = sum(t["low"] != "" for t in study)
                row[view + "_choices"] = len(study)
                row[view + "_every"] = int(
                    bool(study) and all(t["low"] != "" for t in study)
                )
                row[view + "_gene"] = sum(t["gene"] == 1 for t in study)
                row[view + "_pg"] = sum(t["particle"] == 1 for t in study)
            checks.append(row)
    return checks


def count():
    meds = {r["key"]: r for r in read("../parent_levels/current.csv")}
    earlier = read("../what_changes/all.csv")
    order = json.loads(
        (HERE / "../../rounds/2026-12-15-products/picks.json").read_text()
    )
    if len(order) != 33 or any(len(set(x)) != 10 for x in order.values()):
        raise ValueError("changed lists")
    lists = {m: set(x) for m, x in order.items()}
    members = {k: "|".join(name for name, x in lists.items() if k in x) for k in meds}
    if any(r["top_tens"] != members[r["key"]] for r in earlier):
        raise ValueError("ranking order")
    links = defaultdict(list)
    for t in read("links.csv"):
        links[t["key"]].append(t)
    samples = defaultdict(list)
    for t in read("samples.csv"):
        samples[t["key"]].append(t)
    own = audit(meds)
    reviews = {x["key"]: x["review"] for x in own}
    windows = read("windows.csv")
    summary = []
    for k, m in meds.items():
        s = samples[k]
        pair = next(iter(s), {})
        product = pair.get("lab_key", "")
        d = {
            "key": k,
            "name": m["name"],
            "result": m["result"],
            "lists": members[k],
            "records": len(links[k]),
            "active": int(any(a["origin"] == "active" for a in links[k])),
            "related": int(any(a["match"] == "connectivity only" for a in links[k])),
            "review": reviews.get(k, ""),
            "product": pair.get("product", ""),
            "lab_key": product,
            "listed": pair.get("listed", ""),
            "product_result": meds.get(product, {}).get("result", ""),
            "summaries": len(s),
        }
        eligible = [r for r in s if int(r["usable"])]
        d["free_groups"] = len(eligible)
        for view in ("profile", "plates"):
            possible = [
                a
                for a in windows
                if a["view"] == view and a["lab_key"] == product and a["low"]
            ]
            d[view + "_options"] = len(possible)
            d[view + "_any_gene"] = sum(x["gene"] == "1" for x in possible)
            d[view + "_any_pg"] = sum(x["particle"] == "1" for x in possible)
            available = [t for t in eligible if t[view + "_complete"] == "1"]
            d[view + "_groups"] = len(available)
            d[view + "_every"] = int(bool(eligible) and len(available) == len(eligible))

        def both(t):
            return t["profile_complete"] == t["plates_complete"] == "1"

        confirmed = [x for x in eligible if both(x)]
        strict = [x for x in confirmed if x["plates_strict"] == "1"]
        d["two_views"] = len(confirmed)
        d["two_plates"] = len(strict)
        d["all_miss"] = int(
            bool(confirmed)
            and all(
                x[f] == "1"
                for x in confirmed
                for f in [
                    "profile_miss",
                    "profile_pg_miss",
                    "plates_miss",
                    "plates_pg_miss",
                ]
            )
        )
        d["all_repeat_miss"] = int(
            bool(strict)
            and all(
                x["plates_repeat_miss"] == x["plates_repeat_pg_miss"] == "1"
                for x in strict
            )
        )
        d["main_hold"] = int(m["result"] == "Fell short" and d["review"] == "identity")
        d["lower_hold"] = int(
            m["result"] == "Fell short" and d["review"] in {"identity", "lower"}
        )
        summary.append(d)
    return meds, lists, own, summary


def compare(meds, lists, drugs):
    before = {k for k, r in meds.items() if r["result"] != "Fell short"}
    rows = []
    for rule, held in [
        ("original", before),
        ("check identity", before | {x["key"] for x in drugs if x["main_hold"]}),
        (
            "also check lower estimates",
            before | {x["key"] for x in drugs if x["lower_hold"]},
        ),
    ]:
        for (n1, x), (n2, y) in itertools.combinations(lists.items(), 2):
            left = (x - y) & held
            right = (y - x) & held
            rows.append(
                {
                    "review": rule,
                    "first": n1,
                    "second": n2,
                    "unknown": len(left | right),
                    "first_max": len(left),
                    "second_max": len(right),
                    "could_differ": int(bool(left | right)),
                    "first_only": "|".join(sorted(left)),
                    "second_only": "|".join(sorted(right)),
                }
            )
    original = next(
        r
        for r in read("../what_changes/summary.csv")
        if r["assumption"] == "keep previous misses"
        and r["rule"] == "before"
        and r["reference"] == "all"
    )
    if len(rows) != 528 * 3 or int(original["ties"]) != sum(
        not x["could_differ"] for x in rows[:528]
    ):
        raise ValueError("different baseline")
    return rows


def run(verify):
    meds, lists, own, drugs = count()
    by_key = {r["key"]: r for r in drugs}
    save("checked.csv", own, verify)
    save("medicines.csv", drugs, verify)
    categories = {
        "All": set(meds),
        "Too little data": {k for k, x in meds.items() if x["result"] == GAP},
        "Any list": set.union(*lists.values()),
        **lists,
    }
    coverage = []
    for n, g in categories.items():
        s = [by_key[k] for k in g]
        metrics = {
            name: sum(bool(r[name]) for r in s)
            for name in [
                "records",
                "active",
                "related",
                "product",
                "free_groups",
                "profile_groups",
                "plates_groups",
                "two_views",
                "all_miss",
                "two_plates",
                "all_repeat_miss",
                "main_hold",
                "lower_hold",
            ]
        }
        metrics["outside"] = sum(bool(r["two_views"] and r["listed"] == "0") for r in s)
        coverage.append(dict(group=n, medicines=len(s), **metrics))
    save("coverage.csv", coverage, verify)
    scores = compare(meds, lists, drugs)
    save("comparisons.csv", scores, verify)
    print(coverage[0])
    print(
        "ties",
        [
            sum(1 - r["could_differ"] for r in scores[i : i + 528])
            for i in range(0, len(scores), 528)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
