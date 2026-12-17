"""Count distinct additional comparisons. One row per medicine irrespective of repetitions."""

import argparse
import json
import re
from collections import defaultdict

from contrast import DOMAIN, NARROW, ORDER, PROXY, SAFETY, SKIP, TIER
from scan import ROOT, norm, read, save, setup


def joined(ids):
    return "|".join(sorted(ids))


def visit(q):
    txt = norm(q["label"])
    if re.search(r"\b(?:early withdrawal|unscheduled|premature)\b", txt):
        return -1
    if re.search(
        r"\b(?:eos|eot|eo[ts]|follow up|final|end of treatment|end of study|completion)\b",
        txt,
    ):
        return 1e6
    if q["trial"] == "NCT03040011":
        return int(q["idx"]) * 7
    matches = re.findall(
        r"\b(?:day|week|visit|hour|month|c|wk|cycle|at) ?(\d+)|\b(\d+) (?:day|weeks?|hours?|months?|minutes?|min)\b",
        txt,
    )
    # In these two studies a single endpoint spans minutes to hours.
    if q["trial"] == "NCT01699685" and len(matches) > 1:
        return int(matches[1][1]) * (1 if "min" in txt else 60)
    if matches:
        num = next((x for x in matches[0] if x), 0)
        return int(num)
    return 0


def choice(q):
    i = int(q["idx"])
    if q["trial"] == "NCT03040011" and 11 <= i <= 14:
        i = 11
    return (
        TIER[q["level"]],
        ORDER[q["kind"]],
        i,
        int(q["treated"]),
        int(q["control"]),
        -visit(q),
        int(q["class_index"]),
        int(q["category_index"]),
    )


def collect():
    pairs = read("frozen.csv")
    ledger = []
    levels = defaultdict(lambda: defaultdict(set))
    by_study = defaultdict(list)
    for r in read("row_pairs.csv.gz"):
        a = pairs[int(r["pair"]) - 1]
        if any(r[k] != a[k] for k in ["trial", "key", "idx", "name"]):
            raise ValueError(r["trial"])
        q = dict(**a, **{k: v for k, v in r.items() if k not in a})
        if q["level"] != SKIP:
            by_study[q["key"], q["trial"]].append(q)
            levels[q["key"]][q["level"]].add(r["trial"])
    for values in by_study.values():
        best = min(values, key=choice)
        if best["level"] in [NARROW, DOMAIN]:
            if best["better"] == "check definition":
                raise ValueError(best["trial"])
            ledger.append(
                {
                    **best,
                    "link": "https://clinicaltrials.gov/study/"
                    + best["trial"]
                    + "?tab=results",
                }
            )
    return levels, ledger


def compare(verify):
    d = setup()[0]
    meds = read("../paired_trials/medicines.csv")
    order = json.loads(
        (ROOT.parent.parent / "rounds/2026-12-15-products/picks.json").read_text()
    )
    if len(order) != 33 or any(len(set(a)) != 10 for a in order.values()):
        raise ValueError("frozen rankings changed")
    check = {r["key"] for r in read("frozen.csv")}
    levels, ledger = collect()
    drugs = []
    look = {x["key"]: x for x in meds}
    for x in meds:
        k = x["key"]
        older = set(x["combined_ids"].split("|")) - {""}
        if int(x["combined"]) != len(older):
            raise ValueError(k)
        g = levels[k]
        primary = g[NARROW]
        wider = primary | g[DOMAIN]
        record = {
            "key": k,
            "name": x["name"],
            "lab": x["lab"],
            "plan": int(x["plan"]),
            "kept": int(x["kept"]),
            "lists": x["lists"],
            "reviewed": int(k in check),
        }
        rows = {
            "before": older,
            "direct": primary,
            "broader": wider,
            "proxy": g[PROXY],
            "safety": g[SAFETY],
            "added_direct": primary - older,
            "added_broader": wider - older,
            "after": older | primary,
            "including_domains": older | wider,
        }
        for field, ids in rows.items():
            record[field] = len(ids)
            record[field + "_ids"] = joined(ids)
        record["first_direct"] = int(not older and bool(primary))
        record["first_domain_only"] = int(not older and not primary and bool(wider))
        drugs.append(record)
    selected = sorted(
        (
            {
                **r,
                "first_for_medicine": int(look[r["key"]]["combined"] == "0"),
                "lab": look[r["key"]]["lab"],
                "lists": look[r["key"]]["lists"],
            }
            for r in ledger
        ),
        key=lambda r: (r["name"], r["trial"]),
    )
    save("studies.csv", selected, verify)
    save("medicines.csv", drugs, verify)
    batches = {
        "All": list(look),
        "Too little data": [x["key"] for x in drugs if x["lab"] == "Too little data"],
        "Kept": [x["key"] for x in drugs if x["kept"]],
        "Any list": [x["key"] for x in drugs if x["lists"]],
        **order,
    }
    results = []
    for name, keys in batches.items():
        group = [x for x in drugs if x["key"] in keys]
        if len(keys) != len(group):
            raise ValueError(name)
        results.append(
            dict(
                group=name,
                medicines=len(group),
                **{
                    k: sum(int(bool(x[k])) for x in group)
                    for k in [
                        "reviewed",
                        "direct",
                        "broader",
                        "proxy",
                        "safety",
                        "before",
                        "first_direct",
                        "first_domain_only",
                        "after",
                        "including_domains",
                    ]
                },
                first_direct_names=joined(
                    x["name"] for x in group if x["first_direct"]
                ),
                first_domain_names=joined(
                    x["name"] for x in group if x["first_domain_only"]
                ),
            )
        )
    save("coverage.csv", results, verify)
    print(
        d,
        len(ledger),
        [(r["before"], r["after"], r["including_domains"]) for r in results[:4]],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    compare(not p.parse_args().write)
