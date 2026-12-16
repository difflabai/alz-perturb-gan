"""Compare trial availability on each original list. No inference of benefit."""

import argparse
import json
from collections import defaultdict

from screen import ROOT, emit, load


def names(s):
    return "|".join(sorted(s))


def build(check):
    f = load("frozen.csv")
    a = load("pairs.csv")
    earlier = {x["key"]: x for x in load("../other_trials/medicines.csv")}
    current = {x["key"]: x for x in load("../parent_levels/current.csv")}
    plans = {x["key"]: x["kept"] == "True" for x in load("../active_parent/plans.csv")}
    order = json.loads(
        (ROOT.parent / "rounds/2026-12-15-products/picks.json").read_text()
    )
    if (
        len(order) != 33
        or any(len(set(v)) != 10 for v in order.values())
        or current.keys() != earlier.keys()
    ):
        raise ValueError("panel changed")
    seen = defaultdict(lambda: defaultdict(set))
    for k, x in earlier.items():
        old = set((x["prior_ids"] + "|" + x["additional_ids"]).split("|")) - {""}
        seen[k]["earlier"].update(old)
    for x in f:
        seen[x["key"]]["titles"].add(x["trial"])
    for x in a:
        m = seen[x["key"]]
        n = x["trial"]
        if n in m["earlier"]:
            raise ValueError("already counted")
        m["reviewed"].add(n)
        if x["numeric"] == "1":
            m["matched"].add(n)
            if x["population"] != "other population":
                m["population"].add(n)
            if x["stage"] == "PRIMARY":
                m["primary"].add(n)
            if x["model"] == "CROSSOVER":
                m["crossover"].add(n)
            if x["population"] == "COPD, smoking in eligibility":
                m["smoking"].add(n)
    keys = [
        "earlier",
        "titles",
        "reviewed",
        "matched",
        "primary",
        "crossover",
        "population",
        "smoking",
        "first",
        "combined",
    ]
    drugs = []
    for k, x in current.items():
        m = seen[k]
        m["combined"] = m["earlier"] | m["matched"]
        if not m["earlier"]:
            m["first"] = m["matched"]
        drugs.append(
            dict(
                key=k,
                name=x["name"],
                lab=x["result"],
                plan=int(k in plans),
                kept=int(plans.get(k, False)),
                lists=names(o for o, v in order.items() if k in v),
                **{z: len(m[z]) for z in keys},
                **{z + "_ids": names(m[z]) for z in keys},
            )
        )
    emit("medicines.csv", drugs, check)
    sets = {
        "All": current,
        "Too little data": [x["key"] for x in drugs if x["lab"] == "Too little data"],
        "Plans": plans,
        "Kept": [k for k in plans if plans[k]],
        "Any list": [x["key"] for x in drugs if x["lists"]],
        **order,
    }
    result = []
    for name, ids in sets.items():
        look = [x for x in drugs if x["key"] in ids]
        if len(look) != len(ids):
            raise ValueError(name)

        def subset(z, look=look):
            return [x for x in look if x[z]]

        new_scope = [r["name"] for r in subset("first") if r["population"]]
        result.append(
            dict(
                group=name,
                n=len(ids),
                **{z: len(subset(z)) for z in keys},
                first_population=len(new_scope),
                first_names=names(x["name"] for x in subset("first")),
                first_population_names=names(new_scope),
                population_names=names(x["name"] for x in subset("population")),
            )
        )
    emit("coverage.csv", result, check)
    print(
        "all, incomplete, selected",
        [
            (v["earlier"], v["first"], v["combined"], v["first_population"])
            for v in (result[0], result[1], result[4])
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    build(not p.parse_args().write)
