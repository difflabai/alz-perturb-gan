"""Recheck the proposed growth-supported gene tests against each study group."""

import argparse
import math
from collections import defaultdict

from recheck import STUDY, binding, grouped, old, r, write


def assess():
    current, data = r.inputs()
    links = grouped([row for row in binding(current) if not row["issue"]])
    parents, totals = old.review()
    old_plans = r.index(r.read("active_parent/plans.csv"))
    proposed = old.focus.menu()
    if old_plans.keys() != proposed.keys():
        raise ValueError("plans")
    pool = defaultdict(list)
    for q in r.read("outside_growth/menu.csv.gz"):
        if old.focus.flag(q, "qualifies"):
            pool[q["key"]].append(q)
    _, samples = old.d.PANEL.load()
    grids = dict(old.d.groups())
    previous = r.index(r.read("outside_growth/next.csv"))
    outcomes = []
    checks = []
    for k, p in sorted(old_plans.items()):
        assert p["name"] == parents[k]["name"] == current[k]["name"]
        views = [data[w, k] for w in r.VIEWS]
        target = proposed[k]
        mode = p["support"] if p["support"] != "one lab" else ""
        original = old.frozen(target, pool[k], samples[k], grids, mode, previous[k])
        reference = totals[k]

        def revise(groups, plan=original, k=k, v=views, mode=mode):
            return old.revise(v, plan, pool[k], samples[k], grids, mode, groups)

        saved = revise(reference)
        if bool(saved) != bool(p["new_high"]):
            raise ValueError("first replay")
        if saved:
            for field in ("high", "low", "required"):
                assert math.isclose(
                    saved[field], float(p["new_" + field]), rel_tol=1e-12
                )
        tag = {
            "key": k,
            "name": p["name"],
            "support": p["support"],
            "previous_high": p["new_high"],
            "previous_low": p["new_low"],
            "previous_need": p["new_required"],
        }
        fixed = saved or original
        other = []
        for link in links[k]:
            for item in reference:
                lo, hi = item["total_min_uM"], item["total_max_uM"]
                if lo is None:
                    continue
                assert item["kind"] in {"estimated free", "total only"}
                a, b = lo * link["lo"], hi * link["hi"]
                group = {
                    "code": link["material"] + "-" + item["code"],
                    "kind": "alternative estimate",
                    "total_min_uM": lo,
                    "total_max_uM": hi,
                    "free_min_uM": a,
                    "free_max_uM": b,
                }
                other.append(group)
                _, tested = old.check(views, fixed, [group])
                checks.append(
                    dict(
                        **tag,
                        material=link["material"],
                        match=link["match"],
                        study_group=item["code"],
                        tested_high=fixed["high"],
                        tested_low=fixed["low"],
                        tested_need=fixed["required"],
                        total_low=lo,
                        total_high=hi,
                        **tested[0],
                    )
                )
        kind = (
            "No matching fraction"
            if not links[k]
            else "No applicable total"
            if not other
            else old.check(views, fixed, other)[0]
        )
        option = revise(reference + other) if other else None
        if other and saved and kind == old.ALL:
            assert option and (option["high"], option["low"]) == (
                saved["high"],
                saved["low"],
            )
        if not other:
            status = "Unchanged evidence"
        elif not saved:
            status = "Option under other estimate" if option else "Still missing"
        elif kind == old.ALL:
            status = "Kept"
        elif not option:
            status = "Set aside"
        elif (saved["high"], saved["low"]) != (option["high"], option["low"]):
            status = "Other levels"
        else:
            status = "Other growth data"
        outcomes.append(
            dict(
                **tag,
                measurements=len(other),
                materials=len(links[k]),
                comparable_groups=len({g["code"].split("-")[-1] for g in other}),
                lowest=min((g["free_min_uM"] for g in other), default=None),
                highest=max((g["free_max_uM"] for g in other), default=None),
                decision=kind,
                status=status,
                alternative_high=option["high"] if option else None,
                alternative_low=option["low"] if option else None,
                alternative_need=option["required"] if option else None,
                alternative_source=option["origin"] if option else None,
                alternative_plan=option["plan"] if option else None,
                alternative_screens=option["screens"] if option else None,
            )
        )
    return outcomes, checks


def run(check):
    values, details = assess()
    write("plans.csv", values, check)
    write("study_groups.csv", details, check)
    print(
        STUDY,
        len(values),
        len(details),
        [
            (z["name"], z["status"])
            for z in values
            if z["status"] not in ("Kept", "Still missing", "Unchanged evidence")
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
