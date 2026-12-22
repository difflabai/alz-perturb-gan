"""Audit patient counts and endpoints separately from the trial-level prediction test."""

import argparse
import json
from pathlib import Path

from iteration_scope import local_imports, require_local

with local_imports():
    import responder_data as paired
    from outside_join import risks
    from outside_search import rows, save, stamp, write
    from responder_fetch import frozen, study
    from responder_screen import HERE, OUT
require_local(paired)
SIDES = ("left", "right")


def contrast(a, b, c, d):
    if not all(float(x) == int(x) for x in (a, b, c, d)):
        raise ValueError("People require integer counts")
    return risks(int(a), int(b), int(c), int(d))


def people(r, a=None, b=None, source="registry"):
    # Never deduce an integer count from a percent.
    if a is None:
        a, b = r["left_people"], r["right_people"]
    n, m = r["left_response_n"], r["right_response_n"]
    ans = {
        "trial": r["trial"],
        "active": r["left"],
        "comparison": r["right"],
        "visit": r["visit"],
        "source": source,
        "a": a,
        "n": n,
        "c": b,
        "m": m,
        "active_pct": r["left_pct"],
        "comparison_pct": r["right_pct"],
        "reported_gap": r["y"],
    }
    if a != "":
        ci = contrast(a, n, b, m)
        for p, x, y in [
            (r["left_pct"], float(a), float(n)),
            (r["right_pct"], float(b), float(m)),
        ]:
            if abs(100 * x / y - float(p)) > 0.050001:
                raise ValueError("Check precision or group order")
    else:
        ci = dict.fromkeys(("difference", "difference_lower", "difference_upper"), "")
    return {**ans, **ci}


def group(n, side, index, flow_index=None, event_index=None, folder=OUT):
    # Only the first period of the flow table. Keep extensions separate.
    if flow_index is None:
        flow_index = [index]
    if event_index is None:
        event_index = index
    flow = [r for r in rows(folder / "flow.csv") if r["trial"] == n]
    flow = [
        r
        for r in flow
        if r["period"] == flow[0]["period"] and int(r["arm"][2:]) in flow_index
    ]

    def census(measure):
        s = [r for r in flow if r["measure"] == measure]
        if len(s) != len(flow_index) or len({r["arm"] for r in s}) != len(s):
            raise ValueError(n)
        return sum(int(r["people"]) for r in s)

    (ev,) = [
        r
        for r in rows(folder / "events.csv")
        if r["trial"] == n
        and int(r["arm"][2:]) == event_index
        and r["measure"] == "serious"
    ]
    a, b, c = census("STARTED"), census("NOT COMPLETED"), census("COMPLETED")
    if b + c != a or a <= 0:
        raise ValueError("Check participant flow")
    return {
        side + "_started": a,
        side + "_did_not_finish": b,
        side + "_period": flow[0]["period"],
        side + "_flow_name": " + ".join(
            r["title"] for r in flow if r["measure"] == "STARTED"
        ),
        side + "_event_name": ev["title"],
        side + "_event_time": ev.get("period", ""),
        side + "_serious": int(ev["people"]),
        side + "_safety_n": int(ev["n"]),
    }


def pair_ledger(r, ai, bi, **kwargs):
    d = {k: r[k] for k in ["trial", "left", "right", "visit"]}
    for side, j in zip(SIDES, (ai, bi), strict=True):
        d.update(group(r["trial"], side, j, **kwargs.get(side, {})))
    for label, num, den in [
        ("event", "serious", "safety_n"),
        ("exit", "did_not_finish", "started"),
    ]:
        d.update(
            {
                label + "_" + k: v
                for k, v in contrast(
                    *(d[s + "_" + f] for s in SIDES for f in (num, den))
                ).items()
            }
        )
    return d


def more(m, r, i, category, line=1, stat=None):
    record = paired.observation(m, {**r, "x_row": str(line)}, "x")
    # Registry analyses can be for a different row or comparator. Select and verify each explicitly.
    fields = [
        "paramType",
        "paramValue",
        "ciPctValue",
        "ciLowerLimit",
        "ciUpperLimit",
        "pValue",
        "statisticalMethod",
        "groupDescription",
    ]
    a = {}
    if stat:
        a = m["analyses"][stat - 1]
        if set(a["groupIds"]) != {m["groups"][int(r[k])]["id"] for k in SIDES}:
            raise ValueError("Wrong arms")
    return {
        "trial": r["trial"],
        "endpoint": category,
        "index": i,
        "line": line,
        "analysis": stat or "",
        **record,
        **{f: a.get(f, "") for f in fields},
    }


def sets(folder):
    frozen(folder)
    by = {r["trial"]: r for r in paired.reviewed()}
    for r in paired.locked():
        n = r["trial"]
        z = study(folder, n)["resultsSection"]["outcomeMeasuresModule"][
            "outcomeMeasures"
        ]
        yield n, by[n], z, r


# Secondary doses are shown separately and never used to enlarge the training set.
ALSO = {
    "NCT00423085": [1],
    "NCT00814801": [2],
    "NCT01453569": [1],
    "NCT00895895": [2, 3, 4],
    "NCT00818662": [1],
}
SCORES = [
    "best",
    "moderately_better",
    "slightly_better",
    "unchanged",
    "slightly_worse",
    "moderately_worse",
    "worst",
]


def categories(obs, r, den):
    g = {k: r[k] for k in ["trial", "left", "right", "visit"]}
    counts = []
    for s in SIDES:
        paired.global_scale(obs, s)
        b = [int(t[s + "_value"]) for t in obs]
        counts.append(b)
        g.update({s + "_" + name: x for name, x in zip(SCORES, b, strict=True)})
        g[s + "_n"] = sum(b)
        g[s + "_worse"] = sum(b[4:])
        if sum(b) > den[s + "_started"]:
            raise ValueError("Check randomized group")
    a, b = counts
    e, f = sum(a), sum(b)
    u, v = den["left_started"], den["right_started"]
    # A pair with identical categories contributes half. Lower category index is better.
    g["win_percent"] = (
        100 * sum(x * (sum(b[i + 1 :]) + b[i] / 2) for i, x in enumerate(a)) / (e * f)
    )
    for tag, cut in [("moderate", 2), ("better", 3), ("no_decline", 4)]:
        x, y = sum(a[:cut]), sum(b[:cut])
        g[tag + "_active"] = x
        g[tag + "_comparator"] = y
        g.update({tag + "_" + k: p for k, p in contrast(x, e, y, f).items()})
        g[tag + "_low_if_excluded"] = 100 * (x / u - (y + v - f) / v)
        g[tag + "_high_if_excluded"] = 100 * ((x + u - e) / u - y / v)
    if abs(g["better_difference"] - r["y"]) > 1e-8:
        raise ValueError("Cutpoint differs")
    return g


def extract(folder):
    tab, ledger, seven, clinical = [], [], [], []
    for n, spec, z, r in sets(folder):
        for j in [int(spec["left"]), *ALSO.get(n, [])]:
            c = {**spec, "left": str(j)}
            k = int(c["right"])
            entry, obs = paired.read_trial(z, c)
            main = j == int(spec["left"])
            if main and abs(float(r["y"]) - entry["y"]) > 1e-8:
                raise ValueError(n)
            d = pair_ledger(
                entry,
                0 if n == "NCT00814658" else j,
                1 if n == "NCT00814658" else k,
                right={"flow_index": [2, 3]} if n == "NCT00818662" else {},
            )
            tab.append(dict(people(entry), training_panel=main))
            ledger.append(d)
            seven.append(dict(categories(obs, entry, d), training_panel=main))

            # Preserve native units and signs. Never treat an endpoint level as a change.
            def add(i, label, line=1, stat=None, arm=None, c=c, n=n, measures=z):
                out = more(measures[i - 1], arm or c, i, label, line, stat)
                clinical.append(out)

            if n == "NCT00814658":
                add(8, "cognition at week 24", arm=dict(c, left="4", right="5"))
            elif n == "NCT01075763":
                add(5, "daily function at week 28", 2, 2)
            else:
                row = {"NCT00423085": 3, "NCT00895895": 2}.get(n, 1)
                stat = {"NCT00814801": j, "NCT00895895": j, "NCT00818662": j + 1}.get(n)
                unit = "week 24 score" if n == "NCT00895895" else "change"
                add(1, "cognition " + unit, row, stat)
                add(
                    2 if n in ("NCT00895895", "NCT00818662") else 3,
                    "daily function " + unit,
                    row,
                    stat,
                )
    return {
        "counts": tab,
        "comparison": ledger,
        "categories": seven,
        "outcomes": clinical,
    }


FILES = ["counts", "comparison", "outcomes", "categories"]


def manifest():
    return {
        p.relative_to(HERE).as_posix(): stamp(p)
        for p in [
            Path(__file__),
            HERE / "outside_join.py",
            HERE / "responder_people.py",
            OUT / "inputs.json",
            OUT / "events.csv",
            OUT / "flow.csv",
            *[OUT / (k + ".csv") for k in FILES],
        ]
    }


def locked():
    paired.locked()

    if json.loads((OUT / "checks.json").read_text()) != manifest():
        raise ValueError("Check outcomes")
    return {k: rows(OUT / (k + ".csv")) for k in FILES}


def run(folder, check):
    if not folder:
        if not check:
            raise ValueError("Supply archive or use --check")
        locked()
        return
    result = extract(folder)
    if set(result) != set(FILES):
        raise ValueError("Incomplete patient checks")
    for k, v in result.items():
        save(OUT / (k + ".csv"), v, check)
    write(
        OUT / "checks.json",
        (json.dumps(manifest(), indent=2, sort_keys=True) + "\n").encode(),
        check,
    )
    locked()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
