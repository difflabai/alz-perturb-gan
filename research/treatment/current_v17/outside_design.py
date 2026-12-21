"""Audit selected randomized arms in pinned aggregate tables. Build the input first."""

import argparse
import json
from math import isfinite
from pathlib import Path

from outside_fetch import frozen, study
from outside_search import HERE, OUT, SCREEN, rows, save, stamp, write

REVIEW = OUT / "review.csv"
QUERY = OUT / "query.csv"
INDEX = OUT / "inputs.json"
FEATURES = OUT / "predictors.csv"
TRAIN = HERE / "linked" / "pairs.csv"
META = ["trial", "drug", "visit", "endpoint", "known", "head_to_head", "final"]


def reviewed():
    v = rows(REVIEW)
    if [r["trial"] for r in v] != [r["trial"] for r in rows(SCREEN)] or len(
        {r["trial"] for r in v}
    ) != len(v):
        raise ValueError("One decision per screened trial")
    if not all(
        r["note"] and r["role"] in ("omit", "primary", "descriptive") for r in v
    ):
        raise ValueError("Missing decision")
    return [r for r in v if r["role"] == "primary"]


def items(r, k):
    t = r[k]
    return t.split("|") if t else []


def splits():
    train = rows(TRAIN)
    names = {r["drug"] for r in train}
    keys = {r["trial"] for r in train}
    good = reviewed()
    for r in good:
        excluded = items(r, "exclude")
        if (
            r["trial"] in keys
            or not set(excluded) <= names
            or len(names - set(excluded)) < 8
            or not r["drug"]
            or not r["visit"]
        ):
            raise ValueError(
                "Training overlap, unknown exclusion or too few treatments"
            )
        if r["drug"] in names and r["drug"] not in excluded:
            raise ValueError("Missed exact drug")
        if not all(r[k] in ("0", "1") for k in ("known", "head_to_head", "final")):
            raise ValueError("Bad switch")
        if any(not r[x + "_index"] for x in ("x", "y")):
            raise ValueError("Incomplete choice")
        yield r, "|".join(sorted(excluded)) or "all"


def number(z):
    v = float(z)
    if not isfinite(v):
        raise ValueError("Not finite")
    return v


def selected(m, r, k):
    pair = list(map(int, items(r, k + "_arms") or [r["left"], r["right"]]))
    if len(set(pair)) != 2 or len(pair) != 2 or min(pair) < 0:
        raise ValueError("Active and comparator required")
    groups = [m["groups"][p] for p in pair]
    u = int(r[k + "_row"])
    terms = [(c, d) for c in m["classes"] for d in c.get("categories", [])]
    if u < 1:
        raise ValueError("One-based row")
    c, d = terms[u - 1]
    ns = items(r, k + "_n")
    counts = next(
        a["counts"]
        for a in d.get("denoms") or c.get("denoms") or m["denoms"]
        if a["units"].lower().startswith(("participant", "subject", "patient"))
    )
    res = {
        "name": m["title"],
        "time": m.get("timeFrame", ""),
        "row": c.get("title", "") + " " + d.get("title", ""),
        "statistic": m["paramType"],
        "dispersion": m.get("dispersionType", ""),
        "unit": m["unitOfMeasure"],
    }
    for i, group in enumerate(groups):
        gid = group["id"]
        [obs] = [b for b in d["measurements"] if b["groupId"] == gid]
        n = (
            ns[i]
            if ns
            else next(row["value"] for row in counts if row["groupId"] == gid)
        )
        if int(n) < 1 or (ns and len(ns) != 2):
            raise ValueError("No participants")
        name = ("left", "right")[i]
        res[name] = group["title"]
        res[name + "_n"] = int(n)
        res[name + "_value"] = number(obs["value"])
        for f in ["spread", "lowerLimit", "upperLimit"]:
            res[name + "_" + f] = obs.get(f, "")
    res["change"] = res["left_value"] - res["right_value"]
    idx = int(r[k + "_effect"])
    extra = {}
    if idx:
        extra = m["analyses"][abs(idx) - 1]
        if sorted(extra["groupIds"]) != sorted(e["id"] for e in groups):
            raise ValueError("Contrast does not compare selected arms")
        res["change"] = number(extra["paramValue"]) * (1 if idx > 0 else -1)
    res["analysis"] = extra.get("paramType", "")
    res["ci"] = extra.get("ciPctValue", "")
    res["lower"] = (
        extra.get("ciLowerLimit", "")
        if idx >= 0
        else negate(extra.get("ciUpperLimit", ""))
    )
    res["upper"] = (
        extra.get("ciUpperLimit", "")
        if idx >= 0
        else negate(extra.get("ciLowerLimit", ""))
    )
    res["p"] = extra.get("pValue", "")
    scale = number(r[k + "_scale"])
    if scale == 0:
        raise ValueError("Bad unit conversion")
    res["factor"] = scale
    res["scaled"] = scale * res["change"]
    return res


def negate(v):
    return "" if v in (None, "") else -number(v)


def readout(root, r, k):
    ix = int(r[k + "_index"])
    if ix < 1:
        raise ValueError("One-based outcome")
    m = study(root, r["trial"])["resultsSection"]["outcomeMeasuresModule"][
        "outcomeMeasures"
    ][ix - 1]
    return {**{z: r[z] for z in META}, **selected(m, r, k)}


def manifest():
    files = [
        REVIEW,
        FEATURES,
        QUERY,
        TRAIN,
        SCREEN,
        OUT / "records.csv",
        OUT / "records.json",
        OUT / "search.json",
        HERE / "OUTSIDE_PLAN.md",
        HERE / "outside_design.py",
        HERE / "outside_fetch.py",
        HERE / "outside_search.py",
    ]
    return {str(p.relative_to(HERE)): stamp(p) for p in files}


def locked():
    if json.loads(INDEX.read_text()) != manifest():
        raise ValueError("Changed inputs")
    return rows(QUERY)


def build(folder, check):
    frozen(folder)
    q = []
    v = []
    for r, key in splits():
        try:
            x = readout(folder, r, "x")
        except Exception:
            print(r["trial"], flush=True)
            raise
        q.append(
            {
                "trial": r["trial"],
                "key": r["drug"],
                "drug": r["drug"],
                "x": x["scaled"],
                "scope": key,
            }
        )
        v.append(x)
    save(FEATURES, v, check)
    save(QUERY, q, check)
    write(
        INDEX, (json.dumps(manifest(), sort_keys=True, indent=2) + "\n").encode(), check
    )
    locked()
    print(
        len(q),
        "trials",
        len({r["scope"] for r in q}),
        "fits per seed and arm",
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--check", action="store_true")
    build(**vars(cli.parse_args()))
