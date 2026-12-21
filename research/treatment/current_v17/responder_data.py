"""Build paired trial summaries and retain original analysis denominators."""

import argparse
import json
import math
import re
from pathlib import Path

from iteration_scope import local_imports, require_local

with local_imports():
    import outside_design as extract
    import responder_fetch as archive
    from outside_search import STUDY, rows, save, stamp, write
    from responder_screen import HERE, OUT, SCREEN, verify
require_local(archive, extract)
SITES = ("left", "right")
FILE = OUT / "pairs.csv"
REG = OUT / "review.csv"


def reviewed():
    verify()
    r = rows(REG)
    if [x["trial"] for x in r] != [x["trial"] for x in rows(SCREEN)] or not all(
        x["selection"] in ("use", "omit") and x["why"] for x in r
    ):
        raise ValueError("Incomplete decisions")
    used = [x for x in r if x["selection"] == "use"]
    for x in used:
        parts = x["ingredients"].split("|")
        if (
            "" in parts
            or len(set(parts)) != len(parts)
            or x["format"] not in (("scale",) if STUDY == "alz" else ("rate", "count"))
            or min(int(x[k]) for k in ["x_index", "x_row", "y_index", "y_row"]) < 1
            or x["left"] == x["right"]
            or not x["visit"]
        ):
            raise ValueError("Invalid selection")
    return used


def labels(rr):
    """Return full connected components, including indirect links through combinations."""
    owner = {}
    for r in rr:
        group = set(r["ingredients"].split("|"))
        if "" in group:
            raise ValueError("Empty ingredient")
        # Resolve every component before changing any links. Overwriting one
        # too early can drop another member when a new row joins two groups.
        joined = group.union(*(owner.get(part, set()) for part in group))
        for part in joined:
            owner[part] = joined
    return ["|".join(sorted(owner[r["ingredients"].split("|")[0]])) for r in rr]


def observation(m, r, axis, j=0):
    row = int(r[axis + "_row"]) + j
    c, v = [(a, b) for a in m["classes"] for b in a["categories"]][row - 1]
    text = c.get("title", "") + " " + v.get("title", "")
    ns = ""
    note = "category" if v.get("denoms") else "class" if c.get("denoms") else "measure"
    mm = re.search(r"\bn\s*=\s*(\d+(?:\s*,\s*\d+)*)", text, re.IGNORECASE)
    if mm:
        n = [int(t.strip()) for t in mm[1].split(",")]
        if len(n) != len(m["groups"]):
            raise ValueError("Mismatched visit totals")
        ns = "|".join(str(n[int(r[k])]) for k in SITES)
        note = "row label"
    choice = {
        **r,
        axis + "_row": str(row),
        axis + "_n": ns,
        axis + "_scale": "1",
        axis + "_arms": "",
        axis + "_effect": "0",
    }
    data = extract.selected(m, choice, axis)
    if ns and note == "row label" and (c.get("denoms") or v.get("denoms")):
        other = extract.selected(m, {**choice, axis + "_n": ""}, axis)
        if any(other[k + "_n"] != data[k + "_n"] for k in SITES):
            raise ValueError("Conflicting totals")
    return {
        **{
            k: data[k]
            for k in data
            if k
            not in (
                "scaled",
                "factor",
                "change",
                "p",
                "lower",
                "upper",
                "ci",
                "analysis",
            )
        },
        "denominator": note,
        "population": m.get("populationDescription", "").replace("\n", " ").strip(),
    }


def global_scale(values, k):
    if len(values) != 7 or len({v[k + "_n"] for v in values}) > 1:
        raise ValueError("Seven categories and one denominator required")
    count = [v[k + "_value"] for v in values]
    if not all(0 <= x == int(x) for x in count) or sum(count) != values[0][k + "_n"]:
        raise ValueError("Sum differs from analysis count")
    score = sum((3 - i) * x for i, x in enumerate(count)) / sum(count)
    return score, int(sum(count[:3])), int(sum(count[:4]))


def read_trial(ms, r):
    x, y = (ms[int(r[k + "_index"]) - 1] for k in ("x", "y"))
    name = r["trial"]
    data = []

    def add(m, k, j=0):
        v = observation(m, r, k, j)
        data.append(
            dict(
                trial=name,
                source=k,
                index=r[k + "_index"],
                line=int(r[k + "_row"]) + j,
                **v,
            )
        )
        return v

    ans = {
        "trial": name,
        "drug": r["treatment"],
        "ingredients": r["ingredients"],
        "visit": r["visit"],
        "format": r["format"],
    }
    if r["format"] == "scale":
        if x is not y or r["x_row"] != r["y_row"]:
            raise ValueError("Use the same distribution")
        levels = [add(y, "y", j) for j in range(7)]
        for i, v in enumerate(levels):
            text = v["row"].strip().lower()
            if not text.endswith("score " + str(i + 1)) and not re.search(
                (
                    "improv|better"
                    if i < 3
                    else "(unchanged|no change|same)"
                    if i == 3
                    else "wors"
                ),
                text,
            ):
                raise ValueError("Wrong order")
        b = a = levels[0]
    else:
        a = add(x, "x")
        b = add(y, "y")
        if a["statistic"] not in ("MEAN", "LEAST_SQUARES_MEAN") or b[
            "statistic"
        ] not in ("COUNT_OF_PARTICIPANTS", "NUMBER"):
            raise ValueError("Wrong measurement type")
        if (r["format"] == "rate") != bool(
            re.search("percent|%", b["unit"], re.IGNORECASE)
        ):
            raise ValueError("Verify units")
        if STUDY == "copd" and not re.search("change", a["name"], re.IGNORECASE):
            raise ValueError("Require a change")
        if STUDY == "osteo" and not re.search("percent|%", a["unit"], re.IGNORECASE):
            raise ValueError("Require percentage change")
    for k in SITES:
        if b[k] != a[k] or not b[k]:
            raise ValueError("Treatment order")
        n = b[k + "_n"]
        no_worse = ""
        if r["format"] == "scale":
            mean, number, no_worse = global_scale(levels, k)
        else:
            mean = a[k + "_value"] * (-1 if STUDY == "copd" else 1)
            number = b[k + "_value"] if r["format"] == "count" else ""
        if number != "":
            if not 0 <= number <= n or int(number) != number:
                raise ValueError("Invalid count")
            number = int(number)
            pct = 100 * number / n
        else:
            pct = b[k + "_value"]
        if not 0 <= pct <= 100 or not math.isfinite(mean):
            raise ValueError("Invalid result")
        ans.update(
            {
                k: a[k],
                k + "_mean": mean,
                k + "_mean_n": a[k + "_n"],
                k + "_people": number,
                k + "_response_n": n,
                k + "_pct": pct,
                k + "_no_worse": no_worse,
            }
        )
    return ans | {
        "x": ans["left_mean"] - ans["right_mean"],
        "y": ans["left_pct"] - ans["right_pct"],
    }, data


def manifest():
    files = [
        Path(__file__),
        HERE / "outside_design.py",
        HERE / "responder_fetch.py",
        OUT / "records.json",
        OUT / "records.csv",
        OUT / "screen.json",
        REG,
        FILE,
        OUT / "readings.csv",
    ]
    return {p.relative_to(HERE).as_posix(): stamp(p) for p in files}


def locked():
    r = reviewed()
    if json.loads((OUT / "inputs.json").read_bytes()) != manifest() or [
        (x["trial"], x["key"]) for x in rows(FILE)
    ] != list(zip([x["trial"] for x in r], labels(r), strict=True)):
        raise ValueError("Inputs changed")
    return rows(FILE)


def run(folder, check):
    if not folder:
        if not check:
            raise ValueError("Supply source folder")
        locked()
        return
    archive.frozen(folder)
    rr = reviewed()
    pairs = []
    raw = []
    for row, key in zip(rr, labels(rr), strict=True):
        t = archive.study(folder, row["trial"])
        try:
            pair, obs = read_trial(
                t["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"], row
            )
        except Exception as e:
            raise ValueError(row["trial"]) from e
        pairs.append({**pair, "key": key})
        raw += obs
    save(FILE, pairs, check)
    save(OUT / "readings.csv", raw, check)
    write(
        OUT / "inputs.json",
        (json.dumps(manifest(), indent=2, sort_keys=True) + "\n").encode(),
        check,
    )
    locked()
    print(len(pairs), "trials", len(set(labels(rr))), "groups")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
