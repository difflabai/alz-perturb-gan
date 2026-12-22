"""Extract training effect sizes only from the two source diseases."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
from urllib.request import urlopen

from iteration_scope import local_imports, require_local

with local_imports():
    import transfer_inputs as s
require_local(s)
D = s.HELD
HERE = s.HERE
OTHER = tuple(k for k in s.COUNT if k != D)
OUT = HERE / "preferences"
PLAN = HERE / "PREFERENCE_PLAN.md"
FILES = ("everyday/results.csv", "rank_transfer/trials.csv")
COMMITS = {
    "copd": "00ddbbc4d9ed2d801017f2e942ea54c046976162",
    "osteo": "d903ea4bb3251ed1375de5ec2da82a9eb4364d95",
    "alz": "633f378fb7c7905825147f0b0e119b44f496d942",
}
SCALES = {
    "copd": {"points": 4.0, "respond_n": 5.0, "respond_pct": 5.0},
    "osteo": {"risk": 1.0, "person_year": 1.0},
    "alz": {"ADL": 0.2, "FAQ": 0.2, "loss": 0.2},
}
TRIALS = {"copd": 64, "osteo": 6, "alz": 53}


def get(d, rel, remote):
    if d not in OTHER or rel not in FILES:
        raise ValueError("Source diseases only")
    if remote:
        with urlopen(
            f"https://raw.githubusercontent.com/difflabai/{s.NAMES[d]}/{COMMITS[d]}/{s.SOURCE}{rel}",
            timeout=60,
        ) as r:
            return r.read()
    return (Path(os.environ[s.VARS[d]]) / s.SOURCE / rel).read_bytes()


def value(d, a):
    if a["benefit"] == "":
        if a["larger"] != "unknown":
            raise ValueError("Missing benefit")
        return "", "", ""
    v = float(a["benefit"])
    if not math.isfinite(v) or a["unit"] not in SCALES[d]:
        raise ValueError("Unknown unit")
    # Benefit is already oriented and standardized by the original evaluator.
    # For this one trial it used people with a fracture on radiographs.
    if a["unit"] == "person_year" and (
        a["trial"] != "NCT00529373" or not math.isclose(v, 4.136179, abs_tol=0.001)
    ):
        raise ValueError("Need the absolute risk from imaging")
    if d == "alz" and not float(a["pooled_baseline_sd"]) > 0:
        raise ValueError("No baseline spread")
    scale = SCALES[d][a["unit"]]
    if a["larger"] != ("yes" if v >= scale else "no"):
        raise ValueError("Inconsistent benefit threshold")
    x = v / scale
    return scale, max(-1, min(1, x)), x / (1 + abs(x))


def extract(d, files, features, held_families):
    if d not in OTHER:
        raise ValueError("Training only")
    rows = s.parse(files[FILES[0]])
    raw = {r["trial"]: r for r in rows}
    ordered = s.parse(files[FILES[1]])
    if (
        len(raw) != len(rows)
        or len(ordered) != TRIALS[d]
        or len({x["trial"] for x in ordered}) != len(ordered)
    ):
        raise ValueError("Check trial keys")
    records = []
    for x in ordered:
        a = raw[x["trial"]]
        parent = x["parent"]
        f = features[d, parent]
        if (
            a["parent"],
            a["drug"],
            a["outcome"],
            a["selected"],
            a["larger"],
            a["active"],
            a["control"],
            a["reported"],
            a["measure"],
        ) != (
            parent,
            x["name"],
            x["original"],
            str(x["sequence"] == "1"),
            x["larger"],
            x["active"],
            x["control"],
            x["visit"],
            x["measure"],
        ):
            raise ValueError("Different contrast")
        if (x["family"], x["name"], x["sequence"] == "1") != (
            f["family"],
            f["name"],
            f["trial"] == x["trial"],
        ):
            raise ValueError("Different drug")
        if x["family"] in held_families:
            continue
        scale, score, soft = value(d, a)
        records.append(
            {
                "disease": d,
                "parent": parent,
                "name": x["name"],
                "family": x["family"],
                "trial": x["trial"],
                "sequence": x["sequence"],
                "active": a["active"],
                "control": a["control"],
                "visit": a["reported"],
                "measure": a["measure"],
                "unit": a["unit"],
                "benefit": a["benefit"],
                "scale": scale,
                "score": score,
                "soft": soft,
                "original": x["original"],
                "updated": x["updated"],
                "source": a["registry"],
                "report": a["report"],
            }
        )
    return records


def summarize(data, t):
    held = {a["family"] for a in t if a["disease"] == D}
    target = {a["trial"] for a in t if a["disease"] == D}
    indexed = {
        (a["disease"], a["parent"]): a
        for a in t
        if a["disease"] in OTHER and a["family"] not in held
    }
    if (
        {a["disease"] for a in data} != set(OTHER)
        or {a["trial"] for a in data} & target
        or len({a["trial"] for a in data}) != len(data)
        or {(a["disease"], a["parent"]) for a in data} != set(indexed)
    ):
        raise ValueError("Unmatched study or held data")
    profiles = []
    for (d, p), f in sorted(indexed.items()):
        trials = sorted(
            [r for r in data if r["disease"] == d and r["parent"] == p],
            key=lambda r: int(r["sequence"]),
        )
        if (
            [int(r["sequence"]) for r in trials] != list(range(1, len(trials) + 1))
            or trials[0]["trial"] != f["trial"]
            or any((r["name"], r["family"]) != (f["name"], f["family"]) for r in trials)
        ):
            raise ValueError("Trial order changed")
        scores = [float(q["score"]) for q in trials if q["score"] != ""]
        if any(not -1 <= v <= 1 for v in scores):
            raise ValueError("Incorrect scale")
        values = [float(q["soft"]) for q in trials if q["soft"] != ""]
        profiles.append(
            {
                "soft_first": trials[0]["soft"],
                "soft": median(values) if values else "",
                "disease": d,
                "parent": p,
                "family": f["family"],
                "name": f["name"],
                "trials": len(trials),
                "available": len(scores),
                "first": trials[0]["score"],
                "magnitude": median(scores) if scores else "",
            }
        )
    return profiles


def files():
    return [
        PLAN,
        Path(__file__),
        s.PROOF,
        s.OUTPUT / "frozen.json",
        HERE / "rank_transfer_fit.py",
        HERE / "rank_transfer_rank.py",
        OUT / "observations.csv",
        OUT / "drugs.csv",
    ]


def fingerprints():
    return {str(k.relative_to(HERE)): s.digest(k) for k in files()}


def prepare(remote, check):
    t, _ = s.locked()
    held = {a["family"] for a in t if a["disease"] == D}
    features = {(a["disease"], a["parent"]): a for a in t}
    sources = {}
    studies = []
    for d in OTHER:
        raw = {name: get(d, name, remote) for name in FILES}
        sources[d] = {k: s.sha(v) for k, v in raw.items()}
        studies.extend(extract(d, raw, features, held))
    s.save(OUT / "observations.csv", studies, check)
    s.save(OUT / "drugs.csv", summarize(studies, t), check)
    s.store_json(
        OUT / "source.json",
        {"held": D, "commits": COMMITS, "sources": sources, "inputs": fingerprints()},
        check,
    )
    return locked()


def locked():
    t, _ = s.locked()
    proof = json.loads((OUT / "source.json").read_bytes())
    if (
        proof["inputs"] != fingerprints()
        or proof["held"] != D
        or proof["commits"] != COMMITS
        or set(proof["sources"]) != set(OTHER)
    ):
        raise ValueError("Changed input")
    profiles = summarize(s.read(OUT / "observations.csv"), t)
    s.save(OUT / "drugs.csv", profiles, True)
    return profiles


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    access = cli.add_mutually_exclusive_group()
    access.add_argument("--remote", action="store_true")
    access.add_argument("--local", action="store_true")
    a = cli.parse_args()
    if a.remote and not a.check or not (a.local or a.check):
        cli.error("Use --check, --remote --check or --local")
    records = prepare(a.remote, a.check) if a.local or a.remote else locked()
    print(
        D,
        *(sum(x[k] != "" for x in records) for k in ("first", "magnitude")),
        "training drugs",
        sum(x["available"] for x in records),
        "scored trials",
    )
