"""Freeze the union of the earlier search and exact intervention matches."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import defaultdict
from pathlib import Path

HOME = Path(__file__).resolve().parent
TREATMENT = HOME.parent
TYPES = {"DRUG", "DIETARY_SUPPLEMENT", "BIOLOGICAL", "OTHER", "COMBINATION_PRODUCT"}


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(records):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode("utf-8")


def emit(name, data, check):
    target = HOME / name
    if check:
        if data != target.read_bytes():
            raise ValueError(f"Does not reproduce {name}")
    else:
        target.write_bytes(data)


def norm(x):
    return re.sub(r"[^a-z0-9]+", " ", x.lower()).strip()


def match(interventions, terms):
    # Each name is a separate field. Never match across field boundaries.
    fields = defaultdict(set)
    for item in interventions:
        if item.get("type") in TYPES:
            fields["name"].add(norm(item["name"]))
            fields["alias"].update(norm(n) for n in item.get("otherNames", []))
    haystacks = {k: " " + "  ".join(sorted(v)) + " " for k, v in fields.items()}
    for key, aliases in terms.items():
        result = {
            kind: {w for w in aliases if len(w) >= 3 and f" {w} " in hay}
            for kind, hay in haystacks.items()
        }
        found = set().union(*result.values())
        if found:
            yield key, ("name" if result.get("name") else "alias"), "|".join(
                sorted(found)
            )


def setup():
    panel = {r["key"]: r for r in rows(TREATMENT / "clinical_levels/current.csv")}
    plans = rows(TREATMENT / "common_levels/measurements.csv")
    projects = {r["study"] for r in plans}
    if len(projects) != 1:
        raise ValueError("Unexpected project")
    study = projects.pop()
    planned = {r["key"] for r in plans}
    terms = {k: {norm(r["name"])} for k, r in panel.items()}
    for r in rows(TREATMENT / "extended/products.csv"):
        if r["key"] in terms:
            terms[r["key"]].add(norm(r["ingredient"]))
    linked = {
        (r["trial"], r["key"])
        for r in rows(TREATMENT / "clinical_overlap/protocols.csv")
        if r["included"] == "1"
    }
    return study, panel, planned, terms, linked


def build(cache, check):
    study, panel, planned, terms, linked = setup()
    broad = cache / "expanded_protocols"
    old = cache / "trials138"
    version = json.loads((broad / "version.json").read_bytes())
    if version != json.loads((old / "version.json").read_bytes()):
        raise ValueError("Snapshot mismatch")
    source = {p.stem: p for p in sorted((broad / study).glob("NCT*.json"))}
    searched = set(source)
    for n, k in linked:
        p = old / "protocol" / (n + ".json")
        if n in source and sha(p) != sha(source[n]):
            raise ValueError(f"{n} changed")
        source[n] = p
    audit = []
    direct = {}
    for n, p in sorted(source.items()):
        obj = json.loads(p.read_bytes())
        ps = obj["protocolSection"]
        info = ps["designModule"]["designInfo"]
        if (
            "resultsSection" in obj
            or not obj["hasResults"]
            or ps["identificationModule"]["nctId"] != n
            or info["allocation"] != "RANDOMIZED"
            or info["interventionModel"] != "PARALLEL"
        ):
            raise ValueError(f"Study changed: {n}")
        if n in searched:
            interventions = ps.get("armsInterventionsModule", {}).get(
                "interventions", []
            )
            for k, kind, words in match(interventions, terms):
                direct[n, k] = kind, words
        audit.append(
            {
                "trial": n,
                "condition_search": int(n in searched),
                "snapshot": version["dataTimestamp"],
                "protocol_sha256": sha(p),
            }
        )
    previous = {k for n, k in linked}
    found = []
    for n, k in sorted(linked | direct.keys()):
        field, term = direct.get((n, k), ("", ""))
        found.append(
            {
                "trial": n,
                "key": k,
                "name": panel[k]["name"],
                "lab": panel[k]["result"],
                "earlier": int((n, k) in linked),
                "field": field,
                "term": term,
                "first_link": int(k not in previous),
                "planned": int(k in planned),
                "focus": int(
                    k not in previous or (k in planned and (n, k) not in linked)
                ),
            }
        )
    emit("search.csv", table(audit), check)
    emit("matches.csv", table(found), check)
    print(
        study,
        len(searched),
        "screened",
        len(found),
        "links",
        len({a["trial"] for a in found}),
        "trials",
        sum(r["focus"] for r in found),
        "focus links",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build(args.cache, args.check)
