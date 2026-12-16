"""Find drug names in posted group labels when absent from protocols."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from search import (
    BASE,
    HERE,
    classify,
    expansion,
    pack,
    read_protocols,
    rows,
    scan_terms,
    setup,
)

GROUPS = {
    "participantFlowModule": ("groups", {"title", "id", "description"}),
    "baselineCharacteristicsModule": ("groups", {"title"}),
    "adverseEventsModule": ("eventGroups", {"title"}),
    "outcomeMeasuresModule": ("outcomeMeasures", {"title", "type"}),
}


def read_labels(cache):
    seen = set()
    for f in sorted((cache / "labels").glob("page*.json")):
        page = json.loads(f.read_text())
        if "totalCount" in page:
            total = page["totalCount"]
        for obj in page["studies"]:
            ps = obj["protocolSection"]
            n = ps["identificationModule"]["nctId"]
            if n in seen or not obj.get("hasResults"):
                raise ValueError(n)
            seen.add(n)
            rs = obj.get("resultsSection", {})
            if set(rs) - set(GROUPS):
                raise ValueError(f"Unexpected module {n}")
            for module, (key, fields) in GROUPS.items():
                mod = rs.get(module, {})
                if set(mod) - {key} or any(set(r) - fields for r in mod.get(key, [])):
                    raise ValueError(f"Unexpected results data {n}")
            yield n, ps["statusModule"]["lastUpdatePostDateStruct"]["date"], rs
    if len(seen) != total:
        raise ValueError("Missing label page")


def readzip(name):
    import csv

    with gzip.open(HERE / (name + ".csv.gz"), "rt", newline="") as f:
        return list(csv.DictReader(f))


def group_names(ps, rs):
    group = ps.get("armsInterventionsModule", {})
    for arm in group.get("armGroups", []):
        for f in ("label", "description"):
            yield "protocol_" + f, arm.get(f, "")
    for m in (
        "participantFlowModule",
        "baselineCharacteristicsModule",
        "adverseEventsModule",
    ):
        k, _ = GROUPS[m]
        for g in rs.get(m, {}).get(k, []):
            yield "group_title", g.get("title", "")
            if m == "participantFlowModule":
                yield "group_description", g.get("description", "")


def trial_info(matches, ps, rs):
    # Keep source names separate. Each pattern must hit one whole field.
    sources = {}
    for field, text in group_names(ps, rs):
        if text:
            sources.setdefault(field, set()).add(text)
    out = {}
    for field, values in sources.items():
        for key, _, w in matches(
            [{"name": value, "type": "OTHER"} for value in values]
        ):
            if key not in out:
                out[key] = (field, w)
    return out


def collect(cache, check=False):
    study, _, _, terms, _ = setup()
    for row in expansion(check):
        terms[row["key"]].add(row["term"])
    match = scan_terms(terms)
    drugs = {r["key"]: r for r in rows(BASE / "exposure_gaps/current.csv")}
    old = {
        (r["trial"], r["key"]): r for r in rows(BASE / "direct_trials/comparisons.csv")
    }
    indexed = readzip("protocols")
    catalog = {r["trial"]: r for r in indexed}
    known = {}
    for r in readzip("links"):
        known.setdefault(r["trial"], {})[r["key"]] = r
    group_rows = []
    cards = []
    studies = {}
    topics = {}
    for n, p in read_protocols(cache):
        studies[n] = p
    for n, update, rs in read_labels(cache):
        row = catalog.pop(n).copy()
        if update != row["updated"]:
            raise ValueError(n)
        row.pop("protocol_sha256")
        ps = studies.pop(n)
        supplemental = trial_info(match, ps, rs)
        hits = known.get(n, {})
        all_keys = set(supplemental) | set(hits)
        subset = []
        for i, o in enumerate(
            rs.get("outcomeMeasuresModule", {}).get("outcomeMeasures", []), 1
        ):
            if o.get("type") not in {"PRIMARY", "SECONDARY"}:
                continue
            tags = classify(study, o["title"])
            if tags:
                subset.append(
                    {
                        "trial": n,
                        "outcome": i,
                        "kind": o["type"],
                        "signals": "|".join(tags),
                        "title": " ".join(o["title"].split()),
                    }
                )
        if all_keys:
            cards.extend(subset)
        topics[n] = {
            "trial": n,
            "row_hash": hashlib.sha256(
                json.dumps(
                    rs, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                ).encode()
            ).hexdigest(),
            "any_title": int(bool(subset)),
            "any_link": int(bool(all_keys)),
        }
        for k in sorted(all_keys):
            prev = old.get((n, k), {})
            add = supplemental.get(k, ("", ""))
            hit = hits.get(k, {})
            group_rows.append(
                dict(
                    **row,
                    key=k,
                    name=drugs[k]["name"],
                    lab=drugs[k]["result"],
                    usual=hit.get("usual", 0),
                    by_intervention=int(bool(hit)),
                    field=hit.get("field", add[0]),
                    terms=hit.get("terms", add[1]),
                    in_group=int(bool(add[0])),
                    earlier_link=int(bool(prev)),
                    earlier_comparison=int(prev.get("counted", 0)),
                    planned=hit.get("signals", ""),
                    primary=sum(r["kind"] == "PRIMARY" for r in subset),
                    secondary=sum(r["kind"] == "SECONDARY" for r in subset),
                    signals="|".join(
                        sorted({v for r in subset for v in r["signals"].split("|")})
                    ),
                )
            )
    if catalog or studies:
        raise ValueError("Missing study")
    return list(topics.values()), group_rows, cards


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    idx, labels, cards = collect(args.cache, args.check)
    for n, rs, cols in [
        ("index", idx, ["trial"]),
        ("groups", labels, ["trial", "key"]),
        ("outcomes", cards, ["trial", "outcome"]),
    ]:
        f = HERE / (n + ".csv.gz")
        blob = pack(rs, cols)
        if args.check:
            if gzip.decompress(f.read_bytes()) != blob:
                raise ValueError(n)
        else:
            f.write_bytes(gzip.compress(blob, mtime=0))
    print(
        len(idx), len(labels), sum(r["earlier_comparison"] for r in labels), len(cards)
    )


if __name__ == "__main__":
    main()
