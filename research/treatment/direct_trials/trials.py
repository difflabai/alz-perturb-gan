"""Audit study arms and count linked observations, never treatment wins."""

import argparse
import json
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from inventory import HOME, TREATMENT, emit, rows, setup, sha, table

COUNTED = {"add-on", "placebo"}
DESIGNS = COUNTED | {
    "regimen",
    "withdrawal",
    "shared",
    "combination",
    "alternative",
    "missing",
    "unclear",
    "pooled",
}
SOURCE = "https://clinicaltrials.gov/study/"


def unique(items, fields):
    out = {}
    for r in items:
        key = tuple(r[f] for f in fields)
        if key in out:
            raise ValueError(f"Repeated {key}")
        out[key] = r
    return out


def number(x):
    try:
        return Decimal(x.replace(",", "")).is_finite()
    except InvalidOperation:
        return False


def denominators(obj, group):
    return " | ".join(
        f'{c["value"]} {d["units"]}'
        for d in obj.get("denoms", [])
        for c in d["counts"]
        if c["groupId"] == group
    )


def extract(n, items, keep):
    data = []
    tests = []
    for i, o in enumerate(items, 1):
        if o["type"] != "PRIMARY" and i not in keep:
            continue
        base = {"trial": n, "outcome": i, "type": o["type"]}
        for aidx, a in enumerate(o.get("analyses", []), 1):
            tests.append(
                {
                    **base,
                    "analysis": aidx,
                    "groups": "|".join(a.get("groupIds", [])),
                    "method": a.get("statisticalMethod", ""),
                    "test": a.get("nonInferiorityType", ""),
                    "estimate_type": a.get("paramType", ""),
                    "estimate": a.get("paramValue", ""),
                    "interval_percent": a.get("ciPctValue", ""),
                    "sides": a.get("ciNumSides", ""),
                    "lower": a.get("ciLowerLimit", ""),
                    "upper": a.get("ciUpperLimit", ""),
                    "reported_p": a.get("pValue", "").removeprefix("=").strip(),
                }
            )
        base.update(
            {
                "time": o.get("timeFrame", ""),
                "units": o.get("unitOfMeasure", ""),
                "statistic": o.get("paramType", ""),
                "spread_type": o.get("dispersionType", ""),
            }
        )
        arms = {z["id"]: z["title"] for z in o.get("groups", [])}
        if not arms:
            arms = {"": ""}
        for j, section in enumerate(o.get("classes") or [{}], 1):
            for k, category in enumerate(section.get("categories") or [{}], 1):
                measurements = unique(category.get("measurements", []), ["groupId"])
                if not {g for g, in measurements} <= arms.keys():
                    raise ValueError(f"Unknown result group in {n}")
                for g, label in arms.items():
                    a = measurements.get((g,), {})
                    data.append(
                        {
                            **base,
                            "section": j,
                            "section_label": section.get("title", ""),
                            "category": k,
                            "category_label": category.get("title", ""),
                            "group": g,
                            "arm": label,
                            "outcome_n": denominators(o, g),
                            "section_n": denominators(section, g),
                            "value": a.get("value", ""),
                            "spread": a.get("spread", ""),
                            "lower": a.get("lowerLimit", ""),
                            "upper": a.get("upperLimit", ""),
                            "comment_flag": int(bool(a.get("comment"))),
                        }
                    )
    return data, tests


def verify_documents(n, files, expected):
    if sha(files["protocol"]) != expected:
        raise ValueError(f"Unmatched protocol {n}")
    parts = {k: json.loads(p.read_bytes()) for k, p in files.items()}
    if any(
        r["protocolSection"]["identificationModule"]["nctId"] != n
        or not r["hasResults"]
        for r in parts.values()
    ):
        raise ValueError(f"Incorrect trial reference {n}")
    stamps = {
        r["protocolSection"]["statusModule"]["lastUpdatePostDateStruct"]["date"]
        for r in parts.values()
    }
    if len(stamps) != 1:
        raise ValueError("Study version mismatch")
    return (
        parts["protocol"]["protocolSection"],
        parts["results"]["resultsSection"],
        parts["context"]["protocolSection"]["eligibilityModule"],
        stamps.pop(),
    )


def export(cache, check):
    root = cache / "trials218"
    search = unique(rows(HOME / "search.csv"), ["trial"])
    if {r["snapshot"] for r in search.values()} != {
        json.loads((root / "version.json").read_bytes())["dataTimestamp"]
    }:
        raise ValueError("Snapshot changed")
    needed = defaultdict(set)
    for r in rows(HOME / "review.csv"):
        if r["outcome"]:
            needed[r["trial"]].add(int(r["outcome"]))
    samples = []
    evidence = []
    harms = []
    analyses = []
    for n in sorted({r["trial"] for r in rows(HOME / "matches.csv")}):
        files = {
            k: root / k / (n + ".json") for k in ("protocol", "results", "context")
        }
        p, r, e, date = verify_documents(n, files, search[n,]["protocol_sha256"])
        items = r.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
        values, tests = extract(n, items, needed[n])
        evidence.extend(values)
        analyses.extend(tests)
        event = r.get("adverseEventsModule", {})
        for g in event.get("eventGroups", []):
            harms.append(
                {
                    "trial": n,
                    "group": g["id"],
                    "arm": g["title"],
                    "serious_events_people": g.get("seriousNumAffected", ""),
                    "serious_events_at_risk": g.get("seriousNumAtRisk", ""),
                    "deaths": g.get("deathsNumAffected", ""),
                    "death_at_risk": g.get("deathsNumAtRisk", ""),
                }
            )
        status = p["statusModule"]
        samples.append(
            {
                "trial": n,
                "updated": date,
                "start": status.get("startDateStruct", {}).get("date", ""),
                "finish": status.get("completionDateStruct", {}).get("date", ""),
                "status": status["overallStatus"],
                "enrollment": p["designModule"]["enrollmentInfo"]["count"],
                "minimum_age": e.get("minimumAge", ""),
                "maximum_age": e.get("maximumAge", ""),
                "sex": e.get("sex", ""),
                "outcomes": len(items),
                "primary": sum(o["type"] == "PRIMARY" for o in items),
                "result_hash": sha(files["results"]),
                "eligibility_hash": sha(files["context"]),
                "current_record": SOURCE + n + "?tab=results",
            }
        )
    for f, rs in [
        ("records.csv", samples),
        ("measures.csv", evidence),
        ("reported.csv", analyses),
        ("harms.csv", harms),
    ]:
        emit(f, table(rs), check)


def check_pair(r, slices):
    if r["design"] not in DESIGNS:
        raise ValueError("Unknown comparison")
    if not r["population"]:
        raise ValueError("Missing population")
    if r["design"] not in COUNTED | {"withdrawal"}:
        if r["outcome"] or r["with_group"] or r["comparison_group"] or not r["note"]:
            raise ValueError("Explain every exclusion without counting a pair")
        return
    if not r["question"] or not r["outcome"]:
        raise ValueError("Missing measure")
    want = {r["with_group"], r["comparison_group"]}
    if len(want) != 2 or "" in want:
        raise ValueError("Two different arms required")
    common = defaultdict(set)
    for s in slices:
        if (
            s["outcome"] != r["outcome"]
            or s["group"] not in want
            or not number(s["value"])
        ):
            continue
        if s["time"].strip().lower() in {
            "at baseline",
            "baseline",
            "pre-treatment",
            "pretreatment",
            "screening",
        }:
            raise ValueError("Baseline only")
        counts = s["section_n"] or s["outcome_n"]
        if counts and not any(
            number(c.split()[0]) and Decimal(c.split()[0]) > 0
            for c in counts.split(" | ")
        ):
            continue
        common[s["section"], s["category"]].add(s["group"])
    if want not in common.values():
        raise ValueError(f'No same-measure values for {r["trial"]} {r["name"]}')


def checked_review():
    matches = unique(rows(HOME / "matches.csv"), ["trial", "key"])
    review = unique(rows(HOME / "review.csv"), ["trial", "key"])
    records = unique(rows(HOME / "records.csv"), ["trial"])
    studies = {n for n, k in matches}
    if review.keys() != matches.keys() or {(n,) for n in studies} != records.keys():
        raise ValueError("Roster changed")
    study, panel, planned, _, linked = setup()
    previous = {k for n, k in linked}
    if linked != {p for p, a in matches.items() if a["earlier"] == "1"}:
        raise ValueError("Lost previous link")
    numbers = rows(HOME / "measures.csv")
    unique(numbers, ["trial", "outcome", "section", "category", "group"])
    by_study = defaultdict(list)
    for r in numbers:
        by_study[r["trial"]].append(r)
    if set(by_study) != studies:
        raise ValueError("Missing measures")
    for (n,), a in records.items():
        n_primary = len({r["outcome"] for r in by_study[n] if r["type"] == "PRIMARY"})
        if int(a["primary"]) != n_primary:
            raise ValueError("Missing primary measures")
    events = unique(rows(HOME / "harms.csv"), ["trial", "group"])
    if {n for n, g in events} != studies:
        raise ValueError("Missing event groups")
    for k, g in events.items():
        for num, den in [
            ("serious_events_people", "serious_events_at_risk"),
            ("deaths", "death_at_risk"),
        ]:
            if g[num] and g[den] and not 0 <= int(g[num]) <= int(g[den]):
                raise ValueError(f"Unexpected event counts {k}")
    linked_by_key = defaultdict(list)
    links = []
    for (n, k), m in matches.items():
        r = review[n, k]
        if (
            r["name"] != m["name"]
            or panel[k]["name"] != r["name"]
            or panel[k]["result"] != m["lab"]
            or (k in planned) != (m["planned"] == "1")
            or (k not in previous) != (m["first_link"] == "1")
            or (
                (k not in previous or (k in planned and (n, k) not in linked))
                != (m["focus"] == "1")
            )
        ):
            raise ValueError("Changed medicine or priority")
        check_pair(r, by_study[n])
        record = {
            **m,
            **r,
            "counted": int(r["design"] in COUNTED),
            "current_record": records[n,]["current_record"],
        }
        links.append(record)
        linked_by_key[k].append(record)
    return study, panel, links, linked_by_key


def summarize(panel, by_key):
    included = []
    for k, rs in sorted(by_key.items(), key=lambda kv: panel[kv[0]]["name"]):
        relevant = [r for r in rs if r["counted"]]
        included.append(
            {
                "key": k,
                "name": panel[k]["name"],
                "lab": panel[k]["result"],
                "records": len(rs),
                "earlier_records": sum(int(r["earlier"]) for r in rs),
                "with_comparison": len(relevant),
                "added_comparisons": sum(r["earlier"] == "0" for r in relevant),
                "add_on": sum(r["design"] == "add-on" for r in rs),
                "withdrawal": sum(r["design"] == "withdrawal" for r in rs),
                "measures": " | ".join(sorted({r["question"] for r in relevant})),
                "comparison_ids": "|".join(r["trial"] for r in relevant),
                "all_ids": "|".join(r["trial"] for r in rs),
            }
        )
    return included


def coverage(panel, summary):
    picks = json.loads(
        (TREATMENT.parent / "rounds/2026-12-15-products/picks.json").read_bytes()
    )
    linked = {r["key"] for r in summary}
    isolated = {r["key"] for r in summary if r["with_comparison"]}
    previous = {r["key"] for r in summary if r["earlier_records"]}

    def one(label, ks):
        observed = isolated & ks
        return {
            "method": label,
            "medicines": len(ks),
            "earlier_link": len(previous & ks),
            "any_link": len(linked & ks),
            "comparison": len(observed),
            "names": "|".join(sorted(panel[k]["name"] for k in observed)),
        }

    rows_out = []
    for label, setting in picks.items():
        ks = set(setting)
        if len(ks) != 10 or len(setting) != 10 or not ks <= panel.keys():
            raise ValueError(f"Check the frozen ten for {label}")
        rows_out.append(one(label, ks))
    rows_out.append(one("All distinct picks", set().union(*map(set, picks.values()))))
    rows_out.append(one("Full medicine list", set(panel)))
    return rows_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        help="Also replay the search and extraction from the original API release.",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.cache:
        from inventory import build

        build(args.cache, True)
        export(args.cache, args.check)
    study, panel, links, by_key = checked_review()
    summary = summarize(panel, by_key)
    for filename, data in [
        ("comparisons.csv", links),
        ("medicines.csv", summary),
        ("coverage.csv", coverage(panel, summary)),
    ]:
        emit(filename, table(data), args.check)
    counted = [x for x in links if x["counted"]]
    print(
        study,
        len(counted),
        "usable links in",
        len({v["trial"] for v in counted}),
        "trials for",
        len({v["key"] for v in counted}),
        "medicines",
    )


if __name__ == "__main__":
    main()
