"""Trace the individual registry results and their separate safety groups."""

import argparse
from pathlib import Path

from mapping import HERE, IDS, STUDY, URL, read, trial_record, write


def record(cache, nct):
    data, timestamp, digest = trial_record(cache / "records" / (nct + ".json"), nct)
    criteria, date, ctx = trial_record(cache / "eligibility" / (nct + ".json"), nct)
    assert date == timestamp and data["hasResults"] and criteria["hasResults"]
    e = criteria["protocolSection"]["eligibilityModule"]
    result = data["resultsSection"]
    o = result["outcomeMeasuresModule"]["outcomeMeasures"]
    src = {
        "trial": nct,
        "updated": date,
        "results_sha256": digest,
        "criteria_sha256": ctx,
        "min_age": e.get("minimumAge", ""),
        "max_age": e.get("maximumAge", ""),
        "sex": e.get("sex", ""),
        "outcomes": len(o),
        "link": URL + nct + "?tab=results",
    }
    return src, result


def safety(nct, d):
    a = d["adverseEventsModule"]
    g = a["eventGroups"]
    for s in g:
        x, y = int(s["seriousNumAffected"]), int(s["seriousNumAtRisk"])
        assert 0 <= x <= y
        flag = (
            "conflicts with publication, do not interpret"
            if nct == "NCT03085485"
            else "registry count"
        )
        if nct == "NCT03085485":
            # Conflicts with the paper. The mortality fields repeat both any-event counts.
            any_events = d["outcomeMeasuresModule"]["outcomeMeasures"][0]["classes"][0]
            assert any_events["title"] == "Subject with any AE"
            values = any_events["categories"][0]["measurements"]
            assert [int(z["value"]) for z in values] == [
                r["deathsNumAffected"] for r in g
            ]
        yield {
            "trial": nct,
            "id": s["id"],
            "group": s["title"],
            "serious": x,
            "at_risk": y,
            "status": flag,
        }


def neuropathy(d):
    events = d["adverseEventsModule"]["otherEvents"]
    (x,) = [e for e in events if e["term"] == "Peripheral sensory neuropathy"]
    return [
        {
            "trial": "NCT01286077",
            "term": x["term"],
            "id": r["groupId"],
            "affected": r["numAffected"],
            "at_risk": r["numAtRisk"],
        }
        for r in x["stats"]
    ]


def inventory(nct, d):
    for i, x in enumerate(d["outcomeMeasuresModule"]["outcomeMeasures"], 1):
        yield {
            "trial": nct,
            "index": i,
            "type": x["type"],
            "title": x["title"],
            "units": x.get("unitOfMeasure", ""),
            "groups": len(x.get("groups", [])),
            "rows": len(x.get("classes", [])),
            "analyses": len(x.get("analyses", [])),
        }


def readings(nct, d, selected):
    measures = d["outcomeMeasuresModule"]["outcomeMeasures"]
    for plan in selected:
        i = int(plan["index"])
        x = measures[i - 1]
        entry = {
            "trial": nct,
            "measure": plan["measure"],
            "index": i,
            "type": x["type"],
            "kind": x.get("paramType", ""),
            "units": x.get("unitOfMeasure", ""),
            "dispersion": x.get("dispersionType", ""),
        }
        line = x["classes"][int(plan["row"]) - 1]
        g = {s["id"]: s["title"] for s in x["groups"]}
        assert len(line["categories"]) == 1
        nums = {s["groupId"]: s for s in line["categories"][0]["measurements"]}
        source = line.get("denoms") or x["denoms"]
        (people,) = [b for b in source if b["units"].lower() == "participants"]
        ns = {a["groupId"]: int(a["value"]) for a in people["counts"]}
        if nct == "NCT01438060" and i == 11:
            # This visit gives its own group sizes only in the category heading.
            assert line["title"] == "Week 10; n=82, 87"
            ns = {"OG000": 82, "OG001": 87}
        for role in ["active", "control"]:
            k = plan[role]
            if not g[k].lower().startswith(plan[role + "_check"].lower()):
                raise ValueError((nct, i, g[k]))
            entry[role + "_group"] = g[k]
            entry[role + "_n"] = ns[k]
            entry[role + "_value"] = nums[k]["value"]
            entry[role + "_spread"] = nums[k].get("spread", "")
        analysis = {}
        if plan["analysis"]:
            analysis = x["analyses"][int(plan["analysis"]) - 1]
            assert set(analysis["groupIds"]) == {plan["active"], plan["control"]}
            if "ciLowerLimit" in analysis:
                assert (
                    analysis["ciPctValue"] == "95"
                    and analysis["ciNumSides"] == "TWO_SIDED"
                )
        yield dict(
            **entry,
            reported_kind=analysis.get("paramType", ""),
            reported_value=analysis.get("paramValue", ""),
            lower=analysis.get("ciLowerLimit", ""),
            upper=analysis.get("ciUpperLimit", ""),
            p=analysis.get("pValue", ""),
        )


def extract(cache, check):
    design = read(HERE / "extract.csv")
    trials = {
        r["trial"]: r for r in read(HERE / "protocols.csv") if r["included"] == "1"
    }
    sources, groups, entries, index = [], [], [], []
    for n in IDS[STUDY]:
        src, d = record(cache, n)
        if n != "NCT01286077":
            assert src["updated"] == trials[n]["updated"]
        else:
            write("neuropathy.csv", neuropathy(d), check)
        sources.append(src)
        groups.extend(safety(n, d))
        entries.extend(readings(n, d, [r for r in design if r["trial"] == n]))
        index.extend(inventory(n, d))
    assert len(entries) == len(design)
    for name, rows in [
        ("sources", sources),
        ("serious", groups),
        ("values", entries),
        ("outcomes", index),
    ]:
        write(name + ".csv", rows, check)
        print(STUDY, name, len(rows))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("cache", type=Path)
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    extract(args.cache, args.check)
