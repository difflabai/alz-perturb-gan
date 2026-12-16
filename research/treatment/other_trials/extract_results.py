"""Extract the reserved reports with the archived field definitions. No pooling."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
from collections import defaultdict
from pathlib import Path

from labels import readzip
from search import BASE, HERE, classify, norm, rows, table

# search adds the original extractor directory.
from trials import extract, unique  # isort: skip

SOURCE = "https://clinicaltrials.gov/study/"
EVENTS = {
    "copd": r"\bcopd\b|\bchronic obstructive (?:pulmonary|airways?|lung)\b|^emphysema$|\bbronchitis chronic\b|\bchronic bronchitis\b|^obstructive airways disorder$",
    "osteo": r"\bfractur|\bbroken ",
    "alz": r"\bdementia\b|\balzheimer|\bcogniti|\bmemory\b|\bamnesi|\bamnestic|\bmci\b",
}


def _clean(value):
    if not isinstance(value, str):
        return value
    # Protect spreadsheet readers from executable text, preserve signed numbers.
    out = " ".join(value.split())
    if out[:1] in ("=", "+", "@", "-") and not re.fullmatch(
        r"[+-]?[\d.]+(?:[Ee][+-]?\d+)?", out
    ):
        return "'" + out
    return out


def event(study, term):
    s = norm(term)
    return bool(re.search(EVENTS[study], s)) and "tooth" not in s


def emit(name, data, check):
    target = HERE / name
    if not data:
        raise ValueError(name)
    blob = table([{k: _clean(v) for k, v in row.items()} for row in data])
    if check:
        existing = target.read_bytes()
        if target.suffix == ".gz":
            existing = gzip.decompress(existing)
        if blob != existing:
            raise ValueError(f"Cannot reproduce {name}")
    else:
        target.write_bytes(
            gzip.compress(blob, mtime=0) if target.suffix == ".gz" else blob
        )


def read(name):
    value = (HERE / name).read_bytes()
    return list(
        csv.DictReader(
            io.StringIO(
                (gzip.decompress(value) if name.endswith(".gz") else value).decode()
            )
        )
    )


def get_study():
    return json.loads((BASE / "repurpose/freeze.json").read_text())["study"]


def verified(folder, k, n, update):
    b = (folder / k / (n + ".json")).read_bytes()
    doc = json.loads(b)
    ps = doc["protocolSection"]
    if (
        not doc.get("hasResults")
        or ps["identificationModule"]["nctId"] != n
        or ps["statusModule"]["lastUpdatePostDateStruct"]["date"] != update
    ):
        raise ValueError(n)
    return doc, hashlib.sha256(b).hexdigest()


def item_values(n, items, keep):
    # Reuse the same result extractor as in the original condition search.
    # Retain every matched outcome and all primary outcomes for context.
    data, tests = extract(n, items, keep)
    for value in data:
        obj = items[value["outcome"] - 1]
        k, j = value["section"], value["category"]
        sec = (obj.get("classes") or [{}])[k - 1]
        cat = (sec.get("categories") or [{}])[j - 1]
        value["note"] = next(
            (
                v.get("comment", "")
                for v in cat.get("measurements", [])
                if v["groupId"] == value["group"]
            ),
            "",
        )
    for test in tests:
        a = items[test["outcome"] - 1]["analyses"][test["analysis"] - 1]
        test.update(
            p_note=a.get("pValueComment", ""),
            estimate_note=a.get("estimateComment", a.get("paramValueComment", "")),
            design_note=a.get("nonInferiorityComment", ""),
            upper_note=a.get("ciUpperLimitComment", ""),
            dispersion=a.get("dispersionType", ""),
            dispersion_value=a.get("dispersionValue", ""),
            groups_note=a.get("groupDescription", ""),
            method_note=a.get("statisticalComment", ""),
            other_note=a.get("otherAnalysisDescription", ""),
        )
    return data, tests


def events(n, ae, study):
    for pos, x in enumerate(ae.get("seriousEvents", []), 1):
        if not event(study, x["term"]):
            continue
        stats = unique(x.get("stats", []), ["groupId"])
        groups = ae.get("eventGroups", [])
        if not {k for (k,) in stats} <= {g["id"] for g in groups}:
            raise ValueError(n)
        for g in groups:
            s = stats.get((g["id"],), {})
            yield {
                "trial": n,
                "position": pos,
                "term": x["term"],
                "source": x.get("sourceVocabulary", ""),
                "system": x.get("organSystem", ""),
                "assessment": x.get("assessmentType", ""),
                "note": x.get("notes", ""),
                "group": g["id"],
                "arm": g["title"],
                "affected": s.get("numAffected", ""),
                "at_risk": s.get("numAtRisk", ""),
                "events": s.get("numEvents", ""),
            }


def export(cache, check):
    if json.loads((cache / "version.json").read_text()) != {
        "apiVersion": "2.0.5",
        "dataTimestamp": "2026-12-15T10:00:05",
    }:
        raise ValueError("Registry version mismatch")
    study = get_study()
    flagged = defaultdict(dict)
    for r in readzip("outcomes"):
        flagged[r["trial"]][int(r["outcome"])] = r
    frozen = defaultdict(list)
    for row in rows(HERE / "frozen.csv"):
        frozen[row["trial"]].append(row)
    roster = []
    outcomes = []
    measures = []
    tests = []
    safety = []
    terms = []
    flow = []
    for n, links in sorted(frozen.items()):
        outcomes_due = any(x["titles"] == "1" for x in links)
        events_due = any(x["events"] == "1" for x in links)
        date = links[0]["updated"]
        ctx, h0 = verified(cache, "context", n, date)
        info, h1 = verified(cache, "results", n, date)
        ps = ctx["protocolSection"]
        dem = ps["eligibilityModule"]
        c = ps["conditionsModule"].get("conditions", [])
        rs = info["resultsSection"]
        ae = rs.get("adverseEventsModule", {})
        obs = rs.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
        if outcomes_due:
            w = {
                i: classify(study, o["title"])
                for i, o in enumerate(obs, 1)
                if o["type"] in {"PRIMARY", "SECONDARY"} and classify(study, o["title"])
            }
            known = flagged[n]
            if not w or set(w) != set(known):
                raise ValueError(f"Missing title {n}")
            if any(
                norm(known[i]["title"]) != norm(obs[i - 1]["title"])
                or "|".join(v) != known[i]["signals"]
                for i, v in w.items()
            ):
                raise ValueError(f"Title changed {n}")
        else:
            w = {}
        vals, trials = item_values(n, obs, set(w)) if outcomes_due else ([], [])
        measures.extend(vals)
        tests.extend(trials)
        for i, rec in enumerate(obs, 1):
            if not outcomes_due or (i not in w and rec["type"] != "PRIMARY"):
                continue
            outcomes.append(
                {
                    "trial": n,
                    "outcome": i,
                    "kind": rec["type"],
                    "title": rec["title"],
                    "signals": "|".join(w.get(i, [])),
                    "time": rec.get("timeFrame", ""),
                    "status": rec.get("reportingStatus", ""),
                    "population": rec.get("populationDescription", ""),
                    "arms": len(rec.get("groups", [])),
                    "analyses": len(rec.get("analyses", [])),
                }
            )
        for x in rs.get("participantFlowModule", {}).get("groups", []):
            flow.append({"trial": n, "group": x["id"], "arm": x["title"]})
        for a in ae.get("eventGroups", []):
            safety.append(
                {
                    "trial": n,
                    "group": a["id"],
                    "arm": a["title"],
                    "serious": a.get("seriousNumAffected", ""),
                    "serious_n": a.get("seriousNumAtRisk", ""),
                    "deaths": a.get("deathsNumAffected", ""),
                    "death_n": a.get("deathsNumAtRisk", ""),
                }
            )
        detail = list(events(n, ae, study)) if events_due else []
        terms.extend(detail)
        roster.append(
            {
                "trial": n,
                "updated": date,
                "title": ps["identificationModule"]["briefTitle"],
                "conditions": " | ".join(c),
                "enrollment": ps["designModule"]["enrollmentInfo"]["count"],
                "min_age": dem.get("minimumAge", ""),
                "max_age": dem.get("maximumAge", ""),
                "mask": links[0]["mask"],
                "status": ps["statusModule"]["overallStatus"],
                "outcomes_checked": int(outcomes_due),
                "matching_titles": len(w),
                "events_checked": int(events_due),
                "serious_terms": len(ae.get("seriousEvents", [])),
                "matching_terms": len({x["position"] for x in detail}),
                "event_period": ae.get("timeFrame", ""),
                "event_limits": ae.get("description", ""),
                "protocol_hash": h0,
                "results_hash": h1,
                "source": SOURCE + n + "?tab=results",
            }
        )
    for f, rs in [
        ("records.csv.gz", roster),
        ("flow.csv", flow),
        ("questions.csv.gz", outcomes),
        ("values.csv.gz", measures),
        ("contrasts.csv.gz", tests),
        ("safety.csv", safety),
        ("serious.csv", terms),
    ]:
        emit(f, rs, check)
        print(f, len(rs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    export(a.cache, a.check)
