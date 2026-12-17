"""Archive public aggregate rows, study context and paired checks for offline audit."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

from directory import outcomes
from download import STAMP
from scan import ROOT, read, save, sha

from summaries import fields, measurements  # isort: skip


def labels(q):
    basic = {
        k: v
        for k, v in q.items()
        if k
        in [
            "description",
            "reportingStatus",
            "timeFrame",
            "title",
            "type",
            "unitOfMeasure",
        ]
    }

    def only_title(items):
        return [{k: v for k, v in x.items() if k == "title"} for x in items]

    if "groups" in q:
        basic["groups"] = only_title(q["groups"])
    if "classes" in q:
        cs = basic["classes"] = only_title(q["classes"])
        for c, raw in zip(cs, q["classes"]):
            if "categories" in raw:
                c["categories"] = only_title(raw["categories"])
    return basic


def smoke(text):
    return " | ".join(
        " ".join(line.strip().split())[:450]
        for line in text.splitlines()
        if re.search("smok|pack[ -]?year|tobacco", line, re.IGNORECASE)
    )[:1350]


def archived(folder, trials):
    if json.loads((folder / "version.json").read_text())["dataTimestamp"] != STAMP:
        raise ValueError("wrong release")
    result = {}
    for n, indices in sorted(trials.items()):
        docs = [
            json.loads((folder / f / (n + ".json")).read_text())
            for f in ["results", "context"]
        ]
        res, ctx = docs
        for f in docs:
            if f["protocolSection"]["identificationModule"]["nctId"] != n:
                raise ValueError(n)
        info = res["resultsSection"]
        elig = ctx["protocolSection"]["eligibilityModule"]
        ae = info.get("adverseEventsModule", {})
        out = outcomes(res)
        # Preserve original group-specific safety totals. The separate falls counts
        # for this trial are needed to distinguish events from affected people.
        result[n] = {
            "date": res["protocolSection"]["statusModule"]["lastUpdatePostDateStruct"][
                "date"
            ],
            "eligible": smoke(elig.get("eligibilityCriteria", "")),
            "minimum": elig.get("minimumAge", ""),
            "maximum": elig.get("maximumAge", ""),
            "context_sha": sha(ctx),
            "results_sha": sha(res),
            "flow": info.get("participantFlowModule", {}),
            "safety": ae.get("eventGroups", []),
            "safety_time": ae.get("timeFrame", ""),
            "falls": [
                a
                for a in ae.get("otherEvents", [])
                if n == "NCT04002674" and "fall" in a.get("term", "").lower()
            ],
            "results": {str(j): out[j - 1] for j in sorted(indices)},
        }
    return result


def read_archive():
    return json.loads(gzip.decompress((ROOT / "aggregate.json.gz").read_bytes()))


def build(folder, verify):
    pairs = read("frozen.csv")
    trials = defaultdict(set)
    for a in pairs:
        trials[a["trial"]].add(int(a["idx"]))
    dest = ROOT / "aggregate.json.gz"
    if folder:
        res = archived(folder / "aggregate", trials)
        if verify:
            if res != read_archive():
                raise ValueError("changed results")
        else:
            dest.write_bytes(
                gzip.compress(
                    json.dumps(
                        res, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                    ).encode(),
                    mtime=0,
                )
            )
    res = read_archive()
    if trials.keys() != res.keys():
        raise ValueError("roster changed")
    checked = set()
    vals = []
    harms = []
    flow = []
    analysis = []
    ref = []
    contrasts = []
    for n, d in sorted(res.items()):
        assert trials[n] == {int(k) for k in d["results"]}
        ref.append(
            {
                "trial": n,
                "date": d["date"],
                "minimum": d["minimum"],
                "maximum": d["maximum"],
                "smoking": d["eligible"],
                "results_sha": d["results_sha"],
                "context_sha": d["context_sha"],
            }
        )
        groups = {v["id"]: v["title"] for v in d["flow"].get("groups", [])}
        for j, p in enumerate(d["flow"].get("periods", []), 1):
            for a in p.get("milestones", []):
                for v in a.get("achievements", []):
                    gid = v["groupId"]
                    flow.append(
                        {
                            "trial": n,
                            "idx": j,
                            "period": p.get("title", ""),
                            "group": gid,
                            "title": groups[gid],
                            "stage": a["type"],
                            "participants": v.get("numSubjects", ""),
                            "reason": v.get("comment", ""),
                        }
                    )
        for a in d["safety"]:
            harms.append(
                dict(
                    trial=n,
                    group=a["id"],
                    label=a.get("title", ""),
                    time=d["safety_time"],
                    **{
                        x: a.get(x, "")
                        for x in (
                            "deathsNumAffected",
                            "deathsNumAtRisk",
                            "seriousNumAffected",
                            "seriousNumAtRisk",
                            "otherNumAffected",
                            "otherNumAtRisk",
                        )
                    },
                )
            )
    for a in pairs:
        n = a["trial"]
        i = a["idx"]
        o = res[n]["results"][i]
        if sha(labels(o)) != a["digest"]:
            raise ValueError("outcome wording changed " + n)
        tr, ct = [o["groups"][int(a[s]) - 1] for s in ["treated", "control"]]
        if tr["title"] != a["with_label"] or ct["title"] != a["comparison"]:
            raise ValueError(n)
        contrasts.append(
            {
                "trial": n,
                "idx": i,
                "key": a["key"],
                "with_id": tr["id"],
                "without_id": ct["id"],
                "title": a["title"],
                "population": o.get("populationDescription", ""),
                "groups": len(o["groups"]),
            }
        )
        if (n, i) in checked:
            continue
        checked.add((n, i))
        base = {"trial": n, "idx": i}
        vals.extend(measurements(o, base))
        for j, x in enumerate(o.get("analyses", []), 1):
            analysis.append(
                dict(
                    **base,
                    analysis=j,
                    groups="|".join(x.get("groupIds", [])),
                    **{k: x.get(k, "") for k in fields},
                )
            )
    for path, rows in [
        ("records", ref),
        ("flow", flow),
        ("safety", harms),
        ("values", vals),
        ("analyses", analysis),
        ("pairs", contrasts),
    ]:
        save(path + ".csv.gz", rows, verify)
    print(
        len(res),
        "studies",
        len(checked),
        "outcomes",
        len(vals),
        "values",
        len(analysis),
        "analyses",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", nargs="?", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    build(args.cache, not args.write)
