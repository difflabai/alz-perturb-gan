"""Check the fixed registry contrasts without pooling reports, visits or people."""

import argparse
import gzip
import hashlib
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_arms as a
    import blood_pressure_rank as r
require_local(a, r)
P, HERE, D, publish, read, stamp = r.P, r.HERE, r.D, r.publish, r.read, r.stamp
ROOT = HERE.parent / "trial_events"
CACHE = P / "counts.json"
LOCK = P / "events.json"
EXACT = {
    "copd": "chronic obstructive pulmonary disease",
    "osteo": "hip fracture",
    "alz": "dementia",
}[D]
OTHER = {
    "copd": r"\bcopd\b|chronic obstructive|chronic bronchitis|^(?:pulmonary )?emphysema$",
    "osteo": r"\bfalls?\b|(?:fractur.*(?:hip|femoral neck|neck of femur|pelvi|spinal|spine|vertebra|humer|wrist|radius)|(?:hip|femoral neck|neck of femur|pelvi|spinal|spine|vertebra|humer|wrist|radius).*fractur)",
    "alz": r"dementia|alzheimer|cogniti|memory|amnesia",
}[D]


@contextmanager
def imports():
    keep = ("collect_counts", "collect_labels", "match_arms", "compare")
    old = {k: sys.modules.pop(k) for k in keep if k in sys.modules}
    with local_imports():
        sys.path.insert(0, str(ROOT))
        try:
            yield
        finally:
            for k in keep:
                sys.modules.pop(k, None)
            sys.modules.update(old)


with imports():
    import compare
    from collect_labels import get
if Path(compare.__file__).resolve() != ROOT / "compare.py":
    raise ValueError("Different trial reader")


def terms(term):
    text = " ".join(term.lower().split())
    if text == EXACT:
        return "exact"
    return "related" if re.search(OTHER, text) else ""


def fetch(cache, arms):
    from urllib.parse import urlencode

    if cache.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("External source cache required")
    file = cache / "counts.json.gz"
    if file.exists():
        raise FileExistsError(file)
    ids = sorted(set(arms.trial))
    params = {
        "filter.ids": ",".join(ids),
        "fields": "NCTId,LastUpdatePostDate,AdverseEventsModule",
        "format": "json",
        "countTotal": "true",
        "pageSize": 100,
    }
    version = get("version")
    body = get("studies?" + urlencode(params))
    if (
        version != get("version")
        or body.get("nextPageToken")
        or body["totalCount"] != len(ids)
    ):
        raise ValueError("Unstable response")
    if (
        len(body["studies"]) != len(ids)
        or sorted(
            t["protocolSection"]["identificationModule"]["nctId"]
            for t in body["studies"]
        )
        != ids
    ):
        raise ValueError("Study list mismatch")
    cache.mkdir(parents=True, exist_ok=True)
    with file.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(
                    {"version": version, "body": body},
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode(),
                mtime=0,
            )
        )
    print(len(ids), "records", version)


def one(info, g):
    ident = info["protocolSection"]["identificationModule"]["nctId"]
    stamp = info["protocolSection"]["statusModule"]["lastUpdatePostDateStruct"]["date"]
    v = info["resultsSection"]["adverseEventsModule"]
    groups = v["eventGroups"]
    m = {t["id"]: t for t in groups}
    if set(g.trial) != {ident} or set(g.updated) != {stamp}:
        raise ValueError("Different trial or posting date")
    if sorted([*g.first_id, *g.second_id]) != sorted(m) or len(groups) != len(m):
        raise ValueError("Unexpected safety groups")
    for q in g.itertuples():
        ids = q.first_id, q.second_id
        if [m[i]["title"] for i in ids] != [q.first_arm, q.second_arm]:
            raise ValueError("Changed group label")
        basic = {
            "trial": ident,
            "first": q.first,
            "second": q.second,
            "first_id": q.first_id,
            "second_id": q.second_id,
            "common": q.common,
            "window": v.get("timeFrame", ""),
            "threshold": str(v.get("frequencyThreshold", "")),
        }

        def make(kind, category, term, x, j="", organ="", assessment="", basic=basic):
            return dict(
                **basic,
                kind=kind,
                category=category,
                term=term,
                idx=j,
                organ=organ,
                assessment=assessment,
                first_events=x[0],
                first_n=x[1],
                second_events=x[2],
                second_n=x[3],
            )

        for k in ("serious", "deaths"):
            yield make(
                "overall",
                k,
                k,
                [
                    m[i].get(k + "Num" + suffix, "")
                    for i in ids
                    for suffix in ("Affected", "AtRisk")
                ],
            )
        for k in ("seriousEvents", "otherEvents"):
            matched = 0
            for index, event in enumerate(v.get(k, [])):
                term = event["term"]
                cat = terms(term)
                if not cat:
                    continue
                count = event.get("stats", [])
                numbers = {z["groupId"]: z for z in count}
                if len(count) != len(numbers) or set(numbers) - set(m):
                    raise ValueError("Invalid term groups")
                yield make(
                    k,
                    cat,
                    term,
                    [
                        numbers.get(i, {}).get(field, "")
                        for i in ids
                        for field in ("numAffected", "numAtRisk")
                    ],
                    index,
                    event.get("organSystem", ""),
                    event.get("assessmentType", ""),
                )
                matched += int(cat == "exact")
            if not matched:
                yield make(k, "absent", EXACT, [""] * 4)


def digest(cache, arms, check):
    import pandas as pd

    data = gzip.decompress((cache / "counts.json.gz").read_bytes())
    blob = json.loads(data)
    byid = {
        t["protocolSection"]["identificationModule"]["nctId"]: t
        for t in blob["body"]["studies"]
    }
    if len(byid) != len(blob["body"]["studies"]) or set(byid) != set(arms.trial):
        raise ValueError("Incorrect cache")
    rows = [
        row
        for trial, g in arms.groupby("trial", sort=True)
        for row in one(byid[trial], g)
    ]
    publish(P / "counts.csv", pd.DataFrame(rows), check)
    publish(
        CACHE,
        {
            "labels": a.DATE,
            "download": blob["version"],
            "source": hashlib.sha256(data).hexdigest(),
            "arms": stamp(a.LOCK),
            "counts": stamp(P / "counts.csv"),
            "reader": stamp(Path(__file__)),
        },
        check,
    )


def number(x):
    if str(x) == "":
        return None
    value = float(x)
    if value < 0 or int(value) != value:
        raise ValueError("Invalid participant count")
    return int(value)


def measure(first, x):
    missing = {"difference": "", "low": "", "high": "", "point": "unknown"}
    if x["category"] == "absent":
        if any(
            str(x[k]) for k in ("first_events", "first_n", "second_events", "second_n")
        ):
            raise ValueError("Unreported term with counts")
        return dict(**missing, reason="term not listed")
    numbers = [
        number(x[k]) for k in ("first_events", "first_n", "second_events", "second_n")
    ]
    if None in numbers:
        return dict(**missing, reason="incomplete report")
    a, n, b, m = numbers
    if a > n or b > m:
        raise ValueError("Invalid counts")
    if not n or not m:
        return dict(**missing, reason="no denominator")
    diff, low, high = compare.interval(a, n, b, m)
    return {
        "difference": 1000 * diff,
        "low": 1000 * low,
        "high": 1000 * high,
        "point": r.winner(first, x["second"], -diff),
        "reason": "available",
    }


def assess(counts, arms, calls):
    selected = calls[
        (calls.level == 1000)
        & (calls.tag == "named")
        & (calls.method == "balanced")
        & (calls.profile == "generated")
        & calls.survey
    ].set_index(["first", "second"], verify_integrity=True)
    if set(selected.index) != set(r.PAIRS):
        raise ValueError("Call coverage")
    bygroup = counts.groupby(["trial", "first_id", "second_id"], sort=False)
    if bygroup.ngroups != len(arms):
        raise ValueError("Unexpected contrasts")
    for q in arms.itertuples():
        g = bygroup.get_group((q.trial, q.first_id, q.second_id))
        if (
            set(g["first"]) != {q.first}
            or set(g["second"]) != {q.second}
            or set(g.common) != {q.common}
        ):
            raise ValueError("Contrast mismatch")
        for cat in ("serious", "deaths"):
            if sum((g.kind == "overall") & (g.category == cat)) != 1:
                raise ValueError("Missing safety information")
        for kind in ("seriousEvents", "otherEvents"):
            block = g[g.kind == kind]
            if (block.category == "absent").sum() != int(
                not (block.category == "exact").any()
            ):
                raise ValueError("Inconsistent missing term")
        for row in g.to_dict("records"):
            info = measure(q.first, row)
            # Do not assign a model preference against placebo or for general safety.
            call = "unscored"
            if (
                q.second != "placebo"
                and row["kind"] == "seriousEvents"
                and row["category"] in ("exact", "absent")
            ):
                call = selected.at[tuple(sorted([q.first, q.second])), "pick"]
            yield {**row, **info, "model": call}


def run(check, cache=None):
    import pandas as pd

    arms = a.frozen()
    calls = r.frozen()["calls"]
    if cache:
        digest(cache, arms, check)
    elif not check:
        raise ValueError("Use the cached source for the first pass")
    trace = json.loads(CACHE.read_text())
    if (
        trace["reader"] != stamp(Path(__file__))
        or trace["arms"] != stamp(a.LOCK)
        or trace["counts"] != stamp(P / "counts.csv")
        or trace["labels"] != a.DATE
    ):
        raise ValueError("Changed retrieval")
    out = pd.DataFrame(assess(read(P / "counts.csv"), arms, calls))
    publish(P / "events.csv", out, check)
    files = [r.LOCK, a.LOCK, CACHE, ROOT / "compare.py", P / "events.csv"]
    publish(
        LOCK,
        {
            "project": D,
            "files": {str(v.relative_to(HERE.parent)): stamp(v) for v in files},
        },
        check,
    )
    print(D, len(out), "rows", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--download", action="store_true")
    args = cli.parse_args()
    if args.download:
        if not args.cache:
            cli.error("Use --cache to save the source")
        fetch(args.cache, a.frozen())
    else:
        run(args.check, args.cache)
