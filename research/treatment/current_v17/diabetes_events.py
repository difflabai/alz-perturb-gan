"""Read serious adverse reports for each frozen trial. Never convert silence to zero."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import additional_events as ae
    import diabetes_rank as r
    import metabolic_math as math
require_local(r, r.a, ae, ae.original, math)
P, HERE, D, publish, stamp, read = r.P, r.HERE, r.D, r.publish, r.stamp, r.read
get = ae.get
CLINICAL = {
    "copd": [
        "Chronic obstructive pulmonary disease",
        "Infective exacerbation of chronic obstructive airways disease",
        "Pneumonia",
    ],
    "osteo": ["Hip fracture", "Femoral neck fracture", "Fall"],
    "alz": ["Dementia Alzheimer's type", "Dementia", "Cognitive disorder"],
}[D]
HARMS = [
    "Diabetic ketoacidosis",
    "Hypoglycaemia",
    "Dehydration",
    "Urinary tract infection",
    ae.TOTAL,
    ae.DEATHS,
]
TERMS = CLINICAL + HARMS
SHORT = ("NCT00642278", "NCT01059825")
OUT = ("events", "sources", "groups_used")
RECEIPT = P / "events.json"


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


def registry(arm, item):
    s = item["protocolSection"]
    if (
        s["identificationModule"]["nctId"] != arm.trial
        or s["statusModule"]["lastUpdatePostDateStruct"]["date"] != arm.updated
    ):
        raise ValueError("Posting changed")
    y = item["resultsSection"]["adverseEventsModule"]
    labels = y["eventGroups"]
    arms = {z["id"]: z["title"] for z in labels}
    if len(labels) != len(arms) or len(arms) != arm.groups:
        raise ValueError("Changed trial groups")
    for side in ("first", "second"):
        keys = getattr(arm, side + "_id").split("+")
        if " | ".join(arms[k] for k in keys) != getattr(arm, side + "_arm"):
            raise ValueError("Arm assignment mismatch")
    # Only letter case and whitespace vary. Duplicate normalized terms still fail.
    return {
        **y,
        "seriousEvents": [
            {**v, "term": " ".join(v["term"].split())}
            for v in y.get("seriousEvents", [])
        ],
    }


def extract(arm, e, term):
    first, second = arm.first_id.split("+"), arm.second_id.split("+")
    if set(first) & set(second):
        raise ValueError("Overlapping groups")
    cells, meta, present = ae.entries(e, term)
    a, n = ae.combine(cells, first)
    b, m = ae.combine(cells, second)
    ok = n is not None and m is not None
    if ok and n + m > arm.size:
        raise ValueError("Participants counted twice")
    if ok and term not in (ae.TOTAL, ae.DEATHS):
        den = ae.entries(e, ae.TOTAL)[0]
        for k in first + second:
            event, exposed = ae.cell(cells, k)
            any_serious, total = ae.cell(den, k)
            if (
                total is not None
                and exposed != total
                or any_serious is not None
                and event > any_serious
            ):
                raise ValueError("Check serious event denominators")
    status = "complete" if ok else ("incomplete" if present else "absent")
    info = {
        "trial": arm.trial,
        "term": term,
        "first": arm.first,
        "second": arm.second,
        "previous": arm.previous,
    }
    result = dict(
        **info,
        status=status,
        a=a,
        n=n,
        b=b,
        m=m,
        informative=ok and math.Trial(a, n, b, m).useful,
        **meta,
    )
    rows = [
        dict(
            **info,
            arm=k,
            side="first" if k in first else "second",
            affected=ae.cell(cells, k)[0],
            at_risk=ae.cell(cells, k)[1],
        )
        for k in first + second
    ]
    return result, rows


def build(cache, arms):
    source = json.loads(gzip.decompress((cache / "counts.json.gz").read_bytes()))
    records = source["body"]["studies"]
    by_trial = {ae.nct(item): item for item in records}
    if (
        sorted(arms.trial) != sorted(by_trial)
        or len(by_trial) != len(records)
        or not arms.trial.is_unique
    ):
        raise ValueError("Wrong studies")
    events, sources, groups = [], [], []
    for arm in arms.itertuples():
        item = by_trial[arm.trial]
        e = registry(arm, item)
        body = json.dumps(item, sort_keys=True, separators=(",", ":")).encode()
        sources.append(
            {
                "trial": arm.trial,
                "posted": arm.updated,
                "sha256": hashlib.sha256(body).hexdigest(),
                "window": e.get("timeFrame", ""),
                "description": e.get("description", ""),
                "threshold": e.get("frequencyThreshold", ""),
                "url": "https://clinicaltrials.gov/study/" + arm.trial + "?tab=results",
            }
        )
        for term in TERMS:
            q, rows = extract(arm, e, term)
            events.append(q)
            groups.extend(rows)
    return {
        k: pd.DataFrame(rows)
        for k, rows in zip(OUT, (events, sources, groups), strict=True)
    }


def proof():
    files = [
        r.LOCK,
        r.a.LOCK,
        Path(__file__),
        HERE / "metabolic_events.py",
        HERE / "additional_events.py",
        HERE / "metabolic_math.py",
        *(P / (k + ".csv") for k in OUT),
    ]
    return {"project": D, "files": {str(p.relative_to(HERE)): stamp(p) for p in files}}


def frozen():
    r.frozen()
    if json.loads(RECEIPT.read_bytes()) != proof():
        raise ValueError("Changed event records")
    g = read(P / "events.csv")
    if g.duplicated(["trial", "term"]).any() or len(g) != len(r.a.INCLUDE) * len(TERMS):
        raise ValueError("Unmatched trial rows")
    return g


def run(cache, check, download=False):
    r.frozen()
    arms = r.a.frozen()
    if download:
        fetch(cache, arms)
    if cache:
        for k, v in build(cache, arms).items():
            publish(P / (k + ".csv"), v, check)
        publish(RECEIPT, proof(), check)
    elif not check:
        raise ValueError("Supply the trial cache")
    print(D, len(frozen()), "direct event comparisons")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.download and not args.cache:
        cli.error("Supply an external cache path")
    run(**vars(args))
