"""Keep distinct assigned arms, periods, trial boundaries and people at risk."""

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import additional_rank as rank
    import metabolic_events as original
    from additional_rank import HERE, P, prep, publish, read, stamp
    from metabolic_events import DEATHS, TOTAL, get, nct
require_local(rank, prep, original)
OUTPUT = [
    "fractions.csv",
    "sources.csv",
    "groups_used.csv",
    "flared.csv",
    "sensitivity.csv",
]
LOCK = P / "events.json"
ADVERSE = [
    "Pneumonia",
    "Cardiac failure",
    "Cardiac failure congestive",
    "Heart failure",
    "Diabetic ketoacidosis",
    "Ketoacidosis",
    "Dehydration",
    "Hypotension",
    "Hypoglycaemia",
    "Hypoglycemia",
    "Fall",
    "Fracture",
    "Acute kidney injury",
    "Syncope",
    "Amputation",
    "Lower limb amputation",
    "Toe amputation",
]
FLARES = [
    "Exacerbation of Chronic Obstructive Pulmonary Disease",
    "Exacerbation of COPD",
    "Hospital readmission due to chronic obstructive pulmonary disease (COPD) exacerbation",
    "Chronic obstructive airways disease exacerbated",
    "Chronic obstructive pulmonary disease exacerbation",
]
TERMS = original.TERMS + ADVERSE + FLARES
VARIANTS = ["A vs placebo", "B vs placebo", "A vs B"]
SPECIAL = {
    "NCT01032629": [
        ("1", "0", "100 mg", "placebo"),
        ("2", "0", "300 mg", "placebo"),
        ("1", "2", "100 mg", "300 mg"),
    ],
    "NCT03351478": [("1", "2", "empagliflozin", "placebo")],
}


def check_meta(record, r):
    p = record["protocolSection"]
    e = record["resultsSection"]["adverseEventsModule"]
    date = p["statusModule"]["lastUpdatePostDateStruct"]["date"]
    if (
        nct(record) != r.trial
        or date != r.updated
        or e.get("timeFrame", "") != r.window
        or prep.identify(e, r) != (r.left_group, r.right_group)
    ):
        raise ValueError("Registry record changed " + r.trial)
    return e


def store(cache, a):
    rows = {x.trial: x for x in a.itertuples()}
    if len(rows) != 71:
        raise ValueError("Different trial count")
    cache.mkdir(exist_ok=True, parents=True)
    version = get("version")
    if (cache / "version.json").exists() and json.loads(
        (cache / "version.json").read_bytes()
    ) != version:
        raise ValueError("Separate new registry snapshot")
    (cache / "version.json").write_text(json.dumps(version, sort_keys=True))
    ids = [k for k in sorted(rows) if not (cache / (k + ".json.gz")).exists()]
    for i in range(0, len(ids), 4):
        batch = ids[i : i + 4]
        args = {
            "filter.ids": ",".join(batch),
            "fields": "NCTId,LastUpdatePostDate,AdverseEventsModule",
            "pageSize": 10,
            "countTotal": "true",
            "format": "json",
        }
        data = get("studies?" + urlencode(args))
        if (
            data["totalCount"] != len(batch)
            or sorted(map(nct, data["studies"])) != batch
        ):
            raise ValueError("Incomplete registry results")
        for t in data["studies"]:
            k = nct(t)
            check_meta(t, rows[k])
            p = cache / (k + ".json.gz")
            tmp = p.with_suffix(".part")
            tmp.write_bytes(
                gzip.compress(
                    json.dumps(t, sort_keys=True, separators=(",", ":")).encode(),
                    mtime=0,
                )
            )
            tmp.replace(p)
        print("retrieved", batch, flush=True)
        time.sleep(1)
    if version != get("version"):
        raise ValueError("Registry changed during retrieval")


def entries(e, term):
    groups = {r["id"]: r for r in e["eventGroups"]}
    if len(groups) != len(e["eventGroups"]):
        raise ValueError("Duplicate groups")
    fields = {"organ": "", "assessment": "", "notes": ""}
    if term in [TOTAL, DEATHS]:
        prefix = "deaths" if term == DEATHS else "serious"
        terms = {
            i: [r.get(prefix + "Num" + k) for k in ("Affected", "AtRisk")]
            for i, r in groups.items()
        }
        present = any(v is not None for row in terms.values() for v in row)
    else:
        matches = [
            r
            for r in e.get("seriousEvents", [])
            if r.get("term", "").casefold() == term.casefold()
        ]
        if len(matches) > 1:
            raise ValueError("Repeated term " + term)
        present = bool(matches)
        item = matches[0] if present else {}
        fields = {
            "organ": item.get("organSystem", ""),
            "assessment": item.get("assessmentType", ""),
            "notes": item.get("notes", ""),
        }
        stats = item.get("stats", [])
        terms = {
            v["groupId"]: [v.get(k) for k in ("numAffected", "numAtRisk")]
            for v in stats
        }
        if len(terms) != len(stats) or set(terms) - set(groups):
            raise ValueError("Unverified term groups")
    return terms, fields, present


def cell(terms, k):
    a, n = terms.get(k, [None, None])
    if any(x is not None and (type(x) is not int or x < 0) for x in (a, n)) or (
        None not in (a, n) and a > n
    ):
        raise ValueError("Invalid participants")
    return a, n


def combine(terms, groups):
    if not groups or len(set(groups)) != len(groups):
        raise ValueError("Check arms")
    rows = [cell(terms, k) for k in groups]
    if any(n in (0, None) or a is None for a, n in rows):
        return None, None
    return sum(x for x, n in rows), sum(n for x, n in rows)


def fractions(r, e, term, labels=None):
    i, j, x, y = (str(r.a), str(r.b), r.left, r.right) if labels is None else labels
    u, v = prep.ids(i), prep.ids(j)
    if set(u) & set(v):
        raise ValueError("Cannot reuse a participant group")
    t, fields, present = entries(e, term)
    a, n = combine(t, u)
    b, m = combine(t, v)
    ok = n is not None and m is not None
    if ok and n + m > r.enrolled:
        raise ValueError("Overlapping arms " + r.trial + " " + term)
    status = "complete" if ok else ("incomplete" if present else "absent")
    output = dict(
        trial=r.trial,
        series=r.series,
        drug=x,
        against=y,
        previous=r.previous,
        term=term,
        left_arm=i,
        right_arm=j,
        status=status,
        a=a,
        n=n,
        b=b,
        m=m,
        **fields,
    )
    if ok:
        output.update(
            active_per_1000=1000 * a / n,
            control_per_1000=1000 * b / m,
            difference_per_1000=1000 * (a / n - b / m),
        )
    return output, [
        {
            "trial": r.trial,
            "term": term,
            "arm": k,
            "role": "active" if k in u else "comparator",
            "affected": cell(t, k)[0],
            "at_risk": cell(t, k)[1],
        }
        for k in u + v
    ]


def extract(cache, t):
    source = []
    profiles = []
    arms = []
    variants = []
    identified = []
    version = json.loads((cache / "version.json").read_bytes())["dataTimestamp"]
    for i, r in enumerate(t.itertuples()):
        b = gzip.decompress((cache / (r.trial + ".json.gz")).read_bytes())
        ae = check_meta(json.loads(b), r)
        source.append(
            {
                "trial": r.trial,
                "updated": r.updated,
                "registry": version,
                "sha256": hashlib.sha256(b).hexdigest(),
                "description": ae.get("description", ""),
                "window": ae.get("timeFrame", ""),
            }
        )
        for term in TERMS:
            z, rows = fractions(r, ae, term)
            if term in prep.TERMS and (z["status"] != "absent") != t.at[i, term]:
                raise ValueError("Term history changed")
            profiles.append(z)
            if z["status"] != "absent":
                arms.extend(rows)
                if term in FLARES:
                    identified.append(z)
            for sel in SPECIAL.get(r.trial, []):
                variants.append(fractions(r, ae, term, sel)[0])
    return [pd.DataFrame(v) for v in [profiles, source, arms, identified, variants]]


def receipt():
    return {
        str(k.relative_to(HERE)): stamp(k)
        for k in [
            rank.LOCK,
            original.RECEIPT,
            HERE / "additional_events.py",
            *[P / f for f in OUTPUT],
        ]
    }


def frozen():
    rank.frozen()
    if json.loads(LOCK.read_bytes()) != receipt():
        raise ValueError("Changed event download")
    t = read(P / OUTPUT[0])
    if (
        len(t) != 71 * len(TERMS)
        or t.duplicated(["term", "trial"]).any()
        or set(t.term) != set(TERMS)
    ):
        raise ValueError("Wrong event panel")
    return t


def run(cache, fetch, check):
    rank.frozen()
    t = prep.frozen()[0]
    if not cache:
        if fetch or not check:
            raise ValueError("Pass a cache")
        frozen()
        return
    if fetch:
        store(cache, t)
    tables = extract(cache, t)
    for k, v in zip(OUTPUT, tables, strict=True):
        publish(P / k, v, check)
    publish(LOCK, receipt(), check)
    q = frozen()
    print(q[q.term.isin(original.TERMS)].groupby(["term", "status"]).size())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, nargs="?")
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
