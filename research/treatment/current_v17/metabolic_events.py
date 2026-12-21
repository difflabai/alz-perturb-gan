"""Retrieve only the registered studies after freezing all predictions. Keep exact single terms."""

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import metabolic_rank as ranking
    from metabolic_rank import HERE, P, prep, publish, read, stamp
require_local(prep, ranking)
API = "https://clinicaltrials.gov/api/v2/"
TOTAL = "People with any serious report"
DEATHS = "Reported deaths"
TERMS = prep.TERMS + [TOTAL, DEATHS]
LIMIT = ["primary", "separate"]
FILES = ["counts.csv", "sources.csv"]
RECEIPT = P / "counts.json"


def get(url):
    for i in range(6):
        try:
            with urlopen(API + url, timeout=120) as f:
                return json.load(f)
        except (OSError, ValueError):
            if i == 5:
                raise
            time.sleep(2**i)


def nct(record):
    return record["protocolSection"]["identificationModule"]["nctId"]


def check_meta(record, r):
    p = record["protocolSection"]
    e = record["resultsSection"]["adverseEventsModule"]
    date = p["statusModule"]["lastUpdatePostDateStruct"]["date"]
    if (
        nct(record) != r.trial
        or date != r.updated
        or e.get("timeFrame", "") != r.window
        or prep.verify(e, r) != (r.active_label, r.control_label)
    ):
        raise ValueError("Registry record changed " + r.trial)
    return e


def store(cache, a):
    rows = {x.trial: x for x in a.itertuples()}
    if len(rows) != 26:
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


def record(arm, r, term):
    a, b = r.active, r.control
    groups = {g["id"]: g for g in arm["eventGroups"]}
    extra = {"organ": "", "assessment": "", "notes": ""}

    def total(group, prefix):
        return [groups[group].get(prefix + "Num" + k) for k in ["Affected", "AtRisk"]]

    def measure(group, d):
        return [d.get(group, {}).get(k) for k in ["numAffected", "numAtRisk"]]

    if term in (TOTAL, DEATHS):
        prefix = "serious" if term == TOTAL else "deaths"
        pair = total(a, prefix) + total(b, prefix)
        present = any(k is not None for k in pair)
    else:
        q = [
            elt
            for elt in arm["seriousEvents"]
            if elt["term"].casefold() == term.casefold()
        ]
        if len(q) > 1:
            raise ValueError("Ambiguous exact term")
        present = bool(q)
        item = q[0] if present else {}
        extra = {
            "organ": item.get("organSystem", ""),
            "assessment": item.get("assessmentType", ""),
            "notes": item.get("notes", ""),
        }
        stats = item.get("stats", [])
        by = {z["groupId"]: z for z in stats}
        if len(by) != len(stats) or set(by) - set(groups):
            raise ValueError("Invalid serious event table")
        pair = measure(a, by) + measure(b, by)
    if any(k is not None and (type(k) is not int or k < 0) for k in pair):
        raise ValueError("Invalid counts")
    for x, n in [pair[:2], pair[2:]]:
        if x is not None and n is not None and x > n:
            raise ValueError("Invalid fraction")
    available = all(x is not None for x in pair) and min(pair[1::2]) > 0
    if available and max(pair[1::2]) > r.enrolled:
        raise ValueError("Denominator exceeds enrollment")
    status = "complete" if available else "incomplete" if present else "absent"
    z = dict(
        trial=r.trial,
        drug=r.drug,
        parent=r.parent,
        group=r.group,
        active=r.active,
        control=r.control,
        previous=r.previous,
        term=term,
        status=status,
        **extra,
    )
    return {**z, **dict(zip(["a", "n", "b", "m"], pair, strict=True))}


def extract(cache, t):
    source = []
    profiles = []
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
            z = record(ae, r, term)
            if term in prep.TERMS and (z["status"] != "absent") != t.at[i, term]:
                raise ValueError("Term history changed")
            profiles.append(z)
    out = pd.DataFrame(profiles)
    return out, pd.DataFrame(source)


def receipt():
    return {
        str(k.relative_to(HERE)): stamp(k)
        for k in [ranking.LOCK, HERE / "metabolic_events.py", *[P / f for f in FILES]]
    }


def frozen():
    ranking.frozen()
    if json.loads(RECEIPT.read_bytes()) != receipt():
        raise ValueError("Changed event download")
    t = read(P / FILES[0])
    if (
        len(t) != 208
        or t.duplicated(["term", "trial"]).any()
        or set(t.term) != set(TERMS)
    ):
        raise ValueError("Wrong event panel")
    return t


def run(cache, fetch, check):
    ranking.frozen()
    t = prep.frozen()[0]
    if not cache:
        if fetch or not check:
            raise ValueError("Pass a cache")
        frozen()
        return
    if fetch:
        store(cache, t)
    out, sources = extract(cache, t)
    for k, v in zip(FILES, [out, sources], strict=True):
        publish(P / k, v, check)
    publish(RECEIPT, receipt(), check)
    q = frozen()
    print(q.groupby(["term", "status"]).size())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, nargs="?")
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
