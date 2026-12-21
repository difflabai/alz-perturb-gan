"""Fetch only the registered trial records. No automatic substitution of an updated version."""

import argparse
import gzip
import json
import time
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import memory_rank as rank
    from memory_rank import P, publish, stamp
require_local(rank)
CAL = "NCT01984164"
AVEC = "NCT00605072"
CEDAR = "NCT02646982"
EXPECTED = {CAL: "2021-02-21", AVEC: "2013-02-15", CEDAR: "2022-12-01"}
API = "https://clinicaltrials.gov/api/v2/"
SOURCES = P / "registries.csv"


def load(url):
    for j in range(5):
        try:
            with urlopen(API + url, timeout=75) as h:
                return json.load(h)
        except (OSError, ValueError):
            if j == 4:
                raise
            time.sleep(2**j)


def verify(study, key):
    a = study["protocolSection"]
    if (
        a["identificationModule"]["nctId"] != key
        or a["statusModule"]["lastUpdatePostDateStruct"]["date"] != EXPECTED[key]
    ):
        raise ValueError("Changed trial " + key)
    return study["resultsSection"]


def fetch(cache):
    version = load("version")
    cache.mkdir(exist_ok=True, parents=True)
    for key in EXPECTED:
        dest = cache / (key + ".json.gz")
        if dest.exists():
            continue
        record = load("studies/" + key)
        verify(record, key)
        b = json.dumps(record, separators=(",", ":"), sort_keys=True).encode()
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(gzip.compress(b, mtime=0))
        tmp.replace(dest)
    if version != load("version"):
        raise ValueError("Registry changed")


def records(cache, check):
    data = {}
    rows = []
    for key, date in EXPECTED.items():
        f = cache / (key + ".json.gz")
        with gzip.open(f) as h:
            r = json.load(h)
        data[key] = verify(r, key)
        rows.append(
            {
                "trial": key,
                "updated": date,
                "link": API + "studies/" + key,
                "sha256": stamp(f),
            }
        )
    publish(SOURCES, pd.DataFrame(rows), check)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("cache", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    rank.frozen()
    if a.fetch:
        fetch(a.cache)
    print("Registered trials", list(records(a.cache, a.check)))
