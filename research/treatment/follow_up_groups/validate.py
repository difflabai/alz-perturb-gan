"""Independent read of the newly used event fields in alternative MEPS releases."""

import csv
import hashlib
import importlib
from urllib.request import urlopen

import pandas as pd

from baseline import HERE, KEY, STUDY, args, files, save

old = importlib.import_module("verify")


def run(a):
    files.verify(a.cache, a.download)
    if STUDY == "copd":
        for m in csv.DictReader(
            (HERE / "alternate_conditions.csv").read_text().splitlines()
        ):
            old.LINKS[m["module"]] = m
    out = []
    for (role, year), r in files.MAPPING.items():
        if role == "panel":
            cols = {
                "copd": ["IPDISY1", "ERTOTY1", "IPDISY2"],
                "osteo": ["IPDISY1", "ERTOTY1", "WLKLIM3", "STPDIF3"],
                "alz": ["ADLHLP3", "IADLHP3"],
            }[STUDY]
        elif role == "condition" and STUDY == "copd":
            cols = ["IPNUM", "ERNUM"] if year < 2021 else ["IPCOND", "ERCOND"]
            cols += (
                ["ICD9CODX", "CCCODEX"]
                if year < 2016
                else ["ICD10CDX", "CCSR1X", "CCSR2X", "CCSR3X"]
                + (["CCSR4X"] if year >= 2022 else [])
            )
        else:
            continue
        n = r["module"]
        m = old.LINKS[n]
        p = a.cache / "raw" / (n + m["kind"])
        if not p.exists() and a.download:
            with urlopen(m["url"], timeout=150) as f:
                b = f.read()
            if hashlib.sha256(b).hexdigest() != m["sha256"]:
                raise ValueError("Updated source")
            with p.open("xb") as f:
                f.write(b)
        if hashlib.sha256(p.read_bytes()).hexdigest() != m["sha256"]:
            raise ValueError(n)
        t = files.fixed(a.cache, role, year, KEY + cols)
        bad, ext = old.other(a.cache / "raw", n, t)
        if bad:
            raise ValueError((n, bad))
        out.append(
            {
                "module": n,
                "role": role,
                "year": year,
                "fields": "|".join(KEY + cols),
                "cells": t.size,
                "format": ext,
                "sha256": m["sha256"],
            }
        )
    report = pd.DataFrame(out)
    print(len(report), "files", report.cells.sum(), "verified cells")
    save(report, "verified", a.write)


if __name__ == "__main__":
    run(args())
