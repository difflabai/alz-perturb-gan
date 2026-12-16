"""Read public MEPS files in memory and return aggregate comparison cohorts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SET = json.loads((HERE / "design.json").read_text())
STUDY = SET["study"]
YEARS = range(2008, 2024)
KEY = ["PANEL", "DUPERSID"]
BASIC = [
    "AGE1X",
    "RACEAX",
    "RACEBX",
    "RACEWX",
    "HISPANX",
    "MARRY1X",
    "RTHLTH1",
    "MNHLTH1",
    "POVCATY1",
    "INSCOVY1",
    "HIBPDXY1",
    "CHOLDXY1",
    "ARTHDXY1",
    "CHDDXY1",
    "MIDXY1",
    "STRKDXY1",
    "EMPHDXY1",
    "ASTHDXY1",
    "CHBRON1",
    "CANCERY1",
    "WLKLIM1",
    "WLKDIF1",
    "STPDIF1",
    "ADLHLP1",
    "IADLHP1",
    "COGLIM1",
    "SEX",
    "REGION1",
    "LONGWT",
    "DIED",
    "ALL5RDS",
]
EXAM = HERE.parent / "survey_exams"
PAIRS = pd.read_csv(EXAM / "pairs.csv", keep_default_na=False)
GROUPS = pd.read_csv(EXAM / "groups.csv", keep_default_na=False)
with (HERE / "sources.csv").open() as f:
    MAPPING = {(r["role"], int(r["year"])): r for r in csv.DictReader(f)}


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "cache", type=Path, help="MEPS data directory outside the repository"
    )
    p.add_argument("--write", action="store_true", help="Rewrite aggregate results")
    p.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing public files under AHRQ terms",
    )
    a = p.parse_args()
    a.cache = a.cache.resolve()
    if a.cache.is_relative_to(HERE.parents[2]):
        raise ValueError("Keep raw data outside this repository.")
    return a


def save(frame, name, write):
    content = frame.to_csv(
        index=False, lineterminator="\n", float_format="%.8g"
    ).encode()
    path = HERE / (name + ".csv")
    if write:
        path.write_bytes(content)
    elif not path.exists() or path.read_bytes() != content:
        raise ValueError(f"Replay mismatch: {name}")


def verify(cache, download=False):
    for r in MAPPING.values():
        for source, folder, ext in [
            ("layout", "docs", "su.txt"),
            ("data", "raw", "dat.zip"),
        ]:
            p = cache / folder / (r["module"] + "." + ext)
            if not p.exists() and download:
                with urlopen(r[source], timeout=180) as h:
                    data = h.read()
                if hashlib.sha256(data).hexdigest() != r[source + "_sha256"]:
                    raise ValueError("Updated source, review before rerunning")
                p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with p.open("xb") as h:
                    h.write(data)
            if hashlib.sha256(p.read_bytes()).hexdigest() != r[source + "_sha256"]:
                raise ValueError("Input changed: " + p.name)


def layout(cache, n):
    text = (cache / "docs" / (n + ".su.txt")).read_text(encoding="latin1")
    return {
        k: (int(place) - 1, int(w), bool(marker), int(digits or 0))
        for place, k, marker, w, digits in re.findall(
            r"@\s*(\d+)\s+([a-zA-Z0-9_]+)\s+(\$?)(\d+)\.(\d*)", text
        )
    }


def decode(buf, width, columns, fieldmap):
    if len(buf) % width:
        raise ValueError("Nonuniform record width")
    ret = {}
    for key in columns:
        start, w, char, digits = fieldmap[key]
        if start + w > width:
            raise ValueError("Review layout")
        data = np.ndarray(
            (len(buf) // width,),
            dtype=f"|S{w}",
            buffer=buf,
            offset=start,
            strides=(width,),
        )
        if char:
            s = pd.Series(data).str.decode("latin1").str.strip()
        else:
            s = pd.Series(np.char.strip(data))
            vals = pd.to_numeric(s, errors="coerce")
            if (vals.isna() & ~s.isin([b"", b"."])).any():
                raise ValueError("Bad numeric field " + key)
            if digits:
                explicit = np.char.find(data, b".") >= 0
                vals = vals.where(explicit, vals / (10**digits))
            s = vals
        ret[key] = s
    return pd.DataFrame(ret)


def fixed(cache, role, year, columns):
    n = MAPPING[role, year]["module"]
    fmap = layout(cache, n)
    with zipfile.ZipFile(cache / "raw" / (n + ".dat.zip")) as z:
        (name,) = [x for x in z.namelist() if x.lower().endswith(".dat")]
        with z.open(name) as h:
            width = len(h.readline())
        return decode(z.read(name), width, columns, fmap)


def id_update(frame, year):
    # The 2017–18 longitudinal file uses the new ten-character person key
    # while the linked year-one event files still use the old eight characters.
    if year == 2017:
        if not (frame.DUPERSID.str.len() == 8).all():
            raise ValueError("Unexpected 2017 identifier width")
        frame["DUPERSID"] = "22" + frame.DUPERSID
    return frame


def medicine(cache, y):
    base = KEY + ["RXBEGYRX", "PURCHRD", "PCIMPFLG"]
    need_add = y < 2013
    r = fixed(
        cache, "purchases", y, base + (["RXRECIDX"] if need_add else ["RXDRGNAM"])
    )
    r = r.loc[(r.PANEL == y - 1995) & r.PURCHRD.isin([1, 2])].copy()
    if need_add:
        g = fixed(cache, "generic", y, ["DUPERSID", "RXRECIDX", "RXDRGNAM"])
        r = r.merge(g, on=["DUPERSID", "RXRECIDX"], how="left", validate="1:1")
        if r.RXDRGNAM.isna().any():
            raise ValueError("Unmatched medicine record")
        r = r.drop(columns="RXRECIDX")
    r["drug"] = r.RXDRGNAM.str.lower().str.strip()
    return id_update(r.drop(columns="RXDRGNAM"), y)


def condition(cache, panel_start, y):
    new = y >= 2016
    cols = (
        ["ICD10CDX", "CCSR1X", "CCSR2X", "CCSR3X"] + (["CCSR4X"] if y >= 2022 else [])
        if new
        else ["ICD9CODX", "CCCODEX"]
    )
    v = fixed(cache, "condition", y, KEY + cols)
    v = v.loc[v.PANEL.eq(panel_start - 1995)].copy()
    if panel_start == 2017:
        v = id_update(v, y)
    if new:
        broad = v[cols[1:]]
        code = v.ICD10CDX.str[:3]
        armleg = broad.isin(["INJ041", "INJ042", "INJ043"]).any(axis=1) | code.isin(
            ["S42", "S52", "S62", "S72", "S82", "S92"]
        )
        fracture = (
            armleg
            | broad.isin(["INJ039", "INJ040"]).any(axis=1)
            | code.isin(["S22", "S32"])
        )
        bone = broad.isin(["MUS013"]).any(axis=1) | code.isin(["M80", "M81"])
    else:
        code = v.ICD9CODX.str[:3]
        armleg = v.CCCODEX.isin(["226", "229", "230"]) | code.isin(
            [str(k) for k in range(810, 830)]
        )
        fracture = (
            armleg
            | v.CCCODEX.eq("231")
            | code.isin(["805", "806", "807", "808", "809"])
        )
        bone = v.CCCODEX.eq("206")
    return (
        v[KEY]
        .assign(fracture=fracture, limb=armleg, bone=bone)
        .groupby(KEY, as_index=False)
        .max()
    )


def panel(cache, y, follow=False):
    fmap = layout(cache, MAPPING["panel", y]["module"])
    diabetes = "DIABDXY1" if "DIABDXY1" in fmap else "DIABDXY1_M18"
    school = "EDUCYR" if "EDUCYR" in fmap else "EDUYRDG"
    fields = KEY + BASIC + [diabetes, school]
    if STUDY == "copd":
        if follow:
            fields += ["STPDIF3", "WLKDIF3", "WLKLIM3"]
        if "ADSMOK2" in fmap:
            fields += ["ADSMOK2"]
    elif STUDY == "alz":
        if follow:
            fields += ["COGLIM3"]
        if y >= 2013:
            fields += ["DFCOG2"]
            if follow:
                fields += ["DFCOG4"]
    v = fixed(cache, "panel", y, fields).rename(columns={diabetes: "diabetes"})
    if v.duplicated(KEY).any() or not v.PANEL.eq(y - 1995).all():
        raise ValueError("Unexpected panel")
    v["school"] = pd.cut(
        v[school],
        [-0.1, 11, 12, 17] if school == "EDUCYR" else [0.1, 2, 4, 9],
        labels=False,
    )
    v = v.drop(columns=school)
    v = v[v.LONGWT.gt(0) & v.AGE1X.ge(SET["age"])].copy()
    v["age"] = v.AGE1X.clip(upper=80)
    v["weight"] = v.LONGWT / len(YEARS)
    v["year"] = y
    if STUDY == "osteo":
        for year in [y, y + 1] if follow else [y]:
            col = condition(cache, y, year)
            for key in ["fracture", "limb", "bone"]:
                col[key] = col[key].astype(int)
            keys = ["fracture", "limb", "bone"]
            if year != y:
                col = col.rename(columns={k: "after_" + k for k in keys})
                keys = ["after_" + k for k in keys]
            v = v.merge(col, on=KEY, how="left", validate="1:1")
            v[keys] = v[keys].fillna(0)
    return v


def inputs(cache, follow=False):
    design = fixed(cache, "variance", 2024, KEY + ["STRA9624", "PSU9624"])
    clusters = (
        design[["STRA9624", "PSU9624"]]
        .drop_duplicates()
        .rename(columns={"STRA9624": "SDMVSTRA", "PSU9624": "SDMVPSU"})
        .assign(cycle=0)
    )
    if clusters.groupby("SDMVSTRA").size().min() < 2:
        raise ValueError("Singleton stratum")
    people = pd.concat([panel(cache, y, follow) for y in YEARS], ignore_index=True)
    people = (
        people.merge(design, on=KEY, how="left", validate="1:1")
        .rename(columns={"STRA9624": "SDMVSTRA", "PSU9624": "SDMVPSU"})
        .assign(cycle=0)
    )
    if people[["SDMVSTRA", "SDMVPSU"]].isna().any().any():
        raise ValueError("Missing pooled design")
    raw = pd.concat([medicine(cache, y) for y in YEARS], ignore_index=True)
    rx = raw.merge(people[KEY], how="inner", on=KEY, validate="m:1")
    return people, rx, clusters
