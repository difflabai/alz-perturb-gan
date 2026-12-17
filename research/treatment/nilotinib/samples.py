"""Reconcile only published sample labels. No name matching by expression or position."""

from __future__ import annotations

import csv
import gzip
import re
from collections import Counter, defaultdict
from xml.etree import ElementTree

import numpy as np
from openpyxl import load_workbook

from sources import save, source

DRUG = "Nilotinib"
CONTROL = "Placebo"
ARMS = (DRUG, CONTROL)
VISITS = (0, 6, 12)


def rows_by_feature(sheet):
    rows = sheet.iter_rows(max_col=sheet.max_column, values_only=True)
    names, labels = next(rows), next(rows)
    values = {}
    for row in rows:
        if not row[5] or row[5] in values:
            raise ValueError("Expected unique named microRNAs")
        values[row[5]] = row
    return names, labels, values


def study_data(cache):
    book = load_workbook(source(cache, "matrix.xlsx"), read_only=True, data_only=True)
    names, labels, tab = rows_by_feature(book.worksheets[0])
    cols, groups, stats = rows_by_feature(book.worksheets[1])
    book.close()
    if len(set(names[6:])) != len(names) - 6 or len(tab) != 1085 or len(stats) != 1050:
        raise ValueError("Unexpected normalized data dimensions")
    replicate = [
        (names.index(name), i) for i, name in enumerate(cols) if i >= 12 and name
    ]
    if sorted(c for c, _ in replicate) != [
        c for c in range(6, len(names)) if not labels[c].endswith("-6m")
    ]:
        raise ValueError(
            "Statistics sheet should repeat baseline and final visits once"
        )
    for c, i in replicate:
        if groups[i] != labels[c] or any(tab[f][c] != stats[f][i] for f in stats):
            raise ValueError("Conflicting arm or value in the statistics sheet")
    features = sorted(stats)
    data = np.array([tab[f][6:] for f in features], float).T
    if (
        not np.isfinite(data).all()
        or data.min() < 0
        or np.unique(data, axis=0).shape != data.shape
    ):
        raise ValueError("Incomplete, negative or duplicated profile")
    within = np.array([[stats[f][j] for j in (7, 10)] for f in features], float)
    # Named in the paper is not necessarily a member of the reported set of 17.
    root = ElementTree.parse(source(cache, "paper.xml"))
    paper = " ".join("".join(root.find(".//body").itertext()).split())
    mentioned = set(re.findall(r"hsa-[a-zA-Z0-9-]+", paper))
    if "placebo (n = 11) and nilotinib groups (n = 12)" not in paper:
        raise ValueError("Check the source group sizes")
    return names[6:], labels[6:], features, np.log2(data + 1), within, mentioned


def records(cache):
    fields = {}
    with gzip.open(source(cache, "meta.txt.gz"), "rt") as f:
        for row in csv.reader(f, delimiter="\t"):
            if not row or not row[0].startswith("!Sample_"):
                continue
            name = row[0][8:]
            values = row[1:]
            if name == "characteristics_ch1":
                name = values[0].split(": ")[0]
                if not all(item.startswith(name + ": ") for item in values):
                    raise ValueError("Inconsistent metadata")
                values = [s.split(": ", 1)[1] for s in values]
            if name in ("title", "treatment", "time point", "description"):
                if name in fields and fields[name] != values:
                    raise ValueError("Conflicting metadata rows")
                fields[name] = values
    seen = set()
    arms = {}
    for title, group, visit, sample in zip(
        *(fields[k] for k in ("title", "treatment", "time point", "description")),
        strict=True,
    ):
        stem, end = title.split("-")
        # "07-BSL" and "7-12" share the same numeric part.
        person = int(stem)
        time = 0 if end == "BSL" else int(end)
        if visit != f"{time}m" or time not in VISITS or group not in ARMS:
            raise ValueError("Inconsistent visit or treatment")
        if (person, time) in seen or arms.setdefault(person, group) != group:
            raise ValueError("Ambiguous or inconsistent participant key")
        seen.add((person, time))
        yield person, time, group, sample


def match(names, labels, meta, rule):
    def canonical(s):
        key = re.sub(r"_S\d+$", "", s)
        if rule != "literal":
            key = key.replace("-", "")
        if rule == "two_edits":
            # Exploratory only. No inference from position for the two unlabelled columns.
            key = {
                "NIALDSCRN021SCRN": "NILADSCRN021SCRN",
                "NILADSCRN40SCRN": "NILADSCRN040SCRN",
            }.get(key, key)
        return key

    index = {canonical(name): i for i, name in enumerate(names)}
    if len(index) != len(names) or len({canonical(r[3]) for r in meta}) != len(meta):
        raise ValueError("Ambiguous sample key")
    matched = defaultdict(dict)
    for person, time, arm, desc in meta:
        i = index.get(canonical(desc))
        if i is None:
            continue
        if labels[i] != f"{arm}-{time}m":
            raise ValueError("Conflicting arm or visit across sources")
        matched[arm, person][time] = i
    return matched


def changes(mat, matched, month):
    out = []
    for arm in ARMS:
        pairs = [
            mat[visits[month]] - mat[visits[0]]
            for (g, _), visits in sorted(matched.items())
            if arm == g and 0 in visits and month in visits
        ]
        out.append(np.array(pairs))
    return out


def audit(names, labels, meta):
    tally = Counter(labels)
    geo = Counter((arm, v) for _, v, arm, _ in meta)
    matches = {
        r: match(names, labels, meta, r) for r in ("literal", "standard", "two_edits")
    }
    rows = []
    for arm in ARMS:
        for visit in VISITS:
            row = {
                "arm": arm,
                "month": visit,
                "sheet": tally[f"{arm}-{visit}m"],
                "records": geo[arm, visit],
            }
            for rule, m in matches.items():
                row[rule] = sum(visit in cols for (g, _), cols in m.items() if g == arm)
                row[rule + "_pairs"] = (
                    sum(
                        visit in cols and 0 in cols
                        for (g, _), cols in m.items()
                        if g == arm
                    )
                    if visit
                    else ""
                )
            rows.append(row)
    save("coverage.csv", rows)
    return matches
