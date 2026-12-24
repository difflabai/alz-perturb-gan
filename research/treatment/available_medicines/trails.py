"""Reconcile the baseline Trail Making Part B summary by two distinct partitions of each arm."""

from __future__ import annotations

import math
import re
from xml.etree import ElementTree as ET

import crosscheck
from archive_check import HISTORY
from documents import article_id
from extract import tsv
from registry import check, read_csv


def combine(groups):
    """Compute sample mean and SD from nonoverlapping strata with sample SDs."""
    check(
        groups
        and all(
            type(n) is int and n > 0 and sd >= 0 and (n > 1 or sd == 0)
            for n, _, sd in groups
        ),
        "Invalid group",
    )
    n = sum(k for k, _, _ in groups)
    check(n > 1, "Need observations")
    mean = sum(k * a for k, a, s in groups) / n
    ss = sum((k - 1) * s * s + k * (a - mean) ** 2 for k, a, s in groups)
    return n, mean, math.sqrt(ss / (n - 1))


def restore(r):
    n = int(r["total"])
    top = int(r["at_cap"])
    a = combine(
        [(n - top, float(r["below_mean"]), float(r["below_sd"])), (top, 300, 0)]
    )
    b = combine(
        [
            (int(r["completed"]), float(r["complete_mean"]), float(r["complete_sd"])),
            (int(r["dropout"]), float(r["dropout_mean"]), float(r["dropout_sd"])),
        ]
    )
    check(n == a[0] == b[0], "Group membership")
    # With fixed mean and known ceiling counts, setting everyone else equal minimizes variance.
    # Use the highest mean within the printed rounding interval for a conservative floor.
    mean = float(r["mean"])
    minimum = (300 - (mean + 0.05)) * math.sqrt(n * top / ((n - top) * (n - 1)))
    for partition in (a, b):
        check(
            abs(partition[1] - mean) < 0.1
            and abs(partition[2] - float(r["table_sd"])) < 0.11,
            "Revisit rounded inputs",
        )
    return {
        "arm": r["arm"],
        "split_by_time_mean": a[1],
        "split_by_time_sd": a[2],
        "split_by_completion_mean": b[1],
        "split_by_completion_sd": b[2],
        "sd_floor": minimum,
        "paragraph_possible": int(float(r["paragraph_sd"]) + 0.05 >= minimum),
    }


def check_manuscript(cache, rows):
    doc = ET.parse(cache / "papers" / "PMC7411539.xml").getroot()
    check(article_id(doc) == "7411539", "Unexpected study")
    table = crosscheck.cells(doc, "zoi200465t1", 39, [1, 2])
    body = " ".join(
        " ".join(" ".join(p.itertext()) for p in doc.findall(".//body//p")).split()
    )
    for i, r in enumerate(rows):
        check(
            [float(r["mean"]), float(r["table_sd"])] == [float(v) for v in table[i]],
            "Table B",
        )
        labels = [
            r["mean"] + " [" + r["paragraph_sd"] + "] seconds",
            r["at_cap"] + " individuals [",
            r["below_mean"] + " (" + r["below_sd"] + ") seconds",
        ]
        check(all(label in body for label in labels), "Narrative B")
    check(
        re.search(r"300 seconds on the TMT Part B at baseline", body),
        "Ceiling definition",
    )


def recalculate(cache=None):
    rows = tsv("extension/history/trails.tsv")
    if cache:
        check_manuscript(cache, rows)
    result = [restore(r) for r in rows]
    check(
        [r["arm"] for r in result] == ["lisinopril", "candesartan"]
        and [r["paragraph_possible"] for r in result] == [1, 0],
        "SD discrepancy changed",
    )
    return result


def validate(cache=None):
    for r, a in zip(recalculate(cache), read_csv(HISTORY / "trails.csv"), strict=True):
        check(r.keys() == a.keys() and r["arm"] == a["arm"], "Reconstruction")
        for k in r.keys() - {"arm"}:
            check(
                math.isclose(float(a[k]), r[k], abs_tol=1e-10, rel_tol=0),
                "Trail summary",
            )
