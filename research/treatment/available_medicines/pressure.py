"""Arithmetic sensitivity of a cluster trial using only published aggregates."""

from __future__ import annotations

import argparse
import hashlib
import math
from collections import defaultdict
from pathlib import Path

from extract import tsv
from registry import HERE, check, read_csv, save_csv, session

# Participants at enrollment from reporting summary pp 2-3 and Figure 2 C10:C11.
ENROLLED = (17407, 16588)
FOLLOWED = (15972, 15072)  # general clinical follow-up, not cognitive denominators
DEATHS = (1269, 1392)  # supplementary Table 2
COLUMNS = ("cases", "n", "cases_control", "n_control")


def verify_sources(cache, download):
    from openpyxl import load_workbook

    cache.mkdir(exist_ok=True, parents=True)
    paths = []
    for row in read_csv(HERE / "crhcp_inputs.csv"):
        path = cache / row["file"]
        if download and not path.is_file():
            r = session().get(row["url"], timeout=90)
            r.raise_for_status()
            check(
                hashlib.sha256(r.content).hexdigest() == row["sha256"], "Changed source"
            )
            path.write_bytes(r.content)
        check(
            hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"],
            "Archive mismatch",
        )
        paths.append(path)
    for i, path in enumerate(paths[2:]):
        w = load_workbook(path, read_only=True, data_only=False)
        try:
            sheet = w["Sheet1"]
            if i == 0:
                check(
                    tuple(sheet[f"C{r}"].value for r in [10, 11]) == ENROLLED,
                    "Enrollment",
                )
                check(
                    (sheet["C1"].value, sheet["K1"].value) == ("Baseline", 48), "Visits"
                )
                # Ignore interpolated values in unlabelled column J.
                change = [sheet[f"K{r}"].value - sheet[f"C{r}"].value for r in [2, 3]]
                check(
                    math.isclose(change[0] - change[1], -21.7),
                    "Change of displayed means",
                )
            else:
                check(sheet["B3"].value == "DEMENTIA", "Endpoint")
                for item in tsv("crhcp.tsv"):
                    if not item["location"].startswith("Figure 3 "):
                        continue
                    a, b = item["location"].split()[-2:]
                    source = tuple(
                        int(u) for c in [a, b] for u in (sheet[c].value).split("/")
                    )
                    check(
                        source == tuple(int(item[k]) for k in COLUMNS),
                        "Cell value changed",
                    )
                check(
                    sheet["J3"].value.strip() == "0.85 (0.76, 0.95)"
                    and sheet["L3"].value.strip() == "0.88 (0.79, 0.98)",
                    "Cluster estimates",
                )
        finally:
            w.close()
    print("Four source file digests and selected workbook entries verified")


def standardize(rows):
    """Use common pooled weights within one partition. Do not pool across partitions."""
    total = sum(n + m for x, n, y, m in rows)
    a = b = 0
    for x, n, y, m in rows:
        check(0 <= x <= n and 0 <= y <= m and min(n, m) > 0, "Counts")
        w = (n + m) / total
        a += w * x / n
        b += w * y / m
    return 100 * a, 100 * b, 100 * (a - b)


def by_partition(data):
    partitions = defaultdict(list)
    for r in data:
        partitions[r["partition"]].append(tuple(int(r[k]) for k in COLUMNS))
    check(len(partitions["all"]) == 1, "Overall rate")
    overall = partitions["all"][0]
    for k, group in partitions.items():
        check(
            tuple(map(sum, zip(*group, strict=True))) == overall,
            f"Incomplete partition: {k}",
        )
        a, b, d = standardize(group)
        yield {
            "partition": k,
            "strata": len(group),
            "program_per_100": a,
            "usual_per_100": b,
            "difference_pp": d,
        }


def alive_scenarios(data):
    """Hypothetical status at four years. The cognitive assessments exclude deaths.

    Event-free is alive and no dementia. Unknowns can include both unascertained
    deaths and people without a cognitive assessment. This is not an estimator
    of the trial's time-to-event or multiple-imputation model.
    """
    x, n, y, m = next(
        tuple(int(r[k]) for k in COLUMNS) for r in data if r["partition"] == "all"
    )
    a, b = ENROLLED
    u, v = a - n - DEATHS[0], b - m - DEATHS[1]
    check(
        min(u, v) > 0
        and max(n + DEATHS[0] - FOLLOWED[0], m + DEATHS[1] - FOLLOWED[1]) <= 0,
        "Person accounting",
    )
    for case, s, t in [
        ("neither", 0, 0),
        ("both_half", 0.5, 0.5),
        ("both_all", 1, 1),
        ("program_only", 1, 0),
        ("usual_only", 0, 1),
    ]:
        p = (n - x + s * u) / a
        q = (m - y + t * v) / b
        yield {
            "assumption": case,
            "unknown_program": u,
            "unknown_usual": v,
            "program_fraction_good": s,
            "usual_fraction_good": t,
            "program_per_100": 100 * p,
            "usual_per_100": 100 * q,
            "difference_pp": 100 * (p - q),
        }


def run(folder):
    data = tsv("crhcp.tsv")
    save_csv(folder / "crhcp_adjustment.csv", list(by_partition(data)))
    save_csv(folder / "crhcp_missing.csv", list(alive_scenarios(data)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--tables", type=Path, default=HERE / "tables")
    a = p.parse_args()
    if a.download and not a.cache:
        p.error("--download needs --cache")
    if a.cache:
        verify_sources(a.cache, a.download)
    run(a.tables)
