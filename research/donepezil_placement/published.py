"""Recover printed trial landmarks, risk sets and the pooled donepezil curve."""

import argparse
import itertools
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from score import exact_area, observed
from source import paths, table

MONTHS = [6, 12, 24, 36, 48]


def textpage(pdf, n, mode):
    return subprocess.check_output(
        ["pdftotext", "-f", str(n), "-l", str(n), mode, str(pdf), "-"], text=True
    ).replace("·", ".")


def printed(pdf, write):
    all_rows = []
    for page, groups in [
        (4, ["A", "B", "C", "D"]),
        (
            8,
            [
                "continue",
                "stop",
                "stop_minus_continue",
                "without_memantine",
                "memantine",
                "memantine_minus_without",
            ],
        ),
    ]:
        s = textpage(pdf, page, "-layout").split(
            "Probability of NHP by time after randomisation"
        )[1]
        for m in MONTHS:
            line = re.search(rf"^\s*{m}\s+(.+)$", s, re.MULTILINE)[1]
            triples = []
            for val, interval in re.findall(r"([–\-\d.]+)\s+\(([^)]+)\)", line):
                bounds = (
                    interval.split(" to ")
                    if " to " in interval
                    else interval.split("–")
                )
                triples.append((val, *bounds))
            for group, values in zip(groups, triples, strict=True):
                estimate, low, high = [float(v.replace("–", "-")) for v in values]
                all_rows.append(
                    (group, m, estimate, low, high, low <= estimate <= high)
                )
    tab = pd.DataFrame(
        all_rows,
        columns=[
            "group",
            "month",
            "risk_or_difference",
            "lower",
            "upper",
            "bounds_ordered",
        ],
    )
    table(tab, "published_landmarks.csv", write)
    raw = textpage(pdf, 6, "-raw")
    arms = list("ABCD")
    vals = re.search(
        r"Cumulative probability of NHP\n((?:\d+\n){24})Numberatrisk", raw
    )[1]
    risk_sets = np.array(list(map(int, vals.split()))).reshape(6, 4)
    table(
        pd.DataFrame(
            [
                (arm, m, n)
                for m, ns in zip([0, *MONTHS], risk_sets)
                for arm, n in zip(arms, ns)
            ],
            columns=["arm", "month", "at_risk"],
        ),
        "at_risk.csv",
        write,
    )
    current, _ = observed()
    check = tab[tab.group.isin(arms)].copy()
    check["vector_risk"] = [current.loc[r.month, r.group] for r in check.itertuples()]
    check["difference_points"] = 100 * (check.vector_risk - check.risk_or_difference)
    table(check, "figure_table_audit.csv", write)
    return tab


def pooled(pdf, tab, write):
    elements = list(paths(pdf))
    (axis,) = [
        v
        for _, v in elements
        if len(v) == 2
        and 106.9 < v[0, 0] < 107
        and 505 < v[0, 1] < 505.1
        and 365 < v[1, 1] < 366
    ]
    # Axis tick positions in panel B; upper and lower endpoints share the same x.
    ticks = sorted(
        v[0, 0]
        for _, v in elements
        if len(v) == 2
        and abs(v[0, 0] - v[1, 0]) < 0.01
        and abs(v[0, 1] - 504.84) < 0.6
        and 3.3 < v[1, 1] - v[0, 1] < 3.6
    )
    assert len(ticks) == 9
    rows = []
    for arm, red in [("continue", 11), ("stop", 70)]:
        pieces = [
            v
            for rgb, v in elements
            if rgb[0] == red
            and len(v) > 2
            and 385 < v[:, 1].min()
            and v[:, 1].max() < 506
            and np.ptp(v[:, 0]) > 2
            and np.ptp(v[:, 1]) > 0
        ]
        pts = np.concatenate(sorted(pieces, key=lambda v: v[0, 0]))
        rows.append((arm, 0.0, 0.0))
        for prev, cur in itertools.pairwise(pts):
            if prev[1] - cur[1] > 0.1:
                t = (cur[0] - ticks[0]) * 48 / (ticks[-1] - ticks[0])
                p = (axis[0, 1] - cur[1]) / (axis[0, 1] - axis[1, 1])
                rows.append((arm, t, p))
    steps = pd.DataFrame(rows, columns=["arm", "month", "risk"])
    table(steps, "pooled_steps.csv", write)
    result = []
    for m in MONTHS:
        row = []
        for arm in ["stop", "continue"]:
            part = steps[steps.arm == arm]
            row.append((part[part.month <= m].risk.iloc[-1], exact_area(steps, arm, m)))
        pub = tab.query("month==@m and group=='stop_minus_continue'").iloc[0]
        result.append(
            (
                m,
                row[0][0],
                row[1][0],
                100 * (row[0][0] - row[1][0]),
                pub.risk_or_difference * 100,
                row[1][1] - row[0][1],
            )
        )
    table(
        pd.DataFrame(
            result,
            columns=[
                "month",
                "risk_stop",
                "risk_continue",
                "figure_gap_points",
                "published_gap_points",
                "placement_free_advantage_months",
            ],
        ),
        "pooled_check.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    pooled(a.pdf, printed(a.pdf, a.write), a.write)
