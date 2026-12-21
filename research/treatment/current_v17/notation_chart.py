"""Which compounds actually stay in the four picks?"""

import csv
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, TEAL, Canvas

P = Path(__file__).parent / "notation"


def data():
    with (P / "ranges.csv").open(encoding="utf-8", newline="") as f:
        t = [
            r
            for r in csv.DictReader(f)
            if r["panel"] == "daily" and r["rule"] == "balanced_generated"
        ]
    versions = ["original", "A", "B"]
    if len(t) != 39 or any(
        sorted(int(row[v]) for row in t) != list(range(1, 40)) for v in versions
    ):
        raise ValueError("Incomplete ranking")
    chosen = [
        r
        for r in sorted(t, key=lambda r: int(r["original"]))
        if min(int(r[k]) for k in versions) <= 4 or r["outcome"] == "pass"
    ]
    if (
        sum(all(int(r[k]) <= 4 for k in versions) for r in t) != 2
        or len(chosen) != 7
        or sum(r["matched"] == "True" for r in t) != 34
    ):
        raise ValueError("Check the main story")
    return [
        (r["drug"].capitalize(), [int(r[v]) for v in versions], r["outcome"])
        for r in chosen
    ]


def render():
    t = data()
    title = "Two picks stayed in the top four"
    desc = (
        "Rank out of 39 for each drug selected at least once and for both favorable daily skills results. Each molecule had three equivalent spellings. "
        + " ".join(name + " " + ", ".join(map(str, v)) + "." for name, v, _ in t)
    )
    c = Canvas(555, title, desc)
    c.text(20, 35, "Alzheimer’s   /   Testing the drug list", 20, 700, TEAL)
    c.text(20, 78, title, 26, 700)
    c.text(20, 111, "Same 39 drugs, different ways to write them.", 20, 400, GRAY)
    c.text(20, 155, "Drug", 18, 700, GRAY)
    centers = [249, 357, 462]
    for x, s in zip(centers, ["Usual", "Text A", "Text B"], strict=True):
        c.text(x, 155, s, 19, 700, GRAY, True)
    c.rule(168)
    for j, (label, ranks, status) in enumerate(t):
        y = 197 + j * 38
        if status == "pass":
            label += " *"
        c.text(
            20,
            y,
            label,
            19,
            700 if status == "pass" else 500,
            OCHRE if status == "pass" else INK,
        )
        for x, r in zip(centers, ranks, strict=True):
            if r <= 4:
                c.parts.append(
                    f'<rect x="{x - 31}" y="{y - 23}" width="62" height="32" rx="6" fill="#075750"/>'
                )
            c.text(x, y, r, 20, 700, "white" if r <= 4 else GRAY, True)
    c.rule(451)
    c.text(20, 481, "Green marks the four picks in each list.", 19, 600, TEAL)
    c.text(20, 511, "* Encouraging daily skills result in a trial.", 19, 700, OCHRE)
    c.text(20, 538, "First place had no clear daily benefit.", 19, 500, INK)
    return c.finish()
