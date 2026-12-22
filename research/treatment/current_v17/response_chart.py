"""Plot reported observations only. Preserve denominators and comparison groups."""

import csv
from pathlib import Path

from .comparators_chart import GRAY, TEAL, Canvas

ROOT = Path(__file__).parent / "responders"


def records(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def bar(c, x, y, w, color):
    if w > 0:
        c.parts.append(
            f'<rect x="{x:.2f}" y="{y - 15}" width="{w:.2f}" height="16" rx="4" fill="{color}"/>'
        )


TITLE = "What changed over 24 weeks?"
HEIGHT = 529


def table():
    (r,) = [
        r
        for r in records("categories")
        if r["trial"] == "NCT01453569" and r["training_panel"] == "True"
    ]
    if (
        "900mg" not in r["left"]
        or r["right"] != "Placebo"
        or r["left_n"] != r["right_n"]
        or r["left_n"] != "83"
    ):
        raise ValueError("Comparison")
    t = [
        ("Improved", r["better_active"], r["better_comparator"]),
        ("Stayed the same", r["left_unchanged"], r["right_unchanged"]),
        ("Got worse", r["left_worse"], r["right_worse"]),
    ]
    if [v[1:] for v in t] != [("42", "41"), ("35", "25"), ("6", "17")]:
        raise ValueError("Check categories")
    return t


def render():
    t = table()
    c = Canvas(
        HEIGHT,
        TITLE,
        "Sodium oligomannate compared with placebo. 83 people per group. "
        + " ".join(f"{a}, drug {b}, placebo {v}." for a, b, v in t),
    )
    c.text(20, 37, "Sodium oligomannate · 24 weeks", 24, 700)
    c.text(20, 71, "83 people rated in each group", 21, 400, GRAY)
    c.rule(92)
    for i, (title, a, b) in enumerate(t):
        y = 128 + i * 134
        c.text(20, y, title, 22, 700)
        for j, (tag, v, clr) in enumerate([("Drug", a, TEAL), ("Placebo", b, GRAY)]):
            line = y + 38 + 36 * j
            c.text(20, line, tag, 20, 700, clr)
            bar(c, 125, line, int(v) * 7.45, clr)
            c.text(490, line, v, 22, 700, clr, True)
        if i < 2:
            c.rule(y + 96)
    c.text(20, 511, "Overall rating by a clinician and caregiver", 19, 400, GRAY)
    return c.finish()
