"""Build the patient comparison from the archived counts, without a plotting dependency."""

import csv
from pathlib import Path

from .comparators_chart import GRAY, INK, TEAL, Canvas

HERE = Path(__file__).parent


def table(path):
    with (HERE / path).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def one(rows, **keys):
    found = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    if len(found) != 1:
        raise ValueError("Check the trial panel")
    return found[0]


def interval(c, x, y, r, color):
    low, point, high = (x(float(r[k])) for k in ("low", "estimate", "high"))
    if not 22 <= low <= point <= high <= 520:
        raise ValueError("Check interval scale")
    c.parts.append(
        f'<path d="M{low:.1f},{y} H{high:.1f} M{low:.1f},{y - 6}v12 M{high:.1f},{y - 6}v12" stroke="{color}" stroke-width="3" fill="none"/>'
    )
    c.parts.append(
        f'<circle cx="{point:.1f}" cy="{y}" r="7" fill="{color}" stroke="white" stroke-width="1.5"/>'
    )


def render():
    base = table("glucose_memory/cognition.csv")
    rows = [
        one(base, drug=k, measure="ADAS-Cog 14")
        for k in ("dapagliflozin", "empagliflozin")
    ]
    if not all(float(r["low"]) < 0 < float(r["high"]) for r in rows):
        raise ValueError("Revisit interpretation")
    title = "No clear benefit on a thinking test"
    alt = (
        "ADAS-Cog 14 advantage over placebo. "
        + " ".join(
            f"{r['drug']} at {r['week']} weeks, {float(r['estimate']):+.1f} points ({float(r['low']):+.1f} to {float(r['high']):+.1f})."
            for r in rows
        )
        + " Both 95% intervals allow a worse result."
    )
    c = Canvas(506, title, alt)
    c.text(20, 34, "Alzheimer’s   /   Diabetes medicines", 19, 700, TEAL)
    c.text(20, 76, title, 25, 700)
    c.text(20, 108, "Change vs placebo on ADAS-Cog 14, in points", 19, 400, GRAY)

    def x(a):
        return 270 + a * 40

    c.text(32, 149, "Worse", 18, 700, GRAY)
    c.text(270, 149, "No difference", 18, 700, INK, True)
    c.text(447, 149, "Better", 18, 700, TEAL)
    c.parts.append(
        '<path d="M270 159 V376" stroke="#6a7b83" stroke-width="1.5" stroke-dasharray="5,4"/>'
    )
    for i, r in enumerate(rows):
        y = 198 + i * 104
        c.text(20, y, r["drug"].title(), 21, 700)
        c.text(20, y + 26, r["week"] + " weeks", 18, 400, GRAY)
        c.text(319, y, f"{float(r['estimate']):+.1f} points", 21, 700, TEAL)
        interval(c, x, y + 54, r, TEAL)
    for a in range(-6, 7, 2):
        c.text(x(a), 394, f"{a:+}" if a else "0", 17, 500, GRAY, True)
    c.rule(410)
    c.text(20, 441, "Both 95% intervals cross zero.", 22, 700)
    c.text(20, 469, "These short trials tested each drug separately.", 19, 400, GRAY)
    c.text(20, 492, "They cannot tell us which drug is better.", 19, 400, GRAY)
    return c.finish()
