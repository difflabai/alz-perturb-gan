"""Show how a difference in change can end with the same number of words."""

import csv
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, TEAL, Canvas

P = Path(__file__).parent / "memory_pressure"


def data():
    with (P / "paper.csv").open(encoding="utf8", newline="") as f:
        t = [r for r in csv.DictReader(f) if r["measure"] == "delayed recall"]
    if [r["visit"] for r in t] != ["baseline", "6 months", "12 months"]:
        raise ValueError("Check visit order")
    with (P / "flow.csv").open(encoding="utf8", newline="") as f:
        arms = {
            q["arm"]: f"{q['finished']} of {q['started']}"
            for q in csv.DictReader(f)
            if q["trial"] == "NCT01984164"
        }
    scores = {k: [float(q[k]) for q in t] for k in ("candesartan", "lisinopril")}
    if set(arms) != set(scores) or not all(
        0 <= x <= 12 for y in scores.values() for x in y
    ):
        raise ValueError("Check assigned arms")
    return arms, scores


def render():
    arms, scores = data()
    title = "A year later, a difference of 0.02 words"
    gap = scores["candesartan"][-1] - scores["lisinopril"][-1]
    if abs(gap - 0.02) > 1e-8:
        raise ValueError("Revisit summary")
    alt = (
        "Adjusted average words recalled out of 12, at the start, six months and one year in CALIBREX. "
        + " ".join(
            f"{k.title()} {', '.join(map(str, v))}. {arms[k]} finished."
            for k, v in scores.items()
        )
        + " Differences in change did not establish a benefit in daily life."
    )
    c = Canvas(542, title, alt)
    c.text(20, 34, "Alzheimer’s   /   Memory and blood pressure", 19, 700, TEAL)
    c.text(20, 78, title, 24, 700)
    c.text(20, 111, "Average words recalled out of 12, adjusted", 20, 400, GRAY)

    def y(x):
        return 319 - (x - 6.5) * 100

    centers = [93, 260, 438]
    for value in [6.5, 7, 7.5, 8]:
        pos = y(value)
        c.text(17, pos + 6, f"{value:.1f}", 17, 400, GRAY)
        c.parts.append(
            f'<path d="M57,{pos} H517" stroke="#bdcdd1" stroke-dasharray="4,4"/>'
        )
    colors = {"candesartan": TEAL, "lisinopril": OCHRE}
    for k, v in scores.items():
        col = colors[k]
        x = " ".join(f"{i},{y(a):.1f}" for i, a in zip(centers, v, strict=True))
        dash = ' stroke-dasharray="7 5"' if k == "lisinopril" else ""
        c.parts.append(
            f'<polyline points="{x}" stroke="{col}" fill="none" stroke-width="3.5"{dash}/>'
        )
    for k, v in scores.items():
        col = colors[k]
        for j, (x, a) in enumerate(zip(centers, v, strict=True)):
            pos = y(a)
            anchor = pos + 29 if (k == "candesartan") != (j == 2) else pos - 13
            if k == "lisinopril":
                c.parts.append(
                    f'<rect x="{x - 6}" y="{pos - 6:.1f}" width="12" height="12" fill="{col}"/>'
                )
            else:
                c.parts.append(
                    f'<circle cx="{x}" cy="{pos:.1f}" r="7" stroke="white" stroke-width="1.8" fill="{col}"/>'
                )
            c.text(x, anchor, f"{a:.2f}", 19, 700, col, True)
    for x, label in zip(centers, ["Start", "6 months", "1 year"], strict=True):
        c.text(x, 347, label, 18, 600, GRAY, True)
    for j, k in enumerate(colors):
        pos = 382 + 31 * j
        c.parts.append(
            f'<path d="M21,{pos - 6} h40" stroke="{colors[k]}" stroke-width="4"'
            + (' stroke-dasharray="7 5"' if j else "")
            + "/>"
        )
        c.text(76, pos, k.title(), 20, 700, colors[k])
        c.text(278, pos, arms[k] + " finished", 19, 500, INK)
    c.rule(436)
    c.text(20, 469, "The candesartan group started lower.", 21, 700)
    c.text(20, 497, "The trial found no clear benefit for daily tasks.", 19, 400, INK)
    c.text(20, 524, "CALIBREX   /   176 people with high blood pressure", 17, 400, GRAY)
    return c.finish()
