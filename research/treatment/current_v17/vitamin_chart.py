"""Display our prespecified selection and the three randomized placebo contrasts."""

import csv
from pathlib import Path

from .comparators_chart import GRAY, TEAL, Canvas

P = Path(__file__).parent / "vitamin"
NAMES = {"vitamin": "Vitamin E", "memantine": "Memantine", "both": "Both together"}
TITLE = "Which add-on slowed the loss of skills?"
HEIGHT = 532


def read(key):
    with (P / (key + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def signed(x):
    return f"{x:+.2f}".replace("-", "−")


def figures():
    t = [
        r
        for r in read("effects")
        if r["measure"] == "ADCS-ADL" and r["right"] == "placebo"
    ]
    scores = [
        r
        for r in read("comparisons")
        if r["method"] == "balanced_generated"
        and r["setting"] == "standard"
        and r["label"] == "named"
        and r["group"] == "all"
    ]
    if (
        len(scores) != 1
        or scores[0]["choice"] != "alpha-tocopherol"
        or [x["left"] for x in t] != list(NAMES)
    ):
        raise ValueError("Check treatment order")
    rows = []
    for q in t:
        a, b, h, p = [float(q[k]) for k in ["estimate", "lower", "upper", "p"]]
        if (
            q["adjusted"] != "True"
            or q["ci_sides"] != "TWO_SIDED"
            or not -1 <= b < a < h <= 6
            or ((a >= 2 and b > 0 and p < 0.05) != (q["left"] == "vitamin"))
        ):
            raise ValueError("Check contrast")
        rows.append((NAMES[q["left"]], a, b, h, p))
    return rows


def table():
    return [
        (k, signed(a), signed(b) + " to " + signed(h), f"{p:.2f}")
        for k, a, b, h, p in figures()
    ]


def render():
    rows = figures()
    desc = (
        "Every group lost skills. The model picked vitamin E. Difference in points versus placebo with 95% intervals. "
        + " ".join(
            f"{k} {signed(a)}, {signed(b)} to {signed(h)}." for k, a, b, h, p in rows
        )
    )
    c = Canvas(HEIGHT, TITLE, desc)
    c.text(21, 34, "Our pick in TEAM-AD", 19, 700, TEAL)
    c.text(21, 71, "Vitamin E or memantine?", 27, 700)
    c.text(21, 103, "We picked vitamin E. All groups lost skills.", 19)
    c.text(21, 132, "Points kept versus placebo, with 95% intervals", 18, 400, GRAY)

    def pos(x):
        return 181 + 44 * x

    c.text(pos(0), 169, "Tie", 17, 700, GRAY, True)
    c.text(391, 169, "Less decline →", 17, 700, TEAL, True)
    c.parts.append(
        f'<path d="M{pos(0)} 181V397" stroke="#758c96" stroke-width="2" stroke-dasharray="4 4"/>'
    )
    for i, (k, a, b, h, p) in enumerate(rows):
        y = 205 + 78 * i
        chosen = i == 0
        color = TEAL if chosen else GRAY
        c.text(21, y + 6, k, 18, 700, color)
        if i < 2:
            c.text(21, y + 30, "Our pick" if chosen else "Other option", 16, 400, color)
        c.parts.append(
            f'<path d="M{pos(b):.2f} {y}H{pos(h):.2f} M{pos(b):.2f} {y - 6}v12 M{pos(h):.2f} {y - 6}v12" stroke="{color}" stroke-width="3"/>'
        )
        c.parts.append(f'<circle cx="{pos(a):.2f}" cy="{y}" r="8" fill="{color}"/>')
        c.text(482, y + 6, signed(a), 20, 700, color, True)
        c.text(326, y + 31, f"{signed(b)} to {signed(h)}", 17, 400, color, True)
    c.rule(414)
    c.text(21, 448, "Only vitamin E cleared our placebo test.", 21, 700, TEAL)
    c.text(21, 480, "The direct comparison couldn’t tell which", 19, 400, GRAY)
    c.text(21, 506, "single add-on preserved more skills.", 19, 400, GRAY)
    return c.finish()
