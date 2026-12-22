"""Check the source table before generating a small figure for the detailed report."""

import csv
import hashlib
import json
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, TEAL, Canvas

HERE = Path(__file__).resolve().parent
P = HERE / "blood_pressure"
TITLE = "The groups differed before the delay"


def data():
    src = P / "recall_tasks.csv"
    proof = json.loads((P / "recall.json").read_text())
    if (
        hashlib.sha256(src.read_bytes()).hexdigest()
        != proof["files"]["blood_pressure/recall_tasks.csv"]
    ):
        raise ValueError("Recall results changed")
    with src.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def results(table):
    for task, label in [
        ("third", "Right after learning"),
        ("delay", "After a delay"),
        ("delay_minus_third", "Extra gap during the delay"),
    ]:
        rows = [r for r in table if r["task"] == task]
        if (
            len(rows) != 1
            or rows[0]["decision"] != "comparable"
            or (rows[0]["first_n"], rows[0]["second_n"]) != ("77", "85")
        ):
            raise ValueError("Unexpected recall comparison")
        row = rows[0]
        point, lo, hi = [float(row[k]) for k in ("difference", "low", "high")]
        if not -0.6 <= lo <= point <= hi <= 2.1:
            raise ValueError("Check recall interval")
        yield label, point, lo, hi


def render():
    rows = list(results(data()))
    if not (rows[0][2] > 0 and rows[1][2] > 0 and rows[2][2] < 0 < rows[2][3]):
        raise ValueError("Check conclusion")
    desc = (
        "Adjusted differences in words out of ten for hydrochlorothiazide minus losartan. "
        + ". ".join(f"{k} {v:.2f} ({lo:.2f} to {hi:.2f})" for k, v, lo, hi in rows)
        + "."
    )
    c = Canvas(455, TITLE, desc)
    c.text(22, 34, "Memory    /    162 people with high blood pressure", 18, 700, TEAL)
    c.text(22, 72, "How many more words out of ten?", 27, 700, INK)
    c.text(22, 103, "Hydrochlorothiazide compared with losartan", 19, 400, GRAY)

    def x(v):
        return 128 + 174 * v

    c.parts.append(
        '<path d="M128 155V195 M128 237V277 M128 319V354" stroke="#8294a0" stroke-width="2" stroke-dasharray="5 4"/>'
    )
    for j, (label, v, lo, hi) in enumerate(rows):
        y = 147 + 82 * j
        color = TEAL if j != 2 else OCHRE
        c.text(22, y, label, 21, 700)
        c.text(478, y, f"+{v:.2f}", 22, 700, color, True)
        c.parts.append(
            f'<path d="M{x(lo):.2f} {y + 30}H{x(hi):.2f}" stroke="{color}" stroke-width="5" stroke-linecap="round"/><circle cx="{x(v):.2f}" cy="{y + 30}" r="9" fill="{color}" stroke="white" stroke-width="2"/>'
        )
    c.rule(359)
    for tick in (-0.5, 0, 0.5, 1, 1.5, 2):
        c.text(
            x(tick),
            385,
            f"{tick:g}".replace("-", "−"),
            18,
            700 if tick == 0 else 400,
            GRAY,
            True,
        )
    c.text(22, 419, "Lines show 95% intervals. Zero means no gap.", 19, 400, GRAY)
    c.text(22, 443, "The extra difference could go either way.", 19, 700, OCHRE)
    return c.finish()
