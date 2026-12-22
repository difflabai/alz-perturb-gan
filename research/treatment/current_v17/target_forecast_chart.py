"""Check the source table before generating a small figure for the detailed report."""

import csv
import hashlib
import json
import math
from pathlib import Path

from .comparators_chart import GRAY, OCHRE, STUDY, TEAL, Canvas

HERE = Path(__file__).resolve().parent

P = HERE / "target_forecast/mix"
SOURCE = "current_v17/target_forecast/mix/comparisons.csv"
COLUMNS = ("Trial", "First forecast", "Revised forecast", "Trial result")
HEIGHT = 491
TITLE, SUBTITLE, NOTE, AXIS, N, CASES = {
    "copd": (
        "Dupilumab at one year",
        "Breathing survey points gained vs placebo",
        "Higher means people felt better on average.",
        (0, 2, 4),
        47,
        (("NCT03930732", "dupilumab", "BOREAS"), ("NCT04456673", "dupilumab", "NOTUS")),
    ),
    "osteo": (
        "Did we predict fewer fractures?",
        "Drop in the odds of a new spine fracture",
        "Larger drops mean better results.",
        (0, 40, 80),
        15,
        (
            ("FPT", "teriparatide", "Teriparatide · FPT"),
            ("FREEDOM", "denosumab", "Denosumab · FREEDOM"),
        ),
    ),
    "alz": (
        "Donanemab at 76 weeks",
        "Daily activity points saved vs placebo",
        "Below zero means a faster loss of skills.",
        (-1, 0, 1, 2),
        41,
        (
            ("NCT04437511", "donanemab", "Larger trial"),
            ("NCT03367403", "donanemab", "Smaller trial"),
        ),
    ),
}[STUDY]


def data():
    lock = json.loads((P / "evaluation.json").read_text())
    f = P / "comparisons.csv"
    if hashlib.sha256(f.read_bytes()).hexdigest() != lock[str(f.relative_to(HERE))]:
        raise ValueError("Forecasts changed")
    with f.open(encoding="utf8", newline="") as fd:
        return list(csv.DictReader(fd))


def scale(v):
    if STUDY == "osteo":
        return 100 * (-math.expm1(-v))
    if STUDY == "alz":
        return v * 59 / 100
    return v


def label(value):
    if STUDY == "osteo":
        return f"{value:.1f}%"
    return f"{value:+.2f}".replace("-", "−")


def results(raw):
    by_trial = {r["trial"]: r for r in raw}
    if len(raw) != N or len(by_trial) != N:
        raise ValueError("Check missing or repeated trials")
    for trial, drug, title in CASES:
        r = by_trial.get(trial)
        if (
            not r
            or r["drug"] != drug
            or r["covered"] != "True"
            or r["structure"] != "False"
            or r["external"] != "False"
        ):
            raise ValueError("Expected a newly covered trial")
        values = [scale(float(r[k])) for k in ("target", "both_mixed", "y")]
        if not all(AXIS[0] <= v <= AXIS[-1] for v in values):
            raise ValueError("Review axis")
        yield title, values


def rows():
    return [(name, *map(label, values)) for name, values in results(data())]


def render():
    note = (
        "The revised forecast gives equal weight to real and simulated trial results."
    )
    desc = (
        SUBTITLE
        + ". "
        + NOTE
        + " "
        + note
        + " "
        + " ".join(
            row[0]
            + ". "
            + ", ".join(f"{k} {v}" for k, v in zip(COLUMNS[1:], row[1:], strict=True))
            + "."
            for row in rows()
        )
    )
    c = Canvas(HEIGHT, TITLE, desc)
    c.text(20, 35, TITLE, 27, 700)
    c.text(20, 66, SUBTITLE, 23, 400)
    c.text(20, 94, NOTE, 21, 400, GRAY)

    def pos(v):
        return 209 + 212 * (v - AXIS[0]) / (AXIS[-1] - AXIS[0])

    for i, (name, values) in enumerate(results(data())):
        top = 134 + i * 157
        c.text(20, top, name, 22, 700)
        for n in AXIS:
            xx = pos(n)
            tone = "#8ca0ad" if n == 0 else "#cedde4"
            c.parts.append(
                f'<path d="M{xx} {top + 17}v93" stroke="{tone}" stroke-width="1.6"/>'
            )
        if STUDY == "alz":
            c.text(pos(0), top + 1, "0", 18, 700, GRAY, True)
        for j, (k, v, color) in enumerate(
            zip(COLUMNS[1:], values, (OCHRE, GRAY, TEAL), strict=True)
        ):
            y = top + 30 + j * 34
            weight = 700 if j == 2 else 400
            c.text(20, y + 7, k, 21, weight, color)
            c.parts.append(
                f'<path d="M{pos(0)} {y}H{pos(v)}" stroke="{color}" stroke-width="8" stroke-linecap="round"/>'
            )
            c.parts.append(f'<circle cx="{pos(v)}" cy="{y}" r="7" fill="{color}"/>')
            c.text(479, y + 7, label(v), 22, 700, color, True)
        if not i:
            c.rule(top + 124)
    c.rule(417)
    c.text(20, 448, "We revised the last step to give equal", 21, 400, GRAY)
    c.text(20, 475, "weight to real and simulated trial results.", 21, 400, GRAY)
    return c.finish()
