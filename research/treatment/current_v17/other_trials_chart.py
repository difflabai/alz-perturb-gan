"""Compare fixed ParticleGAN forecasts to three illustrative clinical results."""

import csv
import math
from pathlib import Path

from .comparators_chart import GRAY, TEAL, Canvas
from .linked_chart import marker

SOURCE = Path(__file__).with_name("other_trials") / "predictions.csv"
FRACTURES = False
TITLE, UNITS, INTRO, LOW, HIGH, N, ROWS, NOTE, WARN = [
    "How much did daily skills change?",
    "More points favor the first choice. Scale of 100.",
    "Three of six studies with both measurements",
    -5.5,
    2,
    6,
    [
        [
            "NCT00506415",
            "Smaller vs larger patch · 48 weeks",
            "Rivastigmine. Both groups lost skills.",
        ],
        [
            "NCT02484547",
            "Aducanumab vs placebo · 78 weeks",
            "Low dose. The result could reflect chance.",
        ],
        [
            "NCT02783573",
            "Lanabecestat vs placebo · 78 weeks",
            "Trial stopped early. The estimate is uncertain.",
        ],
    ],
    "We missed the size of all three differences.",
    "The last forecast also went the wrong way.",
]


def number(x):
    return f"{x:.2f}" if FRACTURES else f"{x:+.2f}".replace("-", "−")


def position(x):
    if not LOW <= x <= HIGH:
        raise ValueError("Estimate off the fixed scale")
    return 170 + 245 * (x - LOW) / (HIGH - LOW)


def render():
    with SOURCE.open(encoding="utf-8", newline="") as f:
        data = [r for r in csv.DictReader(f) if r["scope"] == "full"]
    keyed = {r["trial"]: r for r in data}
    if len(data) != N or len(keyed) != N or len({q[0] for q in ROWS}) != 3:
        raise ValueError("Trials changed")
    tests = []
    for key, drug, note in ROWS:
        r = keyed[key]
        a, b = [float(r[k]) for k in ("smooth_3000", "y")]
        if FRACTURES:
            a, b = math.exp(-a), math.exp(-b)
            if not math.isclose(b, float(r["ratio"]), abs_tol=1e-10):
                raise ValueError("Odds mismatch")
        tests.append((drug, note, a, b))
    desc = (
        UNITS
        + " "
        + " ".join(
            f"{drug}. {note} Forecast {number(a)}, reported {number(b)}."
            for drug, note, a, b in tests
        )
    )
    c = Canvas(646, TITLE, desc)
    c.text(22, 34, TITLE, 24, 700)
    c.text(22, 65, UNITS, 19)
    c.text(22, 92, INTRO, 18, 400, GRAY)
    zero = position(1 if FRACTURES else 0)
    for i, (drug, note, a, b) in enumerate(tests):
        y = 137 + i * 152
        c.rule(y - 30)
        c.text(22, y, drug, 20, 700)
        c.text(22, y + 25, note, 18, 400, GRAY)
        c.parts.append(
            f'<path d="M{zero:.1f} {y + 42}v65" stroke="#708893" stroke-width="2" stroke-dasharray="4 3"/>'
        )
        for j, (k, v) in enumerate([("ParticleGAN", a), ("Trial result", b)]):
            at = y + 58 + 34 * j
            c.text(22, at + 6, k, 18, 700 if j else 400)
            c.parts.append(
                f'<path d="M170 {at}H415" stroke="#d4dfe2" stroke-width="3"/>'
            )
            marker(c, position(v), at, number(v), j + 1)
    c.rule(563)
    c.text(22, 596, NOTE, 20, 700, TEAL)
    c.text(22, 624, WARN, 18, 400, GRAY)
    return c.finish()
