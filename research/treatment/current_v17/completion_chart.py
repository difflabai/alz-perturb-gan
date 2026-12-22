"""Use only observed counts for the trial withdrawal chart and the table beside it."""

import csv
from pathlib import Path

from .comparators_chart import GRAY, Canvas

ROOT = Path(__file__).parent / "completion"
CASES = [
    ["01504854", "Resveratrol · 52 weeks", "resveratrol"],
    ["00594568", "Semagacestat · 100 mg", "semagacestat"],
    ["02245737", "Lanabecestat · 20 mg", "lanabecestat"],
    ["00679627", "Galantamine · up to 2 years", "galantamine"],
]
TICKS = [-12, -6, 0, 6, 12, 18]
TITLE = "Who left after an adverse event?"
SUBTITLE = "Each pick compared with its own placebo"
COLUMNS = ("Drug", "Drug group", "Placebo", "Difference (95% interval)")
HEIGHT = 193 + 100 * len(CASES)


def records(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def signed(v, digits=1):
    if round(v, digits) == 0:
        return "0"
    return f"{v:+.{digits}f}".replace("-", "−")


def selected():
    t = {r["trial"]: r for r in records("outcomes")}
    extra = {r["trial"]: r for r in records("published") if r["measure"] == "exits"}
    answers = []
    for number, title, drug in CASES:
        n = "NCT" + number
        r = t[n]
        if r["drug"] != drug:
            raise ValueError("Changed comparator")
        if r["ae_per_100"] != "":
            counts = [
                int(r[k])
                for k in (
                    "ae_active",
                    "ae_control",
                    "started_active",
                    "started_control",
                )
            ]
            vals = [float(r["ae_" + k]) for k in ("per_100", "lower", "upper")]
        else:
            u = extra[n]
            counts = [int(u[k]) for k in ("active", "control", "n_active", "n_control")]
            vals = [float(u[k]) for k in ("difference", "lower", "upper")]
        a, b, na, nb = counts
        d, lo, hi = vals
        if not (
            0 <= a <= na
            and 0 <= b <= nb
            and lo <= d <= hi
            and TICKS[0] - 1 <= lo
            and hi <= TICKS[-1] + 1
            and abs(100 * (a / na - b / nb) - d) < 1e-6
        ):
            raise ValueError("Check observed counts")
        answers.append((title, f"{a:,}/{na:,}", f"{b:,}/{nb:,}", d, lo, hi))
    return answers


def table():
    return [
        (name, a, b, f"{signed(d, 2)} ({signed(l, 2)} to {signed(h, 2)})")
        for name, a, b, d, l, h in selected()
    ]


def render():
    rows = selected()
    c = Canvas(
        HEIGHT,
        TITLE,
        SUBTITLE
        + ". Differences per 100 with 95% intervals. "
        + " ".join(f"{t}, {x} vs {y}, {z}." for t, x, y, z in table()),
    )
    lo, hi = TICKS[0], TICKS[-1]

    def pos(v):
        return round(41 + 452 * (v - lo) / (hi - lo), 2)

    def line(x1, y1, x2, y2, color, width):
        c.parts.append(
            f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    c.text(20, 35, "People who left after an adverse event", 24, 700)
    c.text(20, 67, SUBTITLE, 20, 400, GRAY)
    c.text(20, 106, "Fewer per 100", 19, 700, GRAY)
    c.text(379, 106, "More per 100", 19, 700, GRAY)
    for v in TICKS:
        c.text(pos(v), 136, signed(v, 0), 18, 700, GRAY, True)
    for i, (label, a, b, d, lower, upper) in enumerate(rows):
        y = 168 + 100 * i
        c.text(20, y, label, 21, 700)
        effect = signed(d)
        c.text(474, y, effect, 23, 700, "#8b331a" if lower > 0 else "#193e62", True)
        c.text(20, y + 27, a + " vs " + b, 19, 400, GRAY)
        cy = y + 55
        line(21, cy, 519, cy, "#c5d2d9", 1)
        for tick in TICKS:
            size = 13 if tick == 0 else 4
            line(
                pos(tick),
                cy - size,
                pos(tick),
                cy + size,
                GRAY if tick == 0 else "#8294a1",
                2,
            )
        tint = "#8b331a" if lower > 0 else "#193e62"
        line(pos(lower), cy, pos(upper), cy, tint, 4)
        for v in [lower, upper]:
            line(pos(v), cy - 6, pos(v), cy + 6, tint, 3)
        c.parts.append(
            f'<circle cx="{pos(d)}" cy="{cy}" r="8" fill="{tint}" stroke="white" stroke-width="2"/>'
        )
    c.text(20, HEIGHT - 20, "Dot = difference     Line = 95% interval", 19, 400, GRAY)
    return c.finish()
