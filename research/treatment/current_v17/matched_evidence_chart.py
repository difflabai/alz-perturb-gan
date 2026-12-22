"""Compare the same patient outcome across studies without pooling people or visits."""

import csv
import hashlib
import json
import math
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, STUDY, TEAL, Canvas

P = Path(__file__).resolve().parent / "same_question"
LUNG = STUDY == "copd"
BONE = STUDY == "osteo"
FILE = "response" if LUNG else "observed"
SOURCE = "current_v17/same_question/" + FILE + ".csv"
TITLE = {
    "copd": "How many more felt better?",
    "osteo": "New spine fractures on X-ray",
    "alz": "Were daily tasks easier?",
}[STUDY]
SUBTITLE = {
    "copd": "Extra people per 100 vs placebo",
    "osteo": "Fewer people per 100 vs placebo",
    "alz": "Daily skills vs placebo, out of 100",
}[STUDY]
LABELS = {
    "copd": ("GLOW1", "GLOW2", "GLOW7", "GLOW2"),
    "osteo": ("Men", "HORIZON", "ZONE"),
    "alz": ("USA", "INT", "Japan24"),
}[STUDY]
NAMES = {
    "copd": ("GLOW1", "GLOW2", "GLOW7", "GLOW2"),
    "osteo": ("Men", "Women", "Japan"),
    "alz": ("US", "International", "Japan"),
}[STUDY]
COLUMNS = (
    ("Study", "Inhaler", "Placebo", "Extra per 100", "p")
    if LUNG
    else ("Study", "Treated", "Placebo", "Fewer per 100", "95% range")
    if BONE
    else ("Study", "Time", "Difference", "95% range")
)
HEIGHT = 474 if LUNG else 440
NOTES = {
    "copd": ("Glycopyrronium powder", "4+ points better on the breathing survey"),
    "osteo": ("Zoledronic acid", "People with a new fracture over 2 years"),
    "alz": ("Galantamine", "Caregiver ratings at about 6 months"),
}[STUDY]


def read(name):
    with (P / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def study():
    values = read(FILE)
    if not LUNG:
        values = [r for r in values if r["main"] == "yes"]
    if tuple(r["id"] for r in values) != LABELS:
        raise ValueError("Changed comparison")
    if LUNG and [r["weeks"] for r in values] != ["26", "26", "26", "52"]:
        raise ValueError("Incorrect weeks")
    if not LUNG and any(
        not float(r["low"]) <= float(r["effect"]) <= float(r["high"]) for r in values
    ):
        raise ValueError("Invalid interval")
    return values


def check():
    info = json.loads((P / "observations.json").read_bytes())
    for name in ("response", "powder") if LUNG else ("observed", "endpoints"):
        dig = hashlib.sha256((P / (name + ".csv")).read_bytes()).hexdigest()
        if dig != info.get(name + ".csv"):
            raise ValueError("Rebuild the clinical observations")


def fmt(x, sign=False):
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("Nonfinite value")
    return (f"{v:+.1f}" if sign else f"{v:.1f}").replace("-", "−")


def rows():
    check()
    endpoints = {r["id"]: r for r in read("endpoints")}
    data = []
    for name, q in zip(NAMES, study(), strict=True):
        if LUNG:
            a, b = float(q["active_pct"]), float(q["control_pct"])
            if not math.isclose(a - b, float(q["extra"]), abs_tol=1e-10):
                raise ValueError("Wrong difference")
            data.append(
                (
                    name + " · " + q["weeks"] + " weeks",
                    fmt(a) + "%",
                    fmt(b) + "%",
                    fmt(q["extra"]),
                    q["p"],
                )
            )
        else:
            e = endpoints[q["id"]]
            ci = fmt(q["low"]) + " to " + fmt(q["high"])
            if BONE:
                a, b = int(e["active"]) / int(q["n"]), int(e["control"]) / int(q["m"])
                if not math.isclose(100 * (b - a), float(q["effect"]), abs_tol=1e-10):
                    raise ValueError("Wrong count")
                label = {
                    "Men": "Men",
                    "HORIZON": "Women · HORIZON",
                    "ZONE": "Japan · ZONE",
                }[q["id"]]
                data.append(
                    (
                        label,
                        e["active"] + "/" + q["n"],
                        e["control"] + "/" + q["m"],
                        fmt(q["effect"]),
                        ci,
                    )
                )
            else:
                data.append((name, q["visit"], fmt(q["effect"], True), ci))
    return data


def rect(c, x, y, w, h, color, r=0):
    c.parts.append(
        f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}" rx="{r}"/>'
    )


def line(c, x, y, end, color, width=2):
    c.parts.append(
        f'<path d="M{x:.2f} {y} H{end:.2f}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
    )


def render():
    table = rows()
    details = ". ".join(
        ", ".join(h + " " + v for h, v in zip(COLUMNS, t, strict=True)) for t in table
    )
    c = Canvas(HEIGHT, TITLE, NOTES[0] + ". " + SUBTITLE + ". " + details)
    c.text(24, 39, TITLE, 30, 700)
    c.text(24, 73, SUBTITLE, 23, 500, GRAY)
    rect(c, 24, 89, 7, 25, TEAL, 3)
    c.text(43, 109, NOTES[0], 22, 700, TEAL)
    c.text(24, 143, NOTES[1], 22, 500)
    c.rule(161)
    if LUNG:
        c.text(24, 193, "After 26 weeks", 22, 700)
        for i, (name, values) in enumerate(zip(NAMES, table, strict=True)):
            final = i == 3
            y = 405 if final else 225 + 45 * i
            if final:
                c.rule(343)
                c.text(24, 376, "After 52 weeks", 22, 700)
                c.text(250, 376, "Uncertain", 21, 600, OCHRE)
            color = OCHRE if final else TEAL
            c.text(24, y + 7, name, 22, 600)
            rect(c, 136, y - 10, 280, 20, "#e3ebef", 5)
            rect(c, 136, y - 10, 280 * float(values[3]) / 15, 20, color, 5)
            c.text(467, y + 8, values[3], 26, 700, color, True)
        c.text(24, 453, "One trial measured both visits.", 21, 500, GRAY)
    else:
        lo, hi = (0, 10) if BONE else (-6, 6)
        x0, x1 = 182, 435

        def pos(t):
            return x0 + (float(t) - lo) * (x1 - x0) / (hi - lo)

        rect(c, pos(0) - 1, 182, 2, 165, "#7f94a4")
        ticks = (0, 5, 10) if BONE else (-6, 0, 6)
        for t in ticks:
            c.text(pos(t), 372, str(t).replace("-", "−"), 20, 600, GRAY, True)
        for i, (name, r, values) in enumerate(zip(NAMES, study(), table, strict=True)):
            y = 208 + 56 * i
            color = TEAL if float(r["low"]) > 0 else INK
            c.text(24, y + 7, name, 22, 600, INK)
            a, b, x = map(pos, [r["low"], r["high"], r["effect"]])
            if not x0 <= a <= x <= b <= x1:
                raise ValueError("Check plot range")
            line(c, a, y, b, color, 4)
            for t in (a, b):
                rect(c, t - 1.5, y - 8, 3, 16, color, 1)
            c.parts.append(
                f'<circle cx="{x:.2f}" cy="{y}" r="9" fill="{color}" stroke="#f7fafb" stroke-width="2"/>'
            )
            c.text(487, y + 8, values[-2], 25, 700, color, True)
        c.rule(387)
        c.text(24, 420, "95% ranges. Positive favors treatment.", 21, 500, GRAY)
    return c.finish()
