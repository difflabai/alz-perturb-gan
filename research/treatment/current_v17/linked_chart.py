"""Render a trial comparison from forecasts saved before grading."""

import csv
from pathlib import Path

from .comparators_chart import GRAY, OCHRE, TEAL, Canvas

ROOT = Path(__file__).parent / "linked"


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def marker(c, x, y, value, kind):
    color = (GRAY, OCHRE, TEAL)[kind]
    shape = (
        f'<rect x="{x - 6:.1f}" y="{y - 6}" height="12" width="12" rx="2" fill="{color}"/>'
        if kind == 0
        else f'<path d="M{x:.1f},{y - 8}l8,8 -8,8 -8,-8z" fill="{color}"/>'
        if kind == 1
        else f'<circle cx="{x:.1f}" cy="{y}" r="7" fill="{color}"/>'
    )
    c.parts.append(shape)
    if value:
        c.text(473, y + 6, value, 18, 700, color, True)


def render():
    data = []
    for trial, drug, time in [
        ("NCT04437511", "Donanemab", 76),
        ("NCT03061474", "Nicotinamide", 48),
        ("NCT03828747", "Semorinemab", 49),
    ]:
        (r,) = [s for s in rows("dist_predictions") if s["trial"] == trial]
        if r["drug"].lower() != drug.lower():
            raise ValueError("Check intervention")
        data.append((drug, time, float(r["x"]), float(r["smooth_3000"]), float(r["y"])))

    def val(x):
        return f"{x:+.2f}".replace("-", "−")

    title = "A thinking score can miss daily life"
    desc = (
        "The model used thinking scores to predict changes in daily skills. Both scales are shown per 100 points, with positive values favoring treatment. "
        + " ".join(
            f"{name}, {time} weeks. Thinking {val(x)}, forecast {val(model)}, measured daily skills {val(observed)}."
            for name, time, x, model, observed in data
        )
    )
    c = Canvas(577, title, desc)
    c.text(22, 36, title, 24, 700)
    c.text(22, 67, "All three thinking scores favored treatment.", 19)
    c.text(22, 94, "Did daily skills follow? Differences vs placebo.", 18, 400, GRAY)
    for i, (drug, time, x, model, actual) in enumerate(data):
        y = 139 + 121 * i
        c.text(22, y, drug, 20, 700)
        c.text(184, y, f"{time} weeks", 17, 400, GRAY)
        c.text(305, y, "Thinking  " + val(x), 18, 700, GRAY)
        c.parts.append(
            f'<path d="M320 {y + 16}v63" stroke="#8da4ad" stroke-width="2" stroke-dasharray="3 3"/>'
        )
        for j, (key, value) in enumerate(
            [("Our model", model), ("Daily skills", actual)]
        ):
            pos = 320 + 32 * value
            if not 145 < pos < 424:
                raise ValueError("Revisit axis")
            top = y + 32 + 32 * j
            c.text(22, top + 6, key, 18, 700 if j else 400)
            c.parts.append(
                f'<path d="M145 {top}H424" stroke="#dce7eb" stroke-width="3"/><path d="M320 {top}H{pos:.1f}" stroke="{TEAL if j else GRAY}" stroke-width="3"/>'
            )
            marker(c, pos, top, val(value), j * 2)
        c.rule(y + 94)
    c.text(22, 511, "The dotted line marks no difference.", 18, 700)
    c.text(
        22, 537, "Points per 100 on each scale. Higher favors treatment.", 17, 400, GRAY
    )
    c.text(
        22, 561, "Group estimates. The trials differ in size and stage.", 17, 400, GRAY
    )
    return c.finish()
