"""Compare error estimates with equal weight per contrast."""

import csv
from pathlib import Path

from .comparators_chart import GRAY, TEAL, Canvas

ROOT = Path(__file__).parent / "outside"
TITLE = "Can we predict daily activity?"
HEIGHT = 493


def table():
    with (ROOT / "influence.csv").open(encoding="utf8", newline="") as f:
        items = {r["selection"]: r for r in csv.DictReader(f)}
    out = []
    for key, trial, tag in [
        ("locked", 25, "All 25 trials"),
        ("at least 20 per arm", 15, "20+ per group · 15 trials"),
        ("at least 50 per arm", 10, "50+ per group · 10 trials"),
        ("at least 100 per arm", 3, "100+ per group · 3 trials"),
    ]:
        r = items[key]
        if int(r["trials"]) != trial:
            raise ValueError("Check trials")
        out.append((tag, *[f"{float(r[k]):.2f}" for k in ("smooth_3000", "zero")]))
    if [row[1:] for row in out] != [
        ("3.99", "3.89"),
        ("1.86", "1.85"),
        ("1.18", "1.13"),
        ("0.69", "0.77"),
    ]:
        raise ValueError("Check report")
    return out


def render():
    t = table()
    c = Canvas(
        HEIGHT,
        TITLE,
        "Average error on a 100-point scale. "
        + " ".join(
            f"{a}, ParticleGAN {b}, assuming no difference {v}." for a, b, v in t
        ),
    )
    c.text(20, 34, "25 more trials · Alzheimer’s disease", 19, 700, TEAL)
    c.text(20, 73, "Neither method had a clear advantage", 24, 700)
    c.text(
        20, 108, "Average miss in points out of 100. Lower is better.", 19, 400, GRAY
    )
    for i, (label, one, two) in enumerate(t[:2]):
        y = 156 + 140 * i
        c.text(20, y, label, 22, 700)
        for j, (name, val, color) in enumerate(
            [("ParticleGAN", one, TEAL), ("No difference", two, GRAY)]
        ):
            h = y + 41 * j + 39
            c.text(20, h, name, 18, 700, color)
            c.parts.append(
                f'<rect x="150" y="{h - 14}" width="300" height="14" rx="5" fill="#dbe5e9"/>'
            )
            c.parts.append(
                f'<rect x="150" y="{h - 14}" width="{float(val) * 75:.2f}" height="14" rx="5" fill="{color}"/>'
            )
            c.text(491, h, val, 21, 700, color, True)
        c.rule(y + 102)
    c.text(20, 437, "We still need the daily skills result.", 22, 700, TEAL)
    c.text(20, 469, "Thinking scores alone could not replace it.", 19)
    return c.finish()
