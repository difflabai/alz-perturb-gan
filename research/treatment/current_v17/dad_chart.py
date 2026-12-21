"""Compare the two 24-week active controls and their stored forecasts."""

import csv
from pathlib import Path

from .comparators_chart import GRAY, TEAL, Canvas

P = Path(__file__).parent / "dad"
TITLE = "How much did the model miss by?"
HEIGHT = 516


def rows():
    with (P / "predictions.csv").open(encoding="utf-8", newline="") as f:
        z = {r["study"]: r for r in csv.DictReader(f) if r["role"] == "donepezil"}
    if set(z) != {"NCT00428090", "NCT00895895"}:
        raise ValueError("Changed controls")
    out = []
    for k, short in [("NCT00428090", "Study 1"), ("NCT00895895", "Study 2")]:
        r = z[k]
        if (
            r["drug"] != "donepezil"
            or r["visit"] != "Week 24"
            or r["y_level"] != "95"
            or "Placebo" not in r["y_control"]
        ):
            raise ValueError("Check matched visit")
        m, a, b, h = (float(r[n]) for n in ("smooth_3000", "y", "y_low", "y_high"))
        if not -1 < b < 0 < m < a < h < 8:
            raise ValueError("Review scale")
        out.append((k, short, m, a, b, h))
    return out


def span(b, h):
    return f"{b:.1f} to +{h:.1f}".replace("-", "−")


def table():
    return [(k, f"+{m:.2f}", f"+{a:.1f}", span(b, h)) for k, _, m, a, b, h in rows()]


def render():
    desc = "DAD points versus placebo at 24 weeks. " + " ".join(
        f"{k} predicted {m:.2f}, trial {a:.1f} with 95% interval {span(b, h)}."
        for k, _, m, a, b, h in rows()
    )
    c = Canvas(HEIGHT, TITLE, desc)
    c.text(22, 34, "Alzheimer’s disease  /  24 weeks", 18, 700, TEAL)
    c.text(22, 73, "We underestimated donepezil", 28, 700)
    c.text(22, 104, "Daily skill points kept compared with placebo", 19)
    c.text(22, 132, "Lines show 95% intervals for the trial results.", 18, 400, GRAY)

    def x(v):
        return 198 + 31 * v

    c.text(x(0), 169, "No difference", 16, 700, GRAY, True)
    c.text(407, 169, "More skills kept →", 17, 700, TEAL, True)
    c.parts.append(
        f'<path d="M{x(0)} 179V409" stroke="#758c96" stroke-width="2" stroke-dasharray="4 4"/>'
    )
    for i, (_, short, m, a, b, h) in enumerate(rows()):
        y = 207 + 119 * i
        c.text(22, y + 3, short, 20, 700)
        c.text(22, y + 30, "Forecast", 18, 400, GRAY)
        c.text(22, y + 65, "Trial", 18, 700, TEAL)
        c.parts.append(
            f'<rect x="{x(m) - 6:.2f}" y="{y + 18}" width="12" height="12" fill="{GRAY}"/>'
        )
        c.parts.append(
            f'<path d="M{x(b):.2f} {y + 59}H{x(h):.2f} M{x(b):.2f} {y + 53}v12 M{x(h):.2f} {y + 53}v12" stroke="{TEAL}" stroke-width="3"/>'
        )
        c.parts.append(f'<circle cx="{x(a):.2f}" cy="{y + 59}" r="8" fill="{TEAL}"/>')
        c.text(482, y + 30, f"+{m:.2f}", 19, 700, GRAY, True)
        c.text(482, y + 65, f"+{a:.1f}", 20, 700, TEAL, True)
        c.text(309, y + 90, span(b, h), 16, 400, GRAY, True)
    c.rule(432)
    c.text(22, 466, "Both studies favored donepezil.", 21, 700, TEAL)
    c.text(22, 494, "Each interval still includes no difference.", 19)
    return c.finish()
