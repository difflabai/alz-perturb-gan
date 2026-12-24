"""Render absolute risks of selected unfavorable events. No patient data or extra libraries."""

import argparse
from html import escape

from registry import HERE, check, read_csv

# Results are grouped by question. Order does not encode size or certainty.
PANELS = [
    (
        "Cognition and treatment tolerance",
        [
            (
                "sprint",
                "dementia",
                "Probable dementia",
                "Intensive vs standard BP targets · median 5.1 years",
            ),
            (
                "sprint_final",
                "kidney",
                "Serious kidney injury or failure",
                "Same comparison · active treatment period",
            ),
            (
                "don_sr",
                "left_ae",
                "Withdrawal for an adverse event",
                "Donepezil 23 vs 10 mg · 24 weeks",
            ),
        ],
    ),
    (
        "COPD and flare prevention",
        [
            (
                "macro",
                "any_flare",
                "At least one treated flare",
                "Azithromycin vs placebo · 1 year",
            ),
            (
                "poet",
                "admit",
                "Flare requiring hospitalization",
                "Tiotropium vs salmeterol · 1 year",
            ),
            (
                "react_registry",
                "left_ae",
                "Withdrawal for an adverse event",
                "Roflumilast vs placebo · 1 year",
            ),
            (
                "optimize",
                "incomplete",
                "Early discontinuation",
                "Roflumilast lower start vs usual start · 12 weeks",
            ),
        ],
    ),
    (
        "Fractures and falls",
        [
            (
                "fit",
                "fracture",
                "Clinical fracture after a vertebral fracture",
                "Alendronate vs placebo · 3 years",
            ),
            (
                "horizon_rft",
                "fracture",
                "Clinical fracture after hip repair",
                "Zoledronic acid vs placebo · median 1.9 years",
            ),
            (
                "chapuy36",
                "hip",
                "Hip fracture in residential care",
                "Calcium + vitamin D vs placebo · 3 years",
            ),
            (
                "traverse",
                "fracture",
                "Clinical fracture in men with low testosterone",
                "Testosterone gel vs placebo · median 3.2 years",
            ),
            (
                "bolus",
                "fall",
                "At least one fall",
                "Annual high-dose vitamin D vs placebo · 3–5 years",
            ),
        ],
    ),
]


def fmt(v):
    return f"{v:+.2f}".replace("-", "−")


def render(folder):
    rows = {}
    for name, key in [("records", "comparison"), ("supplement", "study")]:
        for r in read_csv(folder / f"{name}.csv"):
            if r["difference_pp"]:
                k = r[key], r["endpoint"]
                if k == ("react", "left_ae"):
                    k = ("react_registry" if name == "records" else "react_paper", k[1])
                check(k not in rows, "Specify a source to disambiguate")
                rows[k] = r
    ink = "#102e42"
    muted = "#435f72"
    good = "#00796d"
    bad = "#b03d23"
    neutral = "#526f82"
    spacing = 63
    height = 140 + len(PANELS) * 48 + sum(len(p) for _, p in PANELS) * spacing + 71

    def scale(v):
        check(-18 <= v <= 18, "Point or interval outside range")
        return 590 + 8.3 * v

    body = []
    parts = []

    def label(x, y, string, sz=16, color=ink, weight=400, align="start"):
        body.append(
            f'<text x="{x}" y="{y}" font-size="{sz}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{escape(string)}</text>'
        )

    def line(x, y, end_x, end_y, color, width=1):
        body.append(
            f'<line x1="{x:.1f}" y1="{y}" x2="{end_x:.1f}" y2="{end_y}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    label(23, 39, "How many more or fewer people had the event?", 27, weight=700)
    label(
        23,
        69,
        "Absolute difference per 100 people. Each row compares the first treatment with its own control.",
        18,
        muted,
    )
    label(23, 114, "Event, comparison and follow-up", 17, muted, 700)
    label(502, 100, "Fewer", 16, good, 700, "middle")
    label(678, 100, "More", 16, bad, 700, "middle")
    label(849, 101, "Difference", 16, muted, 700, "middle")
    label(849, 122, "(95% interval)", 15, muted, 400, "middle")
    ticks = [-15, -10, -5, 0, 5, 10, 15]
    for t in ticks:
        label(scale(t), 123, str(t).replace("-", "−"), 14, muted, 400, "middle")
    y = 140
    for panel, items in PANELS:
        body.append(
            f'<rect x="12" y="{y}" width="926" height="39" rx="7" fill="#e0ebf0"/>'
        )
        label(23, y + 26, panel, 20, ink, 700)
        y += 43
        bottom = y + len(items) * spacing
        for t in ticks:
            x = scale(t)
            line(
                x, y, x, bottom, "#748d9b" if t == 0 else "#dae5eb", 2 if t == 0 else 1
            )
        for study, key, event, context in items:
            row = rows[study, key]
            v, lo, hi = (float(row[k]) for k in ("difference_pp", "low_pp", "high_pp"))
            shade = good if hi < 0 else bad if lo > 0 else neutral
            cy = y + spacing // 2
            label(23, cy - 3, event, 17, ink, 700)
            label(23, cy + 19, context, 15, muted)
            line(scale(lo), cy, scale(hi), cy, shade, 3)
            for t in [lo, hi]:
                line(scale(t), cy - 6, scale(t), cy + 6, shade, 2)
            body.append(
                f'<circle cx="{scale(v):.1f}" cy="{cy}" r="4.8" fill="{shade}" stroke="#f9fbfc" stroke-width="1.1"/>'
            )
            label(849, cy - 1, fmt(v), 20, shade, 700, "middle")
            label(849, cy + 19, f"({fmt(lo)} to {fmt(hi)})", 15, muted, 400, "middle")
            parts.append(
                f"{event}, {context}, {fmt(v)} per 100 (95% interval {fmt(lo)} to {fmt(hi)})."
            )
            y += spacing
            if y < bottom:
                line(22, y, 929, y, "#e0e9ee")
        y += 5
    label(
        23,
        y + 24,
        "Points show crude differences. Lines show unadjusted 95% intervals. Zero means equal observed proportions.",
        16,
        muted,
    )
    label(
        23,
        y + 48,
        "Populations, time windows and denominators vary. See the disease reviews for adjusted estimates and harms.",
        16,
        muted,
    )
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="950" height="{height}" viewBox="0 0 950 {height}" role="img" aria-labelledby="title desc">',
            '<title id="title">Absolute risk differences in selected randomized comparisons</title>',
            '<desc id="desc">' + escape(" ".join(parts)) + "</desc>",
            f'<rect width="950" height="{height}" rx="12" fill="#f9fbfc"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
            *body,
            "</g>",
            "</svg>",
            "",
        ]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    chart = render(HERE / "tables")
    target = HERE / "risk.svg"
    if p.parse_args().check:
        check(target.read_text() == chart, "Update risk.svg")
    else:
        target.write_text(chart)
