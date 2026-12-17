"""A small comparison that also works on mobile and without scripts."""

import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABEL = "Average points lost on a 100-point scale"
TITLE = "Both studies saw daily skills decline"
ALT = "Daily-function points lost at 48 weeks. Placebo, lower dose and higher dose were 7.8, 5.7 and 8.4 in study 1, and 9.5, 9.4 and 10.4 in study 2."
ROWS = [
    [
        "Study 1 · 1,094 people with scores",
        "Placebo",
        "7.8",
        "Lower dose",
        "5.7",
        "Higher dose",
        "8.4",
    ],
    [
        "Study 2 · 1,074 people with scores",
        "Placebo",
        "9.5",
        "Lower dose",
        "9.4",
        "Higher dose",
        "10.4",
    ],
]
LIMIT = 11
HEIGHT = 381


def read(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def values():
    groups = []
    for t in ("NCT00348309", "NCT00348140"):
        first, second = [
            r for r in read("scores.csv") if r["trial"] == t and r["outcome"] == "DAD"
        ]
        total = (
            int(first["placebo_n"]) + int(first["treated_n"]) + int(second["treated_n"])
        )
        assert f"{total:,}" in ROWS[len(groups)][0]
        groups.append(
            [
                f"{-float(s):.1f}"
                for s in (
                    first["placebo_change"],
                    first["treated_change"],
                    second["treated_change"],
                )
            ]
        )
    return groups


def svg():
    if [r[2::2] for r in ROWS] != values():
        raise ValueError("Stale comparison")
    pic = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 428 {HEIGHT}" width="428" height="{HEIGHT}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(TITLE)}</title><desc id="desc">{escape(ALT)}</desc>',
        f'<rect width="428" height="{HEIGHT}" fill="#f3f7f6" rx="12"/>',
        '<g font-family="system-ui,sans-serif" font-size="16" fill="#163836">',
        f'<text x="17" y="32" font-weight="700" font-size="19">{escape(TITLE)}</text>',
        f'<text x="17" y="58">{escape(LABEL)}</text>',
    ]
    y = 94
    for row in ROWS:
        pic.append(
            f'<text x="17" y="{y}" font-size="17" font-weight="700">{escape(row[0])}</text>'
        )
        for label, value in zip(row[1::2], row[2::2], strict=True):
            y += 32
            color = "#55677c" if label == "Placebo" else "#206c64"
            width = 224 * float(value) / LIMIT
            pic.extend(
                [
                    f'<text x="17" y="{y}">{label}</text>',
                    f'<rect x="126" y="{y - 14}" width="{width:.2f}" height="17" rx="2" fill="{color}"/>',
                    f'<text x="{135 + width:.2f}" y="{y}" font-weight="650">{value}</text>',
                ]
            )
        y += 43
    pic.extend(
        [
            f'<path d="M17 {HEIGHT - 46}H411" stroke="#c2d2ce"/>',
            f'<text x="17" y="{HEIGHT - 18}">Losing fewer points would be better.</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(pic) + "\n"


def note(key):
    if key == "CHEMBL121":
        return '<span class="human-note"><a href="#matched-trials">Did rosiglitazone protect daily skills?</a></span>'
    return ""


def section(url):
    link = url + "/blob/main/research/treatment/matched_trials/"
    return f"""
  <details id="matched-trials">
    <summary>Did rosiglitazone preserve daily function?</summary>
    <p><strong>We found no clear benefit.</strong> Both ParticleGAN runs picked rosiglitazone, as did the same models using measured cells. We found 2,168 scores at 48 weeks in two studies.</p>
    <figure style="margin:1rem 0"><a href="matched-trials.svg"><img src="matched-trials.svg" width="428" height="{HEIGHT}" alt="{escape(ALT)}" style="height:auto;width:100%;max-width:31rem"></a><figcaption>Both studies followed people with Alzheimer’s for 48 weeks. The lower and higher doses were 2 and 8 mg. <a href="{link}scores.csv">Source numbers</a></figcaption></figure>
    <p>At the lower dose the first study found 2.1 points less decline than placebo. The second found just 0.1. The combined estimate still allows for no difference. At the higher dose both studies reported greater loss and more swelling than on placebo.</p><p>A dementia rating looked better at the lower dose in one study. The other study didn’t confirm that result. We would put other leads ahead of this one.</p>
    <p><a href="{link}README.md">Compare the studies and see the limits</a> · <a href="matched-trials.csv">Combined estimates and intervals (CSV)</a> · <a href="https://difflabai.github.io/osteoporosis-perturb-gan/#matched-trials">Fractures</a></p>
  </details>
"""
