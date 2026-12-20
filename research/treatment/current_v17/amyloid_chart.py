"""Read the paired comparisons directly from the frozen outcome accounting."""

import argparse
from html import escape
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE / "amyloid_cross"
CHART = HERE.parents[2] / "docs/amyloid-check.svg"


def render():
    row = (
        pd.read_csv(ROOT / "intersection.csv")
        .set_index("group", verify_integrity=True)
        .loc["all"]
    )
    ranking = (
        pd.read_csv(ROOT / "summary.csv")
        .query("fraction==1")
        .set_index("rule", verify_integrity=True)
    )
    if (
        row.parents != 1056
        or row.peptide != row.failed_cell_check + row.joint
        or row.early_both != 1
        or row.both_unresolved
    ):
        raise ValueError("Changed counts")
    ink = "#143040"
    note = "#39586b"
    ok = "#006a64"
    warn = "#95441f"
    gray = "#ccdadf"
    width = 680
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 602" role="img" aria-labelledby="title desc">',
        '<title id="title">What survived both Alzheimer’s cell screens?</title>',
        f'<desc id="desc">Of {row.parents:,} compounds, {row.peptide} passed the amyloid markers and {row.joint} also passed the cell check. One passed the early tau test. It missed the later test. Ranking by similar compounds found three primary results in twenty choices. ParticleGAN found zero.</desc>',
        f'<rect width="{width}" height="602" fill="#f6f9fa" rx="18"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, t, k=21, c=ink, b=400, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{k}" font-weight="{b}" text-anchor="{align}" fill="{c}">{escape(str(t))}</text>'
        )

    def line(x, y, w, h, color=gray, k=2):
        out.append(
            f'<path d="M{x} {y} L{w} {h}" stroke="{color}" stroke-width="{k}" stroke-linecap="round" fill="none"/>'
        )

    text(22, 39, f"{row.parents:,} compounds in both screens", 30, ink, 700)
    items = [
        (row.peptide, "Passed both amyloid marker checks", ink),
        (row.joint, "Also retained at least 90% of the cells", ok),
        (row.early_both, "Also passed the first tau and energy test", ok),
        (row.both_repeated, "Passed both follow-ups", warn),
    ]
    for j, (n, label, c) in enumerate(items):
        y = 91 + 55 * j
        if j > 0:
            line(68, y - 47, 68, y - 28, gray, 3)
        text(84, y, n, 32, c, 700, "end")
        text(113, y - 1, label, 24, ink, 600 if j == 3 else 400)
    line(22, 287, 657, 287)
    text(22, 331, "How many of the 17 did each method find?", 26, ink, 700)
    text(22, 366, "20 choices each. One square per compound.", 22, note)
    for j, (name, label) in enumerate(
        [
            ("Five neighbors", "Similar chemicals"),
            ("Tau and ATP margin", "Tau and energy"),
            ("Earlier network", "Earlier network"),
            ("ParticleGAN", "ParticleGAN"),
        ]
    ):
        r = ranking.loc[name]
        if r.slots != 20:
            raise ValueError("Budget")
        y = 413 + 48 * j
        text(22, y, label, 22, ink, 700 if name == "ParticleGAN" else 500)
        for i in range(20):
            color = ok if i < r.hits else "#d3dfe2"
            out.append(
                f'<rect x="{242 + i * 18}" y="{y - 17}" width="14" height="18" rx="3" fill="{color}"/>'
            )
        text(654, y, int(r.hits), 24, ok if r.hits else warn, 700, "end")
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        if CHART.read_text() != render():
            raise ValueError(CHART)
    else:
        CHART.write_text(render())
