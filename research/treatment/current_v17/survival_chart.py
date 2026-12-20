"""Visualize the four mutually exclusive groups, then show the external limitation."""

import argparse
import html
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE / "survival"
OUT = HERE.parents[2] / "docs/survival-check.svg"


def counts(w, external):
    t = w[w.independent]
    if (
        len(t) != 121
        or t.family.nunique() != 92
        or t.bone.isna().any()
        or t.family.isin(w[w.earlier].family).any()
        or t.key.nunique() != 121
    ):
        raise ValueError("Different families or missing tests")
    rows = []
    for label, x, y in [
        ("Both", True, True),
        ("Bone only", True, False),
        ("Neuron only", False, True),
        ("Neither", False, False),
    ]:
        a = t[t.bone.eq(x) & t.neuron.eq(y)]
        u = a.survival.lt(0.5)
        if a.survival.isna().any() or not a.very_low.eq(u).all():
            raise ValueError("Missing survival")
        rows.append((label, len(a), int(u.sum())))
    z = external[external.both.eq(True) & external.reason.eq("direct")]
    if (
        len(z) != 4
        or z.mtt.isna().any()
        or z.mtt.gt(50).any()
        or z.mtt.gt(30).sum() != 2
        or z.family.nunique() != 4
    ):
        raise ValueError("External evidence changed")
    return rows


def chart():
    rows = counts(
        pd.read_csv(P / "outcomes.csv"), pd.read_csv(P / "external_check.csv")
    )
    title = "When did neuron survival fall?"
    desc = ". ".join(f"{a} had {c} of {b} below half of control" for a, b, c in rows)
    ink, tone, muted = "#133942", "#964908", "#415961"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="672" height="598.5" viewBox="0 0 448 399" font-family="Arial, sans-serif" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title><desc id="desc">{desc}. In another assay none of four crossed the 50% cutoff for toxicity.</desc>',
        '<rect width="448" height="399" rx="13" fill="#f1f7f6"/>',
    ]

    def txt(x, y, t, size=17, bold=False, col=ink, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{col}" text-anchor="{align}">{html.escape(str(t))}</text>'
        )

    txt(16, 34, title, 23, True)
    txt(16, 61, "121 compounds from 92 other chemical families", 17)
    txt(16, 99, "Low energy", 16, True)
    txt(428, 99, "Survival below half of control", 16, True, ink, "end")
    for i, (label, n, a) in enumerate(rows):
        y = 132 + 37 * i
        txt(16, y, label, 17, i == 0)
        svg.append(
            f'<rect x="126" y="{y - 15}" width="171" height="16" rx="2" fill="#d5e3e1"/>'
        )
        if a:
            svg.append(
                f'<rect x="126" y="{y - 15}" width="{171 * a / n:.2f}" height="16" rx="1" fill="{tone}"/>'
            )
        txt(365, y, f"{a}/{n}", 17, True, ink, "end")
        txt(430, y, f"{a / n:.0%}", 17, True, tone, "end")
    svg.append('<path d="M16 267H432" stroke="#b7c9cb"/>')
    txt(16, 296, "A different lab found a weaker signal", 19, True)
    txt(16, 324, "It checked four compounds with both warnings.", 16)
    txt(16, 348, "None crossed its 50% toxicity cutoff.", 16)
    txt(16, 377, "It measured metabolism at a higher concentration.", 15, False, muted)
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    s = chart()
    if p.parse_args().check:
        if OUT.read_text() != s:
            raise ValueError("Chart changed")
    else:
        OUT.write_text(s)
