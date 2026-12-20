"""Compare pairwise drug recognition on exactly the same compounds and genes."""

import argparse
import csv
from html import escape
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent
B = BASE / "blood"
DEST = BASE.parents[2] / "docs/blood-drugs.svg"


def numbers():
    with (B / "second/recognition.csv").open() as fh:
        rows = [
            r
            for r in csv.DictReader(fh)
            if r["scope"] == "near" and r["space"] == "landmark"
        ]
    model = min({r["starter"] for r in rows if r["starter"].endswith("_generated")})

    def rate(tag):
        selected = [r for r in rows if r["starter"] == tag]
        if (
            len({r["unit"] for r in selected}) != 3
            or len(selected) != 3
            or {r["n"] for r in selected} != {"107"}
        ):
            raise ValueError("Missing donor or compound")
        return mean(float(r["accuracy"]) for r in selected)

    return (
        "Could we tell two drugs apart?",
        "107 drugs · same genes · three blood donors",
        [
            ("Guessing", 0.5, False),
            ("ParticleGAN + CellGemma", rate(model), False),
            ("Other lab, different cells", rate("LINCS"), True),
            ("Same lab, other two donors", rate("measured_other_two"), False),
        ],
        "Chance is 50%. Higher means more correct matches.",
        "A match can’t tell us if a drug helps people.",
    )


def render():
    title, subtitle, values, metric, foot = numbers()

    def fmt(v):
        return f"{v:.1%}"

    top = 1
    desc = ". ".join(
        [subtitle, metric] + [f"{name} {fmt(v)}" for name, v, _ in values] + [foot]
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="672" height="534" viewBox="0 0 448 356" role="img" aria-labelledby="title desc" font-family="Arial,sans-serif">',
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
        '<rect width="448" height="356" rx="14" fill="#f1f7f7"/>',
    ]

    def label(x, y, s, size=16, b=False, color="#163c42", end=False):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{"end" if end else "start"}" fill="{color}">{escape(s)}</text>'
        )

    label(22, 33, title, 21, True)
    label(22, 58, subtitle, 16)
    for i, (name, v, ref) in enumerate(values):
        y = 94 + i * 51
        if not 0 <= v <= top:
            raise ValueError("Scale mismatch")
        color = "#006c5e" if ref else "#466681"
        label(22, y, name, 17, ref)
        label(426, y, fmt(v), 18, True, color, True)
        out.append(
            f'<rect x="22" y="{y + 8}" width="404" height="11" rx="4" fill="#d9e6e8"/><rect x="22" y="{y + 8}" width="{404 * v / top:.2f}" height="11" rx="4" fill="{color}"/>'
        )
        if top == 1:
            out.append(f'<path d="M224 {y + 6}v15" stroke="#173540" stroke-width="2"/>')
    label(22, 297, metric, 15)
    label(22, 331, foot, 16, True)
    return "\n".join(out + ["</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    t = render()
    if p.parse_args().check:
        if DEST.read_text() != t:
            raise ValueError("Blood figure drifted")
    else:
        DEST.write_text(t)
