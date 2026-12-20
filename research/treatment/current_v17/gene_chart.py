"""Draw matched performance without treating 1,672 related comparisons as sample size."""

import argparse
import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def draw():
    with (HERE / "predicted/matches.csv").open() as f:
        data = {(x["output"], x["state"]): x for x in csv.DictReader(f)}
    rows = [
        ("expected", "generated", "ParticleGAN brain profile", "#B66239"),
        ("expected", "direct", "Measured brain profile", "#627984"),
        ("expected", "vehicle", "Same lab’s control cells", "#057B72"),
        ("expected", "vehicle_generated", "Control cells + ParticleGAN", "#057B72"),
        ("measured", "First well", "Actual first drug test", "#163E52"),
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 462 390" width="739" height="624" role="img" aria-labelledby="title desc" font-family="Arial, sans-serif">',
        '<title id="title">Which drug caused which gene changes?</title>',
    ]
    desc = [
        "Equal-weight accuracy across two plates and two levels. Guessing gets 50 percent."
    ]

    def text(x, y, t, px=16, bold=400, c="#163E52", side="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{px}" font-weight="{bold}" text-anchor="{side}" fill="{c}">{escape(t)}</text>'
        )

    def pos(x):
        return round(24 + 400 * x, 2)

    parts.append('<rect fill="#F2F7F7" width="462" height="390" rx="14"/>')
    text(22, 31, "Which drug caused which change?", 22, 700)
    text(22, 55, "CellGemma with four inputs, then a real lab test", 16)
    for k, y in enumerate([90, 140, 190, 240, 300]):
        how, state, label, color = rows[k]
        t = data[how, state]
        if int(t["n_pairs"]) != 1672 or int(t["draws"]) != 10000:
            raise ValueError("Verify sample size")
        mean, lo, hi = [float(t[m]) for m in ("score", "low", "high")]
        if not 0 <= lo <= mean <= hi <= 1:
            raise ValueError("Invalid values")
        desc.append(f"{label} {mean:.1%} ({lo:.1%} to {hi:.1%}).")
        text(22, y, label, 17, 600)
        text(437, y, f"{mean:.1%}", 18, 700, color, "end")
        row = y + 14
        parts.extend(
            [
                f'<path d="M24 {row}H424" stroke="#D1DEE0" stroke-width="3"/>',
                f'<path d="M224 {row - 8}v16" stroke="#708085" stroke-width="1.8"/>',
                f'<path d="M{pos(lo)} {row}H{pos(hi)}" stroke="{color}" stroke-width="5" stroke-linecap="round"/>',
                f'<circle cx="{pos(mean)}" cy="{row}" r="6" fill="{color}" stroke="#fff" stroke-width="1.4"/>',
            ]
        )
    parts.append('<path d="M22 270H438" stroke="#C2D7D5"/>')
    for x, label, align in [
        (24, "0%", "start"),
        (224, "50% guessing", "middle"),
        (424, "100%", "end"),
    ]:
        text(x, 342, label, 15, 500, "#455F66", align)
    text(22, 374, "57 drugs · Lines show 95% uncertainty ranges", 16, 500)
    parts.insert(2, '<desc id="desc">' + escape(" ".join(desc)) + "</desc>")
    return "\n".join(parts) + "\n</svg>\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    dest = HERE.parents[2] / "docs/gene-matching.svg"
    svg = draw()
    if parser.parse_args().check:
        if dest.read_text() != svg:
            raise ValueError("Changed figure")
    else:
        dest.write_text(svg)
