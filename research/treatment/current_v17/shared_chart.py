"""Plot the registered age comparison with a zero baseline and direct labels."""

import argparse
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd

ROOT = Path(__file__).resolve().parent / "shared"
ROWS = [
    ("unweighted v21", "ParticleGAN", "#a64b2b"),
    ("balanced v21", "ParticleGAN, matched", "#0b7069"),
    ("all donors", "Measured average", "#a64b2b"),
    ("age and sex", "Average, matched", "#0b7069"),
]


def plot(scores):
    y = (
        scores[
            (scores.variant == "shared")
            & (scores.study == "Seattle")
            & (scores.metric == "contrast_error")
            & scores.updates.isin([0, 3000])
        ]
        .set_index("method", verify_integrity=True)
        .value
    )
    delta = (1 - y["balanced v21"] / y["unweighted v21"]) * 100
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 416" width="760" height="416" role="img" aria-labelledby="title desc">',
        '<title id="title">Error predicting the difference between groups, age 80 and over</title>',
        '<desc id="desc">Lower error is better. '
        + ". ".join(f"{label} {y[key]:.3f}" for key, label, _ in ROWS)
        + ". Same 48 people in Seattle.</desc>",
        '<rect width="760" height="416" rx="16" fill="#f5f6f2"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#132f32">',
        '<text x="28" y="39" font-size="16" font-weight="bold" letter-spacing="1.3">SEATTLE  /  48 PEOPLE AGED 80 OR OLDER</text>',
        f'<text x="28" y="81" font-size="30" font-weight="bold">Matching cut ParticleGAN’s error by {delta:.0f}%</text>',
        '<text x="28" y="113" font-size="19">Error in the predicted group difference. Shorter is better.</text>',
    ]

    def project(v):
        return 263 + 250 * v

    for t in (0, 0.5, 1, 1.5):
        svg.append(
            f'<path d="M{project(t)} 136V347" stroke="#c5d1cc" stroke-width="1.5"/>'
        )
        svg.append(
            f'<text x="{project(t)}" y="368" font-size="16" text-anchor="middle">{t:g}</text>'
        )
    for i, (key, label, color) in enumerate(ROWS):
        top = 143 + 47 * i + int(i >= 2) * 18
        val = y[key]
        if not 0 < val < 1.6:
            raise ValueError("Outside scale")
        svg.extend(
            [
                f'<text x="28" y="{top + 22}" font-size="20">{label}</text>',
                f'<rect x="263" y="{top}" width="{250 * val:.3f}" height="30" rx="4" fill="{color}"/>',
                f'<text x="{project(val) + 11:.3f}" y="{top + 23}" font-size="21" font-weight="bold">{val:.3f}</text>',
            ]
        )
    svg.append(
        '<text x="28" y="399" font-size="17">Matched training used donors aged 80 or older, with equal weight for each sex.</text>'
    )
    svg.extend(["</g>", "</svg>", ""])
    result = "\n".join(svg)
    ElementTree.fromstring(result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p = p.parse_args()
    v = plot(pd.read_csv(ROOT / "older_summary.csv"))
    f = ROOT / "older.svg"
    if p.check:
        if f.read_text() != v:
            raise ValueError("Stale figure")
    else:
        f.write_text(v)
