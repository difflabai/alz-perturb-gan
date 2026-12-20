"""Display the number of independent microscopy warnings in ten selections."""

import argparse
from html import escape

import neural_rank as r


def chart():
    x = r.read(r.NQ / "scores.csv")
    q = x[x.policy.eq(r.SELECTIONS[0]) & x.fraction.eq(1)].set_index(
        "rule", verify_integrity=True
    )
    if not q.n.eq(77).all() or not q.warnings.eq(16).all():
        raise ValueError("Changed denominator")
    rows = [
        ("ParticleGAN + CellGemma", r.MAIN),
        ("Direct average + CellGemma", r.COMPS[3]),
        ("Chemistry", r.COMPS[0]),
        ("Three neighbors", r.COMPS[1]),
        ("After RNA at 1 µM", r.AUX[0]),
        ("After RNA at 10 µM", r.AUX[1]),
    ]
    desc = "Each bar shows warnings in ten selections. " + " ".join(
        f"{name} found {q.at[key, 'hits10']}." for name, key in rows
    )
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" width="744" height="544" viewBox="0 0 465 340">',
        '<title id="title">Which choices caught a low cell count?</title>',
        f'<desc id="desc">{escape(desc)}</desc>',
        '<rect width="465" height="340" rx="15" fill="#f6f9f9"/>',
        '<g font-family="Arial, sans-serif" fill="#123d4b">',
    ]

    def label(x, y, s, size=14, color="#123d4b", weight=400):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(s))}</text>'
        )

    label(17, 29, "Which choices caught a low cell count?", 21, weight=700)
    label(17, 53, "16 of 77 compounds raised a warning under the microscope.")
    label(17, 83, "Before taking a measurement", 15, weight=700)
    label(368, 83, "In ten", 14, weight=700)
    label(17, 230, "Using an early RNA measurement", 15, weight=700)
    for i, (name, key) in enumerate(rows):
        y = 108 + i * 28 + 36 * (i >= 4)
        n = int(q.at[key, "hits10"])
        label(17, y, name)
        for j in range(10):
            color = ("#235675" if i < 4 else "#027568") if j < n else "#cedde2"
            lines.append(
                f'<rect x="{216 + 17 * j}" y="{y - 13}" width="14" height="16" rx="3" fill="{color}"/>'
            )
        label(396, y, f"{n}/10", 15, weight=700)
    label(17, 312, "RNA and microscopy came from the same cell line and lab.", 13)
    label(17, 330, "A warning means fewer viable cells at 48 hours.", 13)
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    f = r.HERE.parents[2] / "docs/neural-warnings.svg"
    a = chart()
    if p.parse_args().check:
        if f.read_text() != a:
            raise ValueError("Chart out of date")
    else:
        f.write_text(a)
