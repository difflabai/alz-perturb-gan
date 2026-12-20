"""Show both the fixed lab budget and how many additional independent counts were found."""

import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "docs" / "retest-picks.svg"
P = HERE / "retest"
D = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
CELL = {"copd": "Lung", "osteo": "Bone", "alz": "Brain"}[D]
LABELS = [
    ("ParticleGAN", "ParticleGAN"),
    ("Direct", "First reading"),
    ("Starting winner", "Starting choice"),
    ("Fresh", "Random mixes"),
    ("Local", "Small changes"),
]


def numbers():
    x = pd.read_csv(P / "count_check.csv.gz").set_index("key", verify_integrity=True)
    new = x[x.growth.eq("unknown") & x.counts.ne("missing")]
    df = pd.read_csv(P / "selected.csv.gz")
    result = pd.read_csv(P / "summary.csv")
    z = result[result.fraction == 1].set_index("rule", verify_integrity=True)
    rows = []
    for k, name in LABELS:
        sub = df[(df.rule == k) & (df.fraction == 1)]
        if not (
            sub.key.is_unique
            and len(sub) == 20
            and np.array_equal(sub.groupby("fold").size(), [5] * 4)
        ):
            raise ValueError("Different budget")
        hits = x.hit.loc[sub.key].sum()
        if hits != z.at[k, "hits"] or hits != sub.hit.sum():
            raise ValueError("Different results")
        rows.append((name, int(hits)))
    return len(x), len(new), int(new.counts.eq("warning").sum()), rows


def svg(n, extra, low, rows):
    title = "What did 20 retests find?"
    desc = (
        f"{CELL} RNA comparison in {n:,} compounds. "
        + " ".join(f"{name} found {hits} in 20." for name, hits in rows)
        + f" Of {extra} new image checks, {low} had low counts."
    )
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t d" viewBox="0 0 416 424" width="624" height="636" font-family="Arial, Liberation Sans, sans-serif">',
        f'<title id="t">{title}</title><desc id="d">{html.escape(desc)}</desc>',
        '<rect width="416" height="424" rx="12" fill="#f3f8f7"/>',
    ]

    def text(x, y, message, r=16, b=False, color="#153f47", anchor="start"):
        items.append(
            f'<text x="{x}" y="{y}" font-size="{r}" font-weight="{700 if b else 400}" fill="{color}" text-anchor="{anchor}">{html.escape(message)}</text>'
        )

    text(16, 34, title, 24, True)
    text(16, 60, f"{CELL} gene pattern · {n:,} compounds", 17)
    text(16, 96, "How we chose", 16, True)
    text(400, 96, "Passed the later RNA check", 16, True, anchor="end")
    for i, (name, count) in enumerate(rows):
        y = 122 + 34 * i
        ink = "#00665d" if i == 0 else "#3a6385"
        text(16, y + 6, name, 16, i == 0)
        for j in range(20):
            c = ink if j < count else "#cddedb"
            items.append(
                f'<rect x="{147 + j * 10.7 + 2 * (j // 5):.1f}" y="{y - 8}" width="8.5" height="17" rx="2" fill="{c}"/>'
            )
        text(399, y + 6, str(count), 18, True, ink, "end")
    text(16, 294, "Each square is one compound. Color means a pass.", 15)
    items.append('<path d="M16 312 H400" stroke="#bfd5d2"/>')
    text(16, 340, "We also checked the whole list", 19, True)
    text(16, 365, f"Cell images filled {extra:,} gaps in the growth data.")
    text(16, 390, f"{low:,} gave a low count.", 17, True, "#97480c")
    text(16, 412, "Fewer cells can make a gene result misleading.", 16)
    return ("\n".join(items) + "\n</svg>\n").encode()


def run(check):
    result = svg(*numbers())
    if check:
        if OUT.read_bytes() != result:
            raise ValueError("Stale chart")
    else:
        OUT.write_bytes(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
