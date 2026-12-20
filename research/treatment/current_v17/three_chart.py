"""Count measured warnings in fixed 20-drug lists before drawing the figure."""

import argparse
import html
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE / "three"
D = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
OUT = HERE.parents[2] / "docs/three-checks.svg"
TITLES = {
    "copd": ("air", "low airway growth", "24 of 30 appeared only in airway cells."),
    "osteo": ("bone", "low bone cell activity", "13 of 17 also appeared in neurons."),
    "alz": ("neuron", "low energy in neurons", "69 of 86 appeared only in neurons."),
}
ROWS = [
    ("Count at 3.33", "Count · 3.33 µM"),
    ("Count at 10", "Count · 10 µM"),
    ("Two assay regression", "Other tissues"),
    ("Starting winner", "Starting rule"),
    ("ParticleGAN", "ParticleGAN"),
    ("Without other assays / ParticleGAN", "No other tests"),
    ("CellGemma only / ParticleGAN", "CellGemma only"),
]


def read():
    selected = pd.read_csv(P / "picked.csv.gz")
    ranks = pd.read_csv(P / "results.csv.gz")
    x = pd.read_csv(P / "observations.csv.gz").set_index("key", verify_integrity=True)
    return (
        selected[selected.fraction.eq(1)],
        ranks[ranks.fraction.eq(1) & ranks.subset.eq("Full")].set_index(
            "rule", verify_integrity=True
        ),
        x,
    )


def counts(selected, ranks, x):
    tissue = TITLES[D][0]
    names = ["air_flag", "bone_flag", "neuron_flag"]
    flags = x[names]
    if (
        len(flags) != 774
        or flags.isna().any().any()
        or not (flags.dtypes == bool).all()
    ):
        raise ValueError("Need all tissue readings")
    target = flags[tissue + "_flag"]
    if (
        target.sum(),
        (target & flags.sum(axis=1).eq(1)).sum(),
        (target & flags.neuron_flag).sum(),
    ) != {"copd": (30, 24, 6), "osteo": (17, 4, 13), "alz": (86, 69, 86)}[D]:
        raise ValueError("Tissue totals changed")
    out = []
    for k, alias in ROWS:
        s = selected[selected.rule.eq(k)]
        if s.key.nunique() != 20 or sorted(zip(s.fold, s.position, strict=True)) != [
            (g, n) for g in range(4) for n in range(1, 6)
        ]:
            raise ValueError("Incomplete list")
        if (
            k.startswith("Count at")
            and x.loc[s.key, ["low", "high"]].isna().any().any()
        ):
            raise ValueError("Missing count")
        h = target.loc[s.key]
        alone = h & flags.loc[s.key].sum(axis=1).eq(1)
        if (
            not h.equals(s.set_index("key").hit)
            or not alone.equals(s.set_index("key").isolated)
            or (h.sum(), alone.sum()) != tuple(ranks.loc[k, ["hits", "isolated"]])
        ):
            raise ValueError("Selection disagrees with measurements")
        out.append((alias, int(h.sum()), int(alone.sum())))
    return out


def chart():
    rows = counts(*read())
    _, term, caption = TITLES[D]
    title = f"Can we flag {term}?"
    desc = ". ".join(
        f"{label} found {value} of 20, {unique} seen only in this tissue"
        for label, value, unique in rows
    )
    blue, amber, ink, grey = "#175d8e", "#914408", "#183641", "#526573"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="672" height="609" viewBox="0 0 448 406" font-family="Arial, sans-serif" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title><desc id="desc">{desc}. A warning is a low lab reading. This does not measure patient harm.</desc>',
        '<rect width="448" height="406" rx="12" fill="#f1f7f6"/>',
    ]

    def txt(x, y, t, size=17, bold=False, col=ink, align="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{col}" text-anchor="{align}">{html.escape(str(t))}</text>'
        )

    txt(16, 34, title, 21, True)
    txt(16, 61, "Warnings found in 20 picks from 774 drugs", 17)
    for x, col, msg in [
        (16, blue, "Only here"),
        (132, amber, "Also elsewhere"),
        (291, "#b7c8c9", "No warning here"),
    ]:
        parts.append(
            f'<rect x="{x}" y="82" width="11" height="11" rx="2" fill="{col}"/>'
        )
        txt(x + 16, 93, msg, 15, True)
    for i, (label, hits, own) in enumerate(rows):
        y = 125 + i * 31
        main = label == "ParticleGAN"
        if main:
            parts.append(
                f'<rect x="8" y="{y - 21}" width="432" height="29" rx="4" fill="#d4e9e4"/>'
            )
        txt(16, y, label, 16, main)
        for j in range(20):
            col = blue if j < own else amber if j < hits else "#b7c8c9"
            parts.append(
                f'<rect x="{166 + j * 11}" y="{y - 14}" width="9" height="15" rx="2" fill="{col}"/>'
            )
        txt(428, y, hits, 18, True, ink, "end")
    txt(16, 351, caption, 18, True)
    txt(16, 375, "The last two rows change ParticleGAN’s inputs.", 15, False, grey)
    txt(
        16, 394, "A lab warning alone cannot establish harm in people.", 15, False, grey
    )
    return "\n".join(parts + ["</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    result = chart()
    if p.parse_args().check:
        if OUT.read_text() != result:
            raise ValueError("Stale figure")
    else:
        OUT.write_text(result)
