"""Show the value of buying a first measurement before choosing twenty more."""

import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE / "first"
OUT = HERE.parents[2] / "docs/first-reading.svg"
D = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
TITLES = {
    "copd": [
        "Did the second donor agree?",
        "Higher airway growth · 691 compounds",
        "Only one of the top three repeated",
        "with a fresh supply. The first reading",
        "and ParticleGAN chose the same three.",
    ],
    "osteo": [
        "Which tests were low on day 14?",
        "Low bone cell activity · 79 compounds",
        "Eight of ten warnings appeared later.",
        "The first reading caught four of those.",
        "ParticleGAN caught three.",
    ],
    "alz": [
        "What passed the second test?",
        "Tau and energy check · 1,516 compounds",
        "Of the 80 retested compounds,",
        "ParticleGAN picked six hits in ten.",
        "The starting rule also found six.",
    ],
}
NAMES = [
    ("First score", "First reading"),
    ("First regression", "Simple model"),
    ("ParticleGAN", "ParticleGAN"),
    ("Starting winner", "Starting rule"),
    ("Without first / ParticleGAN", "No first reading"),
]


def records():
    def main(x):
        return x[(~x.reverse) & (~x.opposite) & x.fraction.eq(1)]

    u = main(pd.read_csv(P / "summary.csv")).set_index("rule", verify_integrity=True)
    v = main(pd.read_csv(P / "selected.csv.gz"))
    observed = pd.read_csv(P / "observations.csv.gz").set_index(
        "key", verify_integrity=True
    )
    if not u.n.eq(len(observed)).all() or not u.positives.eq(observed.hit.sum()).all():
        raise ValueError("Broken panel")
    results = []
    for k, name in NAMES:
        a = v[v.rule == k]
        hit = observed.hit.loc[a.key].sum()
        if (
            not a.key.is_unique
            or len(a) != 20
            or not np.array_equal(a.groupby("fold").size(), [5] * 4)
            or hit != u.at[k, "hits"]
            or hit != a.hit.sum()
        ):
            raise ValueError("Shortlist changed")
        results.append((name, int(hit)))
    if D == "osteo":
        if (
            observed.new.sum(),
            u.at["First score", "new"],
            u.at["ParticleGAN", "new"],
        ) != (8, 4, 3):
            raise ValueError("Later warnings changed")
    else:
        later = pd.read_csv(P / "followup.csv").set_index("rule", verify_integrity=True)
        if D == "copd":
            q = (
                pd.read_csv(P / "followup_picks.csv.gz")
                .groupby("rule")
                .key.apply(set)
                .to_dict()
            )
            if (
                q["First score"] != q["ParticleGAN"]
                or later.at["ParticleGAN", "hits"] != 1
                or len(q["First score"]) != 3
            ):
                raise ValueError("New material changed")
        elif (
            later.at["ParticleGAN", "hits"],
            later.at["Starting winner", "hits"],
            later.at["ParticleGAN", "n"],
        ) != (6, 6, 80):
            raise ValueError("Changed confirmation screen")
    return int(observed.hit.sum()), results


def render(n, results):
    title, subtitle, *note = TITLES[D]
    desc = (
        subtitle
        + ". "
        + " ".join(f"{label} found {h} in 20." for label, h in results)
        + " "
        + " ".join(note)
    )
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t d" viewBox="0 0 424 416" width="636" height="624" font-family="Arial, Liberation Sans, sans-serif">',
        f'<title id="t">{html.escape(title)}</title><desc id="d">{html.escape(desc)}</desc>',
        '<rect width="424" height="416" rx="11" fill="#f3f8f7"/>',
    ]

    def label(x, y, s, size=17, b=False, ink="#153f47", where="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if b else 400}" fill="{ink}" text-anchor="{where}">{html.escape(str(s))}</text>'
        )

    label(16, 36, title, 23, True)
    label(16, 64, subtitle, 17)
    label(16, 100, "How we chose", 16, True)
    label(407, 100, "Found in 20 picks", 16, True, where="end")
    for j, (name, hits) in enumerate(results):
        y = 130 + j * 32
        mark = name == "ParticleGAN"
        color = "#09665b" if mark else "#3a6385"
        label(16, y + 5, name, 17, mark)
        for i in range(20):
            fill = color if i < hits else "#cbdada"
            lines.append(
                f'<circle cx="{166 + 10.5 * i + (i // 5) * 2.5}" cy="{y}" r="4.5" fill="{fill}"/>'
            )
        label(407, y + 6, hits, 19, True, color, "end")
    label(
        16,
        294,
        f"The full screen had {n} "
        + {
            "copd": "high growth readings.",
            "osteo": "low readings.",
            "alz": "hits in the second test.",
        }[D],
        16,
    )
    lines.append('<path d="M16 311 H408" stroke="#bfd5d2"/>')
    for i, s in enumerate(note):
        label(16, 339 + i * 26, s, 18, i == 0)
    return ("\n".join(lines) + "\n</svg>\n").encode()


def run(check):
    out = render(*records())
    if check:
        if OUT.read_bytes() != out:
            raise ValueError("Changed figure")
    else:
        OUT.write_bytes(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
