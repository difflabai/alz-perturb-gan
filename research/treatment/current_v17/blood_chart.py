"""Draw the secondary clinical comparison from the saved study summaries."""

import argparse
import csv
from html import escape
from pathlib import Path
from statistics import mean

from blood_data import STUDY, B

DEST = Path(__file__).resolve().parents[3] / "docs/blood-test.svg"


def rows(key, **select):
    with (B / (key + ".csv")).open() as source:
        return [
            r
            for r in csv.DictReader(source)
            if all(r[k] == v for k, v in select.items())
        ]


def value(key, field, **select):
    (r,) = rows(key, **select)
    return float(r[field])


def numbers():
    if STUDY == "copd":

        def error(method):
            return value("walk", "mae", group="all", scale="distance", method=method)

        return (
            "Predicting a six-minute walk",
            "67 former smokers with COPD · lower error is better",
            [
                ("Average of other people", error("mean"), False),
                ("Clinical information", error("clinical"), True),
                ("Clinical + ParticleGAN", error("324136_full_generated"), False),
                ("Clinical + average RNA", error("324136_full_direct"), False),
            ],
            "Average distance missed in the study’s units",
            "The blood score didn’t improve on the clinical data.",
        )
    if STUDY == "alz":

        def auc(method):
            return value("progression", "auc", method=method)

        return (
            "Who progressed to Alzheimer’s?",
            "51 people with mild impairment and recorded age",
            [
                ("Chance", 0.5, False),
                ("Age and sex", auc("age_sex"), True),
                ("Add blood model A", auc("age_sex_63060_full_generated"), False),
                ("Add blood model B", auc("age_sex_63061_full_generated"), False),
            ],
            "Pairs put in the right order · higher is better",
            "Neither model improved on age and sex.",
        )

    def held(key, **select):
        a = rows(key, **select)
        assert len(a) == 3
        return mean(float(r["auc"]) for r in a)

    return (
        "Which sample had lower bone density?",
        "Pairs ordered correctly · 50% is chance",
        [
            (
                "First study · later scan",
                value(
                    "timing/layout",
                    "later_auc",
                    series="56815",
                    scope="post",
                    block="day",
                ),
                False,
            ),
            (
                "First study · ParticleGAN",
                held("validation", size="full", method="generated"),
                False,
            ),
            (
                "Other study · later scan",
                value(
                    "timing/layout",
                    "later_auc",
                    series="56814",
                    scope="post",
                    block="day",
                ),
                False,
            ),
            (
                "Other study · ParticleGAN",
                value(
                    "outside", "estimate", check="post", method="56815_full_generated"
                ),
                True,
            ),
        ],
        "40 in the first study · 42 in the other",
        "The strong result disappeared outside the first study.",
    )


def render():
    title, subtitle, values, metric, foot = numbers()
    fmt = (lambda v: f"{v:.0f}") if STUDY == "copd" else (lambda v: f"{v:.0%}")
    top = 400 if STUDY == "copd" else 1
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
