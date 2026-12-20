"""Draw a 20-slot comparison from evaluated choices. Each bar counts warnings."""

import argparse
import html

import numpy as np

import warning_model as m
import warning_sources as s

PATH = s.ROOT.parents[1] / "docs" / "cell-warnings.svg"
ROWS = [
    (m.MAIN, "ParticleGAN"),
    ("Original best", "Starting rule"),
    (m.FITTED, "Regression"),
    (m.MEAN, "Average"),
    {
        "copd": ("Image change", "Image shift"),
        "osteo": ("Lab and chemistry", "Lab + chem."),
        "alz": ("Count at 3.33", "Cell count"),
    }[s.D],
]
LABEL = {
    "copd": "Airway growth",
    "osteo": "Bone cell activity",
    "alz": "Neuron energy",
}[s.D]


def counts():
    a = s.table("summary.csv")
    b = s.table("outcomes.csv")
    t = s.table("choices.csv")
    full = a[a.fraction.eq(1)].set_index("rule", verify_integrity=True)
    observed = b.set_index("key", verify_integrity=True).flag
    result = []
    for name, label in ROWS:
        picks = t[t.rule.eq(name)]
        if (
            len(picks) != 20
            or not picks.key.is_unique
            or not np.array_equal(picks.groupby("fold").size(), [5] * 4)
        ):
            raise ValueError("Unbalanced choices")
        n = observed[picks.key].sum()
        if n != full.at[name, "found"] or n != picks.flag.sum():
            raise ValueError("Incorrect warning count")
        result.append((label, int(n)))
    return int(observed.sum()), len(b), result


def svg(warnings, n, rows):
    title = "Which method spotted low readings?"
    sub = f"{LABEL} · {warnings} warnings in {n:,} compounds"
    desc = (
        sub
        + ". "
        + ". ".join(f"{a} found {b} in 20 choices" for a, b in rows)
        + ". A warning is a reason to check the cells."
    )
    text = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" viewBox="0 0 456 346" width="752" height="571" font-family="Arial, Liberation Sans, sans-serif">',
        f'<title id="title">{title}</title><desc id="desc">{html.escape(desc)}</desc>',
        '<rect width="456" height="346" rx="13" fill="#F5F9F8"/>',
    ]

    def label(x, y, s, sz=16, bold=False, tone="#14434B", end=False):
        align = "end" if end else "start"
        weight = 700 if bold else 400
        text.append(
            f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{weight}" fill="{tone}" text-anchor="{align}">{html.escape(s)}</text>'
        )

    label(17, 30, title, 21, True)
    label(17, 55, sub, 16)
    label(17, 88, "20 checks per method", 15, True)
    label(439, 88, "Found", 15, True, end=True)
    for h, (name, num) in enumerate(rows):
        y = 111 + 36 * h
        label(17, y + 6, name, 16, True)
        for i in range(20):
            x = 137 + i * 12 + (i // 5) * 3
            color = "#AB460C" if i < num else "#CCDCD9"
            text.append(
                f'<rect x="{x}" y="{y - 9}" width="10" height="18" rx="2" fill="{color}"/>'
            )
        label(433, y + 6, str(num), 19, True, "#8B3709" if num else "#466469", True)
    text.append('<path d="M17 277 H439" stroke="#B7CFCB"/>')
    label(17, 300, "Orange marks a warning found.", 16, True, "#8B3709")
    extra = {
        "copd": "Low growth can have several causes.",
        "osteo": "Cell activity alone cannot show bone strength.",
        "alz": "Low energy can distort a tau result.",
    }[s.D]
    label(17, 325, extra, 16)
    return "\n".join(text + ["</svg>", ""])


def run(check=False):
    b = svg(*counts()).encode()
    if check:
        if PATH.read_bytes() != b:
            raise ValueError("Stale chart")
    else:
        PATH.write_bytes(b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
