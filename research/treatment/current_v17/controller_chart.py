"""Show performance at the same 20-place budget for each held-family rule."""

import argparse
import html

import numpy as np

import controller_fit as c
from controller_fit import s

PATH = s.ROOT.parents[1] / "docs" / "controller-check.svg"
CONTROL = {"copd": "Cell images", "osteo": "Reverse average", "alz": "Cell count"}[s.D]
PANEL = {
    "copd": "Airway growth",
    "osteo": "Bone cell activity",
    "alz": "Neuron energy",
}[s.D]
ROWS = [
    (c.OLD, "First version"),
    (c.EARLIER, "Keep best rule"),
    (c.MAIN, "Use full reading"),
    (c.name(c.LEVEL, c.INC), "Starting rule"),
    (c.name(c.LEVEL, c.REG), "Regression"),
    (c.name(c.BINARY, c.SIMPLE), CONTROL),
]


def counts():
    values = s.table(c.ROOT / "summary.csv")
    top = s.table(c.ROOT / "results.csv.gz")
    targets = s.table("outcomes.csv").set_index("key", verify_integrity=True)
    primary = values[values.fraction.eq(1)].set_index("rule", verify_integrity=True)
    result = []
    for method, label in ROWS:
        choices = top[top.fraction.eq(1) & top.rule.eq(method)]
        if (
            len(choices) != 20
            or not choices.key.is_unique
            or not np.array_equal(choices.groupby("fold").size(), [5] * 4)
        ):
            raise ValueError("Wrong budget")
        n = targets.flag.loc[choices.key].sum()
        if n != primary.loc[method, "found"] or n != choices.flag.sum():
            raise ValueError("Counts disagree")
        result.append((label, int(n)))
    return len(targets), int(targets.flag.sum()), result


def svg(n, alerts, rows):
    title = "Did we catch more warnings?"
    detail = f"{PANEL} · {alerts} warnings among {n:,} compounds"
    desc = (
        detail
        + ". "
        + " ".join(f"{name} caught {count} in 20." for name, count in rows)
    )
    v = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t d" viewBox="0 0 444 390" width="710" height="624" font-family="Arial, Liberation Sans, sans-serif">',
        f'<title id="t">{title}</title><desc id="d">{html.escape(desc)}</desc>',
        '<rect width="444" height="390" rx="12" fill="#F5F9F8"/>',
    ]

    def text(x, y, s, r=16, em=False, color="#143F47", anchor="start"):
        v.append(
            f'<text x="{x}" y="{y}" font-size="{r}" font-weight="{700 if em else 400}" fill="{color}" text-anchor="{anchor}">{html.escape(s)}</text>'
        )

    text(17, 31, title, 22, True)
    text(17, 56, detail, 15)
    text(17, 90, "ParticleGAN", 16, True)
    text(427, 90, "Found in 20", 15, True, anchor="end")
    for k, (name, count) in enumerate(rows):
        y = (111 if k < 3 else 244) + (k % 3) * 33
        text(17, y + 6, name, 16, k == 2)
        for j in range(20):
            color = ("#AD490B" if k < 3 else "#006961") if j < count else "#CCDCD9"
            v.append(
                f'<rect x="{162 + j * 11 + 2 * (j // 5)}" y="{y - 8}" width="9" height="17" rx="2" fill="{color}"/>'
            )
        text(425, y + 6, str(count), 18, True, "#933C09" if k < 3 else "#005A53", "end")
    text(17, 222, "Other ways to choose", 16, True)
    v.append('<path d="M17 334 H427" stroke="#b5cbc8"/>')
    text(17, 355, "One square per lab check. Color marks a warning.", 15, True)
    text(17, 376, "Low readings need a closer look at the cells.", 15)
    return ("\n".join(v) + "\n</svg>\n").encode()


def run(check):
    out = svg(*counts())
    if check:
        if PATH.read_bytes() != out:
            raise ValueError("Stale chart")
    else:
        PATH.write_bytes(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
