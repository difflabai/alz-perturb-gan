"""All rules spend five slots in each of four unseen groups of chemical families."""

import argparse
import csv
import gzip
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "docs/iteration.svg"
STUDY = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
COMPARE = {
    "copd": ("Forest", "Random forest", "Both airway tests"),
    "osteo": ("Minimum Full forest", "Weakest test first", "Bone signal and controls"),
    "alz": ("Joint Full forest", "Random forest", "Tau signal and control"),
}


def read_values(folder=HERE / "iteration", study=STUDY):
    key, label, title = COMPARE[study]
    with gzip.open(folder / "orders.csv.gz", "rt", encoding="utf-8", newline="") as inp:
        result = [
            r
            for r in csv.DictReader(inp)
            if r["subset"] == "Full" and float(r["fraction"]) == 1
        ]

    def one(name):
        (row,) = [r for r in result if r["rule"] == name]
        passed, missing, failed = (int(row[k]) for k in ("hits", "unknown", "failed"))
        if (
            min(passed, missing, failed) < 0
            or passed + missing + failed != 20
            or int(row["budget"]) != 20
        ):
            raise ValueError("Unexpected outcome totals")
        return passed, missing, int(row["overlap"])

    rows = [
        (desc, *one(name))
        for name, desc in [
            ("Starting winner", "Before training"),
            ("Round 1", "After one round"),
            ("ParticleGAN", "After four rounds"),
            ("Fixed examples", "No feedback¹"),
            (key, label),
        ]
    ]
    if (
        len({p for _, p, _, _ in rows[:3]}) != 1
        or rows[-1][1] <= rows[2][1]
        or json.loads((folder / "decision.json").read_text())["advance"]
    ):
        raise ValueError("Revisit chart conclusion")
    return title, rows


def render():
    title, rows = read_values()
    desc = ". ".join(f"{key} had {p} passes and {u} unclear" for key, p, u, _ in rows)
    unchanged = rows[1][-1]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="534" viewBox="0 0 480 534" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}. Feedback added no passes.</title>',
        f'<desc id="desc">{escape(desc)}. Of the first 20, {unchanged} remained in round four.</desc>',
        '<rect width="480" height="534" rx="16" fill="#f5f8fb"/>',
        '<g font-family="Arial, sans-serif" fill="#152f42">',
    ]

    def label(x, y, caption, size=18, bold=False, end=False):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{"end" if end else "start"}">{escape(caption)}</text>'
        )

    label(20, 34, title, 23, True)
    label(20, 63, "Feedback added no passes in 20 picks.", 20, True)
    colors = ["#097362", "#c48113", "#cedbe5"]
    for (x, key), color in zip(
        [(20, "Passed"), (165, "Unclear"), (310, "Failed")], colors
    ):
        out.append(
            f'<rect x="{x}" y="83" width="17" height="17" fill="{color}" rx="3"/>'
        )
        label(x + 24, 98, key)
    for i, (key, p, u, _) in enumerate(rows):
        y = 136 + i * 63
        label(20, y, key, 19, i == 2)
        label(
            460, y, f"{p} passed" + (f" · {u} unclear" if u else ""), 18, i == 2, True
        )
        for j in range(20):
            color = colors[0 if j < p else 1 if j < p + u else 2]
            out.append(
                f'<rect x="{20 + 22 * j}" y="{y + 10}" width="19" height="17" rx="3" fill="{color}"/>'
            )
    label(20, 445, f"Round four kept {unchanged} of the first 20 picks.", 19, True)
    label(20, 482, "¹ Same four rounds of ParticleGAN training.", 18)
    label(20, 507, "Each round reused the original examples.", 18)
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        if DEST.read_text() != render():
            raise SystemExit("Stale comparison")
    else:
        DEST.write_text(render())
