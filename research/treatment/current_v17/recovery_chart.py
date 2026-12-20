"""Draw exactly one row of evidence per drug with two eligible trials."""

import argparse
import csv
import json
from collections import Counter
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "docs/recovery.svg"
LABELS = [
    ("both pass", "Both favored treatment", "#006b63"),
    ("at least one miss", "At least one missed the test", "#415673"),
    ("unresolved pair", "Still unclear", "#946014"),
]


def render():
    q = json.loads((HERE / "recovery/summary.json").read_text())
    with (HERE / "recovery/pairs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(x["pair_status"] for x in rows)
    n = q["pairs"]
    if (
        len(rows) != q["drugs"]
        or counts["both pass"] != q["both"]
        or n != sum(counts[key] for key, _, _ in LABELS)
        or n + counts["missing repeat"] != len(rows)
        or n <= 0
    ):
        raise ValueError("Missing or duplicate trial pairs")
    title = "Did the result hold up twice?"
    summary = f"{n} of {len(rows)} drug records had a second trial."
    alt = ". ".join(f"{label} ({counts[key]})" for key, label, _ in LABELS)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="470" height="308" viewBox="0 0 470 308" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{summary} {alt}.</desc>',
        '<rect width="470" height="308" rx="14" fill="#f3f7f8"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#172e42">',
    ]

    def label(x, y, s, size=20, bold=False, right=False):
        weight = 700 if bold else 400
        anchor = "end" if right else "start"
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    label(20, 36, title, 26, True)
    label(20, 67, summary, 20)
    for i, (key, s, color) in enumerate(LABELS):
        y = 103 + 58 * i
        label(20, y, s, 20, True)
        k = counts[key]
        label(450, y, f"{k} / {n}", 20, True, True)
        for j in range(n):
            fill = color if j < k else "#d9e2e6"
            x = 20 + j * 431 / n
            width = 431 / n - 3
            parts.append(
                f'<rect x="{x:.2f}" y="{y + 10}" width="{width:.2f}" height="15" fill="{fill}" rx="3"/>'
            )
    label(20, 271, "A pass means one favorable statistical test.", 18)
    label(20, 294, "It can be small or uncertain after other tests.", 18)
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        if DEST.read_text() != render():
            raise ValueError("Outdated figure")
    else:
        DEST.write_text(render())
