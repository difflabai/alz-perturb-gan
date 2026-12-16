"""Build compact, accessible figures from the committed evidence."""

import argparse
import json
from html import escape

from compare_levels import HERE, ROOT, STUDY, audit

NAVY = "#172f46"
BLUE = "#126388"
FAINT = "#e1ebf2"
TEXT = "#37546b"
GOLD = "#854311"


def chart(title, desc, height, lines):
    return "\n".join(
        [
            (
                '<svg xmlns="http://www.w3.org/2000/svg" width="432" '
                f'height="{height}" viewBox="0 0 432 {height}" role="img" aria-labelledby="t d">'
            ),
            f'<title id="t">{escape(title)}</title><desc id="d">{escape(desc)}</desc>',
            f'<rect width="432" height="{height}" fill="#f6f9fc" rx="14"/>',
            '<g font-family="Arial,Helvetica,sans-serif">',
            *lines,
            "</g></svg>\n",
        ]
    )


def label(x, y, s, size=16, color=NAVY, weight=400, align="start"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
        f'font-weight="{weight}" text-anchor="{align}">{escape(str(s))}</text>'
    )


def strip(x, y, width, color):
    return (
        f'<rect x="{x}" y="{y}" width="{width:.2f}" height="10" rx="5" fill="{color}"/>'
    )


def options(folder=HERE):
    rows = {
        int(r["size"]): r
        for r in audit.read(folder / "grid.csv")
        if r["check"] == "original" and r["example"] == "1"
    }
    n = len(
        {
            (r["study"], r["key"])
            for r in audit.read(folder / "all_choices.csv")
            if r["missing"] == "2"
        }
    )
    title = "How many comparisons could we finish?"
    desc = []
    lines = [
        label(20, 32, title, 20, weight=700),
        label(20, 58, f"Each of the {n} needs two new gene readings.", 17, TEXT),
        label(20, 98, "Levels to choose from", 15, TEXT, 700),
        label(410, 98, "Covered", 15, TEXT, 700, "end"),
    ]
    for j, i in enumerate((2, 3, 4, 5, 7)):
        r = rows[i]
        count = int(r["covered"])
        near = int(r["within_fourfold"])
        desc.append(
            f"{i} levels cover {count} of {n}. {near} reach at least a quarter of the estimated blood peak."
        )
        y = 132 + j * 43
        lines.extend(
            [
                label(20, y, f"{i} levels", 16, NAVY, 700 if i == 5 else 400),
                strip(100, y - 11, 226, FAINT),
                strip(100, y - 11, 226 * count / n, "#97c6e1"),
                strip(100, y - 11, 226 * near / n, BLUE),
                label(410, y, f"{count} / {n}", 17, NAVY, 700, "end"),
            ]
        )
    lines.extend(
        [
            strip(20, 333, 20, BLUE),
            label(50, 345, "Higher test at least ¼ of the blood peak", 16),
            strip(20, 360, 20, "#97c6e1"),
            label(50, 372, "Both tests below ¼ of the blood peak", 16),
            label(20, 411, "Coverage only. We don’t know which will pass.", 16, TEXT),
        ]
    )
    return chart(title, " ".join(desc), 432, lines)


def bone():
    records = [r for r in audit.read(HERE / "trace.csv") if r["eligible"] == "True"]
    records.sort(key=lambda x: x["name"])
    title = "One reading each in leukemia cells"
    notes = []
    lines = [
        label(20, 32, title, 21, weight=700),
        label(20, 59, "Does the same reading meet two gene targets?", 17, TEXT),
    ]
    minimum = float(
        json.loads((ROOT / "extended/summary.json").read_text())["threshold"]
    )
    for i, (name, prop, target) in enumerate(
        [
            ("Original bone pattern", "direct", minimum),
            ("Separate bone pattern", "external", 0.05),
        ]
    ):
        y = 102 + 133 * i
        lines += [
            label(20, y, name, 17, NAVY, 700),
            label(411, y, f"Target > {target:.4f}", 15, TEXT, 400, "end"),
        ]
        for j, row in enumerate(records):
            yy = y + 36 + j * 38
            v = float(row[prop])
            meets = v > target
            status = "Met" if meets else "Miss"
            color = BLUE if meets else GOLD
            drug = row["name"].capitalize()
            notes.append(f"{name}, {drug}, {v:.4f}. {status}.")
            lines += [
                label(20, yy, drug, 16),
                strip(127, yy - 11, 154, FAINT),
                strip(127, yy - 11, 154 * v / 0.1, color),
                label(351, yy, f"{v:.4f}", 16, NAVY, 400, "end"),
                label(410, yy, status, 16, color, 700, "end"),
            ]
        x = 127 + 154 * target / 0.1
        lines.append(
            f'<path d="M{x:.2f} {y + 15}v67" stroke="{NAVY}" stroke-width="2" stroke-dasharray="4 3"/>'
        )
    lines += [
        label(20, 358, "The dashed line marks the target in each test.", 16, TEXT),
        label(20, 384, "Neither drug has a second reliable level.", 16, NAVY, 700),
    ]
    return chart(title, " ".join(notes), 407, lines)


def build():
    yield "coverage.svg", options()
    if STUDY == "osteo":
        yield "bone.svg", bone()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for name, image in build():
        if args.check:
            if (HERE / name).read_text() != image:
                raise ValueError(name)
        else:
            (HERE / name).write_text(image)
