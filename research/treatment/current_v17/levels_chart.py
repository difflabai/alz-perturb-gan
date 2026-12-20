"""Draw an accessible summary using measured counts, with each compound counted once."""

import argparse
import csv
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
disease = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
P = HERE / "more_levels"


def tallies():
    with (P / "coverage.csv").open(newline="") as f:
        t = {(r["scope"], r["condition"]): int(r["drugs"]) for r in csv.DictReader(f)}
    with (P / "chosen.csv").open(newline="") as f:
        q = list(csv.DictReader(f))
    with (HERE / "repeated/two_levels.csv").open(newline="") as f:
        v = {r["key"] for r in csv.DictReader(f)}
    reviewed = {r["key"] for r in q}
    old = t["fixed", "all"]
    added = t["added", "all"]
    if not (
        len(v) == old
        and v <= reviewed
        and len(q)
        == len(reviewed)
        == added + old
        == t["every pair", "all"]
        == t["recovered", "all"]
    ):
        raise ValueError("Selection changed")
    if any((r["added"] == "True") != (r["key"] not in v) for r in q):
        raise ValueError("Wrong added count")
    for rule, label in [
        ("joint_mean", "both averages"),
        ("vehicle", "vehicle"),
        ("follow", "eligible"),
    ]:
        if sum(z[rule] == "True" for z in q) != t["recovered", label]:
            raise ValueError("Stale counts")
    x = [old, added, len(q)]
    y = [t["every pair", k] for k in ("both averages", "vehicle", "eligible")]
    if y[-1] or y[1] > y[0] or y[0] > len(q):
        raise ValueError("Review conclusion")
    return x, y


def draw():
    (old, extra, n), (average, every, clear) = tallies()
    name, note = {
        "copd": ("COPD", "Gemcitabine raised a growth warning."),
        "osteo": ("Osteoporosis", "Pralatrexate raised a growth warning."),
        "alz": ("Alzheimer’s", "No drug cleared both RNA thresholds."),
    }[disease]
    if every != int(disease != "alz"):
        raise ValueError("Review note")
    intro = "Two concentrations with repeated tests"
    legend = f"{old} original" + (
        f"  +  {extra} recovered" if extra else "  +  0 recovered"
    )
    rows = [
        ("Passed on average", average),
        ("Held on every plate¹", every),
        ("Also passed growth", clear),
    ]
    desc = (
        f"{name}. {n} compounds had repeat tests at two concentrations within a blood estimate. {extra} added by looking for repeats first. "
        + ". ".join(f"{k} {z}" for k, z in rows)
        + ". "
        + note
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 456 357" width="730" height="572" font-family="Arial, Liberation Sans, sans-serif" role="img" aria-labelledby="t desc">',
        f'<title id="t">{name} · {html.escape(intro)}</title><desc id="desc">{html.escape(desc)}</desc>',
        '<rect width="456" height="357" rx="14" fill="#F3F8F7"/>',
    ]

    def text(x, y, s, size=16, weight=400, color="#143E46", anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{html.escape(str(s))}</text>'
        )

    def rect(x, y, w, h, fill):
        parts.append(
            f'<rect x="{x:.2f}" width="{w:.2f}" y="{y}" height="{h}" rx="3" fill="{fill}"/>'
        )

    text(18, 31, intro, 21, 700)
    text(18, 60, legend)
    text(438, 60, f"{n} total", 17, 700, "#08645C", "end")
    width = (417 if extra else 420) * old / n
    rect(18, 75, width, 20, "#496B87")
    if extra:
        rect(18 + width + 3, 75, 417 - width, 20, "#087D71")
    text(18, 133, "Across all eligible pairs", 19, 700)
    text(438, 133, "Compounds", 16, 600, "#456474", "end")
    for i, (label, z) in enumerate(rows):
        y = 165 + i * 36
        text(18, y, label, 17, 700 if i == 2 else 400)
        text(438, y, f"{z} of {n}", 18, 700, "#91451E" if i == 2 else "#143E46", "end")
        if i < 2:
            rect(18, y + 9, 420, 1, "#CFDCDD")
    text(18, 268, "¹ Includes comparison with solvent controls.", 15, 400, "#456474")
    rect(18, 283, 420, 1, "#B5C9C9")
    text(18, 311, note, 17, 700)
    text(18, 337, "These cell tests can’t establish patient benefit.", 16)
    return ("\n".join(parts) + "\n</svg>\n").encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    out = HERE.parents[2] / "docs/repeat-levels.svg"
    b = draw()
    if args.check:
        if out.read_bytes() != b:
            raise ValueError("Stale chart")
    else:
        out.write_bytes(b)
