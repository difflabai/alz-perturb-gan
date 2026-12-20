"""Count held compounds that could surface in the starting and feedback searches."""

import argparse
import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATH = HERE / "choice"
DEST = HERE.parents[2] / "docs/choice.svg"


def totals(folder=PATH):
    with (folder / "range.csv").open(encoding="utf-8", newline="") as file:
        records = list(csv.DictReader(file))
    with (folder / "diagnosis.csv").open(encoding="utf-8", newline="") as file:
        data = list(csv.DictReader(file))

    def summary(k):
        x = [r for r in records if r["subset"] == k]
        if sorted(r["fold"] for r in x) != list("0123"):
            raise ValueError("Expected four held groups")
        out = tuple(sum(int(r[n]) for r in x) for n in ["n", "passed", "unknown"])
        if min(out) < 0 or out[1] + out[2] > out[0]:
            raise ValueError("Invalid counts")
        return out

    def proposals(k):
        x = [r for r in data if r["method"] == k]
        if sorted(r["fold"] for r in x) != list("0123"):
            raise ValueError("Missing method")
        return tuple(
            sum(int(r[n]) for r in x)
            for n in ["rules", "new_compounds", "new_passes", "new_unresolved"]
        )

    a = summary("Any starting rule")
    b = summary("Any start or ParticleGAN proposal")
    q = summary("Chosen")
    s = proposals("Starting winner")
    p = proposals("ParticleGAN")
    if (
        s[0] != 256
        or p[0] != 768
        or any(w - y != z for w, y, z in zip(b, a, p[1:], strict=True))
        or p[2:] != (0, 0)
        or q[0] != 20
        or q[1] > b[1]
    ):
        raise ValueError("Revisit the interpretation")
    return a, b, q


def render():
    (n, p, u), (m, _, _), (_, h, w) = totals()
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="424" viewBox="0 0 480 424" role="img" aria-labelledby="t d">',
        '<title id="t">Which compounds got a chance?</title>',
        f'<desc id="d">The starting rules shortlisted {n} compounds in total. Another 768 ParticleGAN proposals took that to {m}. The additional proposals reached no new passes. The selected 20 contained {h} passes and {w} unknowns.</desc>',
        '<rect width="480" height="424" rx="18" fill="#f4f8fb"/>',
        '<g font-family="Arial, sans-serif" fill="#142e40">',
    ]

    def text(x, y, s, size=18, bold=False, right=False):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{"end" if right else "start"}">{escape(s)}</text>'
        )

    text(20, 35, "Which compounds got a chance?", 23, True)
    text(20, 69, "We counted each compound once if any rule")
    text(20, 93, "put it among its five picks for a group.")
    colors = ["#146e62", "#c7841d", "#cbd8e3"]
    for (x, key), color in zip(
        [(20, "Passed"), (166, "Unclear"), (309, "Failed")], colors, strict=True
    ):
        out.append(
            f'<rect x="{x}" y="114" width="15" height="15" rx="3" fill="{color}"/>'
        )
        text(x + 22, 129, key)
    for i, (label, count) in enumerate(
        [("Starting rules", n), ("Including all new proposals", m)]
    ):
        y = 168 + i * 74
        text(20, y, label, 19, True)
        text(460, y, f"{p} of {count} passed", 18, False, True)
        x = 20.0
        for v, c in zip((p, u, count - p - u), colors, strict=True):
            if v:
                width = 440 * v / m
                out.append(
                    f'<rect x="{x:.2f}" y="{y + 11}" width="{width:.2f}" height="19" fill="{c}"/>'
                )
                x += width
    text(20, 311, "768 proposals reached no new passes.", 20, True)
    text(20, 343, "We then spent 20 slots on the winning rules.")
    text(20, 379, f"{h} passed   ·   {w} unclear   ·   {20 - h - w} failed", 20, True)
    text(20, 405, "These are lab checks on chemical compounds.", 17)
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        if DEST.read_text() != render():
            raise ValueError("Stale picture")
    else:
        DEST.write_text(render())
