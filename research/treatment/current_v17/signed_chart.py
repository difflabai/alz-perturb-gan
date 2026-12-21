"""Compare equal budgets and the extra compounds reached by the proposals."""

import argparse
import csv
import gzip
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "docs/signed.svg"
D = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
INFO = {
    "copd": (
        "Airway screens",
        "Forest",
        "Still 13 passes. The forest got 16.",
        "Voting kept the total at 13.",
    ),
    "osteo": (
        "Bone screens",
        "Minimum Full forest",
        "Two more passes. The forest got 9.",
        "Voting cost us three passes.",
    ),
    "alz": (
        "Tau screens",
        "Joint Full forest",
        "Two fewer passes. Eleven still unclear.",
        "Voting kept the total at 9.",
    ),
}


def read(p):
    path = HERE / p
    with (
        gzip.open(path, "rt", encoding="utf8", newline="")
        if p.endswith(".gz")
        else path.open(encoding="utf8", newline="")
    ) as f:
        return list(csv.DictReader(f))


def counts(folder):
    t = [
        a
        for a in read(folder + "/orders.csv.gz")
        if a["subset"] == "Full" and a["fraction"] == "1"
    ]
    x = {a["rule"]: (int(a["hits"]), int(a["unknown"]), int(a["failed"])) for a in t}
    if len(x) != len(t) or any(sum(v) != 20 or min(v) < 0 for v in x.values()):
        raise ValueError("Unexpected counts")
    return x


def values():
    title, base, line, more = INFO[D]
    a, b = counts("signed"), counts("agreement")
    if any(
        b[("Signed winner" if k == "ParticleGAN" else k)] != v for k, v in a.items()
    ):
        raise ValueError("Changed outcomes")
    rows = [
        ("Earlier rule", a["Positive feedback"]),
        ("Allow negative weights", a["ParticleGAN"]),
        ("Vote on fifth pick", b["ParticleGAN"]),
        ("Random forest", a[base]),
    ]
    facts = [
        x
        for x in read("signed/diversity.csv")
        if x["method"] == "ParticleGAN" and x["round"] == "4"
    ]
    if len(facts) != 4 or any(int(x["chosen_new"]) for x in facts):
        raise ValueError("Revisit selection")
    added = sum(int(x["added"]) for x in facts)
    extra = sum(int(x["added_hits"]) for x in facts)
    if [v[:2] for _, v in rows] != {
        "copd": [(13, 0), (13, 0), (13, 0), (16, 0)],
        "osteo": [(6, 0), (8, 0), (5, 0), (9, 0)],
        "alz": [(11, 9), (9, 11), (9, 11), (12, 7)],
    }[D]:
        raise ValueError("Revisit takeaway")
    return title, line, more, rows, added, extra


def render():
    title, line, more, rows, added, extra = values()
    alt = ". ".join(
        f"{k} gave {v[0]} passes, {v[1]} unclear and {v[2]} failures" for k, v in rows
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="483" viewBox="0 0 500 483" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}. {escape(line)}</title>',
        f'<desc id="desc">{alt}. Proposals reached {added} more compounds. {extra} passed. The signed rule kept none of the additions.</desc>',
        '<rect width="500" height="483" rx="14" fill="#f5f8fb"/><g font-family="Arial, sans-serif" fill="#112f49">',
    ]

    def label(x, y, s, size=18, bold=False, end=False):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{"end" if end else "start"}" font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'
        )

    def dot(x, y, color):
        out.append(
            f'<rect x="{x}" y="{y}" width="19" height="16" rx="3" fill="{color}"/>'
        )

    colors = ["#097463", "#e4a140", "#c4d4e2"]
    label(20, 32, title + " · 20 choices per rule", 21, True)
    label(20, 65, line, 22, True)
    for x, caption, color in zip(
        [20, 170, 335], ["Passed", "Unclear", "Failed"], colors, strict=True
    ):
        dot(x, 87, color)
        label(x + 26, 102, caption)
    for j, (key, v) in enumerate(rows):
        y = 135 + 61 * j
        label(20, y, key, 18, j == 1)
        label(
            478,
            y,
            f"{v[0]} passed" + (f" · {v[1]} unclear" if v[1] else ""),
            18,
            True,
            True,
        )
        i = 0
        for n, color in zip(v, colors, strict=True):
            for _ in range(n):
                dot(20 + 23 * i, y + 9, color)
                i += 1
    label(20, 379, more, 19, True)
    label(20, 409, f"The model proposed {added} extra compounds.", 18)
    label(20, 435, f"{extra} passed. The original selection kept none.", 18)
    label(
        20,
        460,
        {
            "copd": "The vote kept 3 extras and 1 passed.",
            "osteo": "The vote kept 4 extras. All failed.",
            "alz": "The vote kept 2 extras and 1 passed.",
        }[D],
        18,
    )
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        if DEST.read_text() != render():
            raise ValueError("Old chart")
    else:
        DEST.write_text(render())
