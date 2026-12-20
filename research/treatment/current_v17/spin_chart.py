"""Draw two matched comparisons with separate denominators, in plain English."""

import argparse
import csv
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIR = HERE / "spin"
DEST = HERE.parents[2] / "docs/spin.svg"


def get_values():
    plan = json.loads((DIR / "decision.json").read_text())
    cohort = plan["reference"]
    with (DIR / "scores.csv").open(encoding="utf-8", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["cohort"] == cohort]

    def one(panel, method, n):
        (x,) = [k for k in rows if k["method"] == method and k["condition"] == panel]
        if int(x["drugs"]) != n:
            raise ValueError("Mixed drug sets")
        return float(x["win"])

    with (DIR / "gains.csv").open(encoding="utf-8", newline="") as file:
        (summary,) = [
            k
            for k in csv.DictReader(file)
            if k["cohort"] == cohort and k["condition"] == "stimulated"
        ]
    with (DIR / "direction_drugs.csv").open(encoding="utf-8", newline="") as file:
        q = [
            k
            for k in csv.DictReader(file)
            if k["cohort"] == cohort and k["axis"] == "complete"
        ]
    if len(q) != 16 or any(t["passes"] != "False" for t in q):
        raise ValueError("Review the lab conclusion")
    chosen = one("stimulated", "search", 128)
    best = one("stimulated", summary["best"], 128)
    if chosen >= best or plan["credit_search"]:
        raise ValueError("Review ranking")
    return [
        (128, "ParticleGAN search", chosen),
        (128, "Best simpler rule", best),
        (14, "Same search", one("overlap", "search", 14)),
        (14, "Other lab’s blood data", one("overlap", "OP3_expanded", 14)),
    ]


def render():
    values = get_values()
    title = "Could we tell two drugs apart?"
    desc = " ".join(f"Among {n} drugs, {k} got {v:.1%}." for n, k, v in values)
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="503" viewBox="0 0 480 503" role="img" aria-labelledby="t d">',
        f'<title id="t">{escape(title)}</title><desc id="d">{escape(desc)} A guess scores 50%. This measures identity only.</desc>',
        '<rect width="480" height="503" rx="15" fill="#f7fafb"/>',
        '<g font-family="Arial,Helvetica,sans-serif">',
    ]

    def label(x, y, s, size=18, b=400, fill="#113044", anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{b}" fill="{fill}">{escape(s)}</text>'
        )

    label(22, 39, title, 26, 700)
    label(22, 68, "A guess scores 50%. Higher is better.", 18, 400, "#425d70")
    for j, (n, key, score) in enumerate(values):
        y = 140 + 55 * j + 59 * (j // 2)
        if j % 2 == 0:
            label(
                22,
                y - 32,
                "All 128 drugs"
                if n == 128
                else "14 also measured in another blood study",
                19,
                700,
            )
        color = "#14685e" if j % 2 else "#436181"
        label(22, y, key, 18, 500)
        label(458, y, f"{score:.1%}", 19, 700, color, "end")
        out.append(
            f'<rect x="22" y="{y + 9}" width="436" height="13" rx="4" fill="#dbe5eb"/>'
        )
        out.append(
            f'<rect x="22" y="{y + 9}" width="{436 * score:.3f}" height="13" rx="4" fill="{color}"/>'
        )
        out.append(f'<path d="M240 {y + 6}v19" stroke="#162938" stroke-width="2"/>')
    label(22, 430, "We also checked the direction of change.", 18, 700)
    label(22, 458, "None of 16 drugs measured in both labs", 18)
    label(22, 482, "passed our original blood screen.", 18)
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        if DEST.read_text() != render():
            raise SystemExit("Stale comparison")
    else:
        DEST.write_text(render())
