"""Where would one input rank against the same 51 unchanged drugs?"""

import csv
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, TEAL, Canvas

P = Path(__file__).parent / "resveratrol"


def read():
    with (P / "panel_ranks.csv").open(encoding="utf8", newline="") as f:
        q = [x for x in csv.DictReader(f) if x["method"] == "balanced_generated"]
    if len(q) != 58 or any(x["rank_min"] != x["rank_max"] for x in q):
        raise ValueError("Changed comparison group")
    z = {x["key"]: int(x["rank_min"]) for x in q}
    rows = [
        ("1,000 nM in the original search", z["parent_model_original"]),
        ("1.97 nM in spinal fluid", z["parent_csf_original"]),
        ("1.97 nM with a neutral name", z["parent_csf_neutral"]),
        ("1.97 nM with extra zeros", z["parent_csf_zeros"]),
        ("1.97 nM with equivalent notation", z["parent_csf_equivalent"]),
    ]
    if not all(1 <= n <= 52 for _, n in rows):
        raise ValueError("Rank out of bounds")
    return rows


def render():
    rows = read()
    c = Canvas(
        506,
        "How much did the input matter?",
        "ParticleGAN with CellGemma. Rank of resveratrol among 52 drugs on a prediction of gene changes. "
        + " ".join(f"{s}. Rank {p}." for s, p in rows),
    )
    c.text(20, 32, "Alzheimer’s   /   Resveratrol", 20, 700, TEAL)
    c.text(20, 74, "Same drug. Different ranks.", 27, 700)
    c.text(20, 110, "Lower rank comes first. Five places available.", 20, 400, GRAY)

    def x(a):
        return round(29 + (a - 1) * 9.3, 2)

    for v in [1, 10, 20, 30, 40, 52]:
        c.text(x(v), 148, v, 18, 600, INK, True)
    c.parts.append(
        f'<rect x="20" y="155" width="{x(5) - 11}" height="282" fill="#e1edec" rx="6"/>'
    )
    for i, (s, p) in enumerate(rows):
        y = 202 + 56 * i
        col = TEAL if p <= 5 else OCHRE
        c.text(21, y - 20, s, 20, 600)
        c.text(447, y - 20, f"{p} / 52", 19, 700, col)
        c.parts.append(
            f'<path d="M{x(1)} {y}H{x(52)}" stroke="#b2c3ca" stroke-width="3"/>'
        )
        c.parts.append(f'<circle cx="{x(p)}" cy="{y}" r="8" fill="{col}"/>')
    c.rule(447)
    c.text(20, 472, "Last four rows use the same concentration.", 19, 400, GRAY)
    c.text(20, 495, "These are predictions of gene activity.", 19, 400, GRAY)
    return c.finish()
