"""Check the source table before generating a small figure for the detailed report."""

import csv
import hashlib
import json
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, STUDY, TEAL, Canvas

HERE = Path(__file__).resolve().parent

P = HERE / "formulation_check"
DRUG, N, K = {
    "copd": ("Glycopyrronium", 25, 4),
    "osteo": ("Zoledronic acid", 4, 2),
    "alz": ("Galantamine", 39, 4),
}[STUDY]
TITLE = f"{DRUG} made the shortlist by trial size alone"
ROWS = [
    ("new", "ParticleGAN v17"),
    ("old", "ParticleGAN v21"),
    ("direct", "Measured tissue"),
    ("projected", "Compressed tissue"),
    ("size", "Trial size alone"),
]


def data():
    src = P / "summary.csv"
    proof = json.loads((P / "evidence.json").read_text())
    if (
        proof["disease"] != STUDY
        or hashlib.sha256(src.read_bytes()).hexdigest()
        != proof["files"]["formulation_check/summary.csv"]
    ):
        raise ValueError("Wrong study or changed scores")
    with src.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def results(table):
    for key, label in ROWS:
        method = "enrolled" if key == "size" else "balanced"
        rows = [
            r
            for r in table
            if (r["read"], r["arm"], r["method"]) == ("updated", key, method)
        ]
        if len(rows) != 1:
            raise ValueError(f"Expected one list for {label}")
        row = rows[0]
        rank = int(row["focus_rank"])
        drugs = row["selected"].split("|")
        chosen = DRUG.lower().replace(" ", "_") in drugs
        if (
            len(set(drugs)) != K
            or len(drugs) != K
            or not 1 <= rank <= N
            or (rank <= K) != chosen
            or str(chosen) != row["focus_selected"]
            or chosen != (key == "size")
        ):
            raise ValueError("Check list size, ranks and headline")
        yield label, rank


def render():
    rows = list(results(data()))
    desc = (
        f"Ranks among {N} medicines. The first {K} are picked. "
        + ". ".join(f"{k} {v}" for k, v in rows)
        + "."
    )
    c = Canvas(477, TITLE, desc)
    c.text(22, 39, DRUG, 30, 700, INK)
    c.text(22, 73, f"Who put it in the top {K} of {N}?", 23, 700, TEAL)
    c.text(22, 103, "Each dot is a place. The shaded places qualify.", 19, 400, GRAY)
    for j, (label, rank) in enumerate(rows):
        y = 141 + j * 64
        color = TEAL if rank <= K else OCHRE
        c.text(22, y, label, 21, 700)
        c.text(351, y, f"{rank} of {N}", 20, 700, GRAY, True)
        c.text(469, y, "Picked" if rank <= K else "Missed", 21, 700, color, True)
        gap = 494 / N
        c.parts.append(
            f'<rect x="22" y="{y + 10}" width="{gap * K:.2f}" height="22" rx="5" fill="#c4eee1"/>'
        )
        for i in range(1, N + 1):
            x = 22 + gap * (i - 0.5)
            r = 6 if i == rank else 3.5
            fill = color if i == rank else "#9aafbd" if i > K else "#71b29d"
            c.parts.append(
                f'<circle cx="{x:.2f}" cy="{y + 21}" r="{r}" fill="{fill}"/>'
            )
    c.rule(440)
    c.text(22, 464, "The first four rows use CellGemma predictions.", 19, 400, GRAY)
    return c.finish()
