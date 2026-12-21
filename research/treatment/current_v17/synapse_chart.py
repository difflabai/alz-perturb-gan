"""Show the measurement missing for each choice, and rank the signals we missed."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

from .comparators_chart import GRAY, INK, LABEL, TEAL, Canvas

ROOT = Path(__file__).resolve().parents[3]
P = Path(__file__).resolve().parent / "synapse"


def choices():
    src = P / "evaluated.csv.gz"
    manifest = json.loads((P / "evaluation.json").read_text())
    if (
        hashlib.sha256(src.read_bytes()).hexdigest()
        != manifest[str(src.relative_to(ROOT))]
    ):
        raise ValueError("Unverified picks")
    with gzip.open(src, "rt", encoding="utf-8") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["pool"] == "all"
            and r["training"] == "full"
            and r["method"] == "mix_balanced_generated"
        ]
    a, b = [[r for r in rows if r["source"] == s] for s in ["Bassil", "Greenberg"]]
    if any(
        [int(r["rank"]) for r in q] != list(range(1, 53))
        or sum(r["picked"] == "True" for r in q) != 5
        for q in (a, b)
    ):
        raise ValueError("Incomplete predictions")
    if [x["outcome"] for x in a[:5]] != ["unknown"] * 5 or [
        x["outcome"] for x in b[:5]
    ] != ["fail"] * 5:
        raise ValueError("Recheck chart text")
    return a, b


def render():
    a, b = choices()
    title = "All five picks need another reading"
    description = "We ranked 52 molecules in each screen. At 12.5 micromolar, we need a pass in both cultures. "
    pretty = {"pass": "Pass", "fail": "Miss", "unknown": "Missing"}
    for row in a[:5]:
        description += f"{row['rank']}. {row['label']}. Without microglia {pretty[row['double']]}. With microglia {pretty[row['triple']]}. "
    description += "All five picks in another disease model missed. Ranks of the seven that passed. "
    hits = [r for r in b if r["outcome"] == "pass"]
    if len(hits) != 7:
        raise ValueError("Recheck other signals")
    description += ". ".join(r["label"] + " " + r["rank"] for r in hits) + "."
    c = Canvas(628, title, description)
    c.text(18, 36, title, 26, 700)
    c.text(18, 69, "We needed a pass in two brain cell cultures.", 20, 400, GRAY)
    c.text(18, 95, "Only one included immune cells called microglia.", 19, 400, GRAY)
    for x, value in [(18, "Our top five"), (303, "Without"), (449, "With")]:
        c.text(x, 135, value, 18, 700, GRAY, x != 18)
    c.rule(146)
    for i, r in enumerate(a[:5]):
        y = 177 + 43 * i
        c.text(18, y, r["rank"], 18, 700, GRAY)
        c.text(49, y, r["label"], 21, 700)
        for x, key in [(303, "double"), (449, "triple")]:
            v = r[key]
            _, fg, bg = LABEL[v]
            c.parts.append(
                f'<rect x="{x - 64}" y="{y - 24}" width="128" height="33" rx="8" fill="{bg}"/>'
            )
            c.text(x, y, pretty[v], 18, 700, fg, True)
    c.text(18, 391, "At 12.5 µM, 13 missed and 39 remain unclear.", 19, 400, GRAY)
    c.rule(413)
    c.text(18, 448, "Different disease, separate test", 23, 700)
    c.text(18, 480, "All five picks missed in Sanfilippo syndrome.", 19, 400, GRAY)
    c.text(18, 509, "The seven that passed ranked here out of 52.", 19, 400, GRAY)
    for i, row in enumerate(hits):
        x = 46 + 74 * i
        c.parts.append(f'<circle cx="{x}" cy="550" r="24" fill="{TEAL}"/>')
        c.text(x, 557, row["rank"], 21, 700, "#ffffff", True)
    c.text(
        18, 606, hits[0]["label"] + " came closest to our cutoff of five.", 19, 700, INK
    )
    return c.finish()
