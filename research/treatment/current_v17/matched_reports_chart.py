"""Check the source table before generating a small figure for the detailed report."""

import csv
import hashlib
import json
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, STUDY, TEAL, Canvas

HERE = Path(__file__).resolve().parent

P = HERE / "matched_reports"
TITLE = "Could one person change the result?"
SUBTITLE = {
    "copd": "Serious COPD reports in diabetes trials",
    "osteo": "Serious hip fracture reports in diabetes trials",
    "alz": "Serious dementia reports in diabetes trials",
}[STUDY]
COLUMNS = ("Comparison", "Drug pairs")
SOURCE = "current_v17/matched_reports/stress_pairs.csv"
HEIGHT = 408


def data():
    lock = json.loads((P / "stress.json").read_text())
    f = P / "stress_pairs.csv"
    if hashlib.sha256(f.read_bytes()).hexdigest() != lock[f.name]:
        raise ValueError("Pair table changed")
    with f.open(encoding="utf8", newline="") as fd:
        return list(csv.DictReader(fd))


def results(raw):
    groups = set()
    for r in raw:
        if r["measure"] != "expanded":
            continue
        k = frozenset((r["first"], r["second"]))
        if (
            len(k) != 2
            or k in groups
            or r["observed"]
            and r["observed"] not in k
            or r["stable"]
            and r["stable"] != r["observed"]
        ):
            raise ValueError("Check drug pair")
        groups.add(k)
        yield r
    if len(groups) != 18:
        raise ValueError("Incomplete comparison")


def rows():
    pairs = list(results(data()))
    return [
        ("Drug pairs in 30 trials", str(len(pairs))),
        (
            "One drug had a lower reported rate",
            str(sum(bool(p["observed"]) for p in pairs)),
        ),
        (
            "Still lower after any one case changed",
            str(sum(bool(p["stable"]) for p in pairs)),
        ),
    ]


def render():
    steps = rows()
    c = Canvas(
        HEIGHT, TITLE, SUBTITLE + ". " + " ".join(t + " (" + n + ")." for t, n in steps)
    )
    c.text(22, 38, TITLE, 26, 700)
    c.text(22, 70, SUBTITLE, 21, 400, GRAY)
    for i, (title, n) in enumerate(steps):
        top = 115 + i * 80
        c.text(22, top, n, 26, 700, (INK, TEAL, OCHRE)[i])
        c.text(78, top - 1, title, 21, 700)
        for k in range(int(steps[0][1])):
            fill = (INK, TEAL, OCHRE)[i] if k < int(n) else "#dce5ea"
            c.parts.append(
                f'<rect x="{22 + k * 28}" y="{top + 12}" width="21" height="23" rx="4" fill="{fill}"/>'
            )
    c.rule(334)
    c.text(22, 366, "Each block is one drug pair. A lower rate", 21, 400, GRAY)
    c.text(22, 392, "could still be due to chance in every trial.", 21, 400, GRAY)
    return c.finish()
