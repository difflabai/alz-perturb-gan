"""Compare coverage before and after matching on other medicines, independently by survey."""

import csv
import hashlib
import itertools
import json
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, STUDY, TEAL, Canvas

P = Path(__file__).resolve().parent / "blood_pressure"
TITLE = "Can we compare more drugs?"
SUBTITLE = "Usable comparisons out of 15 in each survey"
COLUMNS = ("What we checked", "Before", "After", "New", "Lost", "Supported")
SOURCE = "current_v17/blood_pressure/background_comparison.csv"
HEIGHT = 432
LABELS = {
    "copd": ("Lung-related hospital stays", "Breathing test"),
    "osteo": ("Fracture records", "Hip bone density"),
    "alz": ("New thinking difficulties", "Delayed word recall"),
}[STUDY]


def data():
    lock = json.loads((P / "background.json").read_bytes())
    path = P / "background_comparison.csv"
    if (
        lock["project"] != STUDY
        or lock["files"][SOURCE] != hashlib.sha256(path.read_bytes()).hexdigest()
    ):
        raise ValueError("Different comparisons")
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def counts(records):
    output = []
    drugs = [
        "amlodipine",
        "chlorthalidone",
        "hydrochlorothiazide",
        "lisinopril",
        "losartan",
        "valsartan",
    ]
    if len(records) != 30:
        raise ValueError("Two surveys required")
    for title, kind in zip(LABELS, ["follow_up", "exam"], strict=True):
        g = [r for r in records if r["survey"] == kind]
        if [(r["first"], r["second"]) for r in g] != list(
            itertools.combinations(drugs, 2)
        ):
            raise ValueError("Pair order or multiplicity")
        total = {"lost": 0, "new": 0, "retained": 0, "unavailable": 0}
        supported = 0
        for r in g:
            before, after = [r[k] == "comparable" for k in ("original", "current")]
            status = {
                (True, False): "lost",
                (False, True): "new",
                (True, True): "retained",
                (False, False): "unavailable",
            }[before, after]
            if status != r["coverage"]:
                raise ValueError("Coverage mismatch")
            total[status] += 1
            if r["supported"] != "unknown":
                if (
                    not after
                    or r["point"] != r["supported"]
                    or r["supported"] not in (r["first"], r["second"])
                ):
                    raise ValueError("Missing support")
                supported += 1
        output.append(
            (
                title,
                total["retained"] + total["lost"],
                total["retained"] + total["new"],
                total["new"],
                total["lost"],
                supported,
            )
        )
    return output


def rows():
    return [(t, *map(str, nums)) for t, *nums in counts(data())]


def render():
    values = counts(data())
    description = " ".join(
        f"{t}. {b} before, {a} after. {n} new, {l} lost. {s} supported a choice."
        for t, b, a, n, l, s in values
    )
    c = Canvas(HEIGHT, TITLE, SUBTITLE + ". " + description)
    c.text(22, 38, TITLE, 27, 700)
    c.text(22, 70, SUBTITLE, 20, 400, GRAY)

    def line(y, name, count, color):
        c.text(22, y, name, 19, 600, GRAY)
        for j in range(15):
            fill = color if j < count else "#d9e4eb"
            c.parts.append(
                f'<rect x="{105 + 24 * j}" y="{y - 18}" width="19" height="22" rx="3" fill="{fill}"/>'
            )
        c.text(496, y, count, 21, 700, color, True)

    for j, (label, before, after, _, _, s) in enumerate(values):
        y = 111 + j * 153
        c.rule(y - 23)
        c.text(22, y + 6, label, 21, 700)
        line(y + 43, "Before", before, GRAY)
        line(y + 76, "After", after, TEAL)
        c.text(
            22,
            y + 112,
            f"Enough evidence to pick a drug in {s} of 15.",
            19,
            700,
            OCHRE if s == 0 else INK,
        )
    c.rule(392)
    c.text(22, 418, "After matching other blood pressure medicines", 19, 400, GRAY)
    return c.finish()
