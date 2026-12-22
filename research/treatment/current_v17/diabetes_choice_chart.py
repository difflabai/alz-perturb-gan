"""Check the source table before generating a small figure for the detailed report."""

import csv
import hashlib
import json
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, STUDY, TEAL, Canvas

HERE = Path(__file__).resolve().parent

P = HERE / "diabetes_choice"
TERM, LABEL, DRUG = {
    "copd": (
        "Chronic obstructive pulmonary disease",
        "Serious COPD reports",
        "empagliflozin",
    ),
    "osteo": ("Hip fracture", "Serious hip fracture reports", "empagliflozin"),
    "alz": (
        "Dementia Alzheimer's type",
        "Serious Alzheimer’s reports",
        "dapagliflozin",
    ),
}[STUDY]
TITLE = "Did the 11 diabetes trials answer our question?"


def data():
    src = P / "events.csv"
    record = json.loads((P / "events.json").read_bytes())
    if (
        record["project"] != STUDY
        or record["files"]["diabetes_choice/events.csv"]
        != hashlib.sha256(src.read_bytes()).hexdigest()
    ):
        raise ValueError("Trial counts changed")
    with src.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def results(rows):
    people = [r for r in rows if r["term"] == TERM]
    if (
        len(people) != 11
        or len({r["trial"] for r in people}) != 11
        or len({(r["first"], r["second"]) for r in people}) != 7
    ):
        raise ValueError("Unexpected trial panel")
    ordered = sorted(
        people,
        key=lambda r: (r["status"] != "complete", r["first"], r["second"], r["trial"]),
    )
    for r in ordered:
        numbers = [r[k] for k in ("a", "n", "b", "m")]
        if r["status"] == "complete":
            a, n, b, m = map(int, numbers)
            if not (0 <= a <= n and 0 <= b <= m and n > 0 and m > 0):
                raise ValueError("Bad trial denominator")
            yield r["first"], r["second"], a, n, b, m
        elif r["status"] == "absent" and not any(numbers):
            yield r["first"], r["second"], None, None, None, None
        else:
            raise ValueError("Recheck missing counts")


def render():
    rows = list(results(data()))
    v = [a for a in rows if a[2] is not None]
    informative = sum(a + b > 0 for _, _, a, n, b, m in v)
    pair = [z for z in rows if z[:2] == (DRUG, "sitagliptin")]
    if (
        len(pair) != 1
        or len(v) != (3 if STUDY == "copd" else 1)
        or informative != {"copd": 3, "osteo": 1, "alz": 0}[STUDY]
    ):
        raise ValueError("Revisit summary")

    def short(z):
        if z[2] is None:
            return "No count for this outcome"
        return f"{z[2]} of {z[3]} vs {z[4]} of {z[5]}"

    count = "1 trial listed" if len(v) == 1 else f"{len(v)} trials listed"
    absent = 11 - len(v)
    msg = f"{count} this outcome. {absent} did not."
    desc = (
        f"{LABEL}. {msg} "
        + " ".join(f"{x} vs {y}. {short((x, y, *z))}." for x, y, *z in v)
        + f" Our question was {DRUG} vs sitagliptin. {short(pair[0])}."
    )
    c = Canvas(479, TITLE, desc)
    c.text(21, 36, LABEL, 27, 700, INK)
    c.text(21, 69, msg, 21, 700, TEAL)
    for j, z in enumerate(rows):
        fill = TEAL if z[2] is not None else "#d7e3e9"
        c.parts.append(
            f'<rect x="{21 + 46 * j}" y="88" width="38" height="28" rx="5" fill="{fill}"/>'
        )
    c.text(21, 149, "How many people had a report?", 22, 700, INK)
    for j, z in enumerate(v):
        y = 182 + j * 58
        c.text(21, y, z[0].capitalize() + " vs " + z[1], 20, 700)
        c.text(21, y + 24, short(z), 20, 400, GRAY)
    if len(v) == 1:
        c.text(21, 248, "An unlisted outcome has no usable count.", 20, 400, GRAY)
        c.text(21, 277, "We kept it separate from a reported zero.", 20, 400, GRAY)
    c.rule(339)
    c.text(21, 373, "The pair we asked about", 21, 700, TEAL)
    c.text(21, 407, DRUG.capitalize() + " vs sitagliptin", 22, 700)
    c.text(21, 437, short(pair[0]), 21, 700, OCHRE)
    c.text(21, 465, "The trials can’t establish which drug helps more.", 18, 400, GRAY)
    return c.finish()
