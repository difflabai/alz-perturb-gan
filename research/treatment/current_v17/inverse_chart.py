"""Show what was missing and which assay signals were reachable in five tests."""

import csv
import hashlib
import json

from .comparators_chart import GRAY, HERE, OCHRE, STUDY, TEAL, Canvas

P = HERE / "inverse"


def rows():
    record = json.loads((P / "evaluation.json").read_text())

    def load(name):
        file = P / name
        if (
            hashlib.sha256(file.read_bytes()).hexdigest()
            != record[str(file.relative_to(HERE.parents[1]))]
        ):
            raise ValueError(f"Changed chart file {name}")
        with file.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    x = load("results.csv")
    y = load("missing.csv")
    h = [
        u
        for u in x
        if u["panel"] == "lab" and float(u["fraction"]) == 1 and u["k"] == "5"
    ]
    out = {u["method"]: u for u in h}
    if len(out) != len(h) or len({(u["count"], u["positives"]) for u in h}) != 1:
        raise ValueError("Inconsistent counts")
    k = out["Combined"]
    n = int(k["count"])
    a = int(k["positives"])
    b = sum(u["outcome"] == "pass" for u in y)
    return n, a, b, out


def render():
    n, a, b, study = rows()
    topic, full = {
        "copd": ("Airway growth signals", 691),
        "osteo": ("Bone formation warnings", 79),
        "alz": ("Tau signals with cell energy preserved", 1516),
    }[STUDY]
    title = "How many could we find?"
    notes = f"Of {a + b} confirmed outcomes, {a} had a match and {b} could not be ranked. {n} of {full} drugs could be compared."
    c = Canvas(522, title, notes)
    c.text(20, 34, topic, 19, 700, TEAL)
    c.text(20, 76, title, 28, 700)
    c.text(
        20, 109, f"The reverse model covered {n:,} of {full:,} drugs.", 19, 400, GRAY
    )
    for i in range(a + b):
        c.parts.append(
            f'<rect x="{22 + i * 38}" y="137" width="30" height="35" rx="5" fill="{TEAL if i < a else OCHRE}"/>'
        )
    c.text(20, 205, f"{a} in reach", 20, 700, TEAL)
    c.text(171, 205, f"{b} missing from the comparison", 20, 700, OCHRE)
    c.rule(231)
    c.text(20, 270, "What reached the first five?", 25, 700)
    c.text(326, 306, "Found", 18, 700, GRAY, True)
    c.text(450, 306, "First at", 18, 700, GRAY, True)
    for i, (k, label) in enumerate(
        [
            ("Combined", "Combined"),
            ("Forward", "Forward only"),
            ("Reverse", "Reverse only"),
            ("Chemistry", "Chemistry alone"),
        ]
    ):
        y = 340 + 36 * i
        row = study[k]
        first = row["rank_first"]
        c.text(20, y, label, 20, 700 if i == 0 else 400, TEAL if i == 0 else GRAY)
        c.text(326, y, f"{row['hits']} of 5", 19, 700, TEAL, True)
        c.text(450, y, f"#{int(first)}" if first else "—", 19, 700, GRAY, True)
    foot = {
        "copd": "The first growth signal failed a fresh test.",
        "osteo": "All three warnings were out of reach.",
        "alz": "The combined list missed the signal at #2.",
    }[STUDY]
    c.rule(467)
    c.text(20, 501, foot, 19, 700, OCHRE)
    return c.finish()
