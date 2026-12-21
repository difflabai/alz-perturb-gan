"""Show the five predictions and the later laboratory finding for every slot."""

import csv
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, STUDY, TEAL, Canvas

P = Path(__file__).parent / "prior_use"


def load(name):
    with (P / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def render():
    results = load("results.csv")
    labels = {t["key"]: t for t in results}
    first = sorted(results, key=lambda r: int(r["ParticleGAN"]))[:5]
    methods = {r["method"]: r for r in load("pairs.csv") if r["roster"] == "reserved"}
    summary = next(r for r in load("summary.csv") if r["roster"] == "reserved")
    n = len(results)
    hits = sum(r["result"] == "pass" for r in first)
    total = sum(r["result"] == "pass" for r in results)
    if (
        len(labels) != n
        or len(first) != 5
        or int(summary["confirmed"]) != total
        or hits != int(summary["model"])
        or n != int(summary["candidates"])
    ):
        raise ValueError("Mismatched results")
    colors = {"pass": TEAL, "fail": GRAY, "unknown": OCHRE}
    tags = {"pass": "Passed", "fail": "Fell short", "unknown": "Unclear"}
    title = {"copd": "COPD", "alz": "Alzheimer’s", "osteo": "Osteoporosis"}[
        STUDY
    ] + " · Five lab choices"
    s = Canvas(
        625,
        title,
        f"ParticleGAN picked {hits} of the {total} later lab passes among {n} candidates. "
        + ". ".join(
            t["display"]
            + " "
            + {"pass": "passed", "fail": "fell short", "unknown": "unclear"}[
                t["result"]
            ]
            for t in first
        )
        + ". The tests cannot establish treatment benefit.",
    )
    s.text(20, 39, title, 27, 700)
    s.text(
        20,
        73,
        f"{total} of {n} passed. {summary['unknown']} remained unclear."
        if int(summary["unknown"])
        else f"{total} of {n} passed the later lab tests.",
        21,
        400,
        GRAY,
    )
    s.rule(95)
    s.text(20, 129, "ParticleGAN’s first five", 22, 700)
    s.text(388, 129, "Lab result", 22, 700)
    for i, r in enumerate(first, 1):
        y = 129 + i * 42
        if int(r["ParticleGAN"]) != i:
            raise ValueError("Rank mismatch")
        s.text(20, y, i, 21, 700, GRAY)
        name = r["display"]
        if name.isupper() and not any(c.isdigit() for c in name):
            name = name.capitalize()
        if len(name) > 27:
            raise ValueError("Add a short name to the chart")
        s.text(57, y, name, 21 if len(name) <= 22 else 19, 700)
        s.text(388, y, tags[r["result"]], 21, 700, colors[r["result"]])
    s.rule(361)
    s.text(20, 395, "How many passed in each list of five?", 22, 700)
    last = (
        ("Simple regression", "Joint First logistic")
        if STUDY == "copd"
        else ("Equal weights", "Equal vote")
    )
    for i, (tag, k) in enumerate(
        [
            ("ParticleGAN", "ParticleGAN"),
            ("Starting rule", "Starting winner"),
            ("Original lab score", "Deposited score"),
            last,
        ]
    ):
        y = 431 + i * 34
        a = int(methods[k]["confirmed"])
        s.text(20, y, tag, 20, 400, INK)
        u = int(methods[k]["unresolved"])
        if a + u + int(methods[k]["failed"]) != 5:
            raise ValueError("Wrong total")
        for j in range(5):
            b = TEAL if j < a else OCHRE if j < a + u else "#d8e3e9"
            s.parts.append(
                f'<rect x="{248 + 37 * j}" y="{y - 17}" width="30" height="18" rx="3" fill="{b}"/>'
            )
        s.text(453, y, f"{a} / 5", 21, 700, TEAL)
    for i, (txt, color) in enumerate(
        [("Passed", TEAL), ("Unclear", OCHRE), ("Fell short", "#d8e3e9")]
    ):
        x = 20 + i * 168
        s.parts.append(
            f'<rect x="{x}" y="549" width="19" height="19" rx="3" fill="{color}"/>'
        )
        s.text(x + 27, 566, txt, 20, 400, INK)
    s.text(20, 603, "A lab pass cannot show benefit in people.", 20, 400, GRAY)
    return s.finish()
