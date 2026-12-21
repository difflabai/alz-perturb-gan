"""Draw locked head-to-head choices or rank the additional drugs against simple controls."""

import argparse
import csv
import hashlib
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = HERE / "comparators"
STUDY = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
DEST = HERE.parents[2] / "docs/comparators.svg"
KEYS = ("balanced_generated", "balanced_direct", "enrolled")
LABEL = {
    "pass": ("Signal", "#075750", "#d6f2e7"),
    "fail": ("Miss", "#31496a", "#e9eef7"),
    "unknown": ("Unclear", "#78440e", "#fff0cf"),
}
INK = "#102e42"
GRAY = "#415a6c"
TEAL = "#08665f"
OCHRE = "#975013"


def inputs():
    review = json.loads((P / "review.json").read_text())
    lock = json.loads((P / "lock.json").read_text())

    def load(name):
        f = P / name
        if name in ("lock.json", "results.csv"):
            expected = review[str(f.relative_to(HERE))]
        else:
            expected = lock[str(f.relative_to(HERE.parents[1]))]
        if hashlib.sha256(f.read_bytes()).hexdigest() != expected:
            raise ValueError("Changed chart inputs")
        if name.endswith(".csv"):
            with f.open(encoding="utf8", newline="") as fd:
                return list(csv.DictReader(fd))

    load("lock.json")
    return load("results.csv"), load("pairs.csv" if STUDY == "osteo" else "list.csv")


def ranked(results, ranks):
    grade = {u["trial"]: u for u in results if u["selected"] == "True"}
    lists = []
    n, k = {"copd": (6, 3), "alz": (5, 2)}[STUDY]
    for method in KEYS:
        a = [
            r for r in ranks if r["panel"] == "both-molecule" and r["method"] == method
        ]
        by_id = {r["trial"]: int(r["rank"]) for r in a}
        if (
            len(by_id) != n
            or len(a) != n
            or sorted(by_id.values()) != list(range(1, n + 1))
        ):
            raise ValueError("Bad ranks")
        if any(
            (int(r["rank"]) <= k) != (r["picked"] == "True")
            or r["drug"] != grade[r["trial"]]["drug"]
            for r in a
        ):
            raise ValueError("Selection changed")
        lists.append(by_id)
    ids = sorted(lists[0], key=lists[0].get)
    if any(set(v) != set(ids) for v in lists):
        raise ValueError("Different trials")
    rows = []
    for trial in ids:
        name = grade[trial]["drug"]
        rows.append(
            (
                name if name.startswith("MK-") else name.capitalize(),
                *[v[trial] for v in lists],
                LABEL[grade[trial]["outcome"]][0],
            )
        )
    return rows, k


def counts(results, ranks):
    data = {r["trial"]: r for r in results}
    pred = {
        r["trial"]: r
        for r in ranks
        if r["panel"] == "target"
        and r["primary"] == "True"
        and r["available"] == "True"
    }
    if set(pred) != {"NCT00051558", "NCT01709110"}:
        raise ValueError("Different pairs")
    rows = []
    for trial, name in [
        ("NCT01709110", "VERO · 2 years"),
        ("NCT00051558", "People taking steroids · 3 years"),
    ]:
        r = data[trial]
        if (r["design"], r["unit"], r["scale"]) != ("head", "people", "lower"):
            raise ValueError("Incompatible outcome")
        for side, col in [("left", "active"), ("right", "control")]:
            drug = pred[trial][side]
            if drug != r["drug" if side == "left" else "right"]:
                raise ValueError("Different drug")
            a, b = [int(r[col + "_" + key]) for key in ("value", "n")]
            if not 0 <= a <= b or b <= 0:
                raise ValueError("Fracture counts")
            rows.append(
                (
                    name,
                    drug.capitalize(),
                    f"{a} of {b}",
                    f"{100 * a / b:.1f}%",
                    "Yes" if pred[trial]["prediction"] == side else "No",
                )
            )
    return rows


def table():
    raw, ranks = inputs()
    if STUDY == "osteo":
        return (
            "People with a new spine fracture",
            "The model picked the higher fracture rate in both trials.",
            ("Study", "Drug", "People", "Rate", "Model pick"),
            counts(raw, ranks),
        )
    rows, k = ranked(raw, ranks)
    return (
        f"{k} picks per list from {len(rows)} drugs",
        "A smaller number is a higher rank. Size uses trial enrollment.",
        ("Drug", "ParticleGAN", "Measured", "Size", "Trial"),
        rows,
    )


class Canvas:
    def __init__(self, height, title, desc):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="540" height="{height}" viewBox="0 0 540 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(desc)}</desc>',
            f'<rect width="540" height="{height}" rx="18" fill="#f7fafb"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]

    def text(self, x, y, label, size=18, weight=400, color=INK, center=False):
        where = "middle" if center else "start"
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{where}">{escape(str(label))}</text>'
        )

    def rule(self, y):
        self.parts.append(f'<path d="M20 {y}H520" stroke="#ccdae0"/>')

    def finish(self):
        return "\n".join([*self.parts, "</g>", "</svg>", ""])


def bone(title, rows, desc):
    c = Canvas(524, title, desc)
    c.text(20, 32, "Osteoporosis · two direct comparisons", 19, 700, TEAL)
    c.text(20, 70, "New spine fractures on scans", 27, 700)
    c.text(20, 100, "Shorter bars are better. Our model picked", 19, 400, GRAY)
    c.text(20, 125, "the drug with more fractures both times.", 19, 400, GRAY)
    for i, (study, drug, count, pct, pick) in enumerate(rows):
        top = 164 + i // 2 * 157
        if not i % 2:
            c.text(20, top, study, 19, 700)
            c.rule(top + 12)
        y = top + 41 + (i % 2) * 52
        a, b = map(int, count.split(" of "))
        width = 145 * (a / b) / 0.13
        if not 0 <= width <= 145:
            raise ValueError("Change the common axis")
        color = OCHRE if pick == "Yes" else TEAL
        c.text(20, y, drug, 18, 700, INK)
        c.text(
            20,
            y + 20,
            "Model pick" if pick == "Yes" else "Fewer fractures",
            15,
            700,
            color,
        )
        c.parts.append(
            f'<rect x="179" y="{y - 10}" width="{width:.2f}" height="24" rx="3" fill="{color}"/>'
        )
        c.text(355, y + 8, pct, 19, 700, color, True)
        c.text(457, y + 8, count, 18, 400, INK, True)
    c.rule(461)
    c.text(20, 486, "The same two targets drove both predictions.", 18, 700)
    c.text(20, 510, "Compare drugs within each trial only.", 17, 400, GRAY)
    return c.finish()


def render():
    title, sub, columns, rows = table()
    desc = (
        sub
        + " "
        + " ".join(
            ", ".join(f"{k} {v}" for k, v in zip(columns, row, strict=True)) + "."
            for row in rows
        )
    )
    if STUDY == "osteo":
        return bone(title, rows, desc)
    k = len(rows) // 2
    meta = {
        "copd": (
            "Breathing and daily life",
            "All three picks showed a signal",
            "Trial size picked the same three drugs.",
            "Only budesonide met our size threshold.",
        ),
        "alz": (
            "Daily activities",
            "Neither pick had a clear benefit",
            "Measured tissue picked the same two.",
            "Three other results were unclear.",
        ),
    }[STUDY]
    foot = 168 + len(rows) * 47
    c = Canvas(foot + 162, title, desc)
    c.text(20, 32, meta[0] + " · " + str(len(rows)) + " drugs", 19, 700, TEAL)
    c.text(20, 70, meta[1], 26, 700)
    c.text(
        20, 100, f"Each list picks {k} drugs. Dark circles show picks.", 19, 400, GRAY
    )
    c.text(20, 151, "Drug", 17, 700, GRAY)
    for x, top, bottom in [
        (217, "ParticleGAN", "rank"),
        (315, "Measured", "rank"),
        (394, "Trial", "size"),
        (480, "Trial", "result"),
    ]:
        c.text(x, 131, top, 15 if x == 217 else 16, 700, INK, True)
        c.text(x, 152, bottom, 17, 700, INK, True)
    for j, (label, pg, measured, size, grade) in enumerate(rows):
        y = 168 + j * 47
        c.rule(y)
        c.text(20, y + 30, label, 18, 700)
        for x, rank in [(217, pg), (315, measured), (394, size)]:
            if rank <= k:
                c.parts.append(f'<circle cx="{x}" cy="{y + 23}" r="17" fill="{TEAL}"/>')
            c.text(x, y + 30, rank, 19, 700, "#ffffff" if rank <= k else GRAY, True)
        lab, fg, bg = next(v for v in LABEL.values() if v[0] == grade)
        c.parts.append(
            f'<rect x="437" y="{y + 7}" width="86" height="33" rx="7" fill="{bg}"/>'
        )
        c.text(480, y + 29, lab, 17, 700, fg, True)
    c.text(20, foot + 26, meta[2], 19, 700)
    c.text(20, foot + 52, meta[3], 19, 700)
    for j, s in enumerate(
        [
            "Signal means a possible benefit on one test.",
            "Miss means the test fell short. Unclear means",
            "we couldn’t verify a result for this comparison.",
        ]
    ):
        c.text(20, foot + 85 + j * 24, s, 18, 400, GRAY)
    return c.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        if DEST.read_text() != render():
            raise ValueError("Outdated comparison")
    else:
        DEST.write_text(render())
