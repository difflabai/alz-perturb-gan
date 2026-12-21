"""The published comparison uses the same records for the chart and its text table."""

import argparse
import csv
import hashlib
import io
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "docs/second-gene.svg"
DATA = HERE / "second_gene"
STUDY = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
EARLIER, PG, CONTROL = "gene_generated", "balanced_generated", "balanced_direct"
INFO = {
    "copd": (
        "Breathing and daily life",
        "One signal slipped out",
        "revefenacin",
        "Revefenacin fell just outside the top four.",
        "Its result was uncertain after other tests.",
    ),
    "osteo": (
        "Fractures",
        "The same two drugs stayed on top",
        "phylloquinone",
        "Zoledronic acid rose one place to third.",
        "Odanacatib also raised stroke risk.",
    ),
    "alz": (
        "Daily activities",
        "Resveratrol rose 25 places",
        "resveratrol",
        "Resveratrol replaced galantamine.",
        "Both signals came from secondary tests.",
    ),
}
NAMES = {
    "phylloquinone": "Vitamin K1",
    "zoledronic_acid": "Zoledronic acid",
    "scyllo_inositol": "Scyllo-inositol",
}
RESULTS = {
    "pass": ("Signal", "#08564f", "#d6f2e7"),
    "fail": ("Miss", "#31496a", "#e9eef7"),
    "unknown": ("Missing", "#78440e", "#fff0cf"),
}


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def rows(show_all=False):
    meta = INFO[STUDY]
    src = DATA / "ranks.csv"
    lock = json.loads((DATA / "lock.json").read_text())
    if (
        lock[str(src.relative_to(HERE.parents[1]))]
        != hashlib.sha256(src.read_bytes()).hexdigest()
    ):
        raise ValueError("Unregistered ranks")
    trial = {
        a["trial"]: a
        for a in read(HERE / "everyday/results.csv")
        if a["selected"] == "True"
    }
    candidates = read(src)
    choices = []
    for rule in (EARLIER, PG, CONTROL):
        g = [x for x in candidates if x["panel"] == "daily" and x["method"] == rule]
        mapping = {x["drug"]: x for x in g}
        if len(g) != len(mapping) or [int(x["rank"]) for x in g] != list(
            range(1, len(g) + 1)
        ):
            raise ValueError("Wrong ordering")
        choices.append(mapping)
    a, b, c = choices
    n = len(b)
    k = min(4, n // 2)
    if set(a) != set(b) or set(c) != set(b):
        raise ValueError("Different candidates")
    for s in choices:
        for x in s.values():
            if (x["picked"] == "True") != (int(x["rank"]) <= k):
                raise ValueError("Wrong budget")
    entries = []
    for name in dict.fromkeys([meta[2], *b, *c, *a]):
        ids = {s[name]["trial"] for s in choices}
        if len(ids) != 1:
            raise ValueError("Trial identity")
        t = trial[next(iter(ids))]
        if t["drug"] != name or {s[name]["parent"] for s in choices} != {t["parent"]}:
            raise ValueError("Not the same drug")
        vals = [int(m[name]["rank"]) for m in choices]
        if show_all or min(vals) <= k or STUDY == "osteo":
            entries.append(
                (
                    NAMES.get(name, name.replace("_", " ").capitalize()),
                    *vals,
                    t["outcome"],
                    *([t["trial"]] if show_all else []),
                )
            )
    return meta, entries, n, k


def public():
    _, records, _, k = rows(True)
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(
        ["Drug", "Before", "Now", "Measured", "Trial test", "Study", "Picks per list"]
    )
    for name, a, b, c, result, trial in sorted(records, key=lambda t: t[2]):
        out.writerow(
            [
                name,
                a,
                b,
                c,
                RESULTS[result][0],
                f"https://clinicaltrials.gov/study/{trial}?tab=results",
                k,
            ]
        )
    return buf.getvalue()


def render():
    (title, main, _, a, b), records, n, k = rows()
    footer = 164 + len(records) * 47
    h = footer + 154
    desc = " ".join(
        f"{label}. ParticleGAN from {first} to {second}. Measured {other}. {RESULTS[grade][0]}."
        for label, first, second, other, grade in records
    )
    ink = "#102e42"
    grey = "#415a6c"
    teal = "#08665f"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="540" height="{h}" viewBox="0 0 540 {h}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(main)}</title>',
        f'<desc id="desc">{escape(desc)}</desc>',
        f'<rect width="540" height="{h}" rx="18" fill="#f7fafb"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(x, y, label, size=18, weight=400, color=ink, center=False):
        where = "middle" if center else "start"
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{where}">{escape(str(label))}</text>'
        )

    text(20, 31, title + " · " + str(n) + " drugs", 19, 700, teal)
    text(20, 68, main, 27, 700)
    text(20, 99, f"Each list picks {k} drugs. Dark circles show picks.", 19, 400, grey)
    text(20, 150, "Drug", 17, 700, grey)
    text(253, 129, "ParticleGAN", 17, 700, ink, True)
    text(212, 151, "Before", 16, 700, grey, True)
    text(294, 151, "Now", 16, 700, grey, True)
    text(382, 129, "Measured", 17, 700, ink, True)
    text(382, 151, "Now", 16, 700, grey, True)
    text(475, 150, "Trial", 17, 700, grey, True)
    for j, (label, first, second, other, grade) in enumerate(records):
        y = 164 + j * 47
        parts.append(f'<path d="M20 {y}H520" stroke="#ccdae0"/>')
        text(20, y + 30, label, 18, 700)
        parts.append(
            f'<path d="M237 {y + 23}h27m-6 -6 6 6 -6 6" fill="none" stroke="#6b808e" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        for x, rank in [(212, first), (294, second), (382, other)]:
            if rank <= k:
                parts.append(f'<circle cx="{x}" cy="{y + 23}" r="17" fill="{teal}"/>')
            text(x, y + 30, rank, 19, 700, "#ffffff" if rank <= k else grey, True)
        lab, fg, bg = RESULTS[grade]
        parts.append(
            f'<rect x="426" y="{y + 7}" width="98" height="33" rx="7" fill="{bg}"/>'
        )
        text(475, y + 29, lab, 17, 700, fg, True)
    text(20, footer + 26, a, 19, 700)
    text(20, footer + 52, b, 19, 700)
    for j, s in enumerate(
        [
            "Signal means a possible benefit in one test.",
            "Miss means the test fell short. Missing means",
            "we couldn’t verify a result for this comparison.",
        ]
    ):
        text(20, footer + 83 + j * 24, s, 18, 400, grey)
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    for dest, val in [(DEST, render()), (DATA / "display.csv", public())]:
        if check:
            if dest.read_text() != val:
                raise ValueError("Outdated comparison")
        else:
            dest.write_text(val)
