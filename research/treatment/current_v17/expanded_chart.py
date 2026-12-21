"""Show every positive lab label, including drugs the earlier model could not name."""

import csv
import gzip
from pathlib import Path

from .comparators_chart import GRAY, INK, TEAL, Canvas

HERE = Path(__file__).resolve().parent
P = HERE / "expanded"
VIEW = ["Forward", "Hidden", "Forward + hidden", "Chemistry"]
SHORT = {
    "SIMVASTATIN, antihyperlipidemic, HMGCoA reductase inhibitor": "Simvastatin",
    "Fluvastatin sodium salt": "Fluvastatin",
    "BENZOXIQUINE, antiinfective": "Benzoxiquine",
    "CETYLPYRIDINIUM CHLORIDE": "Cetylpyridinium",
    "AGK2": "AGK2",
    "4-iodo-SAHA": "4-iodo-SAHA",
}


def rows():
    with (P / "results.csv").open(encoding="utf-8") as f:
        scores = {
            v["method"]: v
            for v in csv.DictReader(f)
            if v["panel"] == "all" and float(v["fraction"]) == 1 and int(v["k"]) == 5
        }
    n = int(scores[VIEW[2]]["count"])
    with gzip.open(P / "signals.csv.gz", "rt", encoding="utf-8") as f:
        s = [
            v for v in csv.DictReader(f) if v["panel"] == "all" and v["method"] in VIEW
        ]
    z = {}
    for row in s:
        k = row["key"]
        name = row["name"]
        h = z.setdefault(
            k,
            {
                "name": SHORT.get(name, name.capitalize()),
                "measurement": row["measured"],
            },
        )
        if (
            row["outcome"] != "pass"
            or h["measurement"] != row["measured"]
            or row["method"] in h
        ):
            raise ValueError("Unexpected repeat, missing or misaligned measurement")
        h[row["method"]] = int(row["rank"])
    out = sorted(
        [
            (v["name"], [v[j] for j in VIEW], v["measurement"] == "True")
            for v in z.values()
        ],
        key=lambda v: v[1][2],
    )
    for j, method in enumerate(VIEW):
        ref = scores[method]
        if (
            int(ref["count"]) != n
            or len(out) != int(ref["positives"])
            or sum(p[j] <= 5 for _, p, _ in out) != int(ref["hits"])
            or min(p[j] for _, p, _ in out) != int(ref["rank_first"])
        ):
            raise ValueError("Ranks do not match the fixed grade")
    return n, out


def render():
    n, items = rows()
    title = {
        691: "Which growth signals did we find?",
        79: "Which bone warnings did we catch?",
        1516: "Which tau signals did we find?",
    }[n]
    text = f"Each lab signal among {n} drugs. First five selected. " + " ".join(
        f"{name}. Forward {p[0]}, hidden {p[1]}, combined {p[2]}, chemistry {p[3]}. RNA comparison "
        + ("measured." if seen else "estimated.")
        for name, p, seen in items
    )
    h = 151 + len(items) * 45
    c = Canvas(h + 155, title, text)
    c.text(18, 34, title, 24, 700)
    c.text(
        18, 64, f"Rank out of {n:,}. Filled ranks made the first five.", 18, 400, GRAY
    )
    for x, head, sub in [
        (201, "Forward", "model"),
        (279, "Hidden", "pattern"),
        (350, "Both", "scores"),
        (417, "Drug", "features"),
        (496, "Drug", "RNA"),
    ]:
        c.text(x, 101, head, 16, 700, INK, True)
        c.text(x, 122, sub, 16, 700, INK, True)
    c.text(18, 121, "Drug", 18, 700)
    c.rule(136)
    for j, (name, places, seen) in enumerate(items):
        y = 160 + 45 * j
        c.text(18, y + 6, name, 17 if len(name) < 15 else 15, 600 if j == 0 else 400)
        for x, p in zip([201, 279, 350, 417], places, strict=True):
            if p <= 5:
                c.parts.append(
                    f'<rect x="{x - 20}" y="{y - 16}" width="40" height="32" rx="7" fill="{TEAL}"/>'
                )
            c.text(
                x,
                y + 6,
                p,
                18,
                700 if p <= 5 or x == 350 else 400,
                "#fff" if p <= 5 else INK if x == 350 else GRAY,
                True,
            )
        c.text(496, y + 6, "Data" if seen else "Estimate", 16, 400, GRAY, True)
    c.rule(h - 5)
    lines = [
        "Forward uses CellGemma and chemical structure.",
        "Hidden compares RNA in DrugReflector. ParticleGAN",
        "supplies the tissue changes. We average both ranks.",
        "Drug features use chemistry alone. An estimate",
        "fills in only the comparison score. Every row has",
        "a measured lab result.",
    ]
    for j, line in enumerate(lines):
        c.text(18, h + 19 + j * 24, line, 17, 400, GRAY)
    return c.finish()
