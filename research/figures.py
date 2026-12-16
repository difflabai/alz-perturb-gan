"""What survived a second measurement, and how many hits each ranking found."""

import itertools
import json

from charts import ACCENT, BLUE, HERE, INK, MUTED, PALE, Chart, box, read, text

TEAL = "#007362"
AMBER = "#ac510c"
LIGHT = "#d5ebe6"


def dot(x, y, r, color, edge="none"):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="{edge}" stroke-width="1.5"/>'


def line(x, y, a, b, color=PALE, width=1, dash="none"):
    return (
        f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{a:.2f}" y2="{b:.2f}" '
        f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
    )


def study():
    return json.loads((HERE / "repurpose/results.json").read_text())


def candidates():
    return {"copd": airway, "osteo": bone, "alz": neurons}[study()["study"]]()


def airway():
    source = "repurpose/assays.csv"
    group = [
        r for r in read(source) if r["role"] == "listed" and r["two_doses"] == "pass"
    ]
    expected = ["mirdametinib", "binimetinib", "trametinib", "midostaurin"]
    if sorted(r["name"] for r in group) != sorted(expected):
        raise ValueError("Review the list of two-dose hits")
    data = {r["name"]: r for r in group}
    rows = []
    left, right = 191, 445

    def at(p):
        return left + (right - left) * p

    marks = [
        text(24, 111, "MEK inhibitors", size=17, weight=700, fill=MUTED),
        text(
            at(0.8),
            111,
            "80% minimum",
            size=17,
            anchor="middle",
            weight=700,
            fill=ACCENT,
        ),
        text(24, 292, "Other kinase inhibitor", size=17, weight=700, fill=MUTED),
    ]
    for name, y in zip(expected, (145, 192, 239, 325), strict=True):
        r = data[name]
        value = float(r["a549_10"])
        if not 0 <= value < 0.8 or r["growth_10"] != "warning":
            raise ValueError("Recheck growth status")
        label = f"{100 * value:.1f}%"
        picked = int(r["pg_rank"]) <= 10
        color = BLUE if picked else INK
        rows.append((name.capitalize(), label, "Yes" if picked else "No"))
        marks.extend(
            [
                text(
                    24,
                    y + 6,
                    name.capitalize(),
                    size=19,
                    fill=color,
                    weight=700 if picked else 500,
                ),
                box(left, y - 6, right - left, 12, PALE, 5),
                box(left, y - 6, at(value) - left, 12, color, 2),
                dot(at(value), y, 6, color),
                text(516, y + 6, label, size=19, anchor="end", weight=700, fill=color),
            ]
        )
    marks.extend(
        [
            line(at(0.8), 119, at(0.8), 345, ACCENT, 2, "4 3"),
            line(24, 355, 516, 355),
            text(
                24,
                385,
                "Blue marks the first ParticleGAN run’s only hit.",
                size=17,
                fill=BLUE,
            ),
            text(
                24,
                410,
                "Lower growth makes an RNA change harder to read.",
                size=17,
                fill=MUTED,
            ),
        ]
    )
    return Chart(
        "All four raised a growth warning",
        "A549 cell growth at 10 µM · percent of control",
        ("Medicine", "Growth vs control", "First ten picks"),
        rows,
        marks,
        433,
        source,
    )


def bone():
    source = "repurpose/series.csv.gz"
    chosen = ["decitabine", "azacitidine"]
    data = {k: [] for k in chosen}
    for r in read(source):
        if r["series"] == "LJP008" and r["name"] in chosen:
            data[r["name"]].append(r)
    for records in data.values():
        records.sort(key=lambda r: float(r["pert_dose"]))
    doses = [0.04, 0.12, 0.37, 1.11, 3.33, 10.0]
    cut = json.loads((HERE / "repurpose/freeze.json").read_text())["cutoff"]
    xs = [71 + i * 84 for i in range(6)]

    def ty(s):
        return 307 - s * 1110

    marks = [
        dot(35, 105, 6, BLUE),
        text(51, 111, "Decitabine", weight=700, size=18, fill=BLUE),
        box(214, 99, 12, 12, TEAL, 1),
        text(237, 111, "Azacitidine", weight=700, size=18, fill=TEAL),
    ]
    for mark in [0, 0.05, 0.1, 0.15]:
        marks.extend(
            [
                line(65, ty(mark), 500, ty(mark), color=MUTED if mark == 0 else PALE),
                text(
                    55, ty(mark) + 6, f"{mark:.2f}", size=16, fill=MUTED, anchor="end"
                ),
            ]
        )
    marks.extend(
        [
            line(65, ty(cut), 501, ty(cut), ACCENT, 2, "6 4"),
            text(
                76, ty(cut) - 9, f"Cutoff {cut:.3f}", size=16, fill=ACCENT, weight=700
            ),
        ]
    )
    for name, color in zip(chosen, [BLUE, TEAL], strict=True):
        series = data[name]
        if [float(r["pert_dose"]) for r in series] != doses:
            raise ValueError("Missing concentration")
        points = [(x, ty(float(r["rna"]))) for x, r in zip(xs, series, strict=True)]
        if not all(130 <= y < 350 for _, y in points):
            raise ValueError("Response outside axis")
        for a, b in itertools.pairwise(points):
            marks.append(line(*a, *b, color, 3))
        for x, y in points:
            marks.append(
                dot(x, y, 6, color)
                if name == chosen[0]
                else box(x - 5, y - 5, 10, 10, color, 1)
            )
    rows = []
    for i, (x, dose) in enumerate(zip(xs, doses, strict=True)):
        marks.append(text(x, 370, f"{dose:g}", size=16, anchor="middle", fill=MUTED))
        readings = [float(data[name][i]["rna"]) for name in chosen]
        rows.append((f"{dose:g}", *(f"{v:.3f}".replace("-", "−") for v in readings)))
    marks.extend(
        [
            text(
                283,
                399,
                "Concentration in the cell test (µM)",
                size=17,
                anchor="middle",
                weight=600,
            ),
            line(24, 417, 516, 417),
            text(
                24,
                444,
                "The first dose above the cutoff differed ninefold.",
                size=17,
                fill=INK,
            ),
            text(
                24,
                469,
                "One series in THP1 cells. Higher scores oppose",
                size=17,
                fill=MUTED,
            ),
            text(
                24,
                491,
                "more of the RNA pattern seen as cells mature.",
                size=17,
                fill=MUTED,
            ),
        ]
    )
    return Chart(
        "Two drugs, different response curves",
        "RNA score at 24 hours · six concentrations",
        ("Dose (µM)", "Decitabine", "Azacitidine"),
        rows,
        marks,
        512,
        source,
    )


def neurons():
    source = "repurpose/views.csv.gz"
    shared = [r for r in read(source) if r["target_call"] == "pass" and r["joint"]]
    shared.sort(key=lambda r: float(r["ab42"]))
    if len(shared) != 8 or any(
        r["joint"] != "False" or float(r["ab42"]) <= 0.8 for r in shared
    ):
        raise ValueError("Review the overlap with the neuron assay")

    def at(x):
        return 205 + (x - 0.70) * 324

    rows = []
    marks = [
        text(
            at(0.8) - 25,
            108,
            "80% target",
            size=16,
            weight=700,
            anchor="middle",
            fill=ACCENT,
        ),
        text(at(1), 108, "100%", size=16, weight=700, anchor="middle", fill=MUTED),
    ]
    for i, r in enumerate(shared):
        y = 136 + 36 * i
        name = r["name"].capitalize()
        value = float(r["ab42"])
        hot = int(r["pg_rank"]) <= 10
        color = BLUE if hot else INK
        if not 0.70 <= value <= 1.4:
            raise ValueError("Amyloid outside scale")
        label = f"{value * 100:.1f}%"
        rows.append((name, label, f"{100 * float(r['survival']):.1f}%"))
        marks.extend(
            [
                text(24, y + 6, name, size=17, weight=700 if hot else 500, fill=color),
                line(at(0.70), y, at(1.4), y),
                dot(at(value), y, 6, color),
                text(516, y + 6, label, size=18, weight=700, anchor="end", fill=color),
            ]
        )
    marks.extend(
        [
            line(at(0.8), 117, at(0.8), 407, AMBER, 2, "5 4"),
            line(at(1), 117, at(1), 407, MUTED, 1.5, "3 4"),
            line(24, 420, 516, 420),
            text(
                24,
                448,
                "Blue marks trazodone, chosen in both runs.",
                fill=BLUE,
                size=17,
            ),
            text(24, 473, "Human neurons from one donor · 2 µM", fill=MUTED, size=17),
        ]
    )
    return Chart(
        "No overlap at the amyloid target",
        "Aβ42 vs control for eight drugs that passed on RNA",
        ("Medicine", "Aβ42", "Cell count"),
        rows,
        marks,
        493,
        source,
    )


def methods():
    meta = study()
    source = "repurpose/performance.csv"
    data = {r["method"]: r for r in read(source)}
    first, label = {
        "copd": ("Three neighbors", "Chemical neighbors"),
        "osteo": ("PC3 transfer", "One other cell type"),
        "alz": ("Joint transfer", "Two other cell types"),
    }[meta["study"]]
    comparisons = [
        (first, label),
        ("CellGemma measured", "CellGemma · measured"),
        ("CellGemma generated", "CellGemma · generated"),
        ("Example mean", "Average weights"),
        ("ParticleGAN", "ParticleGAN"),
        ("ParticleGAN repeat", "Repeat run"),
    ]
    if meta["comparison_methods"] != [first]:
        raise ValueError("Show the strongest comparator")
    rows = []
    marks = []
    for i, (name, label) in enumerate(comparisons):
        rec = data[name]
        score = int(rec["hits"])
        if int(rec["budget"]) != 10 or int(rec["unknown"]) or not 0 <= score <= 10:
            raise ValueError("Unresolved or changed budget")
        y = 109 + i * 45 + (12 if i >= 4 else 0)
        color = BLUE if i >= 4 else TEAL if not i else INK
        rows.append((label, f"{score} of 10"))
        marks.append(
            text(
                24,
                y + 6,
                label,
                size=18,
                fill=color,
                weight=700 if i in (0, 4) else 500,
            )
        )
        for j in range(10):
            marks.append(
                dot(239 + j * 23, y, 7.5, color)
                if j < score
                else dot(239 + j * 23, y, 7, "none", "#97a9bb")
            )
        marks.append(
            text(
                516, y + 6, f"{score}/10", size=18, anchor="end", weight=700, fill=color
            )
        )
    marks.extend(
        [
            line(24, 273, 516, 273),
            line(24, 375, 516, 375),
            text(
                24,
                402,
                f"The two runs shared {meta['common_picks']} of 10 picks.",
                size=18,
                weight=700,
            ),
            text(
                24,
                428,
                "Each dot filled in means a gene change at one level.",
                size=17,
                fill=MUTED,
            ),
        ]
    )
    return Chart(
        "Early gene changes in ten picks",
        f"Same {meta['listed']} listed medicines · 24 hours at 10 µM",
        ("Ranking", "Early gene changes"),
        rows,
        marks,
        450,
        source,
    )



def plates():
    source = "individual_wells/overview.csv"
    counts = {r["study"]: r for r in read(source)}
    marks, rows = [], []
    for i, (name, label) in enumerate(
        [("copd", "Lung"), ("osteo", "Bone"), ("alz", "Brain")]
    ):
        data = counts[name]
        n = int(data["above_first"])
        hit = int(data["repeated"])
        if not 0 <= hit <= n or n == 0:
            raise ValueError("Check the plate agreement counts")
        rows.append((label, str(n), str(hit)))
        y = 115 + i * 53
        marks.append(text(24, y, label, size=21))
        marks.append(box(107, y - 17, 301, 19, PALE, 4))
        marks.append(box(107, y - 17, 301 * hit / n, 19, TEAL, 4))
        marks.append(text(516, y, f"{hit} of {n}", size=20, weight=700, anchor="end"))
    return Chart(
        "How often did a promising result repeat?",
        "Share of first readings that held up on other plates",
        ("Search", "First above target", "Repeated"),
        rows,
        marks,
        249,
        source,
    )


def warnings():
    source = "growth_transfer/scores.csv"
    data = {
        (r["test"], r["method"]): r
        for r in read(source)
        if r["scope"] == "within" and int(r["training_percent"]) == 100
    }
    rules = [
        ("Median", "One reading"),
        ("Curve", "Growth curve"),
        ("ParticleGAN repeat", "ParticleGAN"),
        ("Stack without generated", "Other models combined"),
    ]
    marks, rows = [], []
    for group, (lab, title) in enumerate(
        [("NCI and CTRP", "NCI and CTRP"), ("Sanger", "Sanger")]
    ):
        top = 108 + 184 * group
        ref = data[lab, "Median"]
        n = int(ref["distinct_drugs"])
        alerts = int(ref["medicines_with_warning"])
        label = f"{title}   ·   {alerts} of {n} drugs had a warning"
        marks.append(text(24, top, label, size=20, weight=700))
        for i, (key, display) in enumerate(rules):
            item = data[lab, key]
            hit = int(item["hits"])
            if item["top"] != "10" or item["unknown"] != "0" or hit > min(10, alerts):
                raise ValueError("Review growth warning chart")
            rows.append((title, display, str(hit)))
            y = top + 35 + i * 34
            marks.append(text(24, y, display, size=18))
            for j in range(10):
                color = AMBER if j < hit else PALE
                marks.append(box(243 + 21 * j, y - 16, 17, 17, color, 3))
            marks.append(text(515, y, f"{hit}/10", weight=700, anchor="end"))
    return Chart(
        "Warnings found in ten checks",
        "Only levels within the estimated blood range",
        ("Study", "How we chose", "Warnings in 10"),
        rows,
        marks,
        454,
        source,
    )
