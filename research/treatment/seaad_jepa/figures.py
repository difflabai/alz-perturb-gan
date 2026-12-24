"""Build accessible charts directly from public aggregate results."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from html import escape
from pathlib import Path

FOLDER = Path(__file__).resolve().parent / "results"

NAVY, MUTED, TEAL, GOLD, RULE = "#102e42", "#415a6c", "#08665f", "#a05307", "#cbdbe1"


def read(name):
    with (FOLDER / name).open() as src:
        return list(csv.DictReader(src))


class Chart:
    def __init__(self, height, title, description):
        self.elements = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="620" height="{height}" '
                f'viewBox="0 0 620 {height}" role="img" aria-labelledby="title description">'
            ),
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="description">{escape(description)}</desc>',
            f'<rect width="620" height="{height}" rx="18" fill="#f7fafb"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]

    def text(self, x, y, label, size=18, color=NAVY, weight=400, align="start"):
        self.elements.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{align}">{escape(str(label))}</text>'
        )

    def line(self, x1, y1, x2, y2, color=RULE, width=1):
        self.elements.append(
            f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    def dot(self, x, y, color, r=6):
        self.elements.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>'
        )

    def finish(self):
        return "\n".join([*self.elements, "</g>", "</svg>", ""])


def marker_chart():
    stage = read("seaad_stages.csv")
    depth = read("depth.csv")
    matched = next(
        r
        for r in read("marker.csv")
        if r["comparison"] == "Matched sex and depth" and r["measure"] == "detected"
    )
    table = [depth[0], matched, *depth[1:]]
    names = ["Recorded counts", "Matched pairs", "Two or more", "Draw of 500"]
    title = "Where did CLEC5A show up?"
    desc = "SEA-AD mean fraction of positive nuclei by stage. " + ", ".join(
        f"{r['group']} {100 * float(r['detected']):.1f}%" for r in stage
    )
    desc += (
        ". PsychAD differences for Alzheimer versus control, percentage points and 95% intervals. "
        + ". ".join(
            f"{n} {100 * float(r['difference']):.2f} ({100 * float(r['lo']):.2f} to {100 * float(r['hi']):.2f})"
            for n, r in zip(names, table, strict=True)
        )
    )
    g = Chart(644, title, desc)
    g.text(25, 40, title, 29, weight=700)
    g.text(25, 78, "SEA-AD    /    37 donors", 19, TEAL, 700)
    g.text(25, 106, "Mean share of nuclei with at least one count", 19, MUTED)
    for i, row in enumerate(stage):
        y = 142 + i * 38
        a = float(row["detected"]) * 100
        x = 199 + a * 11
        g.text(25, y + 6, row["group"], 19)
        g.text(177, y + 6, row["donors"], 17, MUTED, align="end")
        g.line(199, y, 529, y, RULE, 3)
        g.line(199, y, x, y, TEAL, 5)
        g.dot(x, y, TEAL)
        g.text(597, y + 6, f"{a:.1f}%", 18, NAVY, 700, "end")
    g.text(25, 294, "Numbers beside the stages count donors.", 16, MUTED)
    g.line(25, 316, 595, 316)
    g.text(
        25, 353, "PsychAD    /    325 Alzheimer and 260 control donors", 19, TEAL, 700
    )
    g.text(25, 383, "Additional detection in Alzheimer’s, percentage points", 19, MUTED)
    for tick in [0, 2, 4, 6]:
        x = 199 + tick * 46
        g.line(x, 400, x, 550, MUTED if tick == 0 else RULE, 1)
        g.text(x, 571, tick, 16, MUTED, align="middle")
    for i, (n, r) in enumerate(zip(names, table, strict=True)):
        y = 418 + i * 38
        d, lo, hi = [float(r[k]) * 100 for k in ("difference", "lo", "hi")]
        color = TEAL if i == 0 else NAVY
        g.text(25, y + 6, n, 18)
        g.line(199 + 46 * lo, y, 199 + 46 * hi, y, color, 3)
        g.dot(199 + 46 * d, y, color)
        g.text(597, y + 6, f"+{d:.2f}", 18, color, 700, "end")
    g.text(25, 601, "Lines show 95% donor bootstrap intervals.", 16, MUTED)
    g.text(
        25,
        625,
        "The matched analysis uses 223 pairs. Each donor counts equally.",
        16,
        MUTED,
    )
    return g.finish()


def pairing_chart():
    x = json.loads((FOLDER / "pairing.json").read_text())
    title = "Can the model identify the same nucleus?"
    labels = {
        "pca": "PCA",
        "jepa": "JEPA",
        "shuffled": "Shuffled teacher",
        "recon": "Reconstruction",
    }
    lines = [
        f"{label} {100 * x['summary'][k]['accuracy']:.2f}%"
        for k, label in labels.items()
    ]
    desc = (
        "Accuracy for matching two halves of the recorded counts. "
        + ", ".join(lines)
        + "."
    )
    g = Chart(535, title, desc)
    g.text(23, 40, title, 26, weight=700)
    g.text(23, 74, "Two choices within donor and subtype   /   37 donors", 19, MUTED)
    g.text(23, 111, "Correct matches", 20, TEAL, 700)
    for i, (k, label) in enumerate(labels.items()):
        value = x["summary"][k]["accuracy"]
        y = 144 + i * 32
        start = 204
        pos = start + (value - 0.5) * 695
        g.text(23, y + 6, label, 18, NAVY)
        g.line(start, y, start + 278, y, RULE, 4)
        g.line(start, y, pos, y, TEAL if k == "jepa" else NAVY, 4)
        g.dot(pos, y, TEAL if k == "jepa" else NAVY)
        g.text(594, y + 6, f"{100 * value:.2f}%", 18, NAVY, 700, "end")
    for tick in (50, 60, 70, 80, 90):
        g.text(start + (tick - 50) * 6.95, 273, f"{tick}%", 15, MUTED, align="middle")
    g.line(23, 292, 596, 292)
    g.text(23, 324, "JEPA minus each alternative", 20, TEAL, 700)
    g.text(23, 349, "Percentage points with 95% donor bootstrap intervals", 18, MUTED)
    for t in (-4, -2, 0, 2, 4):
        xx = 351 + 34 * t
        g.line(xx, 368, xx, 468, MUTED if t == 0 else RULE, 1)
        g.text(xx, 491, str(t).replace("-", "−"), 16, MUTED, align="middle")
    for i, key in enumerate(("pca", "shuffled", "recon")):
        y = 384 + i * 34
        v = x["paired_minus_reference"][key]
        color = TEAL if v["gain_pp"] > 0 else GOLD
        g.text(23, y + 6, labels[key], 18)
        g.line(351 + 34 * v["lo"], y, 351 + 34 * v["hi"], y, color, 4)
        g.dot(351 + 34 * v["gain_pp"], y, color)
        g.text(
            594, y + 6, f"{v['gain_pp']:+.2f}".replace("-", "−"), 18, color, 700, "end"
        )
    g.text(
        23,
        518,
        "Matching molecules tests cell information. No drug was given.",
        16,
        MUTED,
    )
    return g.finish()


def benchmark_chart():
    values = {
        (r["arm"], int(r["step"])): float(r["profile_rmse"])
        for r in read("results.csv")
        if r["study"] == "cv"
    }
    names = {
        "pooled": "Average, all stages",
        "raw": "Raw counts",
        "observed": "Stage averages",
        "pca": "PCA",
        "jepa": "Frozen JEPA",
        "recon": "Reconstruction",
    }
    colors = {"jepa": GOLD, "raw": TEAL, "pca": NAVY, "pooled": TEAL}
    final = {a: values[a, 0 if a in {"observed", "pooled"} else 3000] for a in names}
    g = Chart(
        594,
        "Held-out errors across 37 people",
        "Lower is better. "
        + ", ".join(f"{label} {final[k]:.4f}" for k, label in names.items())
        + ". The early ordering of JEPA and PCA reversed before the last checkpoint.",
    )
    g.text(23, 35, "Predicting profiles for 37 people", 25, NAVY, 700)
    g.text(
        23, 64, "Stage-balanced error across 2,000 genes. Lower is better.", 17, MUTED
    )

    def x(value):
        return 202 + 300 * (value - 0.16) / 0.16

    for t in (0.16, 0.20, 0.24, 0.28, 0.32):
        a = x(t)
        g.line(a, 103, a, 298)
        g.text(a, 94, f"{t:.2f}", 15, MUTED, 400, "middle")
    for i, (arm, label) in enumerate(names.items()):
        y = 119 + i * 33
        v = final[arm]
        color = colors.get(arm, MUTED)
        g.text(23, y + 6, label, 17, color, 700 if arm in ("pooled", "jepa") else 400)
        g.line(202, y, 502, y, RULE, 1)
        g.dot(x(v), y, color)
        g.text(594, y + 6, f"{v:.4f}", 18, color, 700, "end")
    g.line(23, 316, 597, 316)
    g.text(23, 349, "How error changed during training", 21, NAVY, 700)

    def yval(v):
        return 524 - (v - 0.18) * 1260

    for t in (0.18, 0.21, 0.24, 0.27, 0.30):
        g.line(85, yval(t), 476, yval(t))
        g.text(65, yval(t) + 5, f"{t:.2f}", 15, MUTED, 400, "end")
    steps = [750, 1500, 3000]
    xs = [85, 215, 475]
    for step, xpos in zip(steps, xs):
        g.text(xpos, 548, f"{step:,}", 16, MUTED, 400, "middle")
    g.text(593, 548, "updates", 16, MUTED, 400, "end")
    for a, label in [("pca", "PCA"), ("jepa", "JEPA"), ("raw", "Raw")]:
        points = [(u, yval(values[a, step])) for step, u in zip(steps, xs)]
        for prev, cur in itertools.pairwise(points):
            g.line(*prev, *cur, colors[a], 3)
        for u, v in points:
            g.dot(u, v, colors[a], 5)
        g.text(499, points[-1][1] + 6, label, 18, colors[a], 700)
    g.text(
        23,
        579,
        "Three held-out folds and five seeds. Final scores use 3,000 updates.",
        16,
        MUTED,
    )
    return g.finish()


def render(check=False):
    plots = {
        "benchmark.svg": benchmark_chart(),
        "marker.svg": marker_chart(),
        "pairing.svg": pairing_chart(),
    }
    for name, s in plots.items():
        path = FOLDER / name
        if check:
            if not path.exists() or path.read_text() != s:
                raise ValueError(f"Stale chart {name}")
        else:
            path.write_text(s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    render(parser.parse_args().check)
