"""Check the patient comparison and draw one mark per pick."""

import argparse
import csv
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOLDER = HERE / "multi"
OUTPUT = HERE.parents[2] / "docs/more-trials.svg"
LABEL = {"copd": "COPD", "osteo": "Osteoporosis", "alz": "Alzheimer’s"}
HEADER = "Which picks beat placebo?"
CONCLUSION = {
    "copd": ["Two inputs found four out of four.", "Three of our four share a target."],
    "osteo": ["Both small molecules missed.", "Both studies measured bone density."],
    "alz": ["Each input found the same one.", "Galantamine met the thinking test."],
}
TEAL = "#08796E"
INK = "#133F49"
MID = "#425D70"


def table(k):
    with (FOLDER / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


def draw(d):
    z = {(v["panel"], v["method"]): v for v in table("results") if v["scope"] == "all"}
    x = []

    def text(u, y, a, size=16, weight=400, fill=INK, anchor="start"):
        x.append(
            f'<text x="{u}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(str(a))}</text>'
        )

    def mark(u, y, k):
        if k == "pass":
            x.append(
                f'<circle cx="{u}" cy="{y}" r="10" fill="{TEAL}"/><path d="M{u - 5} {y}l3.5 3.5 6.5 -7" stroke="white" stroke-width="2" fill="none"/>'
            )
        elif k == "fail":
            x.append(
                f'<circle cx="{u}" cy="{y}" r="10" fill="#E5D6CD"/><path d="M{u - 5} {y}h10" stroke="#873E1E" stroke-width="2.2"/>'
            )
        else:
            x.append(
                f'<circle cx="{u}" cy="{y}" r="9.3" fill="#FFF" stroke="#879DA9" stroke-width="1.4"/>'
            )
            text(u, y + 5, "?", 14, 700, MID, "middle")

    def count(t, k):
        return int(float(t[k]))

    x.append('<rect width="454" height="466" rx="13" fill="#F4F8F7"/>')
    text(18, 32, HEADER, 23, 700)
    text(18, 56, LABEL[d] + " · One test per drug", 16, 400, MID)
    for a, b, c in [
        (29, "Met test", "pass"),
        (157, "Fell short", "fail"),
        (295, "Unclear", "unknown"),
    ]:
        mark(a, 86, c)
        text(a + 17, 91, b, 15, 600, MID)
    words = []
    for y, panel, label, keys in [
        (
            127,
            "molecule",
            "CellGemma",
            ["gene_generated", "gene_projected", "gene_direct"],
        ),
        (275, "target", "Target genes", ["generated", "projected", "direct"]),
    ]:
        p = z[panel, keys[0]]
        text(18, y, label, 18, 700)
        text(434, y, f"{p['positive']} of {p['n']} met the test", 15, 400, MID, "end")
        words.append(f"{label} among {p['n']} drugs.")
        for j, (key, name) in enumerate(
            zip(
                keys,
                ["ParticleGAN", "Simple compression", "Direct measurement"],
                strict=True,
            )
        ):
            t = z[panel, key]
            top = y + 31 + j * 32
            text(18, top + 5, name, 16, 700 if not j else 400)
            marks = (
                ["pass"] * count(t, "hits")
                + ["fail"] * count(t, "misses")
                + ["unknown"] * count(t, "unknown")
            )
            if len(marks) != count(t, "slots"):
                raise ValueError("Wrong budget")
            for i, k in enumerate(marks):
                mark(203 + i * 28, top, k)
            text(
                434, top + 6, f"{count(t, 'hits')} of {len(marks)}", 17, 700, INK, "end"
            )
            words.append(
                f"{name} found {count(t, 'hits')} of {len(marks)} with {count(t, 'unknown')} unclear."
            )
    x.append('<path d="M18 244H435 M18 394H435" stroke="#C4D8D6"/>')
    line, explain = CONCLUSION[d]
    text(18, 424, line, 18, 700)
    text(18, 448, explain, 16, 400, MID)
    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t d" viewBox="0 0 454 466" width="726" height="746" font-family="Arial, Liberation Sans, sans-serif">',
            f'<title id="t">{HEADER}</title><desc id="d">{escape(" ".join(words))}</desc>',
            *x,
            "</svg>",
            "",
        ]
    )


def run(check):
    d = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
    result = draw(d)
    if check:
        if result != OUTPUT.read_text():
            raise ValueError("Changed figure")
    else:
        OUTPUT.write_text(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
