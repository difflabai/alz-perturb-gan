"""Accessible findings from the original screens. No training libraries required."""

import csv
import json
from html import escape as esc
from pathlib import Path

BASE = Path(__file__).resolve().parent
S = json.loads((BASE / "story.json").read_text())
C = json.loads((BASE / "coverage.json").read_text())
D = C["study"]
H = 386


def read(name):
    with (BASE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


MEDS = {r["key"]: r for r in read("medicines.csv")}


def keys(field):
    return {k for k, r in MEDS.items() if r[field] == "1"}


FIRST = keys("new_answer")
SIGNAL = keys("signal")
KNOWN = keys("matched_answer") & keys("missing")
SALT = keys("extra_answer")
NAMES = {
    "airway": "Airway salt transport",
    "quantity": "CFTR production",
    "bone": "Bone cell signal",
    "translation": "Amyloid precursor signal",
    "tau": "Tau clumping",
}
LABEL = {"pass": "met the target", "fail": "fell short", "unknown": "unclear"}
INK = "#122f4b"
BLUE = "#066ba2"
RED = "#ae451b"


def note(key):
    r = MEDS[key]
    special = S["tip"].get(key, "")
    if not special and key not in KNOWN | SIGNAL | SALT:
        return ""
    why = []
    if special:
        why.append(special)
    else:
        for field, name in NAMES.items():
            v = r.get(field)
            if v in LABEL:
                why.append(f"{name} test {LABEL[v]}.")
        if key in SALT:
            why.append("We only got a clear result after including a salt form.")
    return f'<span class="human-note">{esc(" ".join(why))} <a href="#other-screens">What the tests measured</a></span>'


def text(x, y, s, size=17, weight=500, c=INK, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{c}" text-anchor="{anchor}">{esc(str(s))}</text>'


def svg():
    rows = read("chart.csv")
    buf = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 472 {H}" role="img" aria-labelledby="head alt" font-family="system-ui,sans-serif"><title id="head">{esc(S["chartTitle"])}</title><desc id="alt">{esc(S["alt"])}</desc><rect x="0" y="0" width="472" height="{H}" rx="16" fill="#f0f6fa"/>',
        text(20, 34, S["chartTitle"], 22, 720),
    ]

    def rect(x, y, w, h, c):
        buf.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{c}"/>'
        )

    if D == "copd":
        buf.append(text(20, 61, "Amounts in µM · each lab test has its own target", 16))
        for i, (r, desc) in enumerate(
            zip(
                rows,
                [
                    "Estimated free peak in blood",
                    "Half the fitted airway cell response",
                    "Both protein readings rose eightfold",
                    "35% response in rat thyroid cells",
                ],
                strict=True,
            )
        ):
            y = 95 + 63 * i
            v = float(r["level_uM"])
            buf.extend(
                [
                    text(20, y, desc, 17, 580),
                    text(450, y, f"{v:.2f}", 19, 720, INK, "end"),
                ]
            )
            rect(20, y + 11, 430, 14, "#d3e3ee")
            rect(20, y + 11, round(430 * v / 15, 2), 14, RED if i == 0 else BLUE)
        buf.extend(
            [
                text(
                    20, 344, "Blood and cell tests measure different things.", 16, 630
                ),
                text(20, 368, "We don’t know the level in damaged airways.", 16),
            ]
        )
    elif D == "osteo":
        buf.append(text(20, 59, "Mitoxantrone salt · fall in each signal (%)", 16))
        for x, c, label in ((22, BLUE, "Bone signal"), (217, RED, "Cell energy")):
            rect(x, 80, 15, 15, c)
            buf.append(text(x + 23, 93, label, 17, 650, c))
        for y, t in [(120, 100), (203, 50), (286, 0)]:
            buf.extend(
                [
                    f'<path d="M53 {y}H449" stroke="#b4cad8"/>',
                    text(45, y + 5, t, 15, 540, INK, "end"),
                ]
            )
        for fname, col in (("reporter_drop", BLUE), ("cell_energy_drop", RED)):
            last = None
            for i, r in enumerate(rows):
                x = 68 + 52 * i
                if col == BLUE:
                    buf.append(
                        text(
                            x, 310, f"{float(r['level_uM']):g}", 15, 550, INK, "middle"
                        )
                    )
                if not r[fname]:
                    last = None
                    continue
                y = round(286 - float(r[fname]) * 1.66, 2)
                if last:
                    buf.append(
                        f'<path d="M{last[0]} {last[1]}L{x} {y}" stroke="{col}" stroke-width="3" fill="none"/>'
                    )
                if col == BLUE:
                    buf.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{col}"/>')
                else:
                    rect(x - 4, round(y - 4, 2), 8, 8, col)
                last = x, y
        buf.extend(
            [
                text(
                    235,
                    337,
                    "Drug level (µM) · equal space per test",
                    16,
                    550,
                    INK,
                    "middle",
                ),
                text(
                    235, 366, "No cell energy reading at 8 µM.", 16, 570, INK, "middle"
                ),
            ]
        )
    else:
        buf.append(text(20, 61, "Nerve cell test · 100% is the untreated level", 16))
        for i, r in enumerate(rows):
            y = 99 + 116 * i
            buf.append(text(20, y, r["name"].capitalize(), 19, 700))
            for j, (f, c, label) in enumerate(
                [("ab42_pct", BLUE, "Amyloid"), ("cells_pct", RED, "Cell count")]
            ):
                z = y + 31 + j * 32
                v = float(r[f])
                buf.append(text(20, z, label))
                rect(125, z - 14, 258, 16, "#d3e3ee")
                rect(125, z - 14, round(2.58 * v, 2), 16, c)
                buf.append(text(450, z, f"{v:.0f}%", 18, 700, c, "end"))
        buf.extend(
            [
                text(
                    20,
                    340,
                    "We required at least 90% of the usual cell count.",
                    16,
                    620,
                ),
                text(20, 366, "Both drugs fell below that mark at 2 µM.", 16),
            ]
        )
    return "".join(buf) + "</svg>\n"


def chart():
    return f'<a href="screen-check.svg"><img src="screen-check.svg" alt="{esc(S["alt"])}" width="472" height="{H}" style="height:auto;width:100%;max-width:32rem"></a>'


def section(url):
    link = url + "/blob/main/research/treatment/original_screens/README.md"
    return f"""
  <details id="other-screens">
    <summary>{esc(S["title"])}</summary>
    <p><strong>{esc(S["lead"])}</strong> {esc(S["explain"])}</p>
    <figure style="margin:1.1rem 0">{chart()}<figcaption><a href="screen-figure.csv">Chart data</a></figcaption></figure>
    <p>{esc(S["chartNote"])}</p>
    <p>{esc(S["next"])}</p>
    <p><strong>What could we compare?</strong> {C["exact"]["answered"]} of the {C["gaps"]} medicines missing gene data had a clear result in at least one other test here. Including salt forms brought this to {C["alternative"]["answered"]}. A result can be positive or negative. These tests can’t replace a missing gene measurement.</p>
    <p><strong>What did the models find?</strong> {esc(S["model"])}</p>
    <span id="screenfirst"></span><span id="screenknown"></span><span id="screensalt"></span><span id="screensignal"></span>
    <p><a href="#screenknown">Check the {len(KNOWN)} medicines</a> · <a href="#screenfirst">First result in these searches ({len(FIRST)})</a> · <a href="#screensalt">Added with salt forms ({len(SALT)})</a> · <a href="#screensignal">Early signals ({len(SIGNAL)})</a></p>
    <p><a href="{link}">Evidence and limits</a> · <a href="screen-medicines.csv">All medicines</a> · <a href="screen-methods.csv">All rankings</a></p>
  </details>
"""
