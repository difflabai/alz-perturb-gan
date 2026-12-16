"""What protein data can tell us about the medicines still missing tests."""

import csv
import json
from html import escape
from pathlib import Path

BASE = Path(__file__).resolve().parent


def obj(name):
    return json.loads((BASE / name).read_text())


def table(name):
    with (BASE / name).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


C = obj("summary.json")
S = obj("story.json")
R = next(r for r in table("reach.csv") if r["group"] == "incomplete")
MEDS = {r["key"]: r for r in table("coverage.csv") if r["incomplete"] == "1"}
MATCH = {k for k, r in MEDS.items() if r["same_protein"] == "1"}
TWO = {k for k in MATCH if MEDS[k]["multiple"] == "1"}
STABLE = {k for k in TWO if MEDS[k]["all_checks"] == "1"}
E = {r["key"]: r for r in table("evidence.csv") if r["key"] in STABLE}
if [len(v) for v in [MEDS, MATCH, TWO, STABLE]] != [
    int(R[k]) for k in ["drugs", "same_protein", "multiple", "all_checks"]
]:
    raise ValueError("protein filters")
if any(r["passed_clear"] == "True" for r in E.values()):
    raise ValueError("check page")
H = 364
ALT = f"Of {len(MEDS)} medicines missing tests, {len(MATCH)} had a measurement on a protein the drug acts on, {len(TWO)} had two or more reports of the same kind of binding constant on that protein and {len(STABLE)} met our blood and source checks."


def note(key):
    if key not in MATCH:
        return ""
    if key in STABLE:
        text = "The blood estimate reached the binding measurements in two or more reports."
        if key in E:
            text += " At 10 µM the gene change " + (
                "repeated with a growth warning."
                if E[key]["repeat"] == "1"
                else "did not pass the repeat check."
            )
    elif key in TWO:
        text = "We found two or more reports on the same protein. The match fell short on agreement, source, drug action or blood data."
    else:
        text = "We found a measurement on a protein this drug acts on. We still lack two comparable reports."
    return f'<span class="human-note">{text} <a href="#proteins">Check the protein evidence</a></span>'


def svg():
    dark = "#142f48"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 {H}" role="img" aria-labelledby="title detail" font-family="system-ui,sans-serif"><title id="title">How many drugs could we cross-check?</title><desc id="detail">{escape(ALT)}</desc><rect width="460" height="{H}" rx="16" fill="#f4f8fb"/>'
    ]

    def label(x, y, s, size=18, bold=550, c=dark):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{c}">{escape(s)}</text>'
        )

    label(18, 36, "Can protein data help?", 24, 735)
    label(18, 64, "Each step asks for stronger evidence.", 19)
    for j, (cap, keys, color) in enumerate(
        [
            ("Drugs missing tests", MEDS, "#345b7c"),
            ("Same protein measured", MATCH, "#1a699a"),
            ("Two reports of binding", TWO, "#1a699a"),
            ("Blood and source checks met", STABLE, "#12645d"),
        ]
    ):
        y = 103 + 61 * j
        label(18, y, cap, 20, 620)
        out.append(
            f'<text x="438" y="{y}" text-anchor="end" font-size="24" font-weight="735" fill="{color}">{len(keys)}</text>'
        )
        out.append(
            f'<rect x="19" y="{y + 10}" width="420" height="15" rx="3" fill="#dae4ed"/>'
        )
        w = len(keys) * 420 / len(MEDS)
        if w:
            out.append(
                f'<rect x="19" y="{y + 10}" width="{w:.2f}" height="15" rx="3" fill="{color}"/>'
            )
    label(18, 344, "0 missing drug tests resolved", 20, 720)
    return "".join(out) + "</svg>\n"


def section(url):
    link = url + "/blob/main/research/treatment/target_check/"
    groups = [
        ("match", "Same protein", MATCH),
        ("two", "Two or more reports", TWO),
        ("stable", "Met both checks", STABLE),
    ]
    filters = " · ".join(
        f'<a href="#protein{tag}">{label} ({len(keys)})</a>'
        for tag, label, keys in groups
        if keys
    )
    spans = "".join(
        f'<span id="protein{tag}"></span>' for tag, _, keys in groups if keys
    )
    case = (
        f' <a href="{link}IMATINIB.md">See the imatinib measurements</a>'
        if C["study"] == "alz"
        else ""
    )
    return f"""
  <details id="proteins">
    <summary>Did knowing which proteins a drug acts on help?</summary>
    <p><strong>{escape(S["lead"])}</strong> {escape(S["intro"])}</p>
    <p>We asked ParticleGAN to combine our earlier predictions with two new clues. How did other drugs acting on the same protein do? What happened to gene activity when that protein changed in other cells?</p>
    <p>We checked the predictions against {C["total"]} medicines tested at one concentration. We gave each method ten picks. A gene change had to clear the cutoff on one lab plate and on the rest combined. Replacing the generated data with measured values kept the same repeat results.</p>
    <p><strong>What about the missing tests?</strong> For {len(STABLE)} of {len(MEDS)} medicines, the blood estimate reached the amount reported to bind a protein in at least two reports. We checked the sources and drug forms separately. Of those {len(STABLE)}, {len(E)} also had a repeat test at 10 µM. None passed it without a growth warning.</p>
    <figure style="margin:1.1rem 0"><a href="protein.svg"><img src="protein.svg" width="460" height="{H}" alt="{escape(ALT)}" style="height:auto;width:100%;max-width:32rem"></a><figcaption>A protein match cannot replace a measurement of the drug in cells. <a href="protein-counts.csv">Chart data</a></figcaption></figure>
    <p>{escape(S["focus"])}{case}</p>
    {spans}
    <p>{filters}</p>
    <p><a href="{link}README.md">Evidence and limits</a> · <a href="protein-medicines.csv">Every medicine</a> · <a href="protein-rankings.csv">Compare the lists</a></p>
  </details>
"""
