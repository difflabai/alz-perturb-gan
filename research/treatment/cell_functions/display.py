"""Present growth data and missing information separately from the disease screen."""

import csv
import json
from html import escape
from pathlib import Path

BASE = Path(__file__).resolve().parent
C = json.loads((BASE / "summary.json").read_text())
S = json.loads((BASE / "story.json").read_text())
with (BASE / "lookup.csv").open(encoding="utf-8", newline="") as fp:
    MEDS = {r["key"]: r for r in csv.DictReader(fp)}
EXTRA = {k for k, r in MEDS.items() if r["absent"] == "1"}
FLAG = {k for k, r in MEDS.items() if r["Adjacent levels"] == "warning"}
NEW = {k for k, r in MEDS.items() if r["new_comparison"] == "1"}
H = 320
ALT = f"Of {C['matched']} medicines tested, {C['present']} were in the smaller archive by sample ID and {C['extra']} came from the full experiment. Growth warnings for {C['flags']}, none seen for {C['assessed'] - C['flags']}, unclear for {C['unresolved']}."


def note(key):
    if key not in MEDS:
        return ""
    r = MEDS[key]
    v = r["Adjacent levels"]
    if v == "warning":
        msg = {
            "warning": "Two nearby levels gave a growth warning within the earlier blood estimate.",
            "no warning": "Two nearby levels raised a growth warning. We saw no such pair within the blood estimate.",
            "unknown": "Two nearby levels raised a growth warning. We couldn’t judge a pair within the blood estimate.",
        }[r["Adjacent in range"]]
    elif v == "unknown":
        msg = (
            "The growth experiment lacked enough reliable readings to check this drug."
        )
    else:
        msg = "No two neighboring levels raised a growth warning in this test."
    if r["name"] == "quizartinib":
        msg = "Growth dipped once near the earlier blood estimate. Neither neighboring reading confirmed it."
    prefix = "The smaller archive omitted this sample. " if key in EXTRA else ""
    return f'<span class="human-note">{escape(prefix + msg)} <a href="#growth-records">See the original growth test</a></span>'


def svg():
    dark = "#142f48"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 {H}" role="img" aria-labelledby="title detail" font-family="system-ui,sans-serif"><title id="title">What the full experiment added</title><desc id="detail">{escape(ALT)}</desc><rect width="460" height="{H}" rx="16" fill="#f4f8fb"/>'
    ]

    def label(x, y, s, size=18, bold=550, c=dark):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{c}">{escape(s)}</text>'
        )

    def bar(y, values):
        x = 20
        for n, c in values:
            width = 420 * n / C["matched"]
            out.append(
                f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="21" fill="{c}"/>'
            )
            x += width

    label(20, 37, f"{C['matched']} medicines in the full test", 23, 735)
    blue = "#205787"
    teal = "#127268"
    brown = "#a34219"
    grey = "#596b7e"
    bar(56, [(C["present"], blue), (C["extra"], teal)])
    label(20, 105, f"{C['present']} in the archive", 18, 655, blue)
    label(238, 105, f"{C['extra']} recovered", 18, 700, teal)
    out.append('<path d="M20 129 H440" stroke="#b4c4d0"/>')
    label(20, 166, "Did growth fall at two levels?", 22, 735)
    bar(
        184,
        [
            (C["flags"], brown),
            (C["assessed"] - C["flags"], blue),
            (C["unresolved"], grey),
        ],
    )
    label(20, 236, f"{C['flags']} yes", 19, 700, brown)
    label(143, 236, f"{C['assessed'] - C['flags']} no", 19, 700, blue)
    label(278, 236, f"{C['unresolved']} unclear", 19, 700, grey)
    label(
        20, 276, f"{C['extra_flags']} of the {C['flags']} warnings came from", 18, 600
    )
    label(20, 301, "records missing from the smaller archive.", 18, 600)
    return "".join(out) + "</svg>\n"


def section(url):
    link = url + "/blob/main/research/treatment/cell_functions/README.md"
    return f"""
  <details id="growth-records">
    <summary>{escape(S["title"])}</summary>
    <p><strong>{escape(S["lead"])}</strong> {escape(S["focus"])}</p>
    <p>We checked the full growth experiment because the smaller database left out some samples. All 461 samples carried the same label, “inactive”. We checked what the cells did at each level instead.</p>
    <figure style="margin:1.1rem 0"><a href="growth-records.svg"><img src="growth-records.svg" width="460" height="{H}" alt="{escape(ALT)}" style="height:auto;width:100%;max-width:32rem"></a><figcaption><a href="growth-figure.csv">Chart data</a></figcaption></figure>
    <p>A warning means the signal fell below 80% of the untreated cells at two neighboring levels. We counted the drug once. This helps us spot misleading lab results. It doesn’t tell us whether the drug harms people.</p>
    <p>{escape(S["take"])}</p>
    <p><strong>What could we compare?</strong> {C["gaps_tested"]} medicines with missing gene data had a clear growth result. For {C["new"]}, neither of our two earlier cell searches gave a clear result. The gene data are still missing.</p>
    <p><strong>Which list had fewer growth warnings?</strong> {escape(S["model"])}</p>
    <span id="rawextra"></span><span id="rawflag"></span><span id="rawnew"></span>
    <p><a href="#rawextra">Recovered samples ({len(EXTRA)})</a> · <a href="#rawflag">Growth warnings ({len(FLAG)})</a> · <a href="#rawnew">New comparisons ({len(NEW)})</a></p>
    <p><a href="{link}">Evidence and limits</a> · <a href="growth-lookup.csv">Every medicine in the test</a> · <a href="growth-rules.csv">All rankings</a></p>
  </details>
"""
