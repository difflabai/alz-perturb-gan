"""Show exactly which new comparisons were possible, and what they missed."""

import csv
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(n):
    with (HERE / n).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


STORY = json.loads((HERE / "story.json").read_text())
ALL = read("medicines.csv")
MED = {r["key"]: r for r in ALL}
GROUP = {k for k, r in MED.items() if int(r["groups"])}
FIRST = {k for k, r in MED.items() if int(r["first"])}
PAIR = {k for k, r in MED.items() if int(r["pairs"])}
NEW = {k for k, r in MED.items() if r["new"] == "True"}
KEEP = {k for k, r in MED.items() if int(r["large_repeated_half"])}
if not (
    KEEP <= NEW <= PAIR <= FIRST <= GROUP
    and len(ALL) == len(MED) == STORY["counts"][0]
    and [len(GROUP), len(PAIR), len(NEW), len(KEEP)]
    == [STORY["counts"][i] for i in [2, 6, 7, 8]]
    and all(
        r["both_miss"] == r["pairs"] and r["still_miss"] == r["large_repeated_half"]
        for r in ALL
    )
):
    raise ValueError("recheck conclusions")
BY_NAME = {r["name"]: r for r in ALL}
ROWS = [BY_NAME[v] for v in STORY["chart"]]
ONE = not PAIR
H = 270 if ONE else 100 + len(ROWS) * 72
if ONE:
    [sample] = [r for r in read("levels.csv") if r["name"] == "metformin"]
    if (sample["level"], sample["same_plate"], sample["well_plates"]) != (
        "10.0",
        "1",
        "5",
    ):
        raise ValueError("plate check")
    ALT = "Metformin. 35 of 59 group readings covered one lab concentration. One of five plates cleared both gene cutoffs. A second concentration is missing."
else:
    if {r["key"] for r in ROWS} != PAIR:
        raise ValueError("chart")
    ALT = (
        "Groups or visits covering two lab levels. "
        + ". ".join(
            f"{r['name'].capitalize()} {r['pairs']} of {r['groups']}" for r in ROWS
        )
        + ". All fell short on gene change."
    )


def svg():
    a = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 456 {H}" width="456" height="{H}" role="img" aria-labelledby="t d"><title id="t">{escape(STORY["disease"])} study check</title><desc id="d">{escape(ALT)}</desc><rect width="456" height="{H}" fill="#f0f5f8" rx="10"/><g font-family="Arial,sans-serif" fill="#163850">'
    ]

    def txt(x, y, s, size=19, b=400, color="#163850", side="start"):
        a.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{side}" fill="{color}" font-weight="{b}">{escape(str(s))}</text>'
        )

    def bar(y, x, n):
        for width, color in [
            (410, "#cedde5"),
            (round(410 * int(x) / int(n), 2), "#206285"),
        ]:
            a.append(
                f'<rect x="22" y="{y}" width="{width}" height="11" rx="3" fill="{color}"/>'
            )

    if ONE:
        r = ROWS[0]
        txt(22, 35, "Metformin at one lab level", 24, 700)
        txt(22, 76, "Blood estimates high enough")
        txt(432, 76, r["first"] + " of " + r["groups"], 20, 700, side="end")
        bar(88, r["first"], r["groups"])
        txt(22, 139, "Plates showing the gene change")
        txt(432, 139, "1 of 5", 20, 700, side="end")
        for i in range(5):
            a.append(
                f'<rect x="{22 + 84 * i}" y="153" rx="4" width="74" height="18" fill="{"#206285" if i == 0 else "#cedde5"}"/>'
            )
        txt(22, 212, "All 35 point to the same lab test.", 20, 700)
        txt(22, 243, "We still need a second level.", 20, 700, "#933b0a")
    else:
        txt(22, 32, "Which blood estimates were high", 22, 700)
        txt(22, 58, "enough for two existing lab tests?", 22, 700)
        for i, r in enumerate(ROWS):
            y = 100 + i * 72
            txt(22, y, r["name"].capitalize(), 21, 700)
            txt(432, y, r["pairs"] + " of " + r["groups"], 20, 700, side="end")
            bar(y + 12, r["pairs"], r["groups"])
        txt(22, H - 20, "All missed the gene target.", 21, 700, "#933b0a")
    return "".join(a) + "</g></svg>\n"


def note(key):
    if key not in GROUP:
        return ""
    r = MED[key]
    if key in PAIR:
        t = f"{r['pairs']} of {r['groups']} blood estimates covered two lab levels. All such pairs fell short on gene change."
    elif key in FIRST:
        t = f"{r['first']} of {r['groups']} blood estimates covered at least one lab reading. None reliably covered two."
    else:
        t = "No new blood estimate reliably covered even one lab reading."
    return f'<span class="human-note">{t} <a href="#study-peaks">See the study check</a></span>'


def option():
    if ONE:
        return ""
    return (
        f'<option value="peaknew">New comparisons within studies ({len(NEW)})</option>'
    )


def section(url):
    winners = f'<a href="#peaknew">New comparisons ({len(NEW)})</a> · ' if NEW else ""
    counts = STORY["counts"]
    label = "Counts refer to groups or visits. People may appear more than once."
    href = f"{url}/blob/main/research/treatment/reported_peaks/README.md"
    return f"""
  <details id="study-peaks">
    <summary>{escape(STORY["title"])}</summary>
    <p><strong>{escape(STORY["main"])}</strong> We estimated how much medicine was free in blood in each study group. We checked which lab concentrations fell below that estimate.</p>
    <figure style="margin:1rem 0"><a href="study-peaks.svg"><img src="study-peaks.svg" width="456" height="{H}" style="max-width:31rem;width:100%;height:auto" alt="{escape(ALT)}"></a><figcaption>{label} <a href="peak-medicines.csv">Counts</a> · <a href="peak-levels.csv">Lab readings</a></figcaption></figure>
    <p>{escape(STORY["detail"])}</p><p>{escape(STORY["change"])}</p>
    <p>{escape(STORY["next"])}</p>
    <p>We kept the original results. A brief peak in another study can’t establish how much drug reached the affected tissue or whether anyone benefited.</p>
    <span id="peaknew"></span><span id="peakgroup"></span>
    <p>{winners}<a href="#peakgroup">Medicines with study measurements ({len(GROUP)})</a> · <a href="{href}">Evidence from {counts[4]} studies</a> · <a href="peak-readings.csv">Study data and exclusions</a></p>
  </details>
"""
