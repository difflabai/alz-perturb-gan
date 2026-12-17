"""Report a fixed replay and show how many repeat readings we'd lose."""

import csv
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


STORY = json.loads((HERE / "story.json").read_text())
MED = {r["key"]: r for r in table("medicines.csv")}
FIRST = {k for k, r in MED.items() if r["hit"] == "1"}
AGAIN = {k for k in FIRST if MED[k]["second_hit"] == "1"}
if len(MED) != STORY["count"] or [len(FIRST), len(AGAIN)] != STORY["flags"]:
    raise ValueError("repeat counts")
BARS = table("figure.csv")
if [b["policy"] for b in BARS] != ["Every positive", "Up to ten", "Half"] or any(
    b["orders"] != "5000" for b in BARS
):
    raise ValueError("budget")
H = 400
ALT = (
    "In 5,000 replays at 10 micromolar, the share of repeated signals kept was "
    + ", ".join(f"{b['percent_kept']}% for {b['label'].lower()}" for b in BARS)
    + "."
)


def svg():
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 {H}" width="460" height="{H}" role="img" aria-labelledby="title desc"><title id="title">Would we miss a repeat?</title><desc id="desc">{escape(ALT)}</desc><rect width="460" height="{H}" fill="#f3f7fa" rx="12"/><g font-family="Arial,sans-serif" fill="#173550">'
    ]

    def txt(x, y, v, size=18, b=400, end="start", color="#173550"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{b}" text-anchor="{end}" fill="{color}">{escape(str(v))}</text>'
        )

    txt(20, 35, "How many signals would we keep?", 24, 700)
    txt(20, 64, "Of those that passed on both plates", 19)
    for j, r in enumerate(BARS):
        y = 105 + 92 * j
        pct = float(r["percent_kept"])
        txt(20, y, r["label"], 20, 700)
        txt(440, y, f"{pct:g}%", 22, 700, "end", "#00645b")
        out.append(
            f'<rect x="20" y="{y + 12}" width="420" height="15" rx="2" fill="#d0dfe9"/><rect x="20" y="{y + 12}" width="{pct * 4.2:.2f}" height="15" rx="2" fill="#007969"/>'
        )
        txt(20, y + 53, f"{float(r['tests']):.1f} repeat tests on average", 18)
    txt(20, H - 16, "5,000 replays of the same lab data at 10 µM", 18)
    return "".join(out) + "</g></svg>\n"


def note(key):
    if key not in FIRST:
        return ""
    r = MED[key]
    t = (
        "The gene change repeated."
        if key in AGAIN
        else "The first gene result didn’t repeat."
    )
    why = (
        {
            "clear": "Cell growth cleared this check.",
            "warning": "Growth raised a warning.",
            "unknown": "Growth was uncertain.",
        }[r["growth"]]
        if key in AGAIN
        else ""
    )
    return f'<span class="human-note">At 10 µM, the first plate passed. {t} {why} <a href="#repeat-value">See the repeat test</a></span>'


def section(url):
    return f"""
  <details id="repeat-value">
    <summary>Can we skip some repeat tests?</summary>
    <p><strong>{escape(STORY["take"])}</strong></p>
    <p>We gave each medicine one reading at the same lab concentration. A positive meant that gene activity moved far enough in the direction we wanted. We checked whether it did so again on another plate.</p>
    <figure style="margin:1.1rem 0"><a href="repeat-value.svg"><img width="460" height="{H}" src="repeat-value.svg" alt="{escape(ALT)}" style="height:auto;width:100%;max-width:32rem"></a><figcaption>We repeated the strongest first results and changed which plate came first. The 5,000 replays use the same {len(MED)} medicines. This concentration can exceed what reaches the blood. <a href="repeat-figure.csv">Chart data</a></figcaption></figure>
    <p><strong>In the first replay</strong> we chose the order of plates in advance. {escape(STORY["intro"])}</p>
    <p>{escape(STORY["conclusion"])} {escape(STORY["limit"])}</p>
    <p>Neither ParticleGAN run beat both simple comparisons. A model prediction can’t fill a missing lab result. <a href="repeat-forecast.csv">Compare forecasts</a> · <a href="repeat-budgets.csv">Try other limits</a></p>
    <span id="againfirst"></span><span id="againboth"></span>
    <p><a href="#againfirst">First plate passed ({len(FIRST)})</a> · <a href="#againboth">Both plates passed ({len(AGAIN)})</a></p>
    <p><a href="{url}/blob/main/research/treatment/repeat_value/README.md">Methods and sources</a> · <a href="repeat-medicines.csv">First and second results</a></p>
  </details>
"""
