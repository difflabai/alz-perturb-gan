"""Report what survived a second readout on the same sample."""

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


def subset(col):
    return {k for k, r in MED.items() if r[col] == "1"}


LOCAL = subset("local_all_pair")
HIT = subset("local_all_two" if STORY["panel"] == "AChE" else "local_all_flag")
CLEAN = subset("local_all_support")
PAIR = subset("shared_all_pair")
WARN = subset("shared_all_two")
BLOOD = subset("shared_floor_pair")
if (
    list(map(len, [LOCAL, HIT, CLEAN, PAIR, WARN, BLOOD])) != STORY["counts"]
    or subset("shared_floor_two")
    or not (CLEAN <= HIT <= LOCAL and WARN <= PAIR and BLOOD <= PAIR)
):
    raise ValueError("unexpected counts")
H = 326
ALT = STORY["take"]


def svg():
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 {H}" width="460" height="{H}" role="img" aria-labelledby="title desc"><title id="title">{escape(STORY["title"])}</title><desc id="desc">{escape(ALT)}</desc><rect width="460" height="{H}" fill="#f1f6f9" rx="12"/><g font-family="Arial,sans-serif" fill="#173550">'
    ]

    def txt(x, y, v, size=18, b=400, end="start", color="#173550"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{b}" text-anchor="{end}" fill="{color}">{escape(str(v))}</text>'
        )

    txt(20, 38, STORY["title"], 24, 700)
    for j, (s, c) in enumerate(
        zip(
            ["Medicines we could check", STORY["first"], STORY["second"]],
            STORY["counts"],
        )
    ):
        y = 88 + 78 * j
        tone = ["#245879", "#885200", "#923528"][j]
        txt(20, y, s, 20, 700)
        txt(438, y, str(c), 26, 700, "end", tone)
        out.append(
            f'<rect x="20" y="{y + 12}" width="418" height="16" rx="2" fill="#d3e0e9"/><rect x="20" y="{y + 12}" width="{418 * c / len(LOCAL):.3f}" height="16" rx="2" fill="{tone}"/>'
        )
    txt(20, H - 18, STORY["check"], 19, 700, color="#923528")
    return "".join(out) + "</g></svg>\n"


def note(key):
    bits = []
    if key in LOCAL:
        bits.append(f"{STORY['follow']}. " + STORY["hit" if key in HIT else "miss"])
    if key in WARN:
        bits.append(
            "A one-hour cell test raised a warning twice. We couldn’t confirm that warning twice within the estimated blood range."
        )
    elif key in BLOOD:
        bits.append(
            "No repeated warning in a one-hour cell test within the estimated blood range."
        )
    if not bits:
        return ""
    return f'<span class="human-note">{escape(" ".join(bits))} <a href="#second-reading">What did we check?</a></span>'


def section(url):
    return f"""
  <details id="second-reading">
    <summary>{escape(STORY["title"])}</summary>
    <p><strong>{escape(ALT)}</strong></p>
    <figure style="margin:1.1rem 0"><a href="second-reading.svg"><img width="460" height="{H}" src="second-reading.svg" alt="{escape(ALT)}" style="height:auto;width:100%;max-width:32rem"></a><figcaption>We compared readings on the same drug sample. Some tests used more drug than we’d expect in blood. <a href="reading-funnel.csv">Chart data</a></figcaption></figure>
    <p>{escape(STORY["intro"])} {escape(STORY["detail"])}</p>
    <span id="markerpair"></span><span id="markerflag"></span>
    <p><a href="#markerflag">{escape(STORY["word"])} ({len(HIT)})</a> · <a href="#markerpair">All {len(LOCAL)} medicines we checked</a></p>
    <p><strong>What about possible harm?</strong> A separate one-hour test looked for signs of trouble in the parts of cells that supply energy. {len(WARN)} of {len(PAIR)} medicines raised a warning at two or more concentrations.</p>
    <p>Within our earlier blood estimates, we could check {len(BLOOD)} medicines twice. None raised the warning twice there. This short test can miss later problems and can’t establish safety.</p>
    <span id="markerwarn"></span><span id="markerblood"></span>
    <p><a href="#markerwarn">Repeated warning at any level ({len(WARN)})</a> · <a href="#markerblood">Checked twice in range ({len(BLOOD)})</a></p>
    <p>ParticleGAN’s two rankings performed the same as their measured comparisons on the warning count. None of these tests fills a missing gene reading.</p>
    <p><a href="{url}/blob/main/research/treatment/cell_readouts/README.md">Evidence for each drug and the limits</a> · <a href="reading-medicines.csv">Download results</a> · <a href="reading-times.csv">Check test times</a></p>
  </details>
"""
