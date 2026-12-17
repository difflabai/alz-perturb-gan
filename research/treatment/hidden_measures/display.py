"""Show exact study comparisons beside their uncertainty and limitations."""

import csv
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def obj(name):
    return json.loads((HERE / name).read_text())


STORY = obj("story.json")
MEDS = {r["key"]: r for r in table("medicines.csv")}
DIRECT = {k for k, r in MEDS.items() if int(r["direct"])}
WIDE = {k for k, r in MEDS.items() if int(r["broader"])}
NEW = {k for k, r in MEDS.items() if int(r["first_direct"])}
ITEM = {k for k, r in MEDS.items() if int(r["first_domain_only"])}
GAP = table("coverage.csv")[1]
STUDIES = {}
for r in table("studies.csv"):
    STUDIES.setdefault(r["key"], []).append(r)
if set(STUDIES) != WIDE or not DIRECT <= WIDE or NEW & ITEM:
    raise ValueError("comparison groups")
if int(GAP["after"]) != sum(
    bool(int(x["after"])) and x["lab"] == "Too little data" for x in MEDS.values()
):
    raise ValueError("prior records changed")
(FOCUS,) = [
    x
    for x in table("intervals.csv")
    if x["trial"] == STORY["trial"] and int(x["idx"]) == STORY["idx"]
]


def signed(x):
    return f"{float(x):+.{STORY['places']}f}".replace("-", "−")


POINT, LO, HI = (signed(FOCUS[x]) for x in ("difference", "low95", "high95"))
DESC = f"{STORY['chart']}. {STORY['measure']}. Difference {POINT} {STORY['unit']}. Approximate 95% confidence interval {LO} to {HI}. This includes no difference."
H = 330


def svg():
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="460" height="{H}" viewBox="0 0 460 {H}" role="img" aria-labelledby="title desc"><title id="title">{escape(STORY["chart"])}</title><desc id="desc">{escape(DESC)}</desc><rect width="460" height="{H}" rx="12" fill="#f2f6f9"/><g font-family="Arial, sans-serif" fill="#142e46">'
    ]

    def text(x, y, s, size=18, bold=400, color="#142e46", end="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{end}" fill="{color}" font-size="{size}" font-weight="{bold}">{escape(s)}</text>'
        )

    def line(x, y, x2, y2, width=2, color="#5b7187"):
        out.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    text(18, 36, STORY["chart"], 24, 700)
    text(18, 64, STORY["subtitle"], 19)
    text(18, 100, STORY["measure"], 21, 700)
    l, a, b = (
        230 + float(FOCUS[x]) * 186 / STORY["limit"]
        for x in ("low95", "difference", "high95")
    )
    if not 32 < l < a < b < 428 or not l < 230 < b:
        raise ValueError("interval")
    line(22, 170, 438, 170, 2, "#b2c0cc")
    line(230, 126, 230, 191)
    line(l, 170, b, 170, 6, "#35758b")
    for x, s in [(l, LO), (b, HI)]:
        line(x, 160, x, 180, 3, "#35758b")
        text(x, 145, s, 19, 600, end="middle")
    out.append(
        f'<circle cx="{a}" cy="170" r="9" fill="#142e46" stroke="#fff" stroke-width="2"/>'
    )
    text(20, 213, STORY["left"], 18)
    text(230, 213, "0", 19, 700, end="middle")
    text(440, 213, STORY["right"], 18, end="end")
    text(18, 255, "Difference", 20)
    text(440, 255, POINT + " " + STORY["unit"], 22, 700, end="end")
    text(18, 286, "The 95% confidence interval", 19)
    text(18, 312, "includes no difference.", 21, 700)
    return "".join(out) + "</g></svg>\n"


def note(key):
    if key not in WIDE:
        return ""
    what = (
        "First trial comparison"
        if key in NEW
        else "First result on a narrower measure"
        if key in ITEM
        else "More trial details"
    )
    return f'<span class="human-note"><a href="trials.html#{key.lower()}">{what} for {escape(MEDS[key]["name"])}</a> · <a href="#recovered-trials">About these results</a></span>'


def extra(key):
    if key not in WIDE:
        return ""
    block = []
    for x in STUDIES[key]:
        e = escape
        label = "Main count" if x["level"] == "direct measure" else "Separate count"
        if x["model"] == "CROSSOVER":
            label += " · groups switch treatments"
        detail = " · ".join(e(x[k]) for k in ("title", "label", "time") if x[k])
        lines = "".join(
            f"<p><strong>{e(x[arm])}</strong> · {e(x[side + '_value'])} {e(x['unit'])} (n = {e(x[side + '_n'])})</p>"
            for arm, side in (("with_label", "drug"), ("comparison", "control"))
        )
        block.append(f"""<div class="record"><p><a href="{e(x["link"])}">{x["trial"]}</a> · {e(x["condition"].replace("|", " / "))}</p>
        <p>{detail}</p>{lines}
        <p class="fine">{label} · {e(x["estimate"].replace("_", " ").lower())} · {e(x["kind"].replace("_", " ").lower())} outcome {x["idx"]}</p></div>""")
    return f"""<details class="wider"><summary>Inside the results tables ({len(block)})</summary>
    <p>One result per study. Check the treatment groups and condition first. Some groups include the same people. Counts may apply to the table as a whole. See each trial for missing observations and adjusted effects.</p>
    {"".join(block)}</details>"""


def section(url):
    tags = [
        ("all", "All recovered results", WIDE),
        ("new", "First comparisons", NEW),
        ("item", "First result only in the separate count", ITEM),
    ]
    marks = "".join(f'<span id="hidden{a}"></span>' for a, _, keys in tags if keys)
    links = " · ".join(
        f'<a href="#hidden{a}">{label} ({len(keys)})</a>'
        for a, label, keys in tags
        if keys
    )
    source = (
        f' <a href="{STORY["source"]}">Larger trial</a>' if STORY.get("source") else ""
    )
    return f"""
  <details id="recovered-trials">
    <summary>{escape(STORY["question"])}</summary>
    <p><strong>{escape(STORY["lead"])}</strong> {escape(STORY["intro"])}</p>
    <p>{escape(STORY["finding"])}</p>
    <figure style="margin:1.1rem 0"><a href="recovered.svg"><img src="recovered.svg" width="460" height="{H}" alt="{escape(DESC)}" style="height:auto;width:100%;max-width:32rem"></a><figcaption>The dot shows the difference between groups. The line shows our approximate range of uncertainty. <a href="https://clinicaltrials.gov/study/{STORY["trial"]}?tab=results">Study results</a> · <a href="recovered-ranges.csv">Chart data</a></figcaption></figure>
    <p>{escape(STORY["extra"])}{source}</p>
    <p>We looked inside trial tables for results missing from the headings. Both full ParticleGAN searches gained the same number of comparisons as their versions using measured data. A trial in another condition can’t settle our treatment question.</p>
    {marks}
    <p>Across the entire medicine list · {links}</p>
    <p><a href="trials.html#find">Check the trial groups</a> · <a href="{url}/blob/main/research/treatment/hidden_measures/README.md">Read the evidence</a> · <a href="recovered-studies.csv">Results</a> · <a href="recovered-medicines.csv">All medicines</a> · <a href="recovered-lists.csv">Compare the searches</a></p>
  </details>
"""
