"""Publish the estimates and all withheld pairs with no client-side calculation."""

import csv
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
D = json.loads((ROOT / "design.json").read_text())
C = json.loads((ROOT / "copy.json").read_text())


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def data():
    result = read("results")
    eligible = [r for r in result if r["decision"] == "comparable"]
    skip = [r for r in result if r["decision"] != "comparable"]
    eligible.sort(
        key=lambda r: (
            r["first"] != C["lead"],
            r["primary"] != "1",
            r["second"],
            r["first"],
        )
    )
    assert sum(r["follow"] == "1" for r in eligible) == int(D["study"] == "alz")
    assert eligible[0]["first"] == C["lead"]
    return eligible, skip


def section():
    good, bad = data()
    return f"""  <details id="exams">
    <summary>{escape(C["title"])}</summary>
    <p><strong>{escape(C["headline"])}</strong> {escape(C["take"])}</p>
    <p>{escape(C["sub"])} We can’t tell whether a medicine changed the outcome.</p>
    <p><a href="follow.html">What we learned when we followed people over time</a></p>
    <p><a href="exams.html">See {len(good)} comparisons and why we left out {len(bad)} others</a></p>
  </details>"""


def value(x):
    s = f"{float(x):+.{C['digits']}f}"
    return s.replace("-", "−") if float(s) != 0 else s[1:]


def position(x):
    p = 50 + float(x) * 50 / C["span"]
    if not 0 < p < 100:
        raise ValueError("Change chart limits")
    return p


def draw(r):
    name, other = r["first"], r["second"]
    lo, point, hi = [position(r[k]) for k in ["low", "difference", "high"]]
    delta = value(r["difference"])
    interval = value(r["low"]) + " to " + value(r["high"])
    marker = (
        "Repeat this comparison"
        if r["follow"] == "1"
        else ("First question" if r["primary"] == "1" else "")
    )
    flag = f"<span>{marker}</span>" if marker else ""
    return f"""<li id="{name}" class="row">
    <div class="drug"><div>{flag}</div><b>{name.capitalize()}</b> vs {other}
    <small>{r["first_n"]} vs {r["second_n"]} people</small></div>
    <div class="plot" aria-hidden="true"><div style="left:{lo:.4f}%;width:{hi - lo:.4f}%" class="bar"></div><i style="left:{point:.4f}%"></i></div>
    <div class="number"><b>{delta} {C["unit"]}</b><small><span class="sr">95% interval </span>{interval}</small></div></li>"""


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f7f9fb;color:#1b2b43;font:1.04rem/1.5 var(--dl-font-family-sans,system-ui,sans-serif)}
a{color:#0a5694;text-underline-offset:.18em}a:focus-visible,summary:focus-visible{outline:3px solid #bc6a00;outline-offset:4px}
.wrap{max-width:70rem;margin:auto;padding:0 clamp(1rem,4vw,2.8rem)}
header{background:#1a2b44;color:#fff;margin:0 0 2rem;padding:1.2rem 0 1.8rem}
nav{display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;font-size:.98rem}
nav a{color:#fff}h1,h2,h3{font-family:var(--dl-font-family-display,system-ui);line-height:1.13;text-wrap:balance}
h1{font-size:clamp(1.8rem,4.6vw,3.3rem);max-width:29ch;margin:1.6rem 0 .7rem;letter-spacing:-.024em}
header p{font-size:1.15rem;color:#e4eef8;margin:.6rem 0;max-width:64ch}
h2{font-size:clamp(1.38rem,3vw,1.96rem);margin:1.4rem 0 .6rem}
p{max-width:72ch;margin:.65rem 0}
.intro{display:grid;grid-template-columns:1.28fr 1fr;gap:2.1rem;align-items:start}
.note{border-left:4px solid #b9710c;background:#fff3d7;padding:.85rem 1rem}
figure{margin:1.5rem 0;background:white;border:1px solid #c9d5df;border-radius:.6rem;padding:.8rem 1.2rem}
figcaption h2{margin:.5rem 0}figcaption p{font-size:.99rem;color:#455a72}
ul{list-style:none;margin:0;padding:0}
.row{display:grid;grid-template-columns:1fr 1.34fr .64fr;gap:1rem;align-items:center;border-top:1px solid #dbe3eb;padding:.8rem 0}
.axis{padding:.5rem 0;font-size:.85rem;color:#42526a;border-top:none}
.axis>div:nth-child(2){position:relative;display:flex;justify-content:space-between;text-align:center;gap:.4rem}
.number{text-align:right;font-variant-numeric:tabular-nums}
small{display:block;font-size:.88rem;color:#465a73}
.drug span{display:block;font-size:.82rem;font-weight:700;color:#845108}
.plot{position:relative;height:2.35rem;background:linear-gradient(to right,#f5f8fb 49.85%,#637589 49.85% 50.15%,#f5f8fb 50.15%)}
.bar,i{position:absolute;top:50%;background:#145c90}
.bar{height:3px;transform:translateY(-50%)}
i{width:.88rem;height:.88rem;border-radius:50%;transform:translate(-50%,-50%);box-shadow:0 0 0 2px #fff}
details{border-top:1px solid #c0cddc;padding:.9rem 0}
summary{font-weight:650;cursor:pointer;color:#124e7d}
#omitted li{display:inline-block;font-size:.93rem;margin:0 .65rem .45rem 0}
#omitted h3{font-size:1.04rem;margin-bottom:.6rem}
footer{padding:1.2rem 0 3.5rem;color:#425269;border-top:1px solid #c0cddc;margin-top:1rem;font-size:.96rem}
.sr{position:absolute;overflow:hidden;width:1px;height:1px;clip-path:inset(50%)}
:target{scroll-margin:1rem;background:#fff6df}
@media(max-width:850px){.intro{display:block}figure{padding:1rem}
.row{grid-template-columns:1fr auto;gap:.65rem}.plot,.axis>div:nth-child(2){grid-column:1/-1;grid-row:2}
.axis>div:first-child,.axis>div:last-child{display:none}.number,.drug{font-size:.95rem}small{font-size:.82rem}}
@media(max-width:490px){body{font-size:1rem}header p{font-size:1.05rem}figure{padding:.8rem}.row{display:block}
.axis>div:nth-child(2){font-size:.78rem}.number{display:flex;align-items:baseline;justify-content:space-between;gap:.4rem;text-align:left;flex-wrap:wrap}
.plot{height:1.75rem;margin:.6rem 0}nav{font-size:.92rem;gap:.5rem}.drug{font-size:1rem}}
@media print{.row{break-inside:avoid}header{color:black;background:white}header p{color:black}nav{display:none}*{print-color-adjust:exact}}
"""


def page(url):
    good, bad = data()
    d = D["study"]
    labels = {
        "few users": "Fewer than 50 users in one group",
        "few exams": "Fewer than 40 usable exams in one group",
        "few clusters": "Too few survey locations",
        "little overlap": "Too few similar people after weighting",
        "groups differ": "Groups still differed after weighting",
    }
    stops = []
    for reason, msg in labels.items():
        items = [
            f'<li id="{r["first"]}"><b>{r["first"].capitalize()}</b> vs {r["second"]}</li>'
            for r in bad
            if r["decision"] == reason
        ]
        if items:
            stops.append(f"<h3>{msg}</h3><ul>{''.join(items)}</ul>")
    assert sum(block.count("<li ") for block in stops) == len(bad)
    special = (
        ""
        if d != "alz"
        else """<p>The survey brought this pair to our attention. Pantoprazole missed both of ParticleGAN’s top ten lists in our first drug screen. A <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC10527011/">study following older adults</a> grouped medicines like these together and found no clear link to memory decline or dementia. It didn’t answer our question about these two drugs.</p>"""
    )
    study = url + "/blob/main/research/treatment/survey_exams"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{C["label"]} and medicines · DiffLab</title>
<link rel="icon" href="brand/favicon-32.png"><link rel="stylesheet" href="brand/tokens.css">
<link rel="stylesheet" href="brand/fonts.css"><style>{STYLE}</style></head>
<body><header><div class="wrap"><nav><a href="index.html#medicines">← {D["name"]} report</a><a href="trials.html">Randomized trials</a></nav>
<h1>{C["headline"]}</h1><p>{C["take"]}</p></div></header>
<main class="wrap"><div class="intro"><div><strong>Who took part?</strong><p>{C["info"]}</p><p>{C["sub"]}</p></div>
<p class="note"><strong>What we can learn</strong><br>We compared people already taking different medicines at one visit. We can’t tell whether a drug changed their health. These results give no reason to start, stop or switch a medicine.</p></div>
<figure><figcaption><h2>{C["chart"]}</h2>
<p>Each dot is the difference between the two groups after adjustment. The line shows a 95% interval. If the line crosses zero, the data fit no difference too. We subtract the second group’s average from the first.</p></figcaption>
<div class="row axis" aria-hidden="true"><div>First group vs second</div><div><span>← {C["left"]}</span><b style="position:absolute;left:50%;transform:translateX(-50%)">0</b><span>{C["right"]} →</span></div><div>Difference</div></div>
<ul>{"".join(draw(r) for r in good)}</ul>
</figure>
<h2>What happened next?</h2><p><a href="follow.html">The memory lead weakened when we followed people over time.</a></p>
<h2>What can this survey tell us?</h2><p>{C["end"]}</p><p><strong>{C["next"]}</strong></p>{special}
<details id="omitted"><summary>Why we left out {len(bad)} of {len(good) + len(bad)} comparisons</summary>
<p>We only report the first reason each pair failed our checks. A missing comparison says nothing about which medicine is better.</p>{"".join(stops)}</details>
<details id="method"><summary>How we compared people</summary>
<p>We used US health exam surveys. People reported a prescription in the last month and at least 180 days of use. We compared medicines used for similar reasons. We rarely know why an individual took one.</p>
<p>We gave more weight to people with similar ages, health histories and other measured characteristics. Some people appear in more than one comparison. Access to care, other illnesses and who stayed on treatment could still explain a difference.</p>
<p>The intervals describe each comparison separately. For follow-up we allowed for all {len(good) + len(bad)} planned comparisons and required the direction to hold across survey periods, at least a year of use, another measure and assumptions about missing results. {C["flag"]}</p>
<p>These exams can’t replace the gene and cell tests in our drug search. The lab counts stay the same.</p></details>
<footer><p><a href="{study}/README.md">Research notes</a> · <a href="{study}/PLAN.md">Plan</a> · <a href="{study}/sources.csv">CDC survey files</a> · <a href="exams.csv" download>All comparisons (CSV)</a></p>
<a href="index.html#medicines">Look up a medicine</a></footer></main></body></html>
"""
