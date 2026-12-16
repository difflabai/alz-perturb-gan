"""Readable follow-up summary. Build using only aggregate tables."""

from __future__ import annotations

import csv
import json
from html import escape as e
from pathlib import Path

from treatment.survey_exams.publish import STYLE

HERE = Path(__file__).resolve().parent
C = json.loads((HERE / "copy.json").read_text())
D = json.loads((HERE / "design.json").read_text())
REASONS = {
    "few users": "Fewer than 100 people in one group at the start",
    "few people": "Too few people completed follow-up",
    "few outcomes": "Fewer than ten people with or without a reported problem in one group",
    "few clusters": "Too few sampling locations",
    "little overlap": "Too few comparable participants",
    "groups differ": "The groups still differed after adjustment",
}


def read(name):
    with (HERE / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def panels():
    rows = read("results")
    included = sorted(
        [r for r in rows if r["decision"] == "comparable"],
        key=lambda r: (r["primary"] != "1", r["second"], r["first"]),
    )
    skipped = [r for r in rows if r["decision"] in REASONS]
    assert len(skipped) + len(included) == len(rows)
    assert included[0]["first"] == D["primary"] and all(
        r["follow"] == "0" for r in included
    )
    return included, skipped


def section():
    return f"""  <details id="follow-up">
    <summary>{e(C["title"])}</summary>
    <p><strong>{e(C["headline"])}</strong> {e(C["lead"])}</p>
    <p>{e(C["next"])}</p>
    <p><a href="follow.html">See who we followed and what happened</a> · <a href="exams.html">What we saw at a single visit</a></p>
  </details>"""


def signed(x):
    number = round(float(x), 1)
    return f"{number:+.1f}".replace("-", "−") if number else "0.0"


def mark(r):
    low, point, high = [
        50 + 50 * float(r[k]) / C["span"] for k in ["low", "difference", "high"]
    ]
    if not 0 < low <= point <= high < 100:
        raise ValueError("Update chart bounds")
    name, other = r["first"], r["second"]
    note = "<span>First question</span>" if r["primary"] == "1" else ""
    return f"""<li id="{name}" class="row">
    <div class="drug">{note}<b>{name.capitalize()}</b> vs {other}
    <small>{r["first_n"]} vs {r["second_n"]} people</small></div>
    <div class="plot" aria-hidden="true"><div style="left:{low:.4f}%;width:{high - low:.4f}%" class="bar"></div><i style="left:{point:.4f}%"></i></div>
    <div class="number"><b>{signed(r["difference"])} points</b>
    <small><span class="sr">95% interval </span>{signed(r["low"])} to {signed(r["high"])}</small></div></li>"""


def bars(r):
    values = [float(r[k + "_pct"]) for k in ("first", "second")]
    end = max(values)
    limit = next(x for x in [5, 10, 20, 30, 50, 100] if x >= end)
    rows = []
    for name, x in zip([r["first"], r["second"]], values):
        rows.append(
            f'<div class="item"><div>{name.capitalize()}</div><div class="scale"><div style="width:{100 * x / limit:.3f}%"></div></div><b>{x:.1f}%</b></div>'
        )
    return f"""<figure class="summary"><figcaption><h2>{C["question"]}</h2><p>Share of people in each group after adjusting for measured differences. Both bars run from 0% to {limit}%.</p></figcaption>{"".join(rows)}</figure>"""


EXTRA = """
.item{display:grid;grid-template-columns:9.5rem 1fr 4.4rem;align-items:center;padding:.55rem 0;gap:.75rem}
.item b{text-align:right;font-variant-numeric:tabular-nums}
.scale{height:1.25rem;background:#e5ebf4}
.scale div{height:100%;background:#145c90}
.item+.item .scale div{background:#536782}
@media(max-width:540px){.item{grid-template-columns:1fr auto;gap:.3rem}.scale{grid-column:1/-1;grid-row:2}.axis>div:nth-child(2){font-size:.75rem}}
"""


def page(url):
    good, bad = panels()
    n = len(good) + len(bad)
    reasons = []
    for reason, msg in REASONS.items():
        items = [
            f'<li id="{r["first"]}"><b>{r["first"].capitalize()}</b> vs {r["second"]}</li>'
            for r in bad
            if r["decision"] == reason
        ]
        if items:
            reasons.append(f"<h3>{msg}</h3><ul>{''.join(items)}</ul>")
    title = (
        "How big was the difference?"
        if len(good) == 1
        else f"How big were the differences in all {len(good)} pairs?"
    )
    src = url + "/blob/main/research/treatment/daily_function"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{D["label"]} · DiffLab</title><link rel="icon" href="brand/favicon-32.png">
<link rel="stylesheet" href="brand/tokens.css"><link rel="stylesheet" href="brand/fonts.css">
<style>{STYLE}{EXTRA}</style></head>
<body><header><div class="wrap"><nav><a href="index.html#medicines">← {C["name"]} report</a><a href="exams.html">Earlier exam results</a></nav>
<h1>{C["headline"]}</h1><p>{C["lead"]}</p></div></header><main class="wrap">
<div class="intro"><div><strong>Who took part?</strong><p>{C["before"]}</p></div>
<p class="note"><strong>Why we’re cautious</strong><br>{C["caution"]} We can’t tell whether a medicine caused a difference.</p></div>
{bars(good[0])}
<h2>What else did we check?</h2><p>{C["test"]}</p><p>{C["sensitivity"]}</p><p><strong>{C["next"]}</strong></p>
<figure><figcaption><h2>{title}</h2><p>The dot is the first group’s percentage minus the second’s. The line shows a 95% interval. When it crosses zero, the data also fit no difference. These intervals describe one comparison at a time.</p></figcaption>
<div class="row axis" aria-hidden="true"><div>First group vs second</div><div><span>← {C["left"]}</span><b style="position:absolute;left:50%;transform:translateX(-50%)">0</b><span>{C["right"]} →</span></div><div>Percentage points</div></div>
<ul>{"".join(mark(r) for r in good)}</ul></figure>
<details id="omitted"><summary>Why we left out {len(bad)} of {n} comparisons</summary>
<p>Here is the first check each pair missed. Too little information can’t tell us which drug is better.</p>{"".join(reasons)}</details>
<details id="method"><summary>How did we choose what to follow up?</summary>
<p>We used 16 groups in a US household survey that started from 2008 through 2023. Each person counted once per comparison. We used an early prescription purchase to define each group. We don’t know whether people took the medicine as prescribed, changed drugs or stopped.</p>
<p>We gave more weight to people who were alike on measured factors. Differences in why the drugs were prescribed and who remained in the study could still matter.</p>
<p>We allowed for all {n} planned comparisons, including pairs we couldn’t assess. We also required a consistent direction across periods, a second measure and a check on longer use. No comparison passed all those checks. These findings give no reason to start, stop or switch a medicine.</p>
</details>
<footer><p><a href="{src}/README.md">Research notes</a> · <a href="{src}/PLAN.md">Plan</a> · <a href="{src}/sources.csv">Survey files</a> · <a href="follow.csv" download>All comparisons (CSV)</a></p><a href="index.html#medicines">Look up a medicine</a></footer></main></body></html>"""
