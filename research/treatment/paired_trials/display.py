"""Publish the complementary trial designs next to the original comparison ledger."""

import json
from collections import defaultdict
from html import escape as e
from pathlib import Path

from charts import read

BASE = Path(__file__).resolve().parent
STORY = json.loads((BASE / "story.json").read_text())


def rows(path):
    return read("paired_trials/" + path)


MEDS = {r["key"]: r for r in rows("medicines.csv")}
NEW = {k for k, r in MEDS.items() if int(r["matched"])}
FIRST = {k for k, r in MEDS.items() if int(r["first"])}
DIRECT = {k for k, r in MEDS.items() if int(r["population"])}
GAP = next(r for r in rows("coverage.csv") if r["group"] == "Too little data")
DETAILS = {r["trial"]: r for r in rows("arms.csv")}
RESULTS = defaultdict(list)
VALUES = defaultdict(dict)
for x in rows("pairs.csv"):
    if x["numeric"] == "1" or x["trial"] == "NCT01965756":
        RESULTS[x["key"]].append(x)
for x in rows("values.csv.gz"):
    VALUES[(x["trial"], x["position"], x["group"])][
        (x["class_index"], x["category_index"])
    ] = x


def text(x, y, s, size=18, w=500, color="#182b44", anchor="start"):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{w}">{e(str(s))}</text>'


def svg():
    s = STORY
    disease = s["study"]
    b = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 462 366" role="img" aria-labelledby="ttl desc" font-family="system-ui,sans-serif"><title id="ttl">{e(s["chartMain"])}</title><desc id="desc">{e(alt())}</desc><rect width="462" height="366" rx="14" fill="#eef5fb"/>'
    ]
    b.append(text(22, 36, s["chartMain"], 23, 700))
    b.append(text(22, 63, s["aux"], 16))
    if disease == "copd":
        local = rows("values.csv.gz")
        for i, (n, act, base) in enumerate(
            [("NCT00958919", "OG001", "OG000"), ("NCT01378520", "OG000", "OG001")]
        ):
            y = 99 + i * 116
            obs = {v["group"]: v for v in local if v["trial"] == n}
            b.append(text(22, y, s["line" + str(i + 1)], 18, 700))
            for j, g in enumerate((act, base)):
                z = y + 31 + j * 31
                value = obs[g]["value"]
                label = s["ab"[j] + str(i + 1)]
                if s["v" + str(i * 2 + j + 1)] != value:
                    raise ValueError("chart")
                b.append(text(22, z, label, 16, 550))
                b.append(
                    f'<rect x="153" y="{z - 13}" width="223" height="14" rx="2" fill="#d3e2ee"/><rect x="153" y="{z - 13}" width="{float(value) * 2.23:.2f}" height="14" rx="2" fill="{["#036197", "#536983"][j]}"/>'
                )
                b.append(text(437, z, value, 18, 700, anchor="end"))
        b.append(text(22, 326, s["foot"], 17, 700))
        b.append(
            text(22, 349, "Each bar starts at zero and ends on a 0–100 scale.", 15)
        )
    else:
        items = [
            r
            for r in rows("uncertainty.csv")
            if (disease == "osteo" and "add 0 to" in r["calculation"])
            or (disease == "alz" and r["measure"].startswith("Word list"))
        ]
        bound = 0.4 if disease == "osteo" else 2

        def scale(v):
            return round(231 + 201 * float(v) / bound, 2)

        b.append(
            '<path d="M231 112V144M231 208V240M231 267V273" stroke="#6c7e90" stroke-dasharray="4 5" stroke-width="2"/>'
        )
        if len(items) != 2:
            raise ValueError("chart")
        for i, item in enumerate(items):
            y = 103 + i * 96
            x = scale(item["difference"])
            lo = scale(item["low"])
            hi = scale(item["high"])
            if min(x, lo) < 26 or max(x, hi) > 436:
                raise ValueError("interval clipped")
            diff = float(item["difference"])
            value = f"{diff:+.2f}".replace("-", "−")
            b.append(text(25, y, s["line" + str(i + 1)], 18, 650))
            b.append(text(436, y, value, 19, 730, "#035789", "end"))
            b.append(
                f'<path d="M{lo} {y + 26}H{hi}M{lo} {y + 20}v12M{hi} {y + 20}v12" stroke="#09618a" stroke-width="3"/><circle cx="{x}" cy="{y + 26}" r="7" fill="#094771"/>'
            )
            low, high = (
                f"{float(item[u]):+.2f}".replace("-", "−") for u in ("low", "high")
            )
            b.append(text(25, y + 56, f"Approx. 95% interval    {low} to {high}", 17))
        for v in (-bound, 0, bound):
            label = f"{v:+g}".replace("-", "−") if v else "0"
            b.append(text(scale(v), 287, label, 15, 600, anchor="middle"))
        b.append(text(21, 317, "← Favors placebo", 16, 560))
        b.append(
            text(
                441,
                317,
                "Favors melatonin →" if disease == "osteo" else "Favors metformin →",
                16,
                560,
                anchor="end",
            )
        )
        b.append(
            text(
                231, 346, "Both ranges include no difference.", 18, 700, anchor="middle"
            )
        )
    return "".join(b) + "</svg>\n"


def alt():
    s = STORY
    return " ".join(
        [s["subject"] + ".", s["note"]]
        + [
            f"{s['line' + i]}. {s['a' + i]} {s['v' + j]}, {s['b' + i]} {s['v' + k]}."
            for i, j, k in [("1", "1", "2"), ("2", "3", "4")]
        ]
    )


def graphic():
    return f'<img src="trial-check.svg" width="462" height="366" style="height:auto;width:100%;max-width:32rem" alt="{e(alt())}">'


def take(key):
    return STORY["tip"].get(key, "")


def section(url):
    s = STORY
    link = url + "/blob/main/research/treatment/paired_trials/README.md"
    return f"""
  <details id="more-trials">
    <summary>Earlier search · What did crossover trials add?</summary>
    <p><strong>{e(s["lead"])}</strong> {e(s["why"])}</p>
    <p>{e(s["explain"])}</p>
    <figure style="margin:1.2rem 0">{graphic()}</figure>
    <p>{e(s["detail"])} <a href="trials.html">Read the trial results</a></p>
    <p>Before checking outcomes inside the tables, we found comparisons for {GAP["combined"]} of {GAP["n"]} medicines missing lab data, up from {GAP["earlier"]}. {e(s["countSentence"])}</p>
    <p><strong>What did the models add?</strong> {e(s["model"])}</p>
    <span id="humanfirst"></span><span id="humantarget"></span>
    <p><a href="#humanfirst">First comparisons across all conditions</a> · <a href="#humantarget">Additional trials in relevant patients</a> · <a href="{link}">Methods and limitations</a> · <a href="trial-coverage.csv" download>Medicine counts</a> · <a href="trial-groups.csv" download>All reviewed pairs</a></p>
  </details>
"""


def headline(base):
    s = STORY
    return f"""<section class="story" id="new"><div><h2>{e(s["subject"])}</h2><p>{e(s["explain"])}</p></div>
 <div class="plot" style="padding:0;background:transparent">{graphic()}</div>
 <div><p>{e(s["detail"])}</p><p><a href="#{s["k1"].lower()}">{e(s["m1"])}</a> · <a href="#{s["k2"].lower()}">{e(s["m2"])}</a> · <a href="{s["sourceLink"]}">Study report</a></p></div></section>
 <p class="lesson">{e(s["support"])} <a href="{base}/paired_trials/README.md">See the studies and uncertainty</a></p>
 <details><summary>What did we learn about the models?</summary><p>{e(s["model"])}</p>
 <p><a href="{base}/paired_trials/coverage.csv">Check all 33 lists</a></p></details>"""


def comparisons():
    return f"""<p>We checked 40,812 trials labeled as parallel studies and another 7,958 with other designs. Among {GAP["n"]} medicines missing lab data, we found comparisons for <strong>{GAP["combined"]}, up from {GAP["earlier"]}</strong>. {e(STORY["countSentence"])}</p>
 <p>These are counts of medicines with results. A comparison can show harm, no clear difference or benefit. It leaves the original lab question open.</p>"""


def reading(row):
    n = row["trial"]
    cond = e(DETAILS[n]["condition"].replace("|", ", "))
    url = f"https://clinicaltrials.gov/study/{n}?tab=results"
    label = {
        "CROSSOVER": "People switched treatments",
        "SINGLE_GROUP": "Check the actual groups below",
        "FACTORIAL": "Several treatments varied",
        "SEQUENTIAL": "Treatment by stage",
    }.get(row["model"], "See the study design")
    b = [
        f'<div class="record" data-posted="{n}"><p><strong>{cond}</strong> · <a href="{url}">{n}</a></p>'
    ]
    if n == "NCT01965756":
        return (
            "".join(b)
            + f'<p>The registry gives scores by treatment order. We kept these out of the group counts and used the <a href="{STORY["sourceLink"]}">published comparison</a>. All 20 people completed 16 weeks. We found no clear advantage on word lists or everyday function.</p></div>'
        )
    note = row["note"]
    if row["population"] == "COPD, smoking unconfirmed in eligibility":
        note += " The posted criteria did not confirm smoking exposure."
    b.append(f"<p>{label}. {e(note)}</p>")
    b.append(
        f'<p>{e(row["endpoint"])} <span class="kind">{e(row["stage"].title())} · {e(row["time"])}</span></p>'
    )
    for pair in row["matched"].split("|"):
        v, w = (VALUES[(n, row["position"], g)] for g in pair.split("-"))
        common = [a for a in v if a in w and "NA" not in (v[a]["value"], w[a]["value"])]
        t = common[0]
        stat = v[t]
        measure = {
            "MEAN": "Mean",
            "LEAST_SQUARES_MEAN": "Adjusted mean",
            "COUNT_OF_PARTICIPANTS": "Count",
            "NUMBER": "Value",
            "GEOMETRIC_MEAN": "Geometric mean",
            "MEDIAN": "Median",
        }[stat["estimate"]]
        b.append(
            f'<div class="resultline arms"><strong>{measure} · {e(stat["units"])}</strong><strong>{e(v[t]["group_title"])}</strong><strong>{e(w[t]["group_title"])}</strong></div>'
        )
        for a in common:
            x, y = v[a], w[a]
            title = (
                " · ".join(s for s in (x["class_title"], x["category"]) if s)
                or "Posted result"
            )
            b.append(
                f'<div class="resultline"><span>{e(title)}</span><span>{e(x["value"])}</span><span>{e(y["value"])}</span></div>'
            )
        b.append(
            f'<p class="fine">People in the full outcome, in order of the columns · {e(stat["participants"])} and {e(w[t]["participants"])}. A visit or subgroup may have fewer.</p>'
        )
    return "".join(b) + "</div>"


def extra(key):
    data = RESULTS.get(key, [])
    if not data:
        return ""
    records = "".join(
        reading(r)
        for r in sorted(
            data, key=lambda r: (r["population"] == "other population", r["trial"])
        )
    )
    return f"""<details class="wider extra"><summary>Additional trials · {len(data)}</summary>
 <p class="fine">These are group summaries. The same people can appear in both columns or several times. For the treatment difference, uncertainty and harms, check the linked analysis. The same drug can have different effects in different conditions.</p>{records}</details>"""
