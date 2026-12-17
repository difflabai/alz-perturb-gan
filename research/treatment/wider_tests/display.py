"""Show what a five-pick comparison can establish."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALT = "The first lab reading found three repeat signals in five choices, chemistry found one and the combined model found none."
TITLE = "Repeat signals in five choices"
ROWS = [
    ["First lab reading", 3],
    ["Chemical structure", 1],
    ["ParticleGAN and CellGemma", 0],
]
NOTE = "Seven of 1,086 passed twice in the lab."


def table(name):
    with (HERE / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    data = {
        r["rule"]: r
        for r in table("results.csv")
        if r["pool"] == "near" and r["fraction"] == "1"
    }
    data["First reading"] = next(
        r
        for r in table("first.csv")
        if r["pool"] == "near"
        and r["direction"] == "A first"
        and r["rule"] == "First reading"
    )
    cost = next(
        r
        for r in table("first_cost.csv")
        if r["pool"] == "near" and r["direction"] == "A first"
    )
    if [
        int(cost[k]) for k in ["second_tests", "later_pass_total", "later_known_missed"]
    ] != [43, 20, 14]:
        raise ValueError("Changed later group")
    for m, (_, n) in zip(
        ["First reading", "Chemistry", "Combined with ParticleGAN"], ROWS, strict=True
    ):
        if (
            int(data[m]["hits"]) != n
            or int(data[m]["n"]) != 1086
            or int(data[m]["hits_total"]) != 7
        ):
            raise ValueError("Changed results")


def svg():
    verify()
    blocks = []
    for i, (label, n) in enumerate(ROWS):
        y = 103 + 68 * i
        bars = "".join(
            f'<rect x="{u * 76}" y="12" width="70" height="13" rx="3" fill="{("#106255" if u < n else "#dce7e6")}"/>'
            for u in range(5)
        )
        blocks.append(
            f'<g transform="translate(24,{y})"><text font-size="17" font-weight="600">{label}</text><text x="374" text-anchor="end" font-size="20" font-weight="700">{n} / 5</text>{bars}</g>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 428 294" width="428" height="294" role="img" aria-labelledby="title desc">
<title id="title">{TITLE}</title>
<desc id="desc">{ALT}</desc>
<rect width="428" height="294" fill="#f4f8f7" rx="15"/>
<g font-family="Arial, sans-serif" fill="#163438">
<text x="23" y="35" font-weight="700" font-size="22">{TITLE}</text>
<text x="23" y="62" fill="#40575e" font-size="16">{NOTE}</text>
{"".join(blocks)}
</g></svg>
"""


def section(url):
    repo = url + "/blob/main/research/treatment/wider_tests/"
    return f"""
  <details id="wider-tests">
    <summary>Which neuron signals repeated?</summary>
    <p><strong>With five choices, the first lab reading found three repeat signals.</strong> Chemistry found one. The model using ParticleGAN and CellGemma found none. We don’t have a new treatment for memory loss.</p>
    <p>We compared 1,086 compounds. A signal meant less of a modified form of tau relative to total tau, with a measure of cell energy above our minimum. The first-reading rule needs one lab test per compound before making a list.</p>
    <figure style="margin:1rem 0"><a href="wider-tests.svg"><img src="wider-tests.svg" alt="{ALT}" width="428" height="294" style="height:auto;width:100%;max-width:31rem"></a><figcaption>Two of the first reading’s five choices also passed a later pair of tests. One fell short. Two had no later result.</figcaption></figure>
    <p><strong>What would we miss?</strong> If we repeated only the 43 initial positives, we would miss 14 of the 20 later positives we know about. The study selected which drugs to test again. We need results for drugs the first reading would have ruled out.</p>
    <p><a href="{repo}README.md">What we checked</a> · <a href="{repo}outcomes.csv">Each compound</a> · <a href="wider-tests.csv">Download the comparison</a> · <a href="{repo}REPLAY.md">Reproduce the results</a></p>
  </details>
"""
