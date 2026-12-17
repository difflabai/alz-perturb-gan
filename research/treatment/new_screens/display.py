"""Show what four other cell screens can tell us about the open cases."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALT = "Of 183 medicines with too little data, 55 had new readings in other cells, 24 had a level inside our blood estimate, 14 had two in one screen and none repeated the change at both."
CASE = "CHEMBL84"


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def counts():
    group = [row for row in rows("lookup.csv") if row["missing_before"] == "True"]
    n = sum(
        row["result"] == "Too little data"
        for row in rows("../parent_levels/current.csv")
    )
    vals = [
        n,
        len(group),
        sum(int(row["levels_in_blood_range"]) > 0 for row in group),
        sum(row["two_levels_in_one_screen"] == "True" for row in group),
    ]
    totals = [
        row
        for row in rows("flow.csv")
        if row["group"] == "missing"
        and row["rule"] == "lower"
        and row["panel"] in ("U2", "HEP", "T", "MCF")
    ]
    vals.append(sum(int(row["pass_direct"]) for row in totals))
    if len(totals) != 4 or vals != [183, 55, 24, 14, 0]:
        raise ValueError("Check the external screen results")
    return vals


def svg():
    vals = counts()
    labels = [
        "Needed more data",
        "Had a test in other cells",
        "Had a level in range",
        "Had two levels in one study",
        "Passed at both levels",
    ]
    blocks = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="428" height="328" viewBox="0 0 428 328" role="img" aria-labelledby="t d">',
        '<title id="t">How many gaps could we check?</title><desc id="d">'
        + ALT
        + "</desc>",
        '<rect width="428" height="328" rx="14" fill="#f4f7f5"/>',
        '<g font-family="system-ui,sans-serif" font-size="18" fill="#183638">',
        '<text x="18" y="32" font-size="22" font-weight="700">How far did the extra tests get?</text>',
        '<text x="18" y="60" font-size="17">Each number counts medicines.</text>',
    ]
    for j, (val, label) in enumerate(zip(vals, labels, strict=True)):
        y = 78 + 46 * j
        bg = ["#e2eae9", "#d6ebe6", "#cde7df", "#bce0d3", "#f6e5cd"][j]
        blocks.extend(
            [
                f'<rect x="14" y="{y}" width="400" height="40" fill="{bg}" rx="7"/>',
                f'<text x="25" y="{y + 26}">{label}</text>',
                f'<text x="399" y="{y + 27}" font-size="22" font-weight="700" text-anchor="end">{val}</text>',
            ]
        )
    blocks.append(
        '<text x="18" y="319" font-size="16">In range means within our blood estimate.</text></g></svg>'
    )
    return "\n".join(blocks) + "\n"


def note(key):
    if key != CASE:
        return ""
    return '<span class="human-note"><a href="#new-screens">Topotecan repeated only far above our blood estimates.</a></span>'


def section(url):
    repo = url + "/blob/main/research/treatment/new_screens/"
    return f"""
  <details id="new-screens">
    <summary>Could four other studies fill the gaps?</summary>
    <p><strong>We found two lab levels for 14 more medicines in other cells.</strong> None repeated the change at both levels within our blood estimates. We still need the nerve cell tests.</p>
    <figure style="margin:1rem 0"><a href="new-screens.svg"><img src="new-screens.svg" alt="{ALT}" width="428" height="328" style="height:auto;width:100%;max-width:31rem"></a><figcaption>These studies used liver, bone cancer or breast cancer cells. We looked for gene activity to shift away from the Alzheimer’s pattern at two levels of the same drug.</figcaption></figure>
    <p>Bezafibrate, caffeine, erythromycin, fluconazole and propofol had two exact matches in both cell types. All five missed. No nerve cell result could be filled in from these tests.</p>
    <p><strong>Across the full list, 7 medicines had two matching levels in both the liver and bone studies.</strong> None passed in both. Different cells can respond differently. We still need the original nerve cell tests.</p>
    <p>Topotecan stood out twice in liver cells. Even the lower level was about ten times our highest blood estimate. Cell growth dropped sharply in other tests at the same levels.</p>
    <p><a href="new-screens.csv">See all 57 medicines</a> · <a href="{repo}README.md">What we learned</a> · <a href="{repo}methods.csv">Compare 33 rankings</a></p>
  </details>
"""
