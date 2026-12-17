"""Display the treatment funnel with the exact matched denominators."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALT = "11 drugs with a matched comparison. 3 repeated at one or more levels, 0 at both selected levels and zero passed the growth check as well."
CASE = "CHEMBL2216870"


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def counts():
    (main,) = [
        r
        for r in rows("coverage.csv")
        if r["panel"] == "Within blood estimate" and r["mode"] == "Main"
    ]
    select = rows("selected.csv")
    vals = [
        int(main["drugs"]),
        int(main["drugs_with_two"]),
        sum(r["repeated"] == "True" for r in select),
        sum(r["growth_clear"] == "True" for r in select),
    ]
    if (
        vals != [11, 3, 0, 0]
        or int(main["solvent_signal_sets"])
        or sum(r["matched"] == "True" for r in select) != 9
    ):
        raise ValueError("Check the matched comparison")
    return vals


def svg():
    vals = counts()
    labels = [
        "Drugs we could compare",
        "Repeated at any level",
        "Repeated at both levels",
        "Also passed the growth check",
    ]
    blocks = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="428" height="294" viewBox="0 0 428 294" role="img" aria-labelledby="t d">',
        '<title id="t">Did the signal repeat?</title><desc id="d">' + ALT + "</desc>",
        '<rect width="428" height="294" rx="14" fill="#f6f7f2"/>',
        '<g font-family="system-ui,sans-serif" font-size="17" fill="#193735">',
        '<text x="18" y="31" font-size="21" font-weight="700">Did the signal repeat?</text>',
        '<text x="18" y="58">Levels within our blood estimates</text>',
    ]
    for j, (val, label) in enumerate(zip(vals, labels, strict=True)):
        y = 80 + 47 * j
        bg = "#dcebe5" if val else "#e6e9e5"
        blocks.extend(
            [
                f'<rect x="14" y="{y - 7}" width="400" height="40" fill="{bg}" rx="7"/>',
                f'<text x="25" y="{y + 19}">{label}</text>',
                f'<text x="399" y="{y + 20}" font-size="21" font-weight="700" text-anchor="end">{val}</text>',
            ]
        )
    blocks.append(
        '<text x="18" y="278" font-size="15">Both levels could be checked for 9 drugs.</text></g></svg>'
    )
    return "\n".join(blocks) + "\n"


def note(key):
    if key != CASE:
        return ""
    return '<span class="human-note"><a href="#solvent-repeats">Idelalisib repeated at the lower level. None of three plates in the same cell group passed at the higher level.</a></span>'


def section(url):
    repo = url + "/blob/main/research/treatment/solvent_repeats/"
    return f"""
  <details id="solvent-repeats">
    <summary>Did the change repeat without a drug?</summary>
    <p><strong>We found no repeats in the matching drug-free samples at these levels.</strong> We followed the same position across lab plates. We also checked positions on those plates where the cells got only the liquid used to carry the drug.</p>
    <figure style="margin:1rem 0"><a href="solvent-repeats.svg"><img src="solvent-repeats.svg" alt="{ALT}" width="428" height="294" style="height:auto;width:100%;max-width:31rem"></a><figcaption>A repeat needs two positives on different plates at the same level in the same cell group. A missing level leaves the comparison open.</figcaption></figure>
    <p>Idelalisib stood out on two of three plates at the lower level. None of the 22 drug-free positions did that. All three plates at the higher level missed in the same cell group.</p>
    <p>Belinostat repeated in different cells at each level. Lamotrigine repeated only at the higher level. None of these tests measured memory or daily function.</p>
    <p>At the higher lab benchmark, some drug-free samples did repeat. A few plates with very few drug-free positions made the difference. We report that comparison separately.</p>
    <p><a href="solvent-repeats.csv">Compare the 11 drugs</a> · <a href="{repo}README.md">How we checked</a> · <a href="{repo}single.csv">Every first positive</a></p>
  </details>
"""
