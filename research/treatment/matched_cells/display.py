"""Summarize the hidden comparison without counting duplicate growth readings."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALT = "Of 17 medicines, 0 passed the gene check, 6 had two growth readings without a nearby warning and none passed both."
COUNTS = (17, 0, 6, 0)


def verify():
    with (HERE / "outcomes.csv").open(encoding="utf8", newline="") as stream:
        t = list(csv.DictReader(stream))
    n, first, second, both = COUNTS
    genes = {r["key"] for r in t if r["pass_direct"] == "True"}
    growth = {r["key"] for r in t if r["extra_clear"] == "True"}
    if (
        len(t) != n
        or len({r["key"] for r in t}) != n
        or len(genes) != first
        or len(growth) != second
        or len(genes & growth) != both
    ):
        raise ValueError("Changed matched results")
    if sum(int(r["reused_clear"] == "True") for r in t) != 15:
        raise ValueError("Growth coverage changed")


def svg():
    verify()
    n, first, second, both = COUNTS
    rows = []
    for j, (label, value, color) in enumerate(
        [
            ("Passed the gene test", first, "#467589"),
            ("Two growth readings, no warning", second, "#11695e"),
            ("Met both conditions", both, "#9d492d"),
        ]
    ):
        y = 101 + 71 * j
        w = 384 * value / n
        rows.append(
            f'<g transform="translate(22,{y})"><text font-size="17" font-weight="600">{label}</text><text x="384" font-size="20" text-anchor="end" font-weight="700" fill="{color}">{value}</text><rect y="14" width="384" height="12" rx="3" fill="#dfe9e7"/><rect y="14" width="{w:.3f}" height="12" rx="{min(w / 2, 3):.3f}" fill="{color}"/></g>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 428 304" width="428" height="304" role="img" aria-labelledby="title desc">
<title id="title">Two tests for the same {n} medicines</title>
<desc id="desc">{ALT}</desc>
<rect width="428" height="304" rx="16" fill="#f5f9f7"/>
<g font-family="Arial, sans-serif" fill="#163438">
<text x="22" y="36" font-size="22" font-weight="700">Two tests for {n} medicines</text>
<text x="22" y="61" font-size="16" fill="#40575e">Each bar covers all {n} drugs.</text>
{"".join(rows)}
</g></svg>
"""


def section(url):
    repo = url + "/blob/main/research/treatment/matched_cells/"
    return f"""
  <details id="matched-cells">
    <summary>Can other cells fill in missing nerve cell tests?</summary>
    <p><strong>We found matching tests in other cells for 61 of 183 gaps. We still need the brain cell results.</strong> We could check the shortcut on only 17 drugs. None passed the gene test.</p>
    <p>We hid 17 known results and gave each method ten picks. None of the 17 moved gene activity in the desired direction in all four readings. We can’t tell whether any model would find a positive result.</p>
    <figure style="margin:1rem 0"><a href="matched-cells.svg"><img src="matched-cells.svg" alt="{ALT}" width="428" height="304" style="height:auto;width:100%;max-width:31rem"></a><figcaption>Each row asks a separate question about the same 17 medicines. Six had two distinct growth readings without a nearby warning. Only two of those pairs also fit the blood estimate.</figcaption></figure>
    <p>Only imatinib had exact matches in other cells for both levels in our 16 plans. None of 11 lines cleared the gene test across repeats. The result in neural precursors remains unknown.</p>
    <p>Of 16 pairs that first looked clear on growth, 15 used one reading twice. We checked five screens for two separate readings and kept any nearby warning.</p>
    <p><a href="{repo}README.md">Compare the models</a> · <a href="{repo}outcomes.csv">Every hidden result</a> · <a href="matched-cells.csv">Download all matches and gaps</a> · <a href="{repo}REPLAY.md">Check our work</a></p>
  </details>
"""
