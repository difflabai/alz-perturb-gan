"""Separate a change in one measurement from benefit in daily life."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALT = "Trazodone improved sleep by 42.5 minutes per night in a two-week study, with no clear improvement in thinking or everyday function."
ROWS = [
    ["Sleep", "+42.5 min", "Per night vs placebo"],
    ["Thinking", "No clear change", "Short tests of cognition"],
    ["Daily tasks", "No clear change", "Independence scale"],
]
COUNTS = [1343, 115, 44, 75, 21, 6, 4, 55, 57, 16, 22, 2]


def read(f):
    with (HERE / (f + ".csv")).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify():
    trials = read("trials")
    links = read("links")
    a = {r["group"]: r for r in read("coverage")}
    actual = [
        len(read("directory")),
        len({r["trial"] for r in read("matches")}),
        len({r["trial"] for r in links}),
        len({r["pmid"] for r in links}),
        len(trials),
        sum(int(r["used"]) for r in trials),
        *(int(a["ALL"][k]) for k in ("comparison", "prior_main", "after_main")),
        int(a["PLANNED"]["medicines"]),
        int(a["DISPUTED"]["medicines"]),
        sum(int(r["used"]) for r in trials if r["source_linked"] == "0"),
    ]
    if actual != COUNTS or int(a["PLANNED"]["comparison"]):
        raise ValueError(actual)


def svg():
    verify()
    body = []
    for i, (q, value, note) in enumerate(ROWS):
        y = 76 + 62 * i
        body.append(
            f'<path d="M20 {y - 27}H408" stroke="#b8c9c6"/><text x="20" y="{y}" font-weight="600">{q}</text><text x="408" y="{y}" font-weight="700" text-anchor="end">{value}</text><text x="408" y="{y + 22}" text-anchor="end" font-size="16" fill="#394f5a">{note}</text>'
        )
    rows = "".join(body)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="428" height="304" viewBox="0 0 428 304" role="img" aria-labelledby="t d">
<title id="t">Trazodone over two weeks</title><desc id="d">{ALT}</desc>
<rect width="428" height="304" rx="14" fill="#f5f7f4"/>
<g fill="#183638" font-size="19" font-family="system-ui,sans-serif">
<text x="20" y="33" font-size="22" font-weight="700">Trazodone over two weeks</text>
{rows}
<path d="M20 236H408" stroke="#b8c9c6"/>
<g font-size="17"><text x="20" y="263">15 people per group in the analysis</text><text x="20" y="286">Longer-term effects are unknown</text></g>
</g></svg>
"""


def section(url):
    repo = url + "/blob/main/research/treatment/missing_reports/"
    return f"""
  <details id="missing-reports">
    <summary>Did either ParticleGAN pick protect memory?</summary>
    <p><strong>Trazodone helped sleep in one short study.</strong> We found no clear benefit for memory or everyday tasks. Celecoxib, another ParticleGAN pick, did not clearly reduce Alzheimer’s diagnoses.</p>
    <p>We recovered trials for two medicines that could change which model looks best in the lab. Both ParticleGAN runs picked trazodone. The first also picked celecoxib.</p>
    <figure style="margin:1rem 0"><a href="missing-reports.svg"><img src="missing-reports.svg" alt="{ALT}" width="428" height="304" style="height:auto;width:100%;max-width:31rem"></a><figcaption>In a two-week study, 30 people with Alzheimer’s and sleep problems slept about 43 minutes longer per night on trazodone than on placebo. The study was too short to judge whether decline slowed.</figcaption></figure>
    <p>Another trial followed people with a family history of dementia for about seven years. The proportion diagnosed with Alzheimer’s was similar on celecoxib and placebo. Neither result tells us who won the lab comparison.</p>
    <p>We checked 21 trial records without results tables. Published reports gave us 6 usable comparisons. None fills a gap in the lab data.</p>
    <p><a href="https://pubmed.ncbi.nlm.nih.gov/24495406/">Study report</a> · <a href="https://pubmed.ncbi.nlm.nih.gov/23562431/">Prevention trial</a> · <a href="{repo}README.md">How we checked</a> · <a href="missing-reports.csv">All 21 decisions</a> · <a href="{repo}coverage.csv">Model lists</a></p>
  </details>
"""
