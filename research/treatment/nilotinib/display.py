"""Public summary from the aggregate nilotinib comparison."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


DAILY = next(
    r for r in read("scores.csv") if r["outcome"] == "ADCS-ADL" and r["month"] == "12"
)
MAIN, ALT = read("separation.csv")[:2]
assert (
    MAIN["month"] == ALT["month"] == "12"
    and MAIN["link"] == "standard"
    and ALT["link"] == "two_edits"
)
assert (MAIN["ordered"], ALT["ordered"], MAIN["comparisons"], ALT["comparisons"]) == (
    "72.0",
    "72.0",
    "100",
    "121",
)
assert (MAIN["features"], MAIN["adjusted_below_05"], ALT["adjusted_below_05"]) == (
    "1050",
    "0",
    "0",
)
assert (
    DAILY["nilotinib_change"],
    DAILY["placebo_change"],
    DAILY["nilotinib_n"],
    DAILY["placebo_n"],
) == ("-5.1", "-5.4", "12", "17")
ALT_TEXT = "After a year, the daily activity score fell 5.1 points on nilotinib and 5.4 on placebo. Only 29 of 37 had scores in the table."


def svg():
    chart = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 242" width="420" height="242" role="img" aria-labelledby="title desc">',
        '<title id="title">Daily tasks got harder in both groups</title>',
        f'<desc id="desc">{ALT_TEXT}</desc>',
        '<rect width="420" height="242" fill="#f3f7f6" rx="12"/>',
        '<g font-family="system-ui,sans-serif" fill="#173b36" font-size="16">',
        '<text x="18" y="30" font-weight="700" font-size="19">Daily tasks got harder in both groups</text>',
        '<text x="18" y="56">Average points lost in one year</text>',
    ]
    for arm, y, color in [("nilotinib", 85, "#276960"), ("placebo", 150, "#526479")]:
        decline = -float(DAILY[f"{arm}_change"])
        w = 54 * decline
        count = DAILY[f"{arm}_n"]
        chart.extend(
            [
                f'<text x="18" y="{y}" font-weight="650">{arm.capitalize()} · {count} people</text>',
                f'<rect x="18" y="{y + 9}" width="{w:.1f}" height="18" rx="3" fill="{color}"/>',
                f'<text x="{28 + w:.1f}" y="{y + 24}" font-weight="700">{decline:.1f}</text>',
            ]
        )
    chart.extend(
        [
            '<path d="M18 197H402" stroke="#bdcec9"/>',
            '<text x="18" y="223">8 of 37 people were missing from this table.</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(chart) + "\n"


def section(url):
    link = url + "/blob/main/research/treatment/nilotinib/README.md"
    return f"""
  <details id="nilotinib">
    <summary>Did nilotinib help people manage daily tasks?</summary>
    <p><strong>The trial found no clear benefit.</strong> One ParticleGAN list and the same list built with measured cells picked nilotinib. We found a small study that compared it with a placebo, a pill without the drug.</p>
    <figure style="margin:1rem 0"><a href="nilotinib.svg"><img width="420" height="242" style="width:100%;max-width:30rem;height:auto" src="nilotinib.svg" alt="{ALT_TEXT}"></a><figcaption>Higher scores mean more independence. The groups started at different scores. <a href="nilotinib-scores.csv">See the averages</a></figcaption></figure>
    <p>The small gap could disappear if the five missing people on nilotinib lost just one more point on average than those with scores. That assumes the three missing people on placebo did about the same as others on placebo. We don’t know what happened to them.</p>
    <p>Memory and thinking tests also showed no clear advantage at one year. The study reported more agitation at the higher dose. Serious events occurred in three people on placebo and none on nilotinib.</p>
    <p><strong>Could the spinal fluid tests tell the groups apart?</strong> We compared changes in 20 people across 1,050 RNA measurements. No single change reliably distinguished the groups after accounting for the number of tests. The paper and the public files disagree on group sizes.</p>
    <p>We wouldn’t move nilotinib ahead on this evidence. Both lab readings are still missing. <a href="#exposure">See the drug levels</a> · <a href="{link}">How we checked</a> · <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC7383852/">Trial</a></p>
  </details>
"""
