"""Show the actual counts before any adjustment or survey weighting."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
COUNTS = [49, 406, 73, 556]
ALT = "New cognitive problems. 49 of 406 on trazodone and 73 of 556 on alternatives. These are raw counts."


def verify():
    with (HERE / "results.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (
        len(rows) != 9
        or sum(r["decision"] == "comparable" for r in rows) != 8
        or sum(int(r["follow"]) for r in rows)
    ):
        raise ValueError("Changed review")
    r = next(r for r in rows if r["first"] == "trazodone" and r["second"] == "group")
    if [
        int(float(r[k]))
        for k in ["first_events", "first_n", "second_events", "second_n"]
    ] != COUNTS:
        raise ValueError("Changed counts")


def svg():
    verify()
    a, b, c, d = COUNTS
    body = []
    for i, (label, n, size) in enumerate(
        [("Trazodone", a, b), ("Three alternatives", c, d)]
    ):
        x = 74 + i * 76
        width = round(382 * n / size, 2)
        body.append(
            f'<text x="23" y="{x}" font-weight="600">{label}</text><text x="405" y="{x}" text-anchor="end">{n} of {size:,}</text><rect x="23" y="{x + 13}" width="382" height="17" rx="3" fill="#d4e2df"/><rect x="23" y="{x + 13}" width="{width}" height="17" rx="3" fill="#126c60"/><text x="405" y="{x + 26}" font-size="15" font-weight="700" text-anchor="end">{100 * n / size:.1f}% </text>'
        )
    bars = "".join(body)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="428" height="288" viewBox="0 0 428 288" role="img" aria-labelledby="t d">
<title id="t">New cognitive problems</title><desc id="d">{ALT}</desc>
<rect width="428" height="288" rx="14" fill="#f5f7f4"/>
<g fill="#183638" font-size="19" font-family="system-ui,sans-serif">
<text x="22" y="35" font-size="22" font-weight="700">New cognitive problems</text>
{bars}
<path d="M22 200H406" stroke="#aabbb8"/>
<g font-size="17"><text x="22" y="226">Reports by the third interview</text><text x="22" y="250">None reported at the first interview</text><text x="22" y="273" font-size="15" fill="#40575e">Raw counts before adjustment</text></g>
</g></svg>
"""


def section(url):
    repo = url + "/blob/main/research/treatment/follow_up_groups/"
    return f"""
  <details id="follow-up-groups">
    <summary>Did trazodone users report fewer memory problems?</summary>
    <p><strong>We found no clear advantage for trazodone.</strong> We compared 962 older adults. New cognitive problems were about as common with trazodone as with the other medicines.</p>
    <p>Both ParticleGAN runs picked trazodone. A short trial found better sleep. We asked a different question in a separate survey of adults aged 60 and older. Were new problems with memory, confusion, decisions or needing supervision less common?</p>
    <figure style="margin:1rem 0"><a href="follow-up-groups.svg"><img src="follow-up-groups.svg" alt="{ALT}" width="428" height="288" style="height:auto;width:100%;max-width:31rem"></a><figcaption>After balancing the groups we found no clear difference in cognitive problems or in needing help with everyday tasks. People were taking different medicines for different reasons. The survey did not require an Alzheimer’s diagnosis.</figcaption></figure>
    <p>We also checked celecoxib. More people reported cognitive problems than with ibuprofen after adjustment. The finding depended on the comparison drug. It cannot show that either medicine caused or prevented problems.</p>
    <p>We used a US survey. People and their clinicians chose treatment. Differences in health and care can explain these results.</p>
    <p><a href="{repo}README.md">Compare the estimates</a> · <a href="#missing-reports">Sleep and prevention trials</a> · <a href="follow-up-groups.csv">All comparisons</a> · <a href="{repo}weighting.csv">Weight checks</a></p>
  </details>
"""
