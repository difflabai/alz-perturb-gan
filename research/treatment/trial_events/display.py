"""Show comparable participant counts and their limits on the research page."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALT = "In adults with normal cognition, 1 of 26 taking simvastatin and 5 of 23 on placebo reported memory problems. A separate trial in 406 people with Alzheimer’s found no slowing of decline."
EXAMPLES = [["NCT01142336", "Healthy adults · 1 year", "Memory Problems", 1, 26, 5, 23]]


def rows(f):
    with (HERE / f).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify():
    summary = next(r for r in rows("coverage.csv") if r["subset"] == "missing")
    if [
        int(summary[k]) for k in ("medicines", "serious", "current", "added", "either")
    ] != [183, 104, 22, 16, 23]:
        raise ValueError("Update coverage")
    source = rows("results.csv")
    data = []
    for n, heading, term, a, u, b, v in EXAMPLES:
        (r,) = [
            r
            for r in source
            if r["trial"] == n
            and r["endpoint"] == "other term"
            and r["term"] == term
            and r["status"] == "compared"
        ]
        if [
            int(r[t])
            for t in ("drug_affected", "drug_n", "placebo_affected", "placebo_n")
        ] != [a, u, b, v]:
            raise ValueError("Check the example against the registry")
        data.append((heading, a, u, b, v))
    return data


def svg():
    out = [
        f"""<svg xmlns="http://www.w3.org/2000/svg" width="428" height="304" viewBox="0 0 428 304" role="img" aria-labelledby="t d">
<title id="t">People reporting memory problems</title><desc id="d">{ALT}</desc>
<rect width="428" height="304" rx="14" fill="#f5f7f4"/>
<g fill="#183638" font-size="17" font-family="system-ui,sans-serif">
<text x="19" y="34" font-weight="700" font-size="20">People reporting memory problems</text>"""
    ]
    for i, (heading, a, n, b, m) in enumerate(verify()):
        y = 70 + 121 * i
        out.append(f'<text x="20" y="{y}" font-weight="700">{heading}</text>')
        for j, (arm, x, total, colour) in enumerate(
            [("Simvastatin", a, n, "#14635f"), ("Placebo", b, m, "#654d83")]
        ):
            yy = y + 33 + 33 * j
            pct = 100 * x / total
            width = 142 * pct / 25
            out.append(
                f'<text x="20" y="{yy}">{arm}</text><rect x="128" y="{yy - 14}" width="{width:.3f}" height="16" fill="{colour}" rx="1.5"/>'
            )
            out.append(
                f'<text x="402" y="{yy}" text-anchor="end" font-size="16">{x}/{total} ({pct:.1f}%)</text>'
            )
        out.append(
            f'<line x1="128" y1="{y + 16}" x2="128" y2="{y + 72}" stroke="#59716c"/>'
        )
    out.append("""<path d="M20 165H408" stroke="#809995"/><text x="20" y="198" font-size="18" font-weight="700">In people with Alzheimer’s</text><text x="20" y="228">A different study tested thinking and</text><text x="20" y="252">memory in 406 people. The drug did</text><text x="20" y="276">not slow their decline.</text></g>
</svg>""")
    return "\n".join(out) + "\n"


def note(key):
    if key != "CHEMBL1064":
        return ""
    return '<span class="human-note"><a href="#trial-events">The small simvastatin trial enrolled healthy adults</a></span>'


def section(url):
    repo = url + "/blob/main/research/treatment/trial_events/"
    return f"""
  <details id="trial-events">
    <summary>Did simvastatin protect memory?</summary>
    <p><strong>We found no reason to pursue simvastatin for memory loss.</strong> Fewer people reported memory problems in a small study of healthy adults. A trial in 406 people with Alzheimer’s found no slowing of decline on a thinking test.</p>
    <figure style="margin:1rem 0"><a href="trial-events.svg"><img src="trial-events.svg" alt="{ALT}" width="428" height="304" style="height:auto;width:100%;max-width:31rem"></a><figcaption>The small trial listed Alzheimer’s disease as the condition. The participants had normal memory and thinking at the start. One of 26 taking simvastatin reported a memory problem, compared with five of 23 on placebo.</figcaption></figure>
    <p>A separate trial randomly assigned 406 people with Alzheimer’s to simvastatin or placebo. Scores on a test of thinking and memory declined at similar rates. That result matters more for treating Alzheimer’s. Whether the medicine prevents later problems is a separate question.</p>
    <p>For treatment, we’d move on to other leads. For prevention, a longer study would have to show that people actually retained memory or everyday skills.</p>
    <p><strong>What did we add?</strong> Of 183 medicines missing lab data, 104 had a comparison of serious events of any kind. 22 had a memory, thinking, amnesia or dementia report. Including earlier results takes the count from 7 to 23. These reports cannot tell us whether a drug works.</p>
    <p><a href="{repo}README.md">Read the comparison</a> · <a href="trial-events.csv">Look up all 193 medicines</a> · <a href="{repo}results.csv">Trial counts and intervals</a> · <a href="https://pubmed.ncbi.nlm.nih.gov/21795660/">Trial of 406 people</a></p>
  </details>
"""
