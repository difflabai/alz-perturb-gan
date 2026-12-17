"""Display multiple nominal amounts and their single shared control."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALT = "Nilotinib for Parkinson’s disease. People with at least one serious event, 3 of 25 on placebo, 5 of 25 at 150 mg and 9 of 25 at 300 mg."
EXAMPLES = [
    [
        "NCT02954978",
        "Parkinson’s trial · 15 months",
        "serious total",
        "",
        ["Placebo", "150 mg", "300 mg"],
        [3, 5, 9],
        [25, 25, 25],
    ]
]


def table(f):
    with (HERE / f).open(encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def check():
    z = next(t for t in table("coverage.csv") if t["panel"] == "missing")
    if [
        int(z[k]) for k in ["n", "any_total", "gain_total", "either_total", "all_terms"]
    ] != [183, 26, 1, 105, 26]:
        raise ValueError("Check the new counts")
    groups = table("arms.csv")
    data = table("counts.csv")
    for n, label, kind, term, levels, counts, totals in EXAMPLES:
        g = [r for r in groups if r["trial"] == n]
        values = [
            r
            for r in data
            if r["trial"] == n and r["endpoint"] == kind and r["term"] == term
        ]
        assert [v["group"] for v in values] == [r["group"] for r in g]
        assert [int(v["affected"]) for v in values] == counts and [
            int(v["at_risk"]) for v in values
        ] == totals
        assert ["Placebo" if not r["mg"] else r["mg"] + " mg" for r in g] == levels


def svg():
    check()
    out = [
        f"""<svg xmlns="http://www.w3.org/2000/svg" width="428" height="269" viewBox="0 0 428 269" role="img" aria-labelledby="t d">
<title id="t">Nilotinib and serious events</title><desc id="d">{ALT}</desc>
<rect width="428" height="269" rx="14" fill="#f5f7f4"/>
<g fill="#183638" font-size="17" font-family="system-ui,sans-serif">
<text x="20" y="34" font-weight="700" font-size="22">People with a serious event</text>"""
    ]
    for i, (_, label, _, _, arms, counts, totals) in enumerate(EXAMPLES):
        y = 70 + i * 158
        out.append(f'<text x="20" y="{y}" font-weight="700">{label}</text>')
        for j, (arm, x, n) in enumerate(zip(arms, counts, totals)):
            yy = y + 34 + j * 34
            pct = 100 * x / n
            w = 155 * pct / 40
            colour = "#195f5a" if j else "#654d83"
            out.append(
                f'<text x="20" y="{yy}">{arm}</text><rect x="112" y="{yy - 14}" width="{w:.3f}" height="16" fill="{colour}" rx="1.5"/>'
            )
            out.append(
                f'<text x="404" y="{yy}" text-anchor="end" font-size="16">{x} of {n} ({pct:.1f}%)</text>'
            )
        out.append(
            f'<line x1="112" x2="112" y1="{y + 17}" y2="{y + 107}" stroke="#59716c"/><path d="M20 {y + 121}H406" stroke="#a7c0b6"/>'
        )
    out.append("""<text x="20" y="226">In all, 17 people had 22 serious events.</text>
<text x="20" y="250">The apparent increase is uncertain.</text></g></svg>""")
    return "\n".join(out) + "\n"


def note(key):
    if key != "CHEMBL255863":
        return ""
    return '<span class="human-note"><a href="#shared-placebo">Why the number of people differs from the event count</a></span>'


def section(url):
    repo = url + "/blob/main/research/treatment/shared_placebo/"
    return f"""
  <details id="shared-placebo">
    <summary>Did the nilotinib dose change who had a serious event?</summary>
    <p><strong>We’d keep nilotinib low on the list.</strong> It didn’t clearly preserve daily skills in the Alzheimer’s trial. In a Parkinson’s trial, more people on the higher dose had a serious event. The difference is uncertain.</p>
    <figure style="margin:1rem 0"><a href="shared-placebo.svg"><img src="shared-placebo.svg" alt="{ALT}" width="428" height="269" style="height:auto;width:100%;max-width:31rem"></a><figcaption>Some people had more than one event. The trial was too small to say whether the higher amount caused more harm. The participants had Parkinson’s disease.</figcaption></figure>
    <p>The published event counts were 4 on placebo, 6 on the lower dose and 12 on the higher dose. We went back to the safety tables. Those reports came from 3, 5 and 9 people. The same 25 people on placebo were the comparison for both doses.</p>
    <p>Nilotinib still needs two gene readings. This trial cannot answer whether people with Alzheimer’s retain everyday skills. The separate Alzheimer’s study found no clear benefit on that measure.</p>
    <p>We checked studies with several drug amounts and one placebo group. This took us from 104 to 105 of the 183 incomplete medicines with overall serious event counts we could compare. We now have a memory, thinking, amnesia or dementia report for 26. The missing lab results stay open.</p>
    <p><a href="{repo}README.md">Check the differences</a> · <a href="shared-placebo.csv">All 193 medicines</a> · <a href="{repo}results.csv">Every comparison</a> · <a href="https://jamanetwork.com/journals/jamaneurology/fullarticle/2757499">Parkinson’s trial</a></p>
  </details>
"""
