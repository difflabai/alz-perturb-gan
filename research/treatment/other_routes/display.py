"""Show the number of observed readings and keep the denominators explicit."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALT = "Six of nineteen people had measurable nicotinamide in spinal fluid. One of five lab plates met the gene target."
EXAMPLES = [["Spinal fluid", "CHEMBL1140", 19, 6], ["Lab plates", "CHEMBL1140", 5, 1]]


def table(f):
    with (HERE / f).open(encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def check():
    s = table("screen.csv")
    if (
        len(s) != 33
        or sum(t["status"] == "Screened" for t in s) != 28
        or len(table("medicines.csv")) != 14
    ):
        raise ValueError("Check coverage")
    p = table("plates.csv")
    for i, (_, k, den, num) in enumerate(EXAMPLES):
        if k == "CHEMBL1140" and i == 0:
            (z,) = table("visits.csv")
            assert (den, num) == (int(z["csf_available"]), int(z["csf_measurable"]))
            continue
        a = [r for r in p if r["key"] == k]
        if EXAMPLES[0][0] == "Higher level":
            levels = sorted({float(r["level"]) for r in a}, reverse=True)
            assert len(levels) == 2
            a = [r for r in a if float(r["level"]) == levels[i]]
        assert len(a) == den
        assert (
            sum(int(r["hit"]) for r in a)
            == sum(int(r["particle_hit"]) for r in a)
            == num
        )


def svg():
    check()
    out = [
        f"""<svg xmlns="http://www.w3.org/2000/svg" width="428" height="245" viewBox="0 0 428 245" role="img" aria-labelledby="t d">
<title id="t">What could we measure?</title><desc id="d">{ALT}</desc>
<rect width="428" height="245" rx="14" fill="#f5f7f4"/>
<g fill="#183638" font-size="17" font-family="system-ui,sans-serif">
<text x="19" y="35" font-weight="700" font-size="21">What could we measure?</text>"""
    ]
    for i, (label, _, n, hits) in enumerate(EXAMPLES):
        y = 74 + i * 76
        out.append(
            f'<text x="20" y="{y}" font-weight="600">{label}</text><text x="407" y="{y}" font-weight="700" text-anchor="end">{hits} of {n}</text>'
        )
        for j in range(n):
            fill = "#12675e" if j < hits else "#ffffff"
            edge = "#12675e" if j < hits else "#728080"
            out.append(
                f'<circle cx="{28 + 20 * j}" cy="{y + 24}" r="7" fill="{fill}" stroke="{edge}" stroke-width="2"/>'
            )
    out.append(
        """<path d="M20 203H407" stroke="#cad7d4"/><text x="20" y="229" font-size="16">Filled circles mark detections or lab matches.</text></g></svg>"""
    )
    return "\n".join(out) + "\n"


def note(key):
    if key != "CHEMBL1140":
        return ""
    return '<span class="human-note"><a href="#other-routes">Nicotinamide in spinal fluid and the lab</a></span>'


def section(url):
    repo = url + "/blob/main/research/treatment/other_routes/"
    return f"""
  <details id="other-routes">
    <summary>Did nicotinamide reach the spinal fluid?</summary>
    <p><strong>Nicotinamide cleared the gene target on just one of five plates.</strong> In an Alzheimer’s trial, researchers could measure it in spinal fluid in only 6 of 19 treated people with samples. A benefit for memory or daily life remains uncertain.</p>
    <figure style="margin:1rem 0"><a href="other-routes.svg"><img src="other-routes.svg" alt="{ALT}" width="428" height="245" style="height:auto;width:100%;max-width:31rem"></a><figcaption>The top row counts people with measurable nicotinamide in spinal fluid. The bottom row counts lab plates that met the gene target at 10 µM. They answer different questions.</figcaption></figure>
    <p>The trial measured nicotinamide, also called niacinamide, after a year of oral treatment. The average blood concentration was 52 µM. Samples were collected at different times after dosing. We cannot tell how many people reached our lab level of 10 µM in brain tissue.</p>
    <p>All five plates used one concentration in immature nerve cells. Pooling the readings missed the target with both the measured and ParticleGAN patterns. Accounting for the liquid used to dissolve the drug gave two matches in five. We still need another level. The trial found no clear improvement on its main spinal fluid marker.</p>
    <p>We checked 33 alternate records across 14 medicines. Of the 28 with comparable units and samples, none reached even one lab level on total concentration alone. The trial visit above was a separate check.</p>
    <p><a href="{repo}README.md">How we checked</a> · <a href="other-routes.csv">All 14 medicines</a> · <a href="{repo}plates.csv">Plate results</a> · <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC11895359/">Blood and spinal fluid study</a> · <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC11655133/">Trial results</a></p>
  </details>
"""
