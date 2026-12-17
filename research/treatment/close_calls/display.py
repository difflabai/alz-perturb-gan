"""Plot how often large score differences kept their order."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHART = [
    ["Hidden test", 50, 48],
    ["Separate repeats", 52, 57],
    ["Other cell type", 49, 45],
]
ALT = "At the high level the clearest quarter changed accuracy from 50 to 48% on hidden tests, 52 to 57% on separate repeats and 49 to 45% in another cell type."
CAPTION = "The first two checks used immature nerve cells. The other lab used leukemia cells. Each drug gets equal weight. Chance averages 50%."


def verify():
    with (HERE / "performance.csv.gz").open("rb") as raw:
        import gzip
        import io

        with gzip.GzipFile(fileobj=raw) as gz:
            data = csv.DictReader(io.TextIOWrapper(gz, encoding="utf-8"))
            rows = {
                (r["group"], r["percent"]): round(100 * float(r["accuracy"]))
                for r in data
                if r["scope"] == "High"
                and r["target"] != "corrected"
                and r["method"] == "Raw"
            }
    for label, before, after in CHART:
        code = {"Hidden test": "Listed", "Separate repeats": "Separate"}.get(
            label, "External"
        )
        if [before, after] != [rows[code, "100"], rows[code, "25"]]:
            raise ValueError("Chart mismatch")


def svg():
    verify()
    out = [
        f"""<svg xmlns="http://www.w3.org/2000/svg" width="428" height="302" viewBox="0 0 428 302" role="img" aria-labelledby="t d">
<title id="t">Can we skip close calls?</title><desc id="d">{ALT}</desc>
<rect width="428" height="302" rx="14" fill="#f5f7f4"/>
<g fill="#183638" font-size="17" font-family="system-ui,sans-serif">
<text x="20" y="34" font-size="21" font-weight="700">Can we skip close calls?</text>
<circle cx="28" cy="61" r="6" fill="#fff" stroke="#455d60" stroke-width="2"/><text x="43" y="67">All pairs</text>
<circle cx="191" cy="61" r="7" fill="#12675e"/><text x="206" y="67">Clearest quarter</text>"""
    ]
    for i, (title, left, right) in enumerate(CHART):
        y = 101 + i * 60
        start = 20 + (left - 35) * 6.45
        end = 20 + (right - 35) * 6.45
        out.append(
            f'<text x="20" y="{y}" font-weight="600">{title}</text><text x="335" y="{y}" text-anchor="end">{left}%</text><text x="351" y="{y}" text-anchor="middle">→</text><text x="408" y="{y}" text-anchor="end" font-weight="700" fill="#12675e">{right}%</text><path d="M20 {y + 20}H407" stroke="#d1dedc" stroke-width="5" stroke-linecap="round"/><path d="M116.75 {y + 9}v22" stroke="#44575d" stroke-width="2"/><path d="M{start} {y + 20}H{end}" stroke="#12675e" stroke-width="4"/><circle cx="{start}" cy="{y + 20}" r="6.5" fill="#fff" stroke="#455d60" stroke-width="2.5"/><circle cx="{end}" cy="{y + 20}" r="7" stroke="#f5f7f4" stroke-width="1.5" fill="#12675e"/>'
        )
    out.append(
        '<text x="20" y="280" font-size="15">35%</text><text text-anchor="middle" x="116.75" y="280" font-size="15" font-weight="600">50% chance</text><text x="408" y="280" font-size="15" text-anchor="end">95%</text></g></svg>'
    )
    return "\n".join(out) + "\n"


def section(url):
    repo = url + "/blob/main/research/treatment/close_calls/"
    return f"""
  <details id="close-calls">
    <summary>Can we trust the biggest differences between drugs?</summary>
    <p><strong>Large differences were no more dependable.</strong> The clearest quarter of drug pairs got the order right 48% of the time in a hidden test. Guessing would average 50%.</p>
    <p>At a high lab concentration, we compared medicines tested separately. We kept the pairs furthest apart on a gene score. Did the drug with the higher score come out ahead again?</p>
    <figure style="margin:1rem 0"><a href="close-calls.svg"><img src="close-calls.svg" alt="{ALT}" width="428" height="302" style="height:auto;width:100%;max-width:31rem"></a><figcaption>{CAPTION}</figcaption></figure>
    <p>The clearest 856 pairs involved 141 medicines. Only two pairs fit both blood estimates. Neither had adequate growth recorded for both drugs.</p>
    <p>The two ParticleGAN runs got 46% and 53% right on hidden tests. Averaging other cell types reached 64%, below the 70% we required. The other lab used leukemia cells, so it cannot tell us whether the result repeats in immature nerve cells.</p>
    <p>The blood and growth check left eight drugs on the hidden tests. We found no comparable pairs with separate repeats there. Keep the direct tests of whether a treatment can protect memory and everyday independence.</p>
    <p><a href="{repo}README.md">Read the checks</a> · <a href="close-calls.csv">See all 856 pairs</a> · <a href="{repo}comparison.csv">Compare methods</a> · <a href="{repo}ranges.csv">Check uncertainty</a></p>
  </details>
"""
