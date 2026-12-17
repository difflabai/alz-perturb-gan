"""Show the tissue control in terms of the group actually tested."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALT = "The lowest tested levels were about 12,150 times the estimated free blood peak for bumetanide and about 160 times for sildenafil. Neither comparison establishes brain exposure."


def rows(filename):
    with (HERE / filename).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def svg():
    parts = []
    src = rows("design.csv")
    for i, drug in enumerate(["bumetanide", "sildenafil"]):
        s = [r for r in src if r["drug"] == drug and r["scale"] == "original"]
        v = min(float(r["level"]) / float(r["blood_reference"]) for r in s)
        if round(v / 10) * 10 != [12150, 160][i]:
            raise ValueError("Exposure mismatch")
        y = 113 + i * 94
        ratio = f"{round(v / 10) * 10:,}×"
        parts.append(f"""<g transform="translate(22,{y})"><text font-size="19" font-weight="600">{drug.capitalize()}</text><text x="384" font-size="21" text-anchor="end" font-weight="700" fill="#8d482c">{ratio}</text>
        <text y="29" font-size="16" fill="#40575e">Lab 10 µM · Blood estimate {float(s[0]["blood_reference"]):.6f} µM</text>
        </g>""")
    parts.append(
        '<path d="M22 171 H406" stroke="#bfd1cd"/><text x="22" y="276" font-size="16">The active level in the brain is unknown.</text>'
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="428" height="300" viewBox="0 0 428 300" role="img" aria-labelledby="title desc">
<title id="title">How high were the lab levels?</title>
<desc id="desc">{ALT}</desc>
<rect width="428" height="300" rx="16" fill="#f5f9f7"/>
<g font-family="Arial, sans-serif" fill="#163438">
<text x="22" y="36" font-size="21" font-weight="700">How high were the lab levels?</text>
<text x="22" y="63" font-size="16" fill="#40575e">Compared with the estimated free blood peak</text>
{"".join(parts)}
</g></svg>
"""


def section(url):
    repo = url + "/blob/main/research/treatment/tissue_check/"
    return f"""
  <details id="tissue-check">
    <summary>Did the two drugs change the neuron results?</summary>
    <p><strong>Neither bumetanide nor sildenafil moves up the list.</strong> Even the lowest lab levels were far above our estimates of free drug in blood. The gene changes were small or inconsistent.</p>
    <p>We found direct measurements in human nerve cells grown in a lab. With bumetanide the gene pattern barely lined up with our earlier test. With sildenafil the answer at the two highest levels changed when we removed one influential gene.</p>
    <figure style="margin:1rem 0"><a href="tissue-check.svg"><img src="tissue-check.svg" alt="{ALT}" width="428" height="300" style="height:auto;width:100%;max-width:31rem"></a><figcaption>For each drug we divided the lowest tested concentration by the earlier estimate of the highest unbound concentration in blood. These are rough comparisons. Neither value tells us what reaches brain cells.</figcaption></figure>
    <p>These studies don’t establish how much drug reaches the brain. They also can’t tell us whether a person would remember more or keep doing everyday tasks.</p>
    <p><a href="{repo}README.md">How we checked</a> · <a href="tissue-check.csv">Download the comparisons</a> · <a href="{repo}REPLAY.md">Repeat the analysis</a></p>
  </details>
"""
