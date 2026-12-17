"""One concrete example of an additional cell check. Works without scripts."""

import csv
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASE = "CHEMBL58"
NAME = "Mitoxantrone"
TITLE = NAME + " · cells in images"
ALT = "Mitoxantrone at 0.123 and 0.041 µM. Counts were 15% and 28% of solvent control. Both low counts held up to stricter checks."
LEVELS = ["0.123 µM", "0.041 µM"]
STEPS = [4, 5]
LINE1 = "Both levels fit the blood estimate."
LINE2 = "Both warnings held up to stricter checks."


@cache
def records(file):
    with (ROOT / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def values():
    idx = {int(t["step"]): t for t in records("linked_levels.csv") if t["key"] == CASE}
    counts = [round(100 * float(idx[i]["ratio"])) for i in STEPS]
    cover = records("coverage.csv")
    if (
        counts != [15, 28]
        or [
            int(cover[0][k])
            for k in ("two_in_range", "no_prior", "close_pair", "close_repeated")
        ]
        != [42, 25, 5, 5]
        or int(cover[1]["close_no_prior"]) != 0
    ):
        raise ValueError("Image study changed")
    return counts


def svg():
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="428" height="306" viewBox="0 0 428 306" role="img" aria-labelledby="t d">',
        f'<title id="t">{TITLE}</title><desc id="d">{ALT}</desc>',
        '<rect width="428" height="306" rx="14" fill="#f6f7f2"/>',
        '<g fill="#1d3332" font-family="system-ui,sans-serif" font-size="17">',
        f'<text x="18" y="34" font-size="21" font-weight="700">{TITLE}</text>',
        '<text x="18" y="61">Lung cancer cells after 48 hours</text>',
    ]
    for i, (name, val) in enumerate(
        zip(["Control", *LEVELS], [100, *values()], strict=True)
    ):
        y = 102 + 39 * i
        ink = "#356c68" if not i else "#a1401d"
        parts.extend(
            [
                f'<text x="18" y="{y}">{name}</text>',
                f'<rect x="120" y="{y - 17}" width="221" height="20" fill="#e4e7df" rx="3"/>',
                f'<rect x="120" y="{y - 17}" width="{val * 2.21:.2f}" height="20" fill="{ink}" rx="3"/>',
                f'<text x="410" y="{y}" font-weight="700" text-anchor="end">{val}%</text>',
            ]
        )
    parts.extend(
        [
            '<path d="M297 116V194" stroke="#3c4140" stroke-width="2" stroke-dasharray="4 3"/>',
            '<text x="297" y="214" text-anchor="middle" font-size="16">80% warning line</text>',
            '<path d="M18 228H410" stroke="#c6ceca"/>',
            f'<text x="18" y="258">{LINE1}</text>',
            f'<text x="18" y="284">{LINE2}</text></g></svg>',
        ]
    )
    return "\n".join(parts) + "\n"


@cache
def flags():
    return {
        r["key"]: r
        for r in records("drugs.csv")
        if r["incomplete"] == "True" and r["no_prior"] == "True"
    }


def note(key):
    if key == CASE:
        return '<span class="human-note"><a href="#image-counts">Check the low counts in cell images</a></span>'
    if key in flags():
        return '<span class="human-note"><a href="#image-counts">Images added cell counts at two or more levels.</a> These are lung cancer cells.</span>'
    return ""


def section(url):
    repo = url + "/blob/main/research/treatment/image_counts/"
    return f"""
  <details id="image-counts">
    <summary>Did images fill a gap in the drug search?</summary>
    <p><strong>No new treatment lead.</strong> Images gave us two counts within the blood estimates for 23 medicines with incomplete results and no earlier growth readings nearby. None had matching gene tests at both levels. The missing measurements are still in nerve cells.</p>
    <p>Mitoxantrone left 15% and 28% as many cells as the controls at the two lowest levels. Both warnings held up to stricter checks. We would set it aside in this search.</p>
    <figure style="margin:1rem 0"><a href="image-counts.svg"><img src="image-counts.svg" alt="{ALT}" width="428" height="306" style="height:auto;width:100%;max-width:31rem"></a><figcaption>The percentage compares the number of cells detected with and without the drug. Low counts can also reflect where the sample sat on a plate. <a href="{repo}POSITIONS.md">How we checked</a></figcaption></figure>
    <p>Of 42 medicines with two image levels within the blood estimate, 5 also had gene measurements near two levels. All 5 had repeat gene tests at both. None met the gene target on both repeats at both levels. These counts cannot show whether a drug reaches the brain or protects a mature neuron.</p>
    <p><strong>Could we predict low counts?</strong> Across the three searches, all ten of the combined model’s first picks showed low counts. All ten already had growth data. Without earlier growth data it found zero in ten. ParticleGAN also found zero in both runs.</p>
    <p><a href="{repo}README.md">Read the comparison</a> · <a href="image-counts.csv">All 108 medicines with images (CSV)</a> · <a href="{repo}MODELS.md">How 47 methods compared</a></p>
  </details>"""
