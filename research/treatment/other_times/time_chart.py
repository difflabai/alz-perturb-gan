"""Show the paired observations and keep positive and negative calls distinct."""

import csv
import gzip
from collections import defaultdict
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(file):
    src = gzip.open if file.endswith(".gz") else open
    with src(HERE / file, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


SITE = rows("cohort.csv")[0]["study"]
PAIR = next(
    r for r in rows("transfer.csv") if r["hours"] == "6" and r["scope"] == "all"
)
LEVELS = defaultdict(list)
for r in rows("limits.csv.gz"):
    if r["basis"] == "original" and int(r["levels"]) > 0:
        LEVELS[r["key"]].append(r)
BOTH = int(PAIR["early_found"])
FIRST = int(PAIR["early_false"])
LAST = int(PAIR["early_missed"])
TOTAL = int(PAIR["levels"])
NONE = TOTAL - FIRST - LAST - BOTH
MISSING = {k for k, v in LEVELS.items() if v[0]["outcome"] == "Too little data"}
IN_RANGE = rows("in_range.csv")
HITS = {
    r["name"]
    for r in IN_RANGE
    if r["basis"] == "original" and (r["d"] == "True" or r["p"] == "True")
}
if min(BOTH, FIRST, LAST, NONE) < 0 or BOTH + LAST != int(PAIR["later"]):
    raise ValueError("time counts")

SPECIAL = {
    "copd": {
        "modafinil": "It met the gene target at six hours on one of two plates. At 24 hours the average went the other way.",
        "gefitinib": "One level met the six-hour target only when we combined the plates. Neither plate met it alone.",
        "sildenafil": "One low level met the target at 24 hours but missed at six. ParticleGAN missed at both times.",
        "selumetinib": "It gave us two levels at six hours. Both missed the target. Each had only one plate.",
        "melatonin": "A different blood estimate gave us two levels at six hours. Neither met the target.",
    },
    "osteo": {
        "edaravone": "One level met the gene target at six hours on a single plate. The second level and both 24-hour readings missed.",
        "everolimus": "Only one level fit at three hours and it missed the gene target.",
        "bortezomib": "Only one level fit at six hours. It missed the gene target and raised a growth warning.",
    },
    "alz": {
        "caffeine": "Only the ParticleGAN pattern cleared the target at six hours. The plates disagreed. Both patterns went the other way at 24 hours.",
        "valproic acid": "One level fit at six hours. It missed the target at both times.",
    },
}[SITE]
LEAD = {
    "copd": "At six hours we spotted 6 of the 23 gene changes seen at 24 hours. We missed 17 and flagged 10 others that fell short later.",
    "osteo": "At six hours we flagged three results. All fell short at 24 hours. We missed the only result that cleared the target later.",
    "alz": "At six hours we missed all eight gene changes seen at 24 hours. The two we flagged early fell short later.",
}[SITE]
NEXT = {
    "copd": "Of 359 incomplete comparisons, only selumetinib had two levels that fit at another time. Both missed the gene target. Modafinil and gefitinib each met it once. Neither result held up across plates or when we accounted for smoking.",
    "osteo": "Of 168 incomplete comparisons, only everolimus and bortezomib had any levels that fit at another time. Each had just one. Edaravone, a separate case, met the target once at six hours, on one plate. It missed at the second level and at 24 hours.",
    "alz": "Of 183 incomplete comparisons, only caffeine and valproic acid had levels that fit at six hours. Each had just one. Caffeine cleared the target only with the ParticleGAN pattern. The plates disagreed and both patterns pointed the other way at 24 hours.",
}[SITE]
MODEL = {
    "copd": "ParticleGAN used the early readings to help pick ten medicines. Four met the 24-hour gene target. Three had growth warnings and one lacked a growth check. A simpler model had a higher average gene score. Only one ParticleGAN run finished.",
    "osteo": "Only 13 medicines had all the data for a fair model comparison. None met the 24-hour gene target at that level. We had too few other drugs to train a new model.",
    "alz": "With the early results, two new ParticleGAN runs picked one and two later hits in ten tries. A simpler test using another cell type picked four. None of those hits had a clear growth check.",
}[SITE]


def alt():
    return f"Of {TOTAL} matching drug levels, {FIRST} met the gene target only at six hours, {BOTH} at both times, {LAST} only at 24 hours and {NONE} at neither time."


def chart():
    fragments = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 416 275" role="img" aria-labelledby="title desc" font-family="Arial,sans-serif" fill="#193852">',
        '<title id="title">When did the same drug level meet the gene target?</title>',
        f'<desc id="desc">{escape(alt())}</desc>',
        '<rect width="416" height="275" fill="#f5f8fa" rx="10"/>',
        f'<text x="18" y="32" font-size="21" font-weight="bold">We matched {TOTAL} drug levels</text>',
        '<text x="18" y="58" font-size="17">Same drug, amount and cell type</text>',
    ]
    for i, (label, n, color) in enumerate(
        [
            ("Only at 6 hours", FIRST, "#886024"),
            ("At both times", BOTH, "#166a66"),
            ("Only at 24 hours", LAST, "#28588e"),
        ]
    ):
        y = 94 + 54 * i
        fragments.extend(
            [
                f'<text x="18" y="{y}" font-size="19">{label}</text>',
                f'<text x="398" y="{y}" text-anchor="end" font-weight="bold" font-size="21">{n}</text>',
                f'<rect x="18" y="{y + 8}" width="380" height="12" fill="#dce4ec"/>',
                f'<rect x="18" y="{y + 8}" width="{380 * n / max(FIRST, LAST, BOTH, 1):.4f}" height="12" fill="{color}"/>',
            ]
        )
    return "\n".join(
        [
            *fragments,
            f'<text x="18" y="254" font-size="18">{NONE} missed the target at both times.</text>',
            "</svg>",
            "",
        ]
    )


def note(key):
    if key not in LEVELS:
        return ""
    units = LEVELS[key]
    msg = SPECIAL.get(units[0]["name"])
    if not msg:
        times = " and ".join(x["hours"] for x in units)
        msg = (
            "We checked levels within our blood estimate at "
            + times
            + " hours. None met the gene target."
        )
    return f'<span class="human-note">{escape(msg)} <a href="#time-check">Compare times</a></span>'


def section(url):
    path = f"{url}/blob/main/research/treatment/other_times"
    return f"""
  <span id="other-times"></span>
  <details id="time-check">
    <summary>Can a six-hour reading replace a missing 24-hour test?</summary>
    <p><strong>No.</strong> {LEAD} These are changes in gene activity in cells. We compared every level we could match, even if the amount was much higher than we’d expect in blood.</p>
    <figure style="max-width:28rem;margin:1rem 0">
      <img src="times.svg" alt="{escape(alt())}" style="width:100%;height:auto">
    </figure>
    <p><strong>What fit our blood estimates?</strong> {NEXT}</p>
    <p><a href="#other-times">See all {len(LEVELS)} medicines with readings in range at other times</a> · <a href="drug-times.csv" download>Those readings (CSV)</a></p>
    <p><strong>Could the early result help us choose what to test?</strong> {MODEL} This comparison used one high lab level. It can’t show whether a drug helps people.</p>
    <p><a href="{path}/README.md">Results and limits</a> · <a href="compare-times.csv" download>Matched counts (CSV)</a> · <a href="timing-models.csv" download>Model comparison (CSV)</a></p>
  </details>"""
