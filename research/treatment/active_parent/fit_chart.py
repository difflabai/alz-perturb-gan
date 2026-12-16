"""Readable results from the locked comparison. Do not change the primary count."""

import csv
from collections import Counter
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(file):
    with (HERE / file).open(encoding="utf-8") as f:
        return {r["key"]: r for r in csv.DictReader(f)}


DATA = rows("decisions.csv")
PLANS = rows("plans.csv")
SITE = next(iter(DATA.values()))["study"]
SUMMARY = {
    "copd": [
        "Five of eight two-lab plans still fit the blood evidence.",
        "Riluzole is one of the five. It still needs both gene readings. For fenofibrate, the blood study could only detect what the body turns it into.",
        "One ParticleGAN run picked riluzole. Its two proposed gene tests fit both blood estimates. No test here measured easier breathing.",
        "Albendazole’s earlier miss depends on the old estimate. In four groups the unchanged drug never reached two of our measured levels.",
    ],
    "osteo": [
        "Neither of the two best documented plans held up.",
        "Mebendazole fits only some groups. A recorded test changes which levels to use for triclabendazole. Lower levels let us reuse one lab’s data for omeprazole.",
        "Dabrafenib could help distinguish the lists, but we have growth results from only one lab. We still need two gene readings. There is no evidence of fewer fractures here.",
        "Albendazole’s earlier miss depends on the old estimate. In four groups the unchanged drug never reached two of our measured levels.",
    ],
    "alz": [
        "Six of nine two-lab plans fit the blood evidence.",
        "We found lower levels for albendazole. Nilutamide still fits at the original levels. Both drugs need two gene readings and evidence that they reach the brain.",
        "CellGemma picked nilutamide with either measured or generated cell data. The blood study was in men with prostate cancer. We still need to know how much reaches the brain.",
        "A lower pair for albendazole fits all four estimates. The blood studies measured the unchanged drug separately from what it becomes in the body.",
    ],
}[SITE]
STRICT = {
    k for k, x in PLANS.items() if x["kept"] == "True" and x["support"] == "strict"
}
KEYS = {
    "unchanged": "same",
    "change pair": "lower",
    "no alternative": "pause",
    "unresolved": "unknown",
}
STATUS = {k: KEYS[x["after"]] for k, x in PLANS.items()}
TOTAL = len(STATUS)
N = Counter(STATUS.values())
KEEP = N["same"] + N["lower"]
LABEL = [
    ("same", "Keep both levels", "#116561"),
    ("lower", "Use lower levels", "#395C97"),
    ("pause", "No pair fits all groups", "#9a4c22"),
    ("unknown", "Need blood data", "#646776"),
]
if len(STRICT) != {"copd": 5, "osteo": 0, "alz": 6}[SITE] or set(PLANS) - DATA.keys():
    raise ValueError("review updated numbers")


def alt():
    return f"Of {TOTAL} plans, {KEEP} fit across the blood studies. " + " ".join(
        f"{label} ({N[k]})." for k, label, _ in LABEL if N[k]
    )


def chart():
    labels = [(k, label, c) for k, label, c in LABEL if N[k]]
    h = 65 + 57 * len(labels)
    result = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 366 {h}" width="366" height="{h}" role="img" aria-labelledby="title desc">',
        '<title id="title">Can we reuse the cell tests?</title>',
        f'<desc id="desc">{escape(alt())}</desc>',
        f'<rect width="366" height="{h}" rx="12" fill="#f1f5f6"/>',
        '<g font-family="system-ui, sans-serif" font-weight="600" fill="#193840" font-size="17">',
        f'<text x="16" y="30">{KEEP} of {TOTAL} plans still fit</text>',
    ]
    for j, (k, label, color) in enumerate(labels):
        y = 63 + 57 * j
        result.extend(
            [
                f'<text x="16" y="{y}" font-weight="500">{label}</text>',
                f'<text x="350" y="{y}" text-anchor="end">{N[k]}</text>',
                f'<rect x="16" y="{y + 9}" width="334" height="12" rx="4" fill="#dce5eb"/>',
                f'<rect x="16" y="{y + 9}" width="{334 * N[k] / TOTAL:.2f}" height="12" rx="4" fill="{color}"/>',
            ]
        )
    return "\n".join([*result, "</g>", "</svg>", ""])


def note(key):
    if key not in DATA:
        return ""
    x = DATA[key]
    if x["name"] == "albendazole":
        t = SUMMARY[3]
    elif key in STATUS:
        mode = STATUS[key]
        if mode in ("same", "lower"):
            t = (
                "The proposed levels fit the blood studies we checked."
                if mode == "same"
                else "Lower levels fit the blood studies and have growth readings."
            )
            t += " We still need two gene readings."
        elif mode == "unknown":
            t = "We couldn’t verify a free blood level for the exact form tested."
        else:
            t = {
                "some groups": "The proposed pair fits some study groups. We found no pair that worked in every group.",
                "above every estimate": "The proposed test needs more drug than any of the free blood estimates we checked.",
                "within range only": "Whether we can reuse the growth checks depends on how much drug is free in blood.",
                "existing level intervenes": "An existing reading would change the pair of levels we need to check.",
            }[PLANS[key]["assessment"]]
    elif x["profile"] == "no pair|gene change fell short":
        t = "With the new estimates we either lack two levels or the gene change falls short."
    elif not int(x["free_groups"]):
        t = "We couldn’t verify the free blood level for this drug in the new review."
    elif x["profile"] == "no pair":
        t = "The new blood estimates leave fewer than two usable levels."
    else:
        t = "With the new blood estimates the gene change still falls short."
    return f'<span class="human-note">{escape(t)} <a href="#blood-fit">Check the proposed tests</a></span>'


def filters():
    return [(k, label, N[k]) for k, label, _ in LABEL if N[k]] + (
        [("strict", "Two labs and blood estimates agree", len(STRICT))]
        if STRICT
        else []
    )


def options():
    return "\n".join(
        f'        <option value="fit{k}">{escape(label)} ({n})</option>'
        for k, label, n in filters()
    )


def section(url):
    where = f"{url}/blob/main/research/treatment/active_parent"
    anchors = "".join(f'<span id="fit{k}"></span>' for k, _, _ in filters())
    links = " · ".join(
        f'<a href="#fit{k}">{escape(label)} ({n})</a>' for k, label, n in filters()
    )
    return f"""
  {anchors}
  <details id="blood-fit">
    <summary>Can we reuse the cell tests at levels found in blood?</summary>
    <p><strong>{escape(SUMMARY[0])}</strong> {escape(SUMMARY[1])}</p>
    <p>We also looked at plans with less evidence. Across all {TOTAL}, we checked both proposed lab levels against the amount of the same drug estimated to be free in blood. A plan had to work in every group we could check.</p>
    <figure style="max-width:27rem;margin:1rem 0">
      <img src="blood-fit.svg" alt="{escape(alt())}" style="width:100%;height:auto">
    </figure>
    <p>{links}</p>
    <p>{escape(SUMMARY[2])}</p>
    <p>{escape(SUMMARY[3])} We kept the original counts so you can compare the results. The new checks help us choose experiments. They cannot tell us which treatments work.</p>
    <p><a href="{where}/README.md">See what changed</a> · <a href="blood-plans.csv" download>Lab plans (CSV)</a> · <a href="blood-evidence.csv" download>Study sources (CSV)</a> · <a href="blood-recheck.csv" download>Earlier results (CSV)</a></p>
  </details>"""
