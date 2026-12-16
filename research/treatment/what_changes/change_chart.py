"""Plain-language answers and a drill-down from the same incomplete comparisons."""

import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def load():
    gaps = read("gaps.csv")
    keyed = {r["key"]: r for r in gaps}
    excluded = {r["key"] for r in gaps if r["exclude_primary"] == "1"}
    one = {r["key"] for r in gaps if r["condition"] == "need another level"}
    other = {r["key"] for r in gaps if r["condition"] == "check product"}
    possible = {
        r["key"]
        for r in gaps
        if r["condition"] in ("check exposure", "check growth and exposure")
    }
    if set.union(excluded, one, other, possible) != keyed.keys() or sum(
        map(len, [excluded, one, other, possible])
    ) != len(gaps):
        raise ValueError("gap partition")
    if any(int(keyed[k]["profile_levels"]) != 1 for k in one) or any(
        int(keyed[k]["profile_pairs"]) < 1 for k in excluded
    ):
        raise ValueError("level counts")
    if any(keyed[k]["top_tens"] for k in possible):
        raise ValueError("a model now has a possible pair")
    if any(r["result"] != "Too little data" for r in gaps):
        raise ValueError("mixed result included")
    return keyed, excluded, one, other, possible


GAPS, EXCLUDED, ONE, HOLD, OPEN = load()
STRONG = {k for k in EXCLUDED if GAPS[k]["exclude_consistent"] == "1"}
IN_LISTS = {k for k in GAPS if GAPS[k]["top_tens"]}
PLANS = read("options.csv")
SITE = PLANS[0]["study"]
FIRST = PLANS[0]
NEXT = next(
    r for r in read("settle.csv") if r["scope"] == "all" and r["allow_up_to"] == "1"
)
EVERY = next(
    r
    for r in read("panels.csv")
    if r["scope"] == "all incomplete"
    and r["panel"] == "all"
    and r["methods"] == "all lists"
    and r["medicines"] == r["feasible_choices"]
)
WHY = {
    "copd": "Riluzole appears on one side of 90 comparisons. One of two final ParticleGAN runs picked it. Two labs checked cell health near both proposed levels.",
    "osteo": "Dabrafenib appears on one side of 182 comparisons. It needs gene tests at lower levels. Only one growth screen fits. Neither of the two best documented lab plans appeared in a top ten.",
    "alz": "Nilutamide appears on one side of 230 comparisons. CellGemma picked it using both measured and generated cell data. Two labs checked cell health near both levels.",
}[SITE]
CAUTION = {
    "copd": "Two medicines cleared both checks only at levels well above our blood estimates. Neither result held up when we checked the individual samples.",
    "osteo": "Three medicines met the gene target only above our blood estimates and lacked growth data. Azacitidine is a separate, mixed result.",
    "alz": "Four medicines met the gene target only above our blood estimates and lacked growth data. The largest gap is missing tests at a second level.",
}[SITE]
CLOSE = {
    "copd": "All its existing levels are too high for the estimate we used.",
    "osteo": "Different blood estimates change the pair for vemurafenib. We’d need to resolve that first.",
    "alz": "The only gene test we found was well above our blood estimate.",
}[SITE]


def legend():
    return [
        ("Every pair fell short", len(EXCLUDED), "#215a87"),
        ("One usable level", len(ONE), "#42738f"),
        ("Gene result only at high levels", len(OPEN), "#626f88"),
        ("Check drug identity", len(HOLD), "#606c77"),
    ]


def alt():
    return f"{len(GAPS)} incomplete comparisons. " + " ".join(
        f"{v} for ‘{t}’." for t, v, _ in legend()
    )


def chart():
    # Keep short bars true to scale and put the numbers outside them.
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t d" width="422" height="333" viewBox="0 0 422 333" font-family="Arial,Helvetica,sans-serif">',
        '<title id="t">Why we still need data</title>',
        f'<desc id="d">{escape(alt())}</desc>',
        '<rect width="422" height="315" rx="12" fill="#f1f6fa"/>',
        f'<text x="18" y="34" font-size="23" font-weight="700" fill="#142e46">{len(GAPS)} incomplete comparisons</text>',
    ]
    for i, (label, n, color) in enumerate(legend()):
        y = 76 + 61 * i
        body.extend(
            [
                f'<text x="18" y="{y}" font-size="21" fill="#1b344c">{escape(label)}</text>',
                f'<text x="402" y="{y}" text-anchor="end" font-size="23" font-weight="700" fill="#142e46">{n}</text>',
                f'<rect x="18" y="{y + 10}" width="384" height="13" fill="#d8e2eb"/>',
                f'<rect x="18" y="{y + 10}" width="{384 * n / len(GAPS):.4f}" height="13" fill="{color}"/>',
            ]
        )
    body.append(
        '<text x="18" y="311" font-size="17" fill="#405971">Each bar is a share of the total above.</text>'
    )
    return "\n".join(body + ["</svg>", ""])


def note(key):
    if key not in GAPS or key in HOLD:
        return ""
    r = GAPS[key]
    if key in EXCLUDED:
        text = (
            "Every available pair missed the gene target at one or both levels."
            if r["exclude_gene"] == "1"
            else "Every available pair either missed the gene target or had a growth warning."
        )
        if key in STRONG:
            text += " The result held up in our strictest check."
    elif key in ONE:
        text = "The original data cover just one level."
        if r["wells_rule_direct"] == "gene change fell short":
            text += " The individual samples gave us a pair. It missed the gene target."
    else:
        text = "The gene result appeared only above the blood estimate and did not hold up in the individual samples."
    return f'<span class="human-note">{escape(text)} <a href="#missing-tests">What could change?</a></span>'


def section(url):
    where = f"{url}/blob/main/research/treatment/what_changes"
    return f"""
  <span id="need-new"></span>
  <span id="one-level"></span>
  <details id="missing-tests">
    <summary>Which medicines need new lab tests?</summary>
    <p><strong>For {len(EXCLUDED)} of {len(GAPS)}, we need new lab readings even if the blood estimate changes.</strong> We tried every pair the rule could select, even at levels far beyond what we’d expect in blood. Each pair missed the gene target or raised a warning about cell growth.</p>
    <figure style="max-width:28rem;margin:1rem 0">
      <img src="missing-tests.svg" alt="{escape(alt())}" style="width:100%;height:auto">
    </figure>
    <p>We kept all {len(GAPS)} in the incomplete count. New tests at other levels could change the answer. With the strictest checks for repeat measurements and agreement between methods, we could make the same statement for {len(STRONG)}. {CAUTION}</p>
    <p><a href="#need-new">Find the {len(EXCLUDED)} medicines</a> · <a href="#one-level">Only one level ({len(ONE)})</a> · <a href="missing-tests.csv" download>All gaps (CSV)</a></p>
    <p><strong>Which new test would tell us the most?</strong> We compared 33 lists of ten picks in 528 ways. {WHY} We count a comparison when one list picked the drug and the other didn’t. All {len(PLANS)} options with growth data still need two gene readings each. Even testing all of them would leave at least one more unknown in each comparison they touch.</p>
    <p><strong>{NEXT["selected"].capitalize()} is the last unknown in {NEXT["comparisons_covered"]} comparisons.</strong> We’d need new gene and growth tests to settle them. {CLOSE} A tie is possible. These results can’t show whether a drug helps people.</p>
    <p><a href="#paired-checks">Where two labs can help</a> · <a href="{where}/README.md">The evidence</a> · <a href="{where}/MODELS.md">What the models added</a> · <a href="test-options.csv" download>Measurements to consider (CSV)</a> · <a href="closest.csv" download>Closest comparisons (CSV)</a></p>
  </details>"""
