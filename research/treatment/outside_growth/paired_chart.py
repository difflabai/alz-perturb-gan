"""Render a phone-sized list of research plans. The labels describe data, never efficacy."""

import csv
from html import escape
from pathlib import Path

BASE = Path(__file__).resolve().parent


def load():
    with (BASE / "next.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    selected = {r["key"]: r for r in rows if r["same_test"] == "True"}
    exact = {k: r for k, r in selected.items() if r["strict"] == "True"}
    if (
        len(rows) != len({r["key"] for r in rows})
        or not exact.keys() <= selected.keys()
    ):
        raise ValueError("duplicate or missing medicine")
    if any(
        r["gene_readings_needed"] != "2"
        or float(r["common_lines"]) < 4
        or float(r["max_ratio"]) > 1.25
        for r in exact.values()
    ):
        raise ValueError("check the comparison labels")
    return {r["key"]: r for r in rows}, selected, exact


ALL, PAIRED, BEST = load()
SITE = next(iter(BEST.values()))["study"]


def chart():
    items = sorted(
        BEST.values(),
        key=lambda r: (r["changed"] != "True", bool(r["tissue_caution"]), r["name"]),
    )
    h = 161 + 39 * len(items)
    ink, sub, blue = "#162d46", "#3b5571", "#155781"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" width="452" height="{h}" viewBox="0 0 452 {h}" font-family="Arial, Helvetica, sans-serif">',
        '<title id="title">Cell lines checked at both levels</title>',
        '<desc id="desc">These experiments have two cell checks. None has the two gene results. '
        + escape(", ".join(r["name"] for r in items))
        + ".</desc>",
        f'<rect width="452" height="{h}" rx="13" fill="#f2f6fa"/>',
    ]

    def label(x, y, text, size=18, color=ink, bold=False, center=False):
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{"middle" if center else "start"}">{escape(text)}</text>'
        )

    label(18, 33, "Where two labs can help", 24, bold=True)
    label(18, 61, "Each still needs two gene readings.", 19, sub)
    label(18, 98, "Medicine", 17, sub, True)
    label(234, 98, "Levels", 17, sub, True, True)
    label(369, 98, "Cell lines", 17, sub, True, True)
    for i, row in enumerate(items):
        y = 112 + i * 39
        out.append(f'<path d="M18 {y}H434" stroke="#cbd9e5"/>')
        label(
            18,
            y + 26,
            row["name"].capitalize() + ("*" if row["tissue_caution"] else ""),
            18,
            bold=True,
        )
        change = row["changed"] == "True"
        label(
            234,
            y + 26,
            "Changed" if change else "Kept",
            17,
            blue if change else sub,
            change,
            True,
        )
        label(369, y + 26, str(int(float(row["common_lines"]))), 18, ink, True, True)
    label(
        18,
        h - 15,
        "* Separate cell count needs review."
        if any(r["tissue_caution"] for r in items)
        else "Kept or changed from the earlier plan.",
        17,
        sub,
    )
    return "\n".join(out + ["</svg>", ""])


def note(key):
    if key not in ALL:
        return ""
    t = ALL[key]
    if key in PAIRED:
        changed = t["changed"] == "True"
        about = "Changing the proposed levels gave us" if changed else "We found"
        docs = (
            "We could verify the exact compound, sample quality and wells."
            if key in BEST
            else "Some records lack the strict identity, sample or well checks."
        )
        text = f"{about} a second lab check near both levels. {docs} Both gene readings are missing."
        if t["tissue_caution"]:
            text += " A separate test counted fewer immature neurons near one level."
    elif t["status"] == "depends on study":
        text = "The two proposed readings depend on which blood study we use. No pair met all the checks across those studies."
    elif t["status"] == "change levels":
        text = "A lower pair fits the other blood estimates but lacks a matching second cell check."
    elif t["status"] == "Sanger only":
        text = (
            "A different lab measured growth at two low levels. Earlier warnings at higher levels remain."
            if SITE == "copd"
            else "A growth study covered two levels. Another test found fewer immature neurons near both. We’d investigate that first."
        )
    else:
        text = "We lack a second cell check that matches both levels and the blood estimates."
    return f'<span class="human-note">{escape(text)} <a href="#paired-checks">Compare the two labs</a></span>'


def section(url):
    gained = sum(r["changed"] == "True" for r in BEST.values())
    changed = "one experiment" if gained == 1 else "two experiments"
    gap = len(PAIRED) - len(BEST)
    missing = (
        "One more medicine has"
        if gap == 1
        else {2: "Two", 3: "Three"}[gap] + " more medicines have"
    )
    caveat = {
        "copd": "A separate test counted fewer immature neurons near one level of methotrexate. We’d check that first.",
        "osteo": "Neither medicine has shown it prevents fractures here.",
        "alz": "Tretinoin had no warning in one growth test. A separate test counted fewer immature neurons near both levels. We kept tretinoin off this list.",
    }[SITE]
    names = ", ".join(r["name"] for r in BEST.values())
    total = sum(bool(r["original_high_uM"]) for r in ALL.values())
    return f"""
  <span id="paired-list"></span>
  <details id="paired-checks">
    <summary>Which {len(BEST)} medicines had the best records in both labs?</summary>
    <p><strong>We found two labs’ measurements for {len(BEST)} of our {total} original plans.</strong> We changed the levels for {changed} to make the comparison work. For each medicine we still need to measure gene activity at both levels.</p>
    <p><a href="#blood-fit">Check which plans still fit the newer blood studies.</a></p>
    <figure style="max-width:30rem;margin:1rem 0">
      <img src="paired-checks.svg" alt="Still missing two gene measurements each for {escape(names)}." style="width:100%;height:auto">
    </figure>
    <p>The first lab measured growth. The second measured an energy signal in cells. The chart counts cell lines tested at both levels in the second lab. The levels had to be close to our proposed ones. We also checked the drug identity, sample quality and original measurements. {missing} a match with less documentation.</p>
    <p>{caveat} These data can help plan experiments. They cannot tell us which drugs help people.</p>
    <p><a href="#paired-list">Find the {len(BEST)} medicines</a> · <a href="{url}/blob/main/research/treatment/outside_growth/README.md">What changed and why</a> · <a href="paired-checks.csv" download>Lab plans (CSV)</a> · <a href="three-studies.csv" download>All three studies (CSV)</a></p>
  </details>"""
