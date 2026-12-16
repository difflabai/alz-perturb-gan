"""Render one mutually exclusive partition of the incomplete comparisons."""

import csv
import json
from collections import Counter
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]


def rows(name):
    with (HERE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def partition():
    data = rows("testing.csv")
    counts = next(
        r
        for r in rows("coverage.csv")
        if r["group"] == "incomplete" and r["coverage"] == "all"
    )
    left = {r["key"]: r for r in data if r["incomplete"] == "1"}
    assigned = Counter()
    parts = {}
    for key, r in left.items():
        if r["coverage"] in ("Verify exposure", "Check drug identity"):
            group = "verify"
        elif r["selected"] == "2":
            group = "recheck"
            if (
                int(r["high_positive"])
                or int(r["low_positive"])
                or r["two_repeated"] == "1"
            ):
                raise ValueError("Recheck repeat interpretation")
        elif r["selected"] == "1":
            group = "another"
        else:
            group = "twonew"
        parts[key] = group
        assigned[group] += 1
    if len(left) != int(counts["drugs"]) or assigned["another"] + assigned[
        "twonew"
    ] != int(counts["new_level_needed"]):
        raise ValueError("Partition drift")
    return left, parts, assigned


MISSING, PART, COUNT = partition()
N = len(MISSING)
NEED = COUNT["another"] + COUNT["twonew"]
REPEAT = COUNT["recheck"]
SOURCE = COUNT["verify"]
MEASURED = COUNT["another"]
RECAP = {
    "copd": "For 31 medicines, going back to the individual lab samples gave us two levels within the blood estimate. At least one level still needs a repeat. Every reading at the selected levels fell short. Repeating them could check the result, but we’d learn more from a new level.",
    "osteo": "For 13 medicines, individual samples gave us a pair within the blood estimate. All readings at both levels missed the gene target. For eight of them, one more plate would complete the repeats. That would check an apparent miss.",
    "alz": "Of the seven with a reading in range, all seven already have repeats at that level. None met our gene target on two plates. The missing piece for each is a second level.",
}[SITE]
CASE = {
    "copd": "Riluzole still needs readings at two new levels. None of the 173 medicines with a repeat somewhere in range met the target twice at the same level.",
    "osteo": "Pralatrexate met the gene target twice at each level. Its higher level raised a growth warning. The lower one missed our separate bone comparison.",
    "alz": "Belinostat had four hits on nine plates at each of two levels. Only three plates met the target at both levels. The higher level also raised a growth warning.",
}[SITE]


def legend():
    return [
        ("twonew", "Need two new levels", "#25587a"),
        ("another", "Need a second level", "#32726b"),
        ("recheck", "Need repeats at current levels", "#715b96"),
        ("verify", "Check blood level or drug identity", "#71562d"),
    ]


def alt():
    return (
        f"{N} incomplete comparisons. "
        + " ".join(f"{COUNT[k]} {s.lower()}." for k, s, _ in legend()[:3] if COUNT[k])
        + f" For {SOURCE}, check the blood level or drug identity first."
    )


def chart():
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 340" role="img" aria-labelledby="title desc" font-family="Arial,sans-serif" fill="#17324c">',
        '<title id="title">What would fill the gaps?</title>',
        f'<desc id="desc">{escape(alt())}</desc>',
        '<rect width="420" height="340" fill="#f4f8fb" rx="10"/>',
        f'<text x="18" y="34" font-size="21" font-weight="bold">{N} incomplete comparisons</text>',
        '<text x="18" y="60" font-size="17">Each medicine appears once.</text>',
    ]
    for i, (k, t, c) in enumerate(legend()):
        y = 99 + i * 56
        s.extend(
            [
                f'<text x="18" y="{y}" font-size="18">{t}</text>',
                f'<text x="402" y="{y}" text-anchor="end" font-size="20" font-weight="bold">{COUNT[k]}</text>',
                f'<rect x="18" y="{y + 9}" width="384" height="14" fill="#d9e6eb"/>',
                f'<rect x="18" y="{y + 9}" width="{384 * COUNT[k] / N:.5f}" height="14" fill="{c}"/>',
            ]
        )
    return "\n".join(
        [
            *s,
            '<text x="18" y="322" font-size="17">A level is an amount of drug tested in cells.</text>',
            "</svg>",
            "",
        ]
    )


def text(key):
    r = MISSING[key]
    k = PART[key]
    if k == "recheck":
        extra = int(r["additional_plate_readings"])
        return (
            "One more plate would complete the repeats."
            if extra == 1
            else "Both levels need a repeat."
        ) + " Every reading at these levels missed the gene target."
    if k == "another":
        n, m = int(r["high_n"]), int(r["high_positive"])
        if n == 1:
            return (
                "The single plate met the gene target."
                if m
                else "The single plate missed the gene target."
            ) + " We need a repeat and a second level."
        return f"{m} of {n} plates met the gene target at the highest level in range. We still need a level at half that amount or below."
    if k == "twonew":
        return "We found no 24-hour plate within the lower blood estimate. Two new levels are needed."
    if r["gap"] == "material":
        return "We need to confirm which form of the drug was tested."
    if r["estimate_uM"] == "0":
        return "Our blood range starts at zero. We need a usable lower estimate before counting tests."
    return "We need a blood estimate before we can count the missing tests."


def note(key):
    if key not in PART:
        return ""
    return f'<span class="human-note">{escape(text(key))} <a href="#repeat-cost">Count the missing tests</a></span>'


def options():
    return "\n".join(
        f'        <option value="cost{k}">{escape(s)} ({COUNT[k]})</option>'
        for k, s, _ in legend()
        if COUNT[k]
    )


def section(url):
    where = f"{url}/blob/main/research/treatment/equal_repeats"
    parts = [(key, title) for key, title, _ in legend() if COUNT[key]]
    links = " · ".join(
        f'<a href="#cost{key}">{escape(title)} ({COUNT[key]})</a>'
        for key, title in parts
    )
    anchors = "".join(f'<span id="cost{key}"></span>' for key, title in parts)
    return f"""
  {anchors}
  <details id="repeat-cost">
    <summary>Would repeating the lab tests be enough?</summary>
    <p><strong>We need a new drug level for {NEED} of the {N} incomplete medicines.</strong> We counted individual lab plates taken at 24 hours. For each medicine we looked for two amounts within our blood estimate, with two plates at each amount. The lower amount must be at most half the higher one.</p>
    <figure style="max-width:28rem;margin:1rem 0">
      <img src="repeat-cost.svg" alt="{escape(alt())}" style="width:100%;height:auto">
    </figure>
    <p>{RECAP} {CASE}</p>
    <p>{links}</p>
    <p>Counting plates helps plan a test. It doesn’t resolve conflicting studies, prove safety or show that people would benefit. We kept the original results.</p>
    <p><a href="{where}/README.md">Results and model comparison</a> · <a href="plate-needs.csv" download>By medicine (CSV)</a> · <a href="repeat-rates.csv" download>Repeat rates (CSV)</a> · <a href="repeat-methods.csv" download>Models (CSV)</a></p>
  </details>"""
