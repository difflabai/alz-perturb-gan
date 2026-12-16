"""Make a one-section-per-medicine index with current study links."""

import argparse
from collections import Counter

from inventory import HOME, TREATMENT, emit, rows
from trials import checked_review

LABELS = {
    "placebo": "Placebo comparison",
    "add-on": "Added to a common treatment",
    "withdrawal": "Withdrawal only",
    "shared": "Shared treatment",
    "combination": "Other drugs changed too",
    "alternative": "Different active drug",
    "regimen": "Regimens differ",
    "pooled": "Groups combined",
    "missing": "Missing arm result",
    "unclear": "Groups unclear",
}


def guide():
    _study, panel, _, by_key = checked_review()
    old = (TREATMENT / "clinical_overlap/LINKS.md").read_text()
    notes = {r["key"]: r["summary"] for r in rows(HOME / "notes.csv")}
    if not notes.keys() <= by_key.keys():
        raise ValueError("Unknown medicine note")
    lines = [
        "# Which trials let us compare the groups?",
        "",
        "We looked for the ingredient versus placebo or as the only addition to a common treatment. A counted study may still be too small, may measure only a marker, or may have enrolled people with another condition. A blank in the lab screen stays blank.",
        "",
        "[Findings](README.md) · [Review criteria](REPLAY.md) · [Group IDs](comparisons.csv) · [All primary measures](measures.csv) · [Serious events](harms.csv)",
        "",
        "Data from [ClinicalTrials.gov](https://clinicaltrials.gov/), processed 15 December 2026. We selected records and added summaries. Follow a trial ID for the current record.",
        "",
    ]
    for k, rs in sorted(by_key.items(), key=lambda kv: panel[kv[0]]["name"]):
        counts = Counter(r["design"] for r in rs)
        n = sum(r["counted"] for r in rs)
        name = panel[k]["name"].capitalize()
        lines.extend(
            [f"## {k}", "", f"**{name}** · {n} of {len(rs)} with a comparison."]
        )
        if k in notes:
            lines.extend(["", notes[k]])
        if counts["withdrawal"]:
            lines.extend(
                [
                    "",
                    "A study of continuing or stopping treatment is listed separately.",
                ]
            )
        if f"## {k}\n" in old:
            lines.extend(
                [
                    "",
                    f"[Earlier search and blood estimates](../clinical_overlap/LINKS.md#{k.lower()})",
                ]
            )
        lines.extend(
            [
                "",
                "| Trial | Groups | Population | Measure or reason for exclusion |",
                "| --- | --- | --- | --- |",
            ]
        )
        for r in sorted(rs, key=lambda r: (-r["counted"], r["trial"])):
            t = r["trial"]
            label = LABELS[r["design"]]
            note = r["note"]
            measure = (r["question"] + ". " if r["question"] else "") + note
            pop = r["population"] + (". " + r["smoking"] if r["smoking"] else "")
            lines.append(
                f'| [{t}]({r["current_record"]}) | {label} | {pop} | {measure.strip()} |'
            )
        lines.append("")
    return "\n".join(lines).encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    emit("GUIDE.md", guide(), parser.parse_args().check)
