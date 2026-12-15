"""Use the same research decision in the headline chart and the drug lookup."""

import csv
import io
from collections import Counter

from charts import ACCENT, INK, PALE, SLATE, Chart, box, read, text

PASS = "Passed both checks"
MIXED = "Depends on the study"
MISS = "Fell short"
UNKNOWN = "Too little data"

# Stop at the first failed check. A missing measurement is never a failure.
OUTCOMES = {
    "no peak": (UNKNOWN, "We lacked an estimate of the drug level in blood."),
    "no level": (UNKNOWN, "No tests were within the estimated blood range."),
    "one level": (UNKNOWN, "Only one test level was within the estimated blood range."),
    "incomplete": (UNKNOWN, "Some of the measurements were missing."),
    "RNA miss": (MISS, "The drug didn’t change gene activity enough at both levels."),
    "growth warning": (MISS, "Cell growth fell below 80% of untreated growth."),
    "growth missing": (UNKNOWN, "We lacked cell growth measurements."),
    "both clear": (
        PASS,
        "Both the gene activity and cell growth met our requirements.",
    ),
}


def updates(medicines):
    # Only supply a new reference for a missing value. Other references are sensitivity checks.
    rows = read("coverage/audit.csv")
    data = {r["key"]: r for r in rows}
    if len(data) != len(rows) or set(data) != {r["key"] for r in medicines}:
        raise ValueError("Incomplete coverage report")
    human = read("coverage/studies.csv")
    for r in medicines:
        row = data[r["key"]]
        if row["original"] != r["exposure"] or row["name"] != r["name"]:
            raise ValueError("Original result changed")
        r["second_result"] = row["second_result"]
        r["second_peak"] = row["second_peak"]
        r["gap"] = row["missing_evidence"]
        r["references"] = [
            q["possible_at_reference"] for q in human if q["key"] == r["key"]
        ]
    return medicines


def outcome(row):
    if row.get("added"):
        if row["gap"] == "one in-range level, need another":
            return (
                UNKNOWN,
                "One level met both targets. We lack a second reliable reading in range.",
            )
        if row["result"] != "no peak":
            return OUTCOMES[row["result"]]
    previous = OUTCOMES[row["exposure"]]
    if row["exposure"] != "no peak":
        return previous
    refs = row["references"]
    if "both clear" in refs:
        if not any(t == "RNA miss" for t in refs):
            raise ValueError("Review human results")
        return (
            MIXED,
            "Both checks cleared with one brief peak in blood. Other estimates gave a different answer.",
        )
    if row["second_peak"]:
        tested = row["second_result"]
        if tested == "RNA miss":
            return (
                MISS,
                "Using the second blood estimate, the gene change fell short at one or both levels.",
            )
        if tested == "one level":
            return (UNKNOWN, "The new blood estimate left only one eligible lab level.")
        if tested == "no level":
            return (UNKNOWN, "All lab levels exceeded the new blood estimate.")
        raise ValueError("Review additional results")
    if any("both clear" in t for t in refs):
        return (
            UNKNOWN,
            "The blood measurements cannot tell us which pair of lab results to use.",
        )
    if refs:
        return (
            UNKNOWN,
            "Reported blood levels were below the range needed for a possible match.",
        )
    return UNKNOWN, {
        "no eligible pair meets gene target": "We lack a blood estimate. No pair of existing tests could meet the gene target.",
        "need peak and more lab levels": "We need a blood estimate and more lab readings.",
        "growth warning at every gene match": "We lack a blood estimate. Every possible gene match also slowed cell growth.",
    }[row["gap"]]


def table(rows):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "name",
            "key",
            "result",
            "reason",
            "first_screen",
            "second_peak_uM",
            "second_result",
            "missing_evidence",
        ]
    )
    for r in sorted(rows, key=lambda x: x["name"]):
        writer.writerow(
            [
                r["name"],
                r["key"],
                *outcome(r),
                r["exposure"],
                r["second_peak"],
                r["second_result"],
                r["gap"],
            ]
        )
    return out.getvalue()


def results(name, medicines):
    total = len(medicines)
    counts = Counter(outcome(r)[0] for r in medicines)
    if total == 0 or counts[PASS]:
        raise ValueError("Review the treatment decision and update the report")
    rows = []
    marks = []
    for i, (label, color) in enumerate(
        [(MIXED if counts[MIXED] else PASS, INK), (MISS, ACCENT), (UNKNOWN, SLATE)]
    ):
        n = counts[label]
        y = 120 + i * 82
        rows.append((label, str(n)))
        marks.extend(
            [
                text(24, y, label, size=27, weight=700 if not i else 500),
                text(
                    516,
                    y,
                    n,
                    size=42 if not i else 34,
                    weight=700,
                    anchor="end",
                    fill=INK if i != 1 else color,
                ),
                box(24, y + 14, 492, 13, PALE, 3),
            ]
        )
        if n:
            marks.append(box(24, y + 14, 492 * n / total, 13, color, 3))
    return Chart(
        f"{name} · {total} medicines reviewed",
        "Each medicine appears in one group.",
        ("Result", "Medicines"),
        rows,
        marks,
        336,
        "extended/current.csv",
    )
