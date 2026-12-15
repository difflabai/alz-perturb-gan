"""Use the same research decision in the headline chart and the drug lookup."""

from collections import Counter

from charts import ACCENT, INK, PALE, SLATE, Chart, box, text

PASS = "Passed both checks"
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


def outcome(row):
    return OUTCOMES[row["exposure"]]


def results(name, medicines):
    total = len(medicines)
    counts = Counter(outcome(r)[0] for r in medicines)
    if total == 0 or counts[PASS]:
        raise ValueError("Review the treatment decision and update the report")
    rows = []
    marks = []
    for i, (label, color) in enumerate([(PASS, INK), (MISS, ACCENT), (UNKNOWN, SLATE)]):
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
        "repurpose/assays.csv",
    )
