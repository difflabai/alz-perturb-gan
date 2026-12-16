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


def current(rows, *, snapshot="parent_levels"):
    """Keep each older snapshot reproducible. Add the clinical review by parent ID."""
    parent = snapshot == "parent_levels"
    plasma = parent or snapshot == "plasma_review"
    material = plasma or snapshot == "available_peaks"
    if material:
        snapshot = "exposure_gaps"
    if snapshot not in {"bounds", "clinical_levels", "common_levels", "exposure_gaps"}:
        raise ValueError("Missing report version")
    historical = snapshot == "bounds"
    latest = snapshot in {"common_levels", "exposure_gaps"}
    refs = read("bounds/decisions.csv")
    growth = read("bounds/opportunities.csv")
    by_key = {r["key"]: r for r in refs}
    if not historical:
        for record in read("clinical_levels/updates.csv"):
            ref = by_key[record["key"]]
            if (
                ref["name"] != record["name"]
                or ref["source"] != "none"
                or ref["result"] != UNKNOWN
            ):
                raise ValueError("Duplicate or conflicting clinical review")
            ref.update(record)
        growth.extend(read("clinical_levels/opportunities.csv"))
    pairs = {r["key"]: r for r in growth if r["missing_profiles_at_anchors"]}
    if len(refs) != len(by_key) or set(by_key) != {r["key"] for r in rows}:
        raise ValueError("Incorrect exposure panel")
    if {r["key"] for r in growth} != {
        r["key"] for r in refs if r["result"] == UNKNOWN and r["levels_in_range"]
    }:
        raise ValueError("Missing growth audit")
    new_plans = {}
    if latest:
        review = read("common_levels/review.csv")
        new_plans = {r["key"]: r for r in review}
        if len(new_plans) != len(review) or set(new_plans) != {
            r["key"] for r in refs if r["result"] == UNKNOWN
        }:
            raise ValueError("Incomplete measurement plan")
    result = []
    for row in rows:
        ref = by_key[row["key"]]
        if ref["name"] != row["name"] or ref["previous"] != outcome(row)[0]:
            raise ValueError("Earlier decision changed")
        pair = pairs.get(row["key"])
        if pair and (pair["name"] != row["name"] or ref["result"] != UNKNOWN):
            raise ValueError("Incorrect growth filter")
        plan = new_plans.get(row["key"])
        if plan and (
            plan["name"] != row["name"] or bool(int(plan["earlier_plan"])) != bool(pair)
        ):
            raise ValueError("Previous plan mismatch")
        needs = plan["additional_tests"] if plan else ""
        result.append(
            dict(
                row,
                audit=ref,
                can_check=bool(needs) if latest else bool(pair),
                needs=needs,
                historical=historical,
                latest=latest,
            )
        )
    if snapshot == "exposure_gaps":
        apply_review(result)
    if material:
        apply_material(result)
    if plasma:
        apply_plasma(result)
    if parent:
        apply_plasma(result, parent=True)
    return result


def apply_plasma(result, *, parent=False):
    """Only fill missing blood estimates or narrow a former total-only range."""
    records = {r["key"]: r for r in result}
    seen = set()
    source = "parent_levels" if parent else "plasma_review"
    for update in read(source + "/updates.csv"):
        k = update["key"]
        row = records[k]
        old = row["audit"]
        if (
            k in seen
            or (parent and (gap(row) != "blood" or old["source"] != "none"))
            or row.get("material")
            or row["can_check"]
            or old["name"] != update["name"]
            or old["result"] != UNKNOWN
            or old["source"] not in {"none", "total upper bound"}
            or update["source"] not in {"adult study", "total upper bound"}
            or update["result"] not in {MISS, UNKNOWN}
            or (update["result"] == MISS and float(update["peak_min"]) <= 0)
        ):
            raise ValueError("Check blood record " + k)
        seen.add(k)
        row["new_exposure"] = True
        row["plasma"] = True
        row["parent_levels"] = parent
        row["audit"] = {**old, **update}


def apply_review(result):
    """Add only the missing estimates. Do not change the previous snapshots."""
    before = {r["key"]: r for r in result}
    plans = {r["key"]: r for r in read("exposure_gaps/measurements.csv")}
    changed = set()
    for new in read("exposure_gaps/updates.csv"):
        k = new["key"]
        row = before[k]
        ref = row["audit"]
        if (
            gap(row) != "blood"
            or k in changed
            or row["name"] != new["name"]
            or row["needs"]
        ):
            raise ValueError("Exposure does not fill a gap")
        changed.add(k)
        ref.update(new)
        row["new_exposure"] = True
        if k in plans:
            row["needs"] = plans[k]["missing_gene_levels"]
            row["can_check"] = True
    if plans.keys() != {r["key"] for r in result if r["can_check"]}:
        raise ValueError("New measurement plan changed coverage")
    for k, plan in plans.items():
        row = before[k]
        if (
            row["audit"]["result"] != UNKNOWN
            or row["name"] != plan["name"]
            or row["needs"] != plan["missing_gene_levels"]
        ):
            raise ValueError("Measurement plan no longer applies")


def apply_material(result):
    """Set aside unresolved drug forms without editing the historical study."""
    by_key = {r["key"]: r for r in result}
    rows = read("available_peaks/adjustments.csv")
    if len(rows) != len(by_key) or {r["key"] for r in rows} != by_key.keys():
        raise ValueError("Missing drug form review")
    for item in rows:
        row = by_key[item["key"]]
        audit = row["audit"]
        if item["name"] != row["name"] or item["old"] != audit["result"]:
            raise ValueError("Drug form review is out of date")
        row["before_material"] = audit["result"]
        if not item["review"]:
            if item["current"] != audit["result"]:
                raise ValueError("Unexpected new result")
            continue
        if row["can_check"] or item["current"] != UNKNOWN or item["in_range_unaffected"] not in {"0", ""}:
            raise ValueError("Check remaining measurements before review")
        row["material"] = True
        row["audit"] = dict(
            audit,
            levels_in_range=item["in_range_unaffected"],
            result=UNKNOWN,
            possible_results="identity unresolved",
            priority="verify drug form",
        )


def gap(row):
    """One missing-evidence category per open comparison, across every estimate."""
    if row.get("material"):
        return "material"
    r = row.get("audit")
    if not r or r["result"] != UNKNOWN:
        return ""
    if not r["peak_max"]:
        return "blood"
    if float(r["lowest"]) > float(r["peak_max"]):
        return "lower"
    if r["levels_in_range"] == "1" or r["priority"] == "one reading throughout range":
        return "single"
    if r["levels_in_range"] == "2":
        return "close"
    return "uncertain"


def revised(row):
    if row.get("material"):
        if row["name"] == "alfacalcidol":
            return UNKNOWN, "The structure and the drug code disagree. We need a verified test and a blood estimate."
        return UNKNOWN, "The lab and blood records don’t identify the same form clearly enough to compare them."
    r = row["audit"]
    status = r["result"]
    reason = r["possible_results"]
    if row.get("parent_levels"):
        if status == MISS:
            if row["name"] != "benzydamine" or reason != "RNA miss":
                raise ValueError("Review the new measurements")
            return MISS, "Both gene readings missed the target. Each came from a single plate."
        if r["priority"] == "uncertain coverage":
            return UNKNOWN, "We need to know how much of the drug was free in blood before we can choose two lab readings."
        if r["priority"] == "no pair within range":
            return UNKNOWN, "We have only one gene test. We also need to know how much drug was free in blood."
        if r["priority"] == "all readings above range":
            return UNKNOWN, "Every gene test used more drug than the study found in blood, even counting drug bound to proteins."
        raise ValueError("Review the new study")
    if row.get("plasma"):
        if status == MISS and reason == "RNA miss":
            return MISS, "One reading met the gene target. The other missed. Each came from a single plate."
        if r["priority"] == "uncertain coverage":
            if r["source"] == "total upper bound":
                return UNKNOWN, "We know the total level in blood. We need the share that was free to reach the lab levels."
            return UNKNOWN, "The blood studies leave a range of possible levels. Only some put both readings in range."
    if status == MISS:
        if reason not in {"RNA miss", "growth warning"}:
            raise ValueError("Unexpected failure")
        if reason == "growth warning":
            return (
                MISS,
                "Gene activity met the target twice. Growth fell below 80% in a separate test.",
            )
        return OUTCOMES[reason]
    if status == MIXED and r["previous"] == MIXED:
        return (
            MIXED,
            "A brief blood peak in one study put both readings in range. Other studies gave different results.",
        )
    if status != UNKNOWN:
        raise ValueError("Review a new result")
    if row.get("new_exposure"):
        if r["priority"] == "one reading throughout range":
            return UNKNOWN, "Only one gene reading was within the blood range."
        if r["priority"] == "uncertain coverage":
            return (
                UNKNOWN,
                "We know the total amount in blood. We need to know how much was free to reach both lab levels.",
            )
        if r["priority"] == "no pair within range":
            return UNKNOWN, "At most one gene reading fits the blood levels we found."
        if gap(row) == "lower":
            if row["can_check"]:
                return (
                    UNKNOWN,
                    "The gene tests used too much drug. We have growth results at two lower levels.",
                )
            if r["source"] == "total upper bound":
                return (
                    UNKNOWN,
                    "Even the total drug level in blood was below every gene test we found.",
                )
            return (
                UNKNOWN,
                "All gene tests were above the highest free drug level we found in blood.",
            )
    if not row["historical"] and gap(row) == "lower" and r["levels_in_range"] != "0":
        return (
            UNKNOWN,
            "Even the lowest gene test was above the highest blood estimate.",
        )
    if row["needs"] == "1" and r["priority"] == "one reading throughout range":
        return (
            UNKNOWN,
            "One sample met the gene target. It missed a second bone check. We need a reliable repeat and a second level.",
        )
    if r["priority"] == "one reading throughout range":
        return (
            UNKNOWN,
            "Only one gene reading was available. It was in range in every study we checked.",
        )
    if r["priority"] == "no pair within range":
        return (
            UNKNOWN,
            "Even the highest total blood level we checked covered just one gene reading.",
        )
    if r["priority"] == "one lower":
        return (
            UNKNOWN,
            "One level met both targets. A lower level has growth data but needs a reliable gene test.",
        )
    if r["alternative_pair"] == "1":
        a = (
            "Two readings were too close together."
            if r["levels_in_range"] == "2"
            else "Only one reading was in range."
        )
        return UNKNOWN, a + " With another blood estimate the gene change fell short."
    if r["levels_in_range"] in {"1", "2"}:
        reason = (
            "We have just one gene reading in range."
            if r["levels_in_range"] == "1"
            else "Two readings are too close together to count as separate levels."
        )
        return UNKNOWN, reason + (
            " Growth data cover two other levels." if row["can_check"] else ""
        )
    if r["levels_in_range"] == "0":
        return UNKNOWN, (
            "All gene tests were above the estimated blood level. Growth data cover two lower levels."
            if row["can_check"]
            else "All gene tests were above the estimated blood level."
        )
    if r["priority"] == "below every match":
        return (
            UNKNOWN,
            "The reported blood levels were too low to reach a possible match.",
        )
    if r["source"] != "none":
        return (
            UNKNOWN,
            "The blood estimate is a range. It might not cover two lab readings.",
        )
    if r["priority"] == "missing levels and peak":
        return UNKNOWN, "We need a blood estimate and more gene readings."
    if r["priority"] == "no qualifying window":
        return (
            UNKNOWN,
            "We lack a blood estimate. No choice of blood level would make the existing tests pass.",
        )
    raise ValueError("Review unexpected gap")


def outcome(row):
    if "audit" in row:
        return revised(row)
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
    if rows and "audit" in rows[0]:
        fields = [
            "source",
            "peak_min",
            "peak_max",
            "levels_in_range",
            "possible_results",
            "priority",
        ]
        stream = io.StringIO()
        current_rows = csv.writer(stream, lineterminator="\n")
        current_rows.writerow(
            [
                "name",
                "key",
                "result",
                "reason",
                "reference",
                "free_peak_min_uM",
                "free_peak_max_uM",
                "levels_in_range",
                "test_result",
                "missing_evidence",
                "growth_for_follow_up",
                *([] if rows[0]["historical"] else ["gap"]),
                *(["additional_gene_levels"] if rows[0]["latest"] else []),
            ]
        )
        for row in sorted(rows, key=lambda r: r["name"]):
            current_rows.writerow(
                [
                    row["name"],
                    row["key"],
                    *outcome(row),
                    *(row["audit"][f] for f in fields),
                    int(row["can_check"]),
                    *([] if row["historical"] else [gap(row)]),
                    *([row["needs"]] if row["latest"] else []),
                ]
            )
        return stream.getvalue()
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
        "available_peaks/current.csv",
    )
