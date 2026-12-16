"""Post-review checks of group order, time windows and statistical context.

A discrepancy is a reason to check the report. Unadjusted differences need not
agree with adjusted models, and tests may account for multiplicity.
"""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal

from compare import emit, finite, index, read

DIRECTIONS = {
    (
        "NCT00386100",
        "17",
    ): "Group labels conflict with Table 30. Withhold all lumbar spine values.",
    (
        "NCT04930744",
        "6",
    ): "The interval excludes zero but p=0.288. Withhold this comparison.",
    (
        "NCT02283762",
        "6",
    ): "Adjusted mixed model. Its interval includes zero. Keep apart from raw means.",
    (
        "NCT00514683",
        "1",
    ): "Check closed testing for multiplicity. See the reported p-value comment.",
    ("NCT02685072", "5"): "The reported difference is placebo minus progesterone.",
    (
        "NCT02685072",
        "7",
    ): "Difference agrees within rounding with placebo minus progesterone. Verify direction.",
    (
        "NCT00736996",
        "1",
    ): "The p-value field contains the threshold for significance. See the paper.",
}


def unique_value(values, analysis, number):
    # Do not infer order from the order of the group IDs in the analysis.
    # Single comparisons are only a diagnostic screen, even at a single visit.
    if len(values) == 1 and number == 1:
        return values[0], "single row"
    n, j = analysis["trial"], analysis["outcome"]
    if n == "NCT00386100" and 17 <= int(j) <= 22:
        prefix = analysis["p_note"].lower().replace(" female population", " population")
        v = [
            r
            for r in values
            if prefix.startswith(r["section_label"].lower().split(", n=")[0] + ".")
        ]
        if len(v) != 1:
            raise ValueError(f"Unresolved time or subgroup {n} {j}")
        return v[0], "subgroup and week"
    return None, "multiple rows or analyses"


def check_interval(a):
    if (
        a["interval_percent"] != "95"
        or a["sides"] != "TWO_SIDED"
        or not all(finite(a[c]) for c in ("lower", "upper", "reported_p"))
    ):
        return ""
    lo, hi, p = [Decimal(a[c]) for c in ("lower", "upper", "reported_p")]
    if lo > hi or p < 0 or p > 1:
        raise ValueError(a["trial"])
    if lo == 0 or hi == 0 or p == Decimal(".05"):
        return "boundary"
    return (
        "check context"
        if ((lo < 0 < hi) == (p < Decimal(".05")))
        else "same side of threshold"
    )


def run_checks():
    values = defaultdict(list)
    for row in read("pairs.csv.gz"):
        if row["status"] != "paired" and not row["status"].startswith("conflicting"):
            continue
        if not row["analyses_for_groups"]:
            continue
        key = tuple(
            row[k] for k in ("trial", "outcome", "key", "with_group", "control_group")
        )
        values[key].append(row)
    analyses = index(read("contrasts.csv.gz"), ["trial", "outcome", "analysis"])
    for (n, j, k, g, h), vs in sorted(values.items()):
        ids = vs[0]["analyses_for_groups"].split("|")
        for i in ids:
            a = analyses[n, j, i]
            if set(a["groups"].split("|")) != {g, h}:
                raise ValueError(n)
            dif = "difference" in a["estimate_type"].lower()
            v, match = unique_value(vs, a, len(ids))
            sign = ""
            if dif and v and finite(a["estimate"]):
                dx = Decimal(v["with_value"]) - Decimal(v["control_value"])
                prod = dx * Decimal(a["estimate"])
                sign = (
                    "opposite"
                    if prod < 0
                    else "same"
                    if prod > 0
                    else "zero in at least one"
                )
            interval = check_interval(a) if dif else ""
            yield {
                "trial": n,
                "key": k,
                "name": vs[0]["name"],
                "outcome": j,
                "with_group": g,
                "control_group": h,
                "analysis": i,
                "matched_by": match,
                "section": v["section"] if v else "",
                "category": v["category"] if v else "",
                "outcome_status": v["status"] if v else "",
                "sign": sign,
                "interval_and_p": interval,
                "review": DIRECTIONS.get((n, j), ""),
                **{
                    c: a[c]
                    for c in (
                        "groups",
                        "test",
                        "method",
                        "estimate_type",
                        "estimate",
                        "interval_percent",
                        "lower",
                        "upper",
                        "reported_p",
                        "estimate_note",
                        "p_note",
                        "design_note",
                        "method_note",
                        "groups_note",
                    )
                },
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    checks = list(run_checks())
    emit("analysis_checks.csv", checks, p.parse_args().check)
    print(
        len(checks),
        Counter(r["sign"] for r in checks),
        Counter(r["interval_and_p"] for r in checks),
    )
