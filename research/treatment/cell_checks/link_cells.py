"""Link concentrations to observed levels without extrapolating between screens."""

from collections import defaultdict

from register import HERE, STUDY, e, maps


def optional(x):
    return e.number(x) if x != "" else None


def within(x, y):
    return None if x is None or y is None else x <= y


def peaks(current, other, k):
    if k in current:
        a = current[k]
        lo, hi = map(optional, [a["free_peak_min_uM"], a["free_peak_max_uM"]])
        if (lo is None) != (hi is None) or (lo is not None and not 0 <= lo <= hi):
            raise ValueError(k)
        return lo, hi, a["result"]
    vals = [
        optional(other[k][c]) for c in ("main_peak", "alternative_peak") if other[k][c]
    ]
    if any(v <= 0 for v in vals):
        raise ValueError("bad peak")
    return min(vals, default=None), max(vals, default=None), "outside product lists"


def fold(a, b):
    return max(a / b, b / a)


def nearest(levels, dose, repeats=False):
    if not dose:
        return None
    subset = [
        d
        for d, r in levels.items()
        if fold(d, dose) <= 1.25 and (not repeats or r["plates"] >= 2)
    ]
    return min(subset, key=lambda d: (fold(d, dose), d), default=None)


def call(mean, first, later, lowest, cut, n):
    if (n == 1) != (later is None):
        raise ValueError("repeats")
    return (
        mean > cut,
        None if n == 1 else min(first, later) > cut,
        None if n == 1 else min(mean, lowest) > cut,
    )


def clean():
    all_rows, current, other, _ = maps()
    u = e.index(e.rows("repurpose/universe.csv"))
    cuts = {
        r["view"]: e.number(r["cutoff"]) for r in e.rows("individual_wells/cutoffs.csv")
    }
    bykey = {k: {"inchikey": r["inchikey"]} for k, r in all_rows.items()}
    _, _, _, usable = e.inventory(current, bykey)
    known = defaultdict(dict)
    fields = [
        "key",
        "pert_dose",
        "role",
        "direct",
        "separate",
        "first",
        "first_pg",
        "later_direct",
        "later_separate",
        "lowest",
        "pg_lowest",
        "plates",
        "anchor",
        "growth",
    ]
    second = (
        {}
        if STUDY == "alz"
        else {
            (v["key"], e.number(v["pert_dose"])): v["consistent"] == "True"
            for v in e.rows(
                "individual_wells/other_views.csv.gz",
                ["key", "pert_dose", "consistent"],
            )
        }
    )
    for row in e.rows("individual_wells/levels.csv.gz", fields):
        if row["role"] != "listed":
            continue
        k, d = row["key"], e.number(row["pert_dose"])
        if d not in usable[k]:
            continue
        n = int(row["plates"])
        if n != usable[k][d] or d in known[k]:
            raise ValueError(k)
        rec = {
            "plates": n,
            "anchor": row["anchor"],
            "growth": row["growth"],
            "other": None if STUDY == "alz" else second[k, d],
        }
        for col, prefix, first in [
            ("direct", "", "first"),
            ("separate", "pg_", "first_pg"),
        ]:
            y = e.number(row[col])
            result = call(
                y,
                e.number(row[first]),
                optional(row["later_" + col]),
                e.number(row[prefix + "lowest"]),
                cuts[col],
                n,
            )
            rec[prefix + "score"] = y
            for field, value in zip(
                ["average", "split", "repeat"], result, strict=True
            ):
                rec[prefix + field] = value
        known[k][d] = rec
    if any(set(usable[k]) != set(known[k]) for k in current):
        raise ValueError("listed level")
    for row in e.rows("wider_plates/summaries.csv.gz"):
        k, d = row["key"], e.number(row["dose"])
        if k not in other or d in known[k]:
            raise ValueError("extra level")
        rec = {
            "plates": int(row["n"]),
            "anchor": row["anchor"],
            "growth": row["growth"],
        }
        for prefix in ("", "pg_"):
            rec[prefix + "score"] = e.number(row[prefix + "score"])
            for field in ("average", "split", "repeat"):
                rec[prefix + field] = flag(row[prefix + field])
        rec["other"] = flag(row["second"])
        known[k][d] = rec
    for k, r in other.items():
        if len(known[k]) != int(r["levels"]):
            raise ValueError(k)
    return all_rows, current, other, known, u


def flag(v):
    if v not in ("", "1", "0"):
        raise ValueError(v)
    return None if v == "" else v == "1"


def run(check):
    all_rows, current, other, known, u = clean()
    joined = []
    for r in e.rows(HERE / "cells.csv"):
        k = r["key"]
        z = all_rows[k]
        if z["hold"] or r["inchikey"] != z["inchikey"] or r["group"] != z["group"]:
            raise ValueError("identity")
        if k in u and (u[k]["inchikey"] != r["inchikey"] or u[k]["role"] != r["role"]):
            raise ValueError("role")
        lo, hi, decision = peaks(current, other, k)
        ceiling = hi if lo == 0 else None
        if ceiling is not None:
            lo = hi = None
        dose = optional(r["dose_uM"])
        levels = known[k]
        close = nearest(levels, dose)
        repeated = nearest(levels, dose, True)
        result = {
            "key": k,
            "name": r["name"],
            "panel": r["panel"],
            "dose_uM": r["dose_uM"],
            "outcome": r["outcome"],
            "warning": r["warning"],
            "group": z["group"],
            "listed": k in current,
            "lab_decision": decision,
            "role": r["role"],
            "calibration": k in other and flag(other[k]["calibration"]),
            "prior_rna": u.get(k, {}).get("prior_rna", ""),
            "prior_tau": u.get(k, {}).get("prior_tau", ""),
            "low_peak": lo,
            "high_peak": hi,
            "ceiling_only": ceiling,
            "above_ceiling": None
            if dose is None or ceiling is None
            else dose > ceiling,
            "within_low": within(dose, lo),
            "within_high": within(dose, hi),
            "available_levels": len(levels),
            "nearest": close,
            "exact": None if not close else close == dose,
            "within_at_nearest": within(close, lo),
            "within_at_nearest_high": within(close, hi),
            "repeat_level": repeated,
            "different_level": None if not repeated else repeated != close,
        }
        for pre, target in [("", close), ("repeated_", repeated)]:
            sel = levels.get(target, {})
            for c in (
                "plates",
                "score",
                "average",
                "split",
                "repeat",
                "pg_score",
                "pg_average",
                "pg_split",
                "pg_repeat",
                "other",
                "growth",
                "anchor",
            ):
                result[pre + c] = sel.get(c)
        joined.append(
            {n: e.flag(v) if isinstance(v, bool) else v for n, v in result.items()}
        )
    e.save(HERE / "comparison.csv", joined, check)
    summary = []
    for panel, dose in sorted(
        {(r["panel"], r["dose_uM"] if r["panel"] == "ENZO" else "") for r in joined}
    ):
        rows = [
            r
            for r in joined
            if r["panel"] == panel and (not dose or r["dose_uM"] == dose)
        ]
        if len(rows) != len({r["key"] for r in rows}):
            raise ValueError("duplicate")
        for kind in ("all", "listed", "gaps", "outside"):
            g = [
                r
                for r in rows
                if kind == "all"
                or (kind == "listed" and r["listed"])
                or (kind == "gaps" and r["lab_decision"] == "Too little data")
                or (kind == "outside" and not r["listed"])
            ]
            pos = [r for r in g if r["outcome"] == "pass"]
            rep = [r for r in g if r["repeat"] is not None]
            summary.append(
                {
                    "panel": panel,
                    "dose": dose,
                    "group": kind,
                    "drugs": len(g),
                    "known": sum(r["outcome"] != "unknown" for r in g),
                    "passed": len(pos),
                    "warnings": sum(r["warning"] == "1" for r in g),
                    "with_dose": sum(bool(r["dose_uM"]) for r in g),
                    "with_peak_and_dose": sum(r["within_low"] is not None for r in g),
                    "within_low": sum(r["within_low"] == 1 for r in g),
                    "within_high": sum(r["within_high"] == 1 for r in g),
                    "pass_in_range": sum(r["within_low"] == 1 for r in pos),
                    "pass_at_higher_limit": sum(r["within_high"] == 1 for r in pos),
                    "pass_above": sum(r["within_high"] == 0 for r in pos),
                    "pass_unresolved": sum(r["within_low"] is None for r in pos),
                    "matched": sum(r["nearest"] is not None for r in g),
                    "exact": sum(r["exact"] == 1 for r in g),
                    "matched_repeat": len(rep),
                    "any_repeated": sum(r["repeat_level"] is not None for r in g),
                    "repeat_changes_dose": sum(r["different_level"] == 1 for r in g),
                    "passed_with_gene_match": sum(
                        r["nearest"] is not None for r in pos
                    ),
                    "both_average": sum(r["average"] == 1 for r in pos),
                    "both_split": sum(r["split"] == 1 for r in pos),
                    "both_strict": sum(r["repeat"] == 1 for r in pos),
                    "both_pg": sum(r["pg_repeat"] == 1 for r in pos),
                    "both_alternate": sum(r["repeated_repeat"] == 1 for r in pos),
                }
            )
    e.save(HERE / "counts.csv", summary, check)
    print(
        STUDY,
        [
            (x["panel"], x["drugs"], x["passed"], x["matched"], x["pass_in_range"])
            for x in summary
            if x["group"] == "all"
        ],
    )


if __name__ == "__main__":
    run(e.checkarg())
