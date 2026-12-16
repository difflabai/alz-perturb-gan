"""Use exact observed levels at all current exposure boundaries. Retain every gap."""

import argparse
from collections import Counter

import numpy as np
import pandas as pd

from locked_wells import verify
from tables import HERE, LEVEL, emit, frame

MISSING = "Too little data"
EMPTY = "missing"
SINGLE = "single"
MIXED = "mixed"
PASS = "above"
FAIL = "below or equal"


def select(data, ceiling):
    choices = [v for v in data if v <= ceiling]
    if not choices:
        return (None, None)
    high = max(choices)
    return high, max((v for v in choices if 2 * v <= high), default=None)


def state(record, cut, prefix=""):
    if record is None:
        return EMPTY
    low, high = record[prefix + "lowest"], record[prefix + "highest"]
    aggregate = record["separate" if prefix else "direct"]
    if not all(np.isfinite(v) for v in (aggregate, low, high)):
        return EMPTY
    if record["plates"] < 2:
        return SINGLE
    if min(aggregate, low) > cut:
        return PASS
    if max(aggregate, high) <= cut:
        return FAIL
    return MIXED


def check_pair(hi, lo, cut, prefix=""):
    states = {state(m, cut, prefix) for m in [hi, lo]}
    if EMPTY in states:
        return EMPTY
    if SINGLE in states:
        return SINGLE
    if FAIL in states:
        return FAIL
    if states == {PASS}:
        return PASS
    return MIXED


def flag(hi, lo, col, limit):
    if hi is None or lo is None or pd.isna(hi[col]) or pd.isna(lo[col]):
        return EMPTY
    return PASS if min(hi[col], lo[col]) > limit else FAIL


def evidence(data, hi, lo, cuts):
    a, b = data.get(hi), data.get(lo)
    d = cuts["direct"]
    bounds = {"higher_uM": hi, "lower_uM": lo}
    for k, v in [("higher", a), ("lower", b)]:
        bounds[k + "_check"] = state(v, d)
        for f in [
            "plates",
            "direct",
            "score",
            "growth",
            "combined_direct",
            "separate",
            "adjusted_direct",
            "lowest",
            "highest",
            "accepted_plates",
            "rejected_plates",
        ]:
            bounds[k + "_" + f] = None if v is None else v[f]
    g = {x["growth"] if x is not None else "unknown" for x in [a, b]}
    bounds.update(
        {
            "aggregate": flag(a, b, "direct", d),
            "plates": check_pair(a, b, d),
            "adjusted": flag(a, b, "adjusted_direct", d),
            "combined": flag(a, b, "combined_direct", cuts["combined_direct"]),
            "accepted_only": flag(a, b, "accepted", d),
            "original_cutoff": flag(a, b, "direct", cuts["score"]),
            "original_score": flag(a, b, "score", cuts["score"]),
            "pg_aggregate": flag(a, b, "separate", cuts["separate"]),
            "pg_plates": check_pair(a, b, cuts["separate"], "pg_"),
            "pg_adjusted": flag(a, b, "adjusted_separate", cuts["separate"]),
            "pg_combined": flag(a, b, "combined_separate", cuts["combined_separate"]),
            "growth": "warning"
            if "warning" in g
            else ("clear" if g == {"clear"} else "unknown"),
        }
    )
    return bounds


def consistency(rows, field):
    flags = {r[field] for r in rows}
    if not flags or EMPTY in flags:
        return EMPTY
    if SINGLE in flags:
        return SINGLE
    if len(flags) != 1:
        return MIXED
    return next(iter(flags))


def windows(ref, data, cuts):
    low, high = ref.free_peak_min_uM, ref.free_peak_max_uM
    if ref.reference in ("none", "total upper bound"):
        return []
    if not 0 <= low <= high or high == 0:
        raise ValueError("Invalid blood estimate")
    return [
        {"boundary_uM": v, **evidence(data, *select(data, v), cuts)}
        for v in sorted({low, high, *(k for k in data if low < k < high)})
    ]


def old_pairs(root, data, cuts):
    out = []
    for row in frame(root / "exposure_gaps/pairs.csv").itertuples():
        evidence_row = evidence(data[row.key], row.higher_uM, row.lower_uM, cuts)
        if evidence_row["original_score"] == EMPTY:
            raise ValueError("Old incomplete")
        expected = (
            "RNA miss"
            if evidence_row["original_score"] == FAIL
            else {
                "clear": "both clear",
                "warning": "growth warning",
                "unknown": "missing growth",
            }[evidence_row["growth"]]
        )
        if expected != row.result:
            raise ValueError((row.name, expected, row.result))
        out.append(
            {
                "key": row.key,
                "name": row.name,
                "verdict": row.verdict,
                "original": row.result,
                "boundary_uM": row.boundary_uM,
                **evidence_row,
            }
        )
    return pd.DataFrame(out)


def plans(root, data, cuts, known):
    follow = frame(root / "growth_transfer/followups.csv")
    fresh = frame(root / "growth_transfer/additional_checks.csv")
    more = fresh.loc[fresh.eligible.eq(1)].assign(prior="Sanger")
    prior = pd.concat([follow, more], ignore_index=True)
    if not prior.key.is_unique:
        raise ValueError("Repeated plan")
    rows = []
    for r in prior.itertuples():
        t = data[r.key]
        peak = known.at[r.key, "free_peak_min_uM"]
        if r.high_uM > peak:
            raise ValueError("Unexpected planned level")
        for label, v in [("high", r.high_uM), ("low", r.low_uM)]:
            matches = [k for k in t if max(v, k) <= 1.25 * min(v, k)]
            near = (
                min(matches, key=lambda x: (max(v / x, x / v), x)) if matches else None
            )
            z = t.get(near)
            rows.append(
                {
                    "key": r.key,
                    "name": r.name,
                    "prior": r.prior,
                    "side": label,
                    "planned_uM": v,
                    "match": "exact" if v == near else ("near" if near else "absent"),
                    "nearby_uM": near,
                    "within_peak": int(near <= peak) if near else None,
                    "new": int(pd.isna(z["score"])) if z else None,
                    "status": state(z, cuts["direct"]),
                    **{
                        f: z[f] if z else None
                        for f in [
                            "direct",
                            "adjusted_direct",
                            "separate",
                            "score",
                            "plates",
                            "growth",
                        ]
                    },
                }
            )
    return pd.DataFrame(rows)


def intervention(row, cuts):
    return {
        "key": row["key"],
        "name": row["name"],
        "level": row["pert_dose"],
        "added": int(pd.isna(row["score"])),
        "plates": row["plates"],
        "direct": row["direct"],
        "passes": int(row["direct"] > cuts["direct"]),
        "state": state(row, cuts["direct"]),
        "particle": row["separate"],
        "passes_pg": int(row["separate"] > cuts["separate"]),
        "adjusted": row["adjusted_direct"],
        "growth": row["growth"],
    }


def review(folder, check):
    verify(folder)
    root = folder.parent
    current = frame(root / "exposure_gaps/current.csv")
    saved = frame(root / "exposure_gaps/slots.csv").set_index("key")
    partial = frame(root / "exposure_gaps/partial.csv").set_index("key")
    q = frame(folder / "levels.csv.gz")
    t = q[q.role.eq("listed") & q.direct.notna()].copy()
    if set(t.key) != set(current.key) or t.duplicated(LEVEL).any():
        raise ValueError("Incomplete list")
    levels = {
        k: {r["pert_dose"]: r for r in g.to_dict("records")}
        for k, g in t.groupby("key")
    }
    cuts = frame(folder / "cutoffs.csv").set_index("view").cutoff.to_dict()
    readings = []
    points = []
    records = []
    for z in current.itertuples():
        data = levels[z.key]
        chosen = windows(z, data, cuts)
        tag = {"key": z.key, "name": z.name, "original": z.result}
        points.extend([{**tag, **x} for x in chosen])
        eligible = [r for v, r in data.items() if chosen and v <= z.free_peak_min_uM]
        extra = [r for r in eligible if pd.isna(r["score"])]
        if z.result == MISSING:
            readings.extend(intervention(r, cuts) for r in eligible)
        results = {
            field: consistency(chosen, field)
            for field in [
                "aggregate",
                "plates",
                "adjusted",
                "combined",
                "original_cutoff",
                "accepted_only",
                "pg_aggregate",
                "pg_plates",
            ]
        }
        flags = {
            "reference": z.reference,
            "gap": z.gap,
            "in_range": len(eligible) if chosen else None,
            "added": len(extra) if chosen else None,
            "above": sum(r["direct"] > cuts["direct"] for r in eligible)
            if chosen
            else None,
            "added_above": sum(r["direct"] > cuts["direct"] for r in extra)
            if chosen
            else None,
            "paired": int(bool(chosen and chosen[0]["lower_uM"] is not None)),
            "any_aggregate_pair": int(any(x["aggregate"] == PASS for x in chosen)),
            "any_repeat_pair": int(any(x["plates"] == PASS for x in chosen)),
            "any_growth_warning": int(any(x["growth"] == "warning" for x in chosen))
            if chosen
            else None,
            "always_clear": int(all(x["growth"] == "clear" for x in chosen))
            if chosen
            else None,
            "early_lists": saved.at[z.key, "in_lists"] if z.key in saved.index else 0,
            "differences": saved.at[z.key, "unresolved_differences"]
            if z.key in saved.index
            else None,
        }
        flags.update({"earlier_single": None, "recheck": None, "score_at_single": None})
        if z.key in partial.index:
            spot = data[partial.at[z.key, "higher_uM"]]
            flags.update(
                {
                    "earlier_single": partial.at[z.key, "current"],
                    "recheck": state(spot, cuts["direct"]),
                    "score_at_single": spot["direct"],
                }
            )
        records.append({**tag, **flags, **results})
    report = pd.DataFrame(records)
    obs = pd.DataFrame(readings)
    orig = old_pairs(root, levels, cuts)
    check_plans = plans(root, levels, cuts, current.set_index("key"))
    for name, df in [
        ("review.csv", report),
        ("original.csv", orig),
        ("windows.csv", pd.DataFrame(points)),
        ("open_levels.csv", obs),
        ("plans.csv", check_plans),
    ]:
        emit(folder / name, df, check)
    missing = report[report.original.eq(MISSING)]
    print(
        "Recovered",
        missing.added.sum(),
        int(missing.added.gt(0).sum()),
        "pairs",
        missing.paired.sum(),
        Counter(missing.plates),
    )
    print(
        "Previous",
        Counter(orig.plates),
        Counter(orig["aggregate"]),
        Counter(orig.combined),
    )
    print(
        "New or nearby",
        Counter(check_plans.match),
        check_plans[check_plans.new.eq(1)].name.to_list(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    review(HERE, parser.parse_args().check)
