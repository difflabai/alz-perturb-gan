"""Recheck reach at every possible lab concentration. No extrapolation or new fits."""

import argparse
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "parent_levels"))
import screen
from common import lab, old, states, windows


def load(name):
    return lab.read(HERE / name)


def save(name, rows, check, fields=None):
    lab.emit(str(HERE / name), rows, check, fields)


def entry(rows):
    return lab.index(rows)


def earlier():
    return entry(lab.read("parent_levels/current.csv"))


def first(levels):
    return min((a.dose for a, b in windows.points(levels)), default=None)


def replay(levels, lo, hi):
    if lo > hi:
        raise ValueError("decreasing range")
    periods = list(states(levels, lo, hi))
    return {
        "some": int(any(r["low_uM"] for r in periods)),
        "all": int(all(r["low_uM"] for r in periods)),
        **{v: old.span(periods, v) for v in windows.VIEWS},
    }


def prefixed(prefix, data):
    return {prefix + "_" + k: v for k, v in data.items()}


def ratio(a, b):
    return a / b if a and b else ""


def rank(flag, prior, need, total):
    if not flag or total is None:
        return ""
    if total < need:
        return "no pair even at total"
    if prior >= 4 * total:
        return "free at least four times total"
    return ""


def alarm(r):
    return windows.CLEAR in r["direct"] or windows.CLEAR in r["particle"]


def summary(t, levels, arms, other):
    k = t["key"]
    assessed = t["result"] != "Too little data"
    ident = {
        "name": t["name"],
        "key": k,
        "result": t["result"],
        "prior": t["reference"],
        "gap": t["gap"],
    }
    d = levels["profile", k]
    w = levels["wells", k]
    if not d or not w:
        raise ValueError("coverage " + k)
    lo = lab.optional(t["free_peak_min_uM"])
    hi = lab.optional(t["free_peak_max_uM"])
    if (lo is None) != (hi is None) or (lo is not None and not 0 <= lo <= hi):
        raise ValueError("limits " + k)
    need = first(d)
    dw = {v: z for v, z in d.items() if z.plates >= 2}
    n2 = first(dw)
    if n2 is not None and (not need or need > n2):
        raise ValueError("missing single plate measurement")
    if assessed and not (lo and need and need <= lo):
        raise ValueError(("check earlier decision", ident, lo, need))
    leads = [
        (screen.convert(r), r) for r in arms if screen.screening(r) == "read source"
    ]
    mx = max((n for n, _ in leads), default=None)
    reason = rank(assessed, lo, need, mx)
    flags = []
    for total, r in leads:
        if reason:
            flags.append(
                {
                    **ident,
                    "reason": reason,
                    "id": r["id"],
                    "source": r["url"],
                    "matrix": r["matrix"],
                    "route": r["route"],
                    "value": r["value"],
                    "units": r["units"],
                    "mass": r["mass"],
                    "total_uM": total,
                    "first_pair_uM": need,
                    "original_low_uM": lo,
                    "can_reach_pair_at_total": int(total >= need),
                    "low_to_total": lo / total,
                }
            )
    detail = []

    def possible(mode, data):
        threshold = first(data)
        bottom = threshold if threshold and threshold <= (hi or 0) else (lo or 0)
        start = min(bottom, lo or 0)
        full = replay(data, start, hi or 0)
        main = replay(data, lo or 0, hi or 0)
        if assessed:
            for row in states(data, start, hi):
                detail.append(
                    {
                        **ident,
                        "view": mode,
                        "at_original_estimate": int(
                            row["until_uM"] > lo
                            or row["include_right"]
                            and row["until_uM"] == lo
                        ),
                        **row,
                    }
                )
        return {
            **prefixed("prior", main),
            **prefixed("lower", full),
            "may_clear": int(alarm(full)),
            "within_prior": int(alarm(main)),
            "ever_clear": int(alarm(replay(data, 0, max(data)))),
        }

    reason2 = (
        "completed"
        if assessed
        else "no pair anywhere"
        if not need
        else "no positive lower estimate"
        if not lo
        else "higher peak might add pair"
        if need > lo
        else "check other evidence"
    )
    record = {
        **ident,
        "readings": len(d),
        "unmatched_profile_levels": "|".join(str(v) for v in sorted(set(d) - set(w))),
        "first_uM": min(d),
        "first_pair_uM": need or "",
        "first_repeated_pair_uM": n2 or "",
        "first_wells_pair_uM": first(w) or "",
        "low_uM": lo if lo is not None else "",
        "high_uM": hi if hi is not None else "",
        "question": reason2,
        "margin": ratio(lo, need),
        "factor_to_pair": ratio(need, lo),
        "at_half": int(bool(need and need <= lo / 2)) if lo else "",
        "at_tenth": int(bool(need and need <= lo / 10)) if lo else "",
        "two_plates": int(bool(n2 and n2 <= lo)) if lo else "",
        "plates_at_half": int(bool(n2 and n2 <= lo / 2)) if lo else "",
        "plates_at_tenth": int(bool(n2 and n2 <= lo / 10)) if lo else "",
        "source_records": len(leads),
        "max_total_uM": mx or "",
        "highest_ids": "|".join(r["id"] for n, r in leads if n == mx),
        "low_over_total": ratio(lo, mx),
        "source_flag": reason,
        "both_sources": int(k in other),
        "pair_other": other.get(k, {}).get("pair_2", ""),
        "other_free_uM": other.get(k, {}).get("free_2_uM", ""),
        **possible("profile", d),
        **prefixed("wells", possible("wells", w)),
    }
    return record, flags, detail


def run(check):
    current = earlier()
    levels = lab.load()[2]
    arms = lab.grouped(lab.read("parent_levels/leads.csv"))
    other = entry(lab.read("plasma_review/agreement.csv"))
    rows = []
    flags = []
    detail = []
    for k, t in current.items():
        if t["gap"] == "material":
            continue
        record, source, cases = summary(t, levels, arms[k], other)
        rows.append(record)
        flags.extend(source)
        detail.extend(cases)
    save("coverage.csv", rows, check)
    save("readings.csv.gz", detail, check)
    save("flagged.csv", flags, check)
    complete = [r for r in rows if r["question"] == "completed"]
    print("coverage", len(complete), Counter(r["question"] for r in rows))
    print(
        {
            k: sum(int(r[k]) for r in complete)
            for k in (
                "at_half",
                "at_tenth",
                "two_plates",
                "plates_at_half",
                "plates_at_tenth",
                "may_clear",
                "within_prior",
                "wells_may_clear",
                "ever_clear",
            )
        }
    )
    print(
        "flagged",
        Counter(r["source_flag"] for r in complete if r["source_flag"]),
        len(flags),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
