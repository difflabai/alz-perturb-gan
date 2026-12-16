"""Recheck verified group summaries separately. No best-arm substitution."""

import argparse
from collections import defaultdict

from common import before, lab, load, old, save, states, windows
from screen import convert, fractions, screening


def score(doses, lo, hi, prefix=""):
    seq = list(states(doses, lo, hi))
    paired = [s for s in seq if s["low_uM"]]
    q = {
        "some_pair": int(bool(paired)),
        "always_pair": int(len(paired) == len(seq)),
        "repeated_pair": int(
            any(min(s["high_plates"], s["low_plates"]) >= 2 for s in paired)
        ),
        **{v: old.span(seq, v) for v in windows.VIEWS},
        "any_clear": int(
            any(s[v] == windows.CLEAR for s in seq for v in ("direct", "particle"))
        ),
    }
    return {prefix + k: val for k, val in q.items()}


def compare(sources, current, leads, levels):
    """A study arm can have many possible pairs. Preserve every boundary."""
    lab.index(sources, "group_id")
    f = fractions(current)
    results = []
    ranges = defaultdict(list)
    for r in sources:
        if r["anchor"] not in leads:
            continue
        anchor = leads[r["anchor"]]
        k = anchor["key"]
        t = current[k]
        if (
            not t["gap"]
            or t["gap"] in ("material", "blood")
            or float(t["free_peak_min_uM"]) <= 0
        ):
            continue
        if (
            anchor["name"] != r["name"]
            or r["matrix"] not in ("serum", "plasma")
            or r["route"] != anchor["route"].upper()
            or screening(anchor) != "read source"
            or not r["source"].startswith("https://")
            or not r["binding_source"]
            or not r["context"]
            or r["participants"]
            and int(r["participants"]) < 2
        ):
            raise ValueError(
                "check identity, eligibility and citations " + r["group_id"]
            )
        mass = {**anchor, "value": r["peak"], "units": r["units"].replace("ug", "μg")}
        total = convert(mass)
        lb, ub = map(float, (r["free_low"], r["free_high"]))
        orig_l, orig_h = f[k]
        if not (0 <= lb <= ub <= 1 and lb <= orig_l + 1e-9 and ub >= orig_h - 1e-9):
            raise ValueError("narrowed binding range " + r["group_id"])
        lo, hi = total * lb, total * ub
        d = levels["profile", k]
        w = levels["wells", k]
        if not set(d).issubset(w):
            raise ValueError("missing supporting wells")
        first = min((a.dose for a, _ in windows.points(d)), default=None)
        ranges[k].append((lo, hi))
        results.append(
            {
                **r,
                "key": k,
                "total_uM": total,
                "free_lower_uM": lo,
                "free_upper_uM": hi,
                "first_pair_uM": first or "",
                "fraction_needed": first / total if first else "",
                "prior_lower_uM": t["free_peak_min_uM"],
                "prior_upper_uM": t["free_peak_max_uM"],
                **score(d, lo, hi),
                **score(w, lo, hi, "wells_"),
                **score(d, total * orig_l, total * orig_h, "previous_binding_"),
                **score(d, 0.5 * lo, total, "stress_"),
                **score(w, 0.5 * lo, total, "wells_stress_"),
            }
        )
    for k, arms in ranges.items():
        t = current[k]
        lo = min([float(t["free_peak_min_uM"])] + [l for l, h in arms])
        hi = max([float(t["free_peak_max_uM"])] + [h for l, h in arms])
        full = score(levels["profile", k], lo, hi, "span_")
        full.update(score(levels["wells", k], lo, hi, "wells_span_"))
        for row in results:
            if row["key"] == k:
                row.update(span_low_uM=lo, span_high_uM=hi, **full)
    return results


def run(check):
    leads = lab.index(load("leads.csv"), "id")
    results = compare(load("alternate_sources.csv"), before(), leads, lab.load()[2])
    save("alternatives.csv", results, check)
    print("Groups", len(results), "drugs", len({r["key"] for r in results}))
    for c in (
        "some_pair",
        "always_pair",
        "repeated_pair",
        "span_always_pair",
        "any_clear",
        "stress_any_clear",
    ):
        print(c, sorted({r["name"] for r in results if r[c]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
