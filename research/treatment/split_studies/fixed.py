"""Separate evidence needed to fill a file from evidence that can change a locked pair."""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd

from common import MIXED, OPEN, emit, inputs, lists, read, select


def at(g, fn="strong"):
    return any(getattr(r, fn) for r in g)


def same_high(g, h):
    return bool(g and h and g[0].dose == h[0].dose)


def fixed(c, y):
    ledger = read("../equal_repeats/medicines.csv").set_index("Drug ID")
    plans = read("../active_parent/plans.csv")
    active = plans[plans.kept].set_index("key")
    assert active.index.is_unique
    groups = {
        k: list(g.sort_values("dose", ascending=False).itertuples())
        for k, g in y.groupby("key")
    }
    rows = []
    menu = lists()
    for r in c[c.result.ne("Fell short")].sort_values("name").itertuples():
        records = groups.get(r.key, [])
        selected = select(records, r.cap)
        known = r.gap != "material" and r.cap > 0
        alt = [z for z in records if z.dose <= r.cap]
        pairs = [(a, b) for a, b in combinations(alt, 2) if a.dose >= 2 * b.dose]
        old = ledger.loc[r.key]
        cost = 4 - sum(min(2, a.total) for a in selected) if known else np.nan
        if known:
            assert cost == int(old["Additional plate readings at minimum"])
            for j, n in enumerate(["Higher", "Lower"]):
                actual = old[n + " level (uM)"]
                if len(selected) > j:
                    assert np.isclose(
                        selected[j].dose, float(actual), atol=1e-14, rtol=1e-12
                    )
                else:
                    assert actual == ""
        locked = at(selected)
        other = select(records, r.upper)
        half = select(records, r.cap / 2)
        levels = [r.cap] + [z.dose for z in records if r.cap < z.dose <= r.upper]
        limits = [select(records, peak) for peak in levels]
        stable = locked and all(same_high(selected, v) and at(v) for v in limits)
        keep = r.key in active.index
        plan = active.loc[r.key] if keep else None
        new_hi = float(plan.new_high) if keep else np.nan
        new_lo = float(plan.new_low) if keep else np.nan
        prior = {z.dose for z in records if z.strong}
        target = {new_hi, new_lo} if keep else set()
        keep_level = bool(prior & target)
        matching = bool(
            keep and len(selected) == 2 and target == {z.dose for z in selected}
        )
        old_pair = any(z.dose in target for z in selected)
        row = {
            "key": r.key,
            "name": r.name,
            "result": r.result,
            "gap": r.gap,
            "coverage": old["Technical coverage"],
            "limit": r.cap,
            "upper": r.upper,
            "known": known,
            "levels": len(alt),
            "chosen": len(selected),
            "required": cost,
            "one_miss": at(selected, "single_miss"),
            "locked": locked,
            "projects": at(selected, "multi"),
            "high_fixed": bool(selected and selected[0].strong),
            "skips": cost if locked else 0,
            "every_high": bool(alt) and all(z.strong for z in alt),
            "pairs": len(pairs),
            "every_pair": bool(pairs) and all(at(p) for p in pairs),
            "stable": stable,
            "same_at_half": locked and same_high(selected, half) and at(half),
            "other_high": other[0].dose if other else np.nan,
            "active": keep,
            "plan_high": new_hi,
            "plan_low": new_lo,
            "same_pair": matching,
            "any_selected_level": old_pair,
            "prior_miss_in_plan": keep_level,
            "lists": sum(r.key in v for v in menu.values()),
        }
        for tag, z in zip(["high", "low"], selected, strict=False):
            for k in [
                "dose",
                "total",
                "sources",
                "direct",
                "separate",
                "direct_pass",
                "particle_pass",
                "strong",
                "growth",
            ]:
                row[tag + "_" + k] = getattr(z, k)
        rows.append(row)
    df = pd.DataFrame(rows)
    for k in [
        "dose",
        "total",
        "sources",
        "direct",
        "separate",
        "direct_pass",
        "particle_pass",
        "strong",
        "growth",
    ]:
        if "low_" + k not in df:
            df["low_" + k] = np.nan
    return df


def costs(d):
    x = d[d.result.eq(OPEN)]
    rows = []
    for subset, g in [
        ("all", x),
        ("one or more lists", x[x.lists.gt(0)]),
        ("retained plans", x[x.active]),
    ]:
        for label, method in [
            ("current fixed level", "locked"),
            ("two projects", "projects"),
            ("higher level", "high_fixed"),
            ("every ceiling", "stable"),
            ("half limit", "same_at_half"),
            ("any one direct miss", "one_miss"),
            ("all measured starting levels", "every_high"),
        ]:
            b = g[g[method]]
            rows.append(
                {
                    "subset": subset,
                    "rule": label,
                    "incomplete": len(g),
                    "known": int(g.known.sum()),
                    "any_level": int(g.chosen.gt(0).sum()),
                    "two": int(g.chosen.eq(2).sum()),
                    "ruled_out": len(b),
                    "single": int(b.chosen.eq(1).sum()),
                    "two_levels": int(b.chosen.eq(2).sum()),
                    "new_level": int((b.chosen.eq(1) & b.high_total.ge(2)).sum()),
                    "required": int(g.required.sum()),
                    "deferred": int(b.required.sum()),
                    "remaining": int(g.required.sum() - b.required.sum()),
                    "unchanged_plan": int(b.same_pair.sum()),
                    "shared_plan_level": int(b.any_selected_level.sum()),
                    "affected_plan": int(b.prior_miss_in_plan.sum()),
                }
            )
    return pd.DataFrame(rows)


def cancellation(d):
    menu = lists()
    known = d[d.result.eq(OPEN)]
    pool = set(d.key)
    assert set(d.result) <= {MIXED, OPEN}
    rows = []
    for rule in ["none", "locked", "projects", "stable", "one_miss", "every_high"]:
        eligible = pool if rule == "none" else pool - set(known[known[rule]].key)
        for left, right in combinations(menu, 2):
            a, b = menu[left], menu[right]
            first = (a - b) & eligible
            second = (b - a) & eligible
            rows.append(
                {
                    "rule": rule,
                    "left": left,
                    "right": right,
                    "shared": len(a & b),
                    "first": len(first),
                    "second": len(second),
                    "lower": -len(second),
                    "upper": len(first),
                    "open": len(first | second),
                    "tied": not (first | second),
                    "one_side": bool(first) != bool(second),
                    "particle": bool(
                        {left, right} & {"ParticleGAN", "ParticleGAN repeat"}
                    ),
                }
            )
    full = pd.DataFrame(rows)
    return full, full.groupby("rule").agg(
        contrasts=("tied", "size"),
        guaranteed_ties=("tied", "sum"),
        one_can_gain=("one_side", "sum"),
        possible_differences=("open", "sum"),
        widest=("open", "max"),
    ).reset_index()


def run(check):
    c, _, y = inputs()
    cases = fixed(c, y)
    delta, comparison = cancellation(cases)
    value = costs(cases)
    for f, t in [
        ("medicines.csv", cases),
        ("costs.csv", value),
        ("differences.csv.gz", delta),
        ("methods.csv", comparison),
    ]:
        emit(f, t, check)
    print(value.iloc[0].to_dict())
    print(comparison[comparison.rule.isin(["none", "locked"])].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
