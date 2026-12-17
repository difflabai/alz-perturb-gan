"""Trace the preselected comparisons to drugs and identify remaining evidence gaps."""

import argparse

import numpy as np
import pandas as pd

from selective import STUDY, local, read, save


def audit(check):
    a = local("cases.csv.gz").join(local("outcomes.csv.gz"))
    x = local("quarter.csv.gz")
    l = read("individual_wells/levels.csv.gz", ["key", "pert_dose", "name", "growth"])
    l = l[l.pert_dose.eq(10)].set_index("key")
    s = read("parent_levels/current.csv", ["key", "free_peak_min_uM"]).set_index("key")
    records = []
    details = []
    for group in ("Listed", "Separate", "External"):
        c = x[x.scope.eq("High") & x.method.eq("Raw") & x.group.eq(group)].set_index(
            "row"
        )
        t = a.loc[c.index].copy()
        if not c.index.is_unique or t.dose.ne(10).any():
            raise ValueError("Rows")
        t["prediction"] = c.sign
        t["outcome"] = np.sign(
            t["transfer" if group == "External" else "original"].astype(float)
        )
        t["matched"] = 0.5 + 0.5 * t.prediction * t.outcome
        t["check"] = group
        for k in ("left", "right"):
            t[k + "_name"] = t[k].map(l.name)
            t[k + "_growth"] = t[k].map(l.growth)
            t[k + "_in_range"] = pd.to_numeric(
                t[k].map(s.free_peak_min_uM).replace("", np.nan)
            ).ge(10)
        if (
            not t.fit.eq(t.left_in_range & t.right_in_range).all()
            or not t["clear"]
            .eq(t.left_growth.eq("clear") & t.right_growth.eq("clear"))
            .all()
        ):
            raise ValueError("Filters disagree")
        warn = t.left_growth.eq("warning") | t.right_growth.eq("warning")
        rec = {
            "group": group,
            "drugs": len(set(t.left) | set(t.right)),
            "selected": len(t),
            "match": int(t.matched.eq(1).sum()),
            "tie": int(t.matched.eq(0.5).sum()),
            "both_in_range": int(t.fit.sum()),
            "low_growth": int(warn.sum()),
            "unknown_growth": int((~warn & ~t.clear).sum()),
            "adequate_growth": int(t.clear.sum()),
            "both_checks": int((t.fit & t.clear).sum()),
        }
        records.append(rec)
        t["higher_on_first"] = np.where(
            t.prediction > 0,
            t.left_name,
            np.where(t.prediction < 0, t.right_name, "Tie"),
        )
        t["higher_on_check"] = np.where(
            t.outcome > 0, t.left_name, np.where(t.outcome < 0, t.right_name, "Tie")
        )
        keep = [
            "check",
            "left",
            "right",
            "left_name",
            "right_name",
            "higher_on_first",
            "higher_on_check",
            "matched",
            "left_growth",
            "right_growth",
            "left_in_range",
            "right_in_range",
            "fit",
            "clear",
        ]
        details.append(t[keep].rename_axis("row").reset_index())
    d = pd.concat(details, ignore_index=True)
    save("growth.csv", pd.DataFrame(records), check)
    save("pairs.csv.gz", d, check)
    goal = "External" if STUDY == "osteo" else "Listed"
    save("examples.csv", d[d.check.eq(goal)], check)
    z = local("ranges.csv")
    result = []
    for (group, scope, method), t in z.groupby(
        ["group", "scope", "method"], sort=False
    ):
        y = t[t.axis.eq("Family")].iloc[0]
        one = {
            "group": group,
            "scope": scope,
            "method": method,
            "eligible": y.eligible,
            "kept": y.retained,
            "drugs": y.drugs,
            "plates": "" if group == "External" else y.plates,
            "all_pct": f"{y.all_accuracy * 100:.1f}",
            "quarter_pct": f"{y.accuracy * 100:.1f}",
            "family_low": f"{y.quarter_low * 100:.1f}",
            "family_high": f"{y.quarter_high * 100:.1f}",
            "passes_here": bool(t.usable.all()),
            "beats_simple_here": bool(t.beats_simple.all()),
        }
        result.append(one)
    save("comparison.csv", pd.DataFrame(result), check)
    print(STUDY, goal, records[2 if goal == "External" else 0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    audit(parser.parse_args().check)
