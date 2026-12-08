"""Cross-check off-drug snapshots with prior-year use, psychosis and functional stage."""

import argparse
from pathlib import Path

import pandas as pd

from evaluate import comparisons
from medication_data import BASE, FOLLOW, MED, outcomes, records, table
from predict_medication import forecasts_frame


def confirmation(cache, write):
    d = outcomes(
        records(
            cache,
            BASE
            + FOLLOW
            + ["AP_Status_1", "AP_Assess_1", "Antipsy_3_level_1", "FAST_1"],
        )
    )
    users = d[d[MED].eq(1)].copy()
    users["past_use_recorded"] = (
        users.AP_Status_1.eq(1)
        & users.AP_Assess_1.eq(2)
        & users.Antipsy_3_level_1.eq(1)
    )
    users["history_conflict"] = users.AP_Status_1.eq(2) & users.Antipsy_3_level_1.eq(0)
    users["function_change"] = users.FAST_1 - users.FAST_0
    assert (users.past_use_recorded | users.history_conflict)[users.off].all()
    users["confirmed"] = users.success & users.past_use_recorded
    users["stable_function"] = users.success & users.function_change.le(0)
    rows = []
    for arm, g in users.groupby("arm"):
        s = g[g.success]
        sub = s[s.FAST_0.lt(7)]
        rows.append(
            {
                "arm": arm,
                "baseline_users": len(g),
                "off": g.off.sum(),
                "off_history_agrees": (g.off & g.past_use_recorded).sum(),
                "off_history_conflicts": (g.off & g.history_conflict).sum(),
                "off_stable": len(s),
                "off_stable_history_agrees": s.past_use_recorded.sum(),
                "off_stable_history_conflicts": s.history_conflict.sum(),
                "off_stable_worse_psychosis": s.psychosis_change.gt(0).sum(),
                "off_stable_missing_psychosis": s.psychosis_change.isna().sum(),
                "off_stable_stage7_at_entry": s.FAST_0.eq(7).sum(),
                "off_stable_paired_stage": s.function_change.count(),
                "off_stable_worse_stage": s.function_change.gt(0).sum(),
                "below_stage7_paired": sub.function_change.count(),
                "below_stage7_worse": sub.function_change.gt(0).sum(),
                "off_stable_and_stage_maintained": g.stable_function.sum(),
            }
        )
    table(pd.DataFrame(rows), "confirmation.csv", write)
    homes = d[["home", "block", "arm"]].drop_duplicates().sort_values("home")
    table(
        comparisons(
            users, homes, {key: users[key] for key in ["confirmed", "stable_function"]}
        ),
        "confirmed_contrasts.csv",
        write,
    )
    pred = forecasts_frame(include_balanced=True)
    merged = pred.merge(
        users[["confirmed", "success"]],
        left_on="id",
        right_index=True,
        validate="many_to_one",
    )
    sel = []
    for (block, method), g in merged.groupby(["block", "method"]):
        sel.append(
            {
                "block": block,
                "method": method,
                "slots": g.selected.sum(),
                "confirmed_in_block": g.confirmed.sum(),
                "reached_primary": g.selected @ g.success,
                "reached_confirmed": g.selected @ g.confirmed,
            }
        )
    table(pd.DataFrame(sel), "history_checked_selections.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    confirmation(a.cache, a.write)
