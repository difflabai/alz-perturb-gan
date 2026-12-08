"""Measure quality of life, agitation and loss to follow-up after the offer list is frozen."""

import argparse
from pathlib import Path

import pandas as pd
from wheld_data import FEATURES, OUTCOME, change, records, save

EXTRA = [
    "CMAI_items_1",
    "DEMQOL_patient_0",
    "DEMQOL_patient_1",
    "FAST_1",
    "Antipsy_current_YN",
    "Antipsy_current_YN_1",
    "Death_new",
    "base_foll",
]


def outcomes(cache, held=False):
    d = records(cache, [*FEATURES, OUTCOME, *EXTRA], offset=625 if held else 0)
    d["qchange"] = change(d[OUTCOME], d.DEMQOL_proxy_0)
    d["achange"] = change(d.CMAI_items_1, d.CMAI_items_0)
    d["self_change"] = change(d.DEMQOL_patient_1, d.DEMQOL_patient_0)
    d["documented"] = d.qchange.ge(0)
    d["gain3"] = d.qchange.ge(3)
    d["less_agitated"] = d.achange.lt(0)
    d["both_gains"] = d.qchange.gt(0) & d.less_agitated
    d["stage_stable_or_better"] = d.FAST_1.le(d.FAST_0)
    d["q_observed"] = d.qchange.notna()
    d["qol_improved"] = d.qchange.gt(0)
    d["died_no_followup"] = d.Death_new.eq(1)
    return d


def clinical(cache, write):
    d = outcomes(cache)
    rows = []
    for sample, sub in [
        ("all", d),
        ("development", d[d.block != 3]),
        ("held", d[d.block == 3]),
    ]:
        for arm, g in sub.groupby("arm"):
            meds = g[["Antipsy_current_YN", "Antipsy_current_YN_1"]].dropna()
            row = {
                "sample": sample,
                "arm": arm,
                "residents": len(g),
                "homes": g.home.nunique(),
                "followup_flag": g.base_foll.sum(),
                "missing_death_status": g.Death_new.isna().sum(),
                "died_also_completed": g.Death_new.eq(2).sum(),
                "died_no_followup": g.died_no_followup.sum(),
                "paired_proxy": g.qchange.count(),
                "proxy_maintained": g.documented.sum(),
                "proxy_gained_3": g.gain3.sum(),
                "mean_proxy_change": g.qchange.mean(),
                "paired_agitation": g.achange.count(),
                "less_agitated": g.less_agitated.sum(),
                "mean_agitation_change": g.achange.mean(),
                "both_scales_paired": g[["qchange", "achange"]].dropna().shape[0],
                "proxy_improved_and_less_agitated": g.both_gains.sum(),
                "paired_self_reports": g.self_change.count(),
                "self_maintained": g.self_change.ge(0).sum(),
                "mean_self_change": g.self_change.mean(),
                "paired_fast": g[["FAST_0", "FAST_1"]].dropna().shape[0],
                "fast_stable_or_better": g.stage_stable_or_better.sum(),
                "paired_medication": len(meds),
                "on_antipsychotic_baseline_among_pairs": meds.iloc[:, 0].sum(),
                "stopped": ((meds.iloc[:, 0] == 1) & (meds.iloc[:, 1] == 0)).sum(),
                "started": ((meds.iloc[:, 0] == 0) & (meds.iloc[:, 1] == 1)).sum(),
            }
            # Bounds assume known deaths without examination cannot have an observed
            # 9-month benefit. The other missing paired measurements are unrestricted.
            unknown = (~g.q_observed) & (~g.died_no_followup)
            row["potential_success_lower"] = g.documented.mean()
            row["potential_success_upper"] = (g.documented | unknown).mean()
            rows.append(row)
    save(pd.DataFrame(rows), "clinical_outcomes.csv", write)
    agree = d[d.block == 3].dropna(subset=["self_change", "qchange"])
    report = (
        agree.assign(
            proxy_maintained=agree.qchange >= 0, self_maintained=agree.self_change >= 0
        )
        .groupby(["arm", "proxy_maintained", "self_maintained"])
        .size()
        .rename("people")
        .reset_index()
    )
    save(report, "proxy_and_self.csv", write)
    q = d[
        [
            "arm",
            "home",
            "block",
            "documented",
            "gain3",
            "less_agitated",
            "both_gains",
            "q_observed",
            "stage_stable_or_better",
            "died_no_followup",
        ]
    ]
    byhome = q.groupby(["block", "home", "arm"]).mean()
    byhome["residents"] = d.groupby(["block", "home", "arm"]).size()
    save(byhome.reset_index(), "observed_home_outcomes.csv", write)
    return d, byhome.reset_index()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    clinical(a.cache, a.write)
