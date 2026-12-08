"""Check the discordant fourth profile against reported peak, time, AUC and Figure 1."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# isort: split
from clinical import correlation, observations
from cohort import HERE, book, profiles, table
from score_pk import selected


def reconcile(cache, write):
    d = profiles(cache, 28)
    first = profiles(cache, 1)
    extra = book(cache, 5)
    sheet = extra["Table S4"]
    pid = 4
    assert sheet.cell(2, 2 + pid).value == pid
    peak, tpeak, auc = (float(sheet.cell(i, 2 + pid).value) for i in (11, 12, 10))
    extra.close()
    assert tpeak == 0.5
    r = d.loc[pid]
    # Hold the predose, one-hour and four-hour concentrations as deposited.
    # Trapezoidal weights are 0.25, 0.5, 0.75, 1.5 and 1.0 hours.
    c2 = (auc - 0.25 * r.c0 - 0.5 * peak - 0.75 * r.c1 - r.c4) / 1.5
    scenarios = []
    forecasts = pd.read_csv(HERE / "forecasts.csv")
    obs, _ = observations(cache)
    for label, half, two in [
        ("deposited", r.c05, r.c2),
        ("summary_consistent", peak, c2),
    ]:
        repeat = d.copy()
        repeat.loc[pid, ["c05", "c2", "late", "total"]] = [
            half,
            two,
            two + r.c4,
            0.25 * r.c0 + 0.5 * half + 0.75 * r.c1 + 1.5 * two + r.c4,
        ]
        h = repeat.dropna()
        row = {
            "scenario": label,
            "person4_half": half,
            "person4_two": two,
            "person4_late": h.loc[pid, "late"],
            "person4_total": h.loc[pid, "total"],
            "mean_half": h.c05.mean(),
            "mean_two": h.c2.mean(),
            "mean_total": h.total.mean(),
            "sd_half": h.c05.std(),
            "sd_two": h.c2.std(),
            "raw_hour1_hits": selected(h.c1, h.late, 3)["recovered"],
        }
        for method in [
            "training_median",
            "proportional",
            "median_ratio",
            "log_ridge",
            "day1_area",
            "primary_3000_direct",
            "primary_3000_scaled",
            "primary_guarded",
        ]:
            pred = (
                forecasts[forecasts.method == method]
                .set_index("person")
                .late.reindex(h.index)
            )
            row[method + "_mae"] = (pred - h.late).abs().mean()
            row[method + "_hits"] = selected(pred, h.late, 3)["recovered"]
        q = pd.read_csv(HERE / "timing_2h.csv").set_index("person").predicted_c4
        training = first[first.fold != r.fold]
        q.loc[pid] = two * (training.c4 / training.c2).median()
        row["two_hour_c4_mae"] = (q - h.c4).abs().mean()
        row["two_hour_raw_hits_four"] = selected(h.c2, h.c4, 3)["recovered"]
        row["two_hour_pred_hits_four"] = selected(q, h.c4, 3)["recovered"]
        row["c1_vs_late_rho"] = spearmanr(h.c1, h.late).statistic
        pairs = obs[obs.arm == "active"].set_index("person").join(h.late)
        pairs["oligomer_log2_ratio"] = np.log2(pairs.oligomers_28 / pairs.oligomers_1)
        for measure in ("oligomers", "oligomer_log2_ratio", "cerad", "wms"):
            row[measure + "_rho"] = correlation(pairs, "late", measure)["spearman_rho"]
        scenarios.append(row)
    table("source_sensitivity.csv", pd.DataFrame(scenarios), write)
    agree = scenarios[1]
    assert all(
        np.isclose(round(agree[key], 1), expected)
        for key, expected in [
            ("mean_half", 12.5),
            ("mean_two", 6.1),
            ("sd_half", 13.3),
            ("sd_two", 5.3),
        ]
    )
    assert abs(agree["mean_total"] - 26.8) < 0.1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    reconcile(a.cache, a.write)
