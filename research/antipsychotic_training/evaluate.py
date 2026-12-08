"""Estimate medication transitions, randomized differences and held-home accuracy."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from medication_data import BASE, FOLLOW, MED, outcomes, records, table
from predict_medication import PRIMARY, PROB, forecasts_frame

NOW = MED + "_1"


def audit(d):
    rows = []
    for visit, suffix in [("entry", ""), ("month9", "_1")]:
        flag = d[MED + suffix]
        level = d["Antipsy_3_level" + suffix]
        prescribed = d["AP_Assess" + suffix]
        complete = d["AP_comp" + suffix]
        history = d["AP_Status" + suffix]
        dose = d["kAP_Dose_cpz" + suffix]
        for arm, g in d.groupby("arm"):
            idx = g.index
            yes = flag.loc[idx].eq(1)
            row = {
                "visit": visit,
                "arm": arm,
                "residents": len(g),
                "current_yes": yes.sum(),
                "known_current": flag.loc[idx].count(),
                "completed_form": complete.loc[idx].eq(1).sum(),
                "current_yes_form_not_marked_complete": (
                    yes & ~complete.loc[idx].eq(1)
                ).sum(),
                "explicit_day_yes": prescribed.loc[idx].eq(1).sum(),
                "current_yes_with_explicit_day_yes": (
                    yes & prescribed.loc[idx].eq(1)
                ).sum(),
                "current_yes_with_positive_cpz": (yes & dose.loc[idx].gt(0)).sum(),
                "current_no_with_positive_cpz": (
                    flag.loc[idx].eq(0) & dose.loc[idx].gt(0)
                ).sum(),
                "three_level_disagreements": (
                    flag.loc[idx].notna()
                    & level.loc[idx].notna()
                    & (yes != level.loc[idx].eq(2))
                ).sum(),
                "three_level_paired": (
                    flag.loc[idx].notna() & level.loc[idx].notna()
                ).sum(),
                "current_yes_with_no_year_history": (
                    yes & history.loc[idx].eq(2)
                ).sum(),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def clinical_rows(d):
    rows = []
    for (arm, entry), g in d.groupby(["arm", MED], dropna=False):
        confirmed = g[NOW].notna() & g.change.notna()
        unknown = ~g[NOW].eq(1) & ~g.change.gt(0) & ~g.success & ~g.Death_new.eq(1)
        rows.append(
            {
                "arm": arm,
                "baseline_current": entry,
                "residents": len(g),
                "homes": g.home.nunique(),
                "med_known": g[NOW].count(),
                "on_at_followup": g[NOW].eq(1).sum(),
                "off_at_followup": g.off.sum(),
                "missing_med": g[NOW].isna().sum(),
                "paired_agitation": g.change.count(),
                "both_assessed": confirmed.sum(),
                "off_and_stable": g.success.sum(),
                "off_and_worse": (g.off & g.change.gt(0)).sum(),
                "off_agitation_unknown": (g.off & g.change.isna()).sum(),
                "on_and_stable": (g[NOW].eq(1) & g.change.le(0)).sum(),
                "on_and_worse": (g[NOW].eq(1) & g.change.gt(0)).sum(),
                "off_and_stable_psychosis": (
                    g.success & g.psychosis_change.le(0)
                ).sum(),
                "off_and_change_le3": (g.off & g.change.le(3)).sum(),
                "death_no_followup": g.Death_new.eq(1).sum(),
                "death_completed": g.Death_new.eq(2).sum(),
                "unknown_possible_success": unknown.sum(),
            }
        )
    return pd.DataFrame(rows)


def resamples(homes):
    rng = np.random.default_rng(702)
    w = np.zeros((4000, len(homes)), dtype=int)
    for ids in homes.groupby(["block", "arm"], sort=True).indices.values():
        w[:, ids] = rng.multinomial(
            len(ids), np.full(len(ids), 1 / len(ids)), size=len(w)
        )
    return w


def limits(x):
    return np.nanquantile(x, [0.025, 0.975])


def comparisons(d, totals, measures):
    rows = []
    for name, y in measures.items():
        byhome = (
            d.assign(y=y)
            .groupby(["home", "block", "arm"])
            .y.agg(["sum", "size"])
            .reset_index()
        )
        homes = totals.merge(byhome, on=["home", "block", "arm"], how="left").fillna(0)
        w = resamples(homes)
        for weighting in ["resident", "home_with_users"]:
            rates = []
            draws = []
            for arm in [0, 1]:
                g = homes.arm.eq(arm)
                count, n = homes["sum"].to_numpy()[g], homes["size"].to_numpy()[g]
                if weighting == "home_with_users":
                    count = np.divide(count, n, out=np.zeros_like(count), where=n > 0)
                    n = n > 0
                rates.append(count.sum() / n.sum())
                draws.append((w[:, g] @ count) / (w[:, g] @ n))
            lo, hi = limits(100 * (draws[1] - draws[0]))
            rows.append(
                {
                    "outcome": name,
                    "weighting": weighting,
                    "usual_percent": 100 * rates[0],
                    "wheld_percent": 100 * rates[1],
                    "difference_per100": 100 * (rates[1] - rates[0]),
                    "lower": lo,
                    "upper": hi,
                }
            )
    return pd.DataFrame(rows)


def evaluate_scores(d, totals, balanced=False):
    preds = forecasts_frame(balanced)
    reference = f"balanced_{PRIMARY}" if balanced else PRIMARY
    assert not preds.duplicated(["id", "method"]).any()
    assert set(preds.id) == set(d.index)
    target = d[["home", "block", "arm", "success"]].reset_index()
    joined = preds.merge(
        target, on=["id", "home", "block", "arm"], validate="many_to_one"
    )
    rows = []
    for scope, blocks in [("reserved", [3]), ("all", [1, 2, 3])]:
        p = joined[joined.block.isin(blocks)].copy()
        p["brier"] = (p.score - p.success.astype(float)) ** 2
        p["reached"] = p.selected * p.success
        homes = totals[totals.block.isin(blocks)].reset_index(drop=True)
        w = resamples(homes)
        ids = homes.home
        base = (
            p[p.method == reference]
            .groupby("home")
            .brier.sum()
            .reindex(ids, fill_value=0)
            .to_numpy()
        )
        n = (
            p[p.method == reference]
            .groupby("home")
            .size()
            .reindex(ids, fill_value=0)
            .to_numpy()
        )
        for method, g in p.groupby("method"):
            probabilistic = method in [*PROB, "pooled_rate"] or method.startswith(
                ("primary_", "challenger_", "balanced_")
            )
            losses = g.groupby("home").brier.sum().reindex(ids, fill_value=0).to_numpy()
            diffs = (w @ (losses - base)) / (w @ n) if probabilistic else [np.nan]
            lo, hi = limits(diffs) if probabilistic else (np.nan, np.nan)
            rows.append(
                {
                    "scope": scope,
                    "method": method,
                    "people": len(g),
                    "successes": g.success.sum(),
                    "slots": g.selected.sum(),
                    "reached": g.reached.sum(),
                    "brier": g.brier.mean() if probabilistic else np.nan,
                    "brier_improvement_of_primary": (losses - base).sum() / n.sum()
                    if probabilistic
                    else np.nan,
                    "lower_improvement": lo,
                    "upper_improvement": hi,
                }
            )
    return pd.DataFrame(rows)


def evaluate(cache, write):
    other = [
        k + s
        for k in [
            "AP_comp",
            "AP_Assess",
            "AP_Status",
            "Antipsy_3_level",
            "kAP_Dose_cpz",
        ]
        for s in ["", "_1"]
    ]
    d = outcomes(records(cache, BASE + FOLLOW + other))
    totals = d[["home", "block", "arm"]].drop_duplicates().sort_values("home")
    users = d[d[MED].eq(1)]
    assert len(users) == 141 and totals.home.nunique() == 67
    table(audit(d), "medication_coding.csv", write)
    clinical = clinical_rows(d)
    table(clinical, "observed_transitions.csv", write)
    table(
        comparisons(
            users,
            totals,
            {
                "documented_off_stable": users.success,
                "documented_off": users.off,
                "documented_off_stable_psychosis": users.success
                & users.psychosis_change.le(0),
                "documented_off_change_le3": users.off & users.change.le(3),
            },
        ),
        "randomized_comparisons.csv",
        write,
    )
    table(evaluate_scores(users, totals), "held_scores.csv", write)
    table(evaluate_scores(users, totals, balanced=True), "balanced_scores.csv", write)
    g = clinical[clinical.baseline_current.eq(1)].set_index("arm")
    low = g.off_and_stable / g.residents
    high = (g.off_and_stable + g.unknown_possible_success) / g.residents
    table(
        pd.DataFrame(
            [
                {
                    "usual_lower": low[0],
                    "usual_upper": high[0],
                    "wheld_lower": low[1],
                    "wheld_upper": high[1],
                    "worst_difference_per100": 100 * (low[1] - high[0]),
                    "best_difference_per100": 100 * (high[1] - low[0]),
                }
            ]
        ),
        "missing_bounds.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    evaluate(a.cache, a.write)
