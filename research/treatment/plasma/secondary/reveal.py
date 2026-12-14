"""Evaluate the locked off-target assay predictions at the parent and assay levels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from match import adjudicate, clinical, tables
from predict_extra import METHODS
from secondary import HERE, library, publish

SEED = 125099


def measured_scores(d):
    known = d[d.positive.notna()]
    if known.positive.nunique() == 2:
        return {m: average_precision_score(known.positive, known[m]) for m in METHODS}
    return dict.fromkeys(METHODS, np.nan)


def assess(pred, d):
    merged = pred.merge(
        d[["key", "label", "positive"]],
        on=["key", "label"],
        how="left",
        validate="one_to_one",
    )
    summary = []
    selections = []
    ranked = []
    for k, s in merged.groupby("key"):
        valid = s.positive.notna()
        aps = measured_scores(s)
        for m in METHODS:
            order = s.sort_values([m, "label"], ascending=[False, True])
            for group, panel in [
                ("reported", order.loc[valid.loc[order.index]]),
                ("all", order),
            ]:
                if group == "reported" and len(panel) < 20:
                    continue
                picks = panel.iloc[:5]
                ranked.append(
                    {
                        "pool": group,
                        "key": k,
                        "method": m,
                        "n": len(panel),
                        "known": int(valid.sum()),
                        "events": int(s.positive.sum()),
                        "hits": int(picks.positive.sum()),
                        "unknown": int(picks.positive.isna().sum()),
                        "ap": aps[m],
                    }
                )
                for position, r in enumerate(picks.itertuples(), 1):
                    selections.append(
                        {
                            "pool": group,
                            "key": k,
                            "method": m,
                            "rank": position,
                            "label": r.label,
                            "event": r.positive,
                        }
                    )
    indiv = pd.DataFrame(ranked)
    for (group, m), z in indiv.groupby(["pool", "method"]):
        assays = merged.loc[merged.key.isin(z.key) & merged.positive.notna()]
        summary.append(
            {
                "pool": group,
                "method": m,
                "drugs": len(z),
                "event_drugs": z.ap.count(),
                "known": len(assays),
                "events": assays.positive.sum(),
                "chosen": len(z) * 5,
                "hits": z.hits.sum(),
                "unknown": z.unknown.sum(),
                "precision": z.hits.mean() / 5,
                "macro_ap": z.ap.mean(),
                "pooled_ap": measured_scores(assays)[m],
            }
        )
    return pd.DataFrame(summary), indiv, pd.DataFrame(selections)


def paired(per):
    t = per.loc[per.pool == "reported"]
    rng = np.random.default_rng(SEED)
    diff = []
    for col in ["hits", "ap"]:
        wide = t.pivot(index="key", columns="method", values=col).dropna()
        if len(wide) == 0:
            continue
        draw = rng.integers(len(wide), size=(10000, len(wide)))
        for ref in ["nearest", "prevalence"]:
            delta = (wide.kernel - wide[ref]).values
            lo, hi = np.quantile(delta[draw].mean(axis=1), [0.025, 0.975])
            diff.append(
                {
                    "metric": col,
                    "baseline": ref,
                    "n": len(delta),
                    "wins": (delta > 0).sum(),
                    "losses": (delta < 0).sum(),
                    "gain": delta.mean(),
                    "lower": lo,
                    "upper": hi,
                }
            )
    return pd.DataFrame(diff)


def benchmarking(pred, d):
    out = []
    differences = []
    runs = []
    training = pred.loc[pred.split == "ordinary"]
    all_labels = set.intersection(
        *[set(x.label) for _, x in training.groupby("fraction")]
    )
    uncommon = set(pred.loc[pred.split == "scaffold", "label"])
    shared = set(training.loc[training.fraction == 1, "label"]) & uncommon
    for fraction, z in training.groupby("fraction"):
        runs.extend(
            [
                ("ordinary", fraction, z),
                ("learning", fraction, z.loc[z.label.isin(all_labels)]),
            ]
        )
    for split, z in pred.loc[(pred.fraction == 1) & pred.label.isin(shared)].groupby(
        "split"
    ):
        runs.append(("common_" + split, 1.0, z))
    for key, frac, p in runs:
        s, per, picks = assess(p, d)
        out.append(
            s.assign(comparison=key, fraction=frac, assay_groups=p.label.nunique())
        )
        if key == "ordinary" and frac == 1.0:
            main = picks
            individuals = per
        if frac == 1.0:
            delta = paired(per)
            if not delta.empty:
                differences.append(delta.assign(comparison=key))
    comparisons = pd.concat(differences, ignore_index=True)
    win = comparisons.loc[comparisons.comparison.isin(["ordinary", "common_scaffold"])]
    lower = win.loc[(win.comparison == "ordinary") & (win.baseline == "nearest")]
    assert len(win) == 8 and len(lower) == 2
    print("Predictor qualifies", bool((win.gain > 0).all() & (lower.lower > 0).all()))
    return {
        "metrics": pd.concat(out, ignore_index=True),
        "individual": individuals,
        "comparison": comparisons,
        "picks": main,
    }


def exposures(folder, d, candidates):
    ref = library()
    clinical_data = clinical(folder).query("unambiguous")
    rep = ref.loc[ref.full.isin(candidates.full)].copy()
    z = candidates[["key", "clinical", "linked"]].merge(
        clinical_data[
            ["key", "active", "total_uM", "free_uM", "peak_source", "ppb_source"]
        ],
        on="key",
        validate="one_to_one",
        how="left",
    )
    z = z.merge(
        d.groupby("key").size().rename("tested"),
        left_on="key",
        right_index=True,
        how="left",
    )
    z["tested"] = z.tested.fillna(0).astype(int)
    z["eligible"] = z.active.eq(True) & z.tested.gt(0)
    z["projects"] = z.key.map(
        rep.groupby("key").disease.apply(lambda rows: " + ".join(sorted(set(rows))))
    )
    b = d[["key", "label", "op", "ac50", "source_free"]].merge(
        z, on="key", validate="many_to_one"
    )
    use = b.loc[b.eligible].copy()
    assert np.isclose(use.source_free, use.free_uM, rtol=1e-6, atol=1e-10).all()
    for label, factor in [("low", 1 / 3), ("base", 1.0), ("high", 3.0)]:
        peak = np.minimum(use.total_uM, use.free_uM * factor)
        use[label] = adjudicate(use.op, use.ac50, 10 * peak)
        temp = use.groupby("key")[label]
        z = z.join(temp.sum().rename(label + "_flags"), on="key")
        z = z.join(
            temp.apply(lambda a: a.isna().sum()).rename(label + "_unknown"), on="key"
        )
    use["margin"] = use.ac50 / use.free_uM
    flags = use.loc[
        use.high.eq(1) | use.high.isna(),
        [
            "projects",
            "clinical",
            "label",
            "op",
            "ac50",
            "free_uM",
            "margin",
            "low",
            "base",
            "high",
        ],
    ]
    flags = flags.rename(
        columns={"ac50": "ac50_uM_or_bound", "margin": "ratio_or_bound"}
    )
    cmp = rep.loc[rep.nominal_nM.notna()].drop_duplicates(
        ["disease", "panel", "name", "nominal_nM", "key"]
    )
    levels = cmp[["disease", "panel", "name", "key", "nominal_nM"]].merge(
        b[["key", "label", "op", "ac50"]], on="key"
    )
    levels["exceeds_half"] = adjudicate(
        levels.op, levels.ac50, levels.nominal_nM / 1000
    )
    levels = levels.rename(columns={"exceeds_half": "nominal_at_least_ac50"})
    counts = (
        levels.groupby(["disease", "panel", "name", "nominal_nM"])
        .nominal_at_least_ac50.agg(["size", "sum", "count"])
        .reset_index()
    )
    counts["unknown"] = counts["size"] - counts["count"]
    near = levels.loc[levels.nominal_at_least_ac50.eq(1)].copy()
    return {
        "drug_margins": z,
        "concentration_flags": flags.sort_values(
            ["clinical", "ratio_or_bound", "label"]
        ),
        "nominal": counts.drop(columns="count").rename(
            columns={"sum": "flags", "size": "assays"}
        ),
        "nominal_flags": near.drop(columns="nominal_at_least_ac50"),
    }


def run(folder, write):
    pred = pd.read_csv(HERE / "forecast.csv")
    assert len(pred) == 13984
    d, t, m, stats = tables(folder, True)
    publish({"alignment": m}, False)
    assert set(t.key) == set(pred.key)
    out = benchmarking(pred, d)
    print(
        out["metrics"]
        .query("fraction==1 & comparison=='ordinary'")
        .round(4)
        .to_string(index=False)
    )
    print(
        out["comparison"]
        .query("comparison=='ordinary'")
        .round(4)
        .to_string(index=False)
    )
    out.update(exposures(folder, d, t))
    out["test_audit"] = stats
    z = out["drug_margins"]
    print(
        "Measured",
        z.eligible.sum(),
        "eligible parents,",
        z.loc[z.eligible, "tested"].sum(),
        "measurements",
    )
    print(z.filter(regex="flags|unknown").sum())
    publish(out, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    run(args.folder, args.write)
