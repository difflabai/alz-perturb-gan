"""Check held-out decisions and corroboration of the cognitive signal at 26 weeks."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.stats.proportion import confint_proportions_2indep

from sources import EVENTS, HERE, table


def adjusted(df, endpoint):
    baseline, late = endpoint + "0", endpoint + "6"
    d = df[[baseline, late, "age", "arm"]].dropna()
    x = np.column_stack(
        [np.ones(len(d)), d.arm, d[baseline] - d[baseline].mean(), d.age - d.age.mean()]
    )
    inv = np.linalg.inv(x.T @ x)
    coeff = inv @ x.T @ d[late]
    resid = d[late].to_numpy() - x @ coeff
    leverage = np.einsum("ij,jk,ik->i", x, inv, x)
    meat = (x * (resid / (1 - leverage))[:, None]).T @ (
        x * (resid / (1 - leverage))[:, None]
    )
    se = np.sqrt((inv @ meat @ inv)[1, 1])
    half = t.ppf(0.975, len(d) - x.shape[1]) * se
    groups = d.groupby("arm")
    means = groups[late].mean()
    change = groups[late].mean() - groups[baseline].mean()
    return {
        "n_placebo": len(d[d.arm == 0]),
        "n_active": len(d[d.arm == 1]),
        "mean_placebo": means[0],
        "mean_active": means[1],
        "raw_difference": means[1] - means[0],
        "placebo_change": change[0],
        "active_change": change[1],
        "difference_in_changes": change[1] - change[0],
        "adjusted": coeff[1],
        "low": coeff[1] - half,
        "high": coeff[1] + half,
    }


def risk_row(name, d, positive):
    groups = d.assign(yes=positive.astype(int)).groupby("arm").yes.agg(["sum", "size"])
    a, na = groups.loc[1].tolist()
    p, np_ = groups.loc[0].tolist()
    low, high = confint_proportions_2indep(
        a, na, p, np_, method="newcomb", compare="diff"
    )
    return {
        "measure": name,
        "active_yes": a,
        "active_total": na,
        "placebo_yes": p,
        "placebo_total": np_,
        "difference": a / na - p / np_,
        "low": low,
        "high": high,
    }


def evaluate(write):
    d = pd.read_csv(HERE / "participants.csv")
    preds = pd.read_csv(HERE / "forecasts.csv")
    known = d.dropna(subset=["late_adas", "late_dsrs"]).copy()
    known["joint"] = (known.late_adas >= 0) & (known.late_dsrs >= 0)
    risks = [risk_row("maintained_both_week26", known, known.joint)]
    for c in [
        "ae_composite",
        *(v.lower().replace(" ", "_") for v in EVENTS),
        "increased_appetite",
        "weight_gain",
    ]:
        risks.append(risk_row(c, d, d[c]))
    mmse_known = d.dropna(subset=["mmse0", "mmse6"])
    risks.append(
        risk_row(
            "maintained_mmse_week26", mmse_known, mmse_known.mmse6 >= mmse_known.mmse0
        )
    )
    table(pd.DataFrame(risks), "observed_risks.csv", write)
    r = risks[0]
    amin = r["active_yes"] / 15
    amax = (r["active_yes"] + 15 - r["active_total"]) / 15
    pmin = r["placebo_yes"] / 14
    pmax = (r["placebo_yes"] + 14 - r["placebo_total"]) / 14
    table(
        pd.DataFrame(
            [
                {
                    "randomized_active": 15,
                    "randomized_placebo": 14,
                    "active_observed": r["active_total"],
                    "placebo_observed": r["placebo_total"],
                    "lower_difference": amin - pmax,
                    "upper_difference": amax - pmin,
                }
            ]
        ),
        "missing_bounds.csv",
        write,
    )
    effects = []
    influence = []
    for endpoint in ("mmse", "adas", "dsrs", "qol"):
        effects.append(dict(endpoint=endpoint, **adjusted(d, endpoint)))
        for key in d.loc[d[endpoint + "6"].notna() & d[endpoint + "0"].notna(), "key"]:
            influence.append(
                (endpoint, key, adjusted(d[d.key != key], endpoint)["adjusted"])
            )
    table(pd.DataFrame(effects), "treatment_effects.csv", write)
    table(
        pd.DataFrame(influence, columns=["endpoint", "omitted", "adjusted_difference"]),
        "leave_one_out.csv",
        write,
    )
    checked = preds.merge(
        known[["key", "arm", "fold", "joint", "early_mmse"]],
        on=["key", "arm", "fold"],
        validate="many_to_one",
    )
    results = []
    for (method, step), g in checked.groupby(["method", "updates"]):
        assert g.key.is_unique and set(g.key) == set(known.key)
        flag = g.prob_maintenance < 0.2
        for arm, sel in [
            ("both", np.ones(len(g), dtype=bool)),
            ("active", g.arm == 1),
            ("placebo", g.arm == 0),
        ]:
            results.append(
                (
                    method,
                    step,
                    arm,
                    sel.sum(),
                    g.joint[sel].sum(),
                    flag[sel].sum(),
                    (flag[sel] & g.joint[sel]).sum(),
                    (
                        (g.prob_maintenance[sel] - g.joint[sel].astype(float)) ** 2
                    ).mean(),
                )
            )
    for arm, g in [
        ("both", known),
        ("active", known[known.arm == 1]),
        ("placebo", known[known.arm == 0]),
    ]:
        flag = g.early_mmse <= 0
        results.append(
            (
                "retain_only_mmse_gain",
                0,
                arm,
                len(g),
                g.joint.sum(),
                flag.sum(),
                (flag & g.joint).sum(),
                np.nan,
            )
        )
    model = pd.DataFrame(
        results,
        columns=[
            "method",
            "updates",
            "arm",
            "evaluable",
            "maintainers",
            "flagged",
            "missed_maintainers",
            "brier",
        ],
    )
    table(model, "model_scores.csv", write)
    primary_rows = preds.query("method == 'primary' and updates == 3000").merge(
        d[["key", "arm", "fold", "early_mmse", "late_adas", "late_dsrs"]],
        on=["key", "arm", "fold"],
        validate="one_to_one",
    )
    assert set(primary_rows.key) == set(d.key)
    primary_rows["flagged"] = primary_rows.prob_maintenance < 0.2
    primary_rows["maintained"] = (
        (primary_rows.late_adas >= 0) & (primary_rows.late_dsrs >= 0)
    ).where(primary_rows.late_adas.notna() & primary_rows.late_dsrs.notna())
    table(primary_rows, "participant_decisions.csv", write)
    # Post-scoring sensitivity: does arm information help a simple frequency forecast?
    pooled_rows = []
    for fold in sorted(d.fold.unique()):
        train = known[known.fold != fold]
        test = known[known.fold == fold]
        pooled_rows.extend(
            (row.key, fold, train.joint.mean(), row.joint) for row in test.itertuples()
        )
    pooled = pd.DataFrame(
        pooled_rows, columns=["key", "fold", "training_joint_rate", "joint"]
    )
    pooled["squared_error"] = (
        pooled.training_joint_rate - pooled.joint.astype(float)
    ) ** 2
    table(pooled, "pooled_baseline_sensitivity.csv", write)
    # Directly link independently observed cognitive, severity and safety outcomes.
    markers = []
    for arm, g in known.groupby("arm"):
        for category, sub in [
            ("all_known", g),
            ("mmse3_gained", g[g.early_mmse > 0]),
            ("mmse3_flat_or_fell", g[g.early_mmse <= 0]),
            ("mmse3_missing", g[g.early_mmse.isna()]),
        ]:
            markers.append(
                (
                    arm,
                    category,
                    len(sub),
                    sub.joint.sum(),
                    ((sub.mmse6 - sub.mmse0) > 0).sum(),
                    sub.ae_composite.sum(),
                )
            )
    table(
        pd.DataFrame(
            markers,
            columns=[
                "arm",
                "early_status",
                "evaluable",
                "joint_maintainers",
                "later_mmse_gains",
                "any_composite_event",
            ],
        ),
        "concordance.csv",
        write,
    )
    final = model.query("arm=='both' and (updates==3000 or updates==0)")
    primary = final[final.method == "primary"].iloc[0]
    best = final[
        final.method.isin(["arm_prevalence", "nearest_measured", "early_joint_status"])
    ].brier.min()
    eligible = (
        primary.flagged >= 0.2 * primary.evaluable
        and primary.missed_maintainers == 0
        and primary.brier < best
    )
    print(final.to_string(index=False), "\nUse abbreviated follow-up:", bool(eligible))
    print(pd.DataFrame(effects).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    evaluate(p.parse_args().write)
