"""Score frozen held-out probabilities and compare behavior on the matched treatment controls."""

import argparse

import numpy as np
import pandas as pd
from forecast import HERE, TRIAL, table


def score(write):
    observed = pd.read_csv(TRIAL / "participants.csv")[
        ["key", "fold", "arm", "late_adas", "late_dsrs"]
    ]
    observed["maintained"] = (
        observed[["late_adas", "late_dsrs"]]
        .min(axis=1, skipna=False)
        .ge(0)
        .astype(float)
    )
    missing = observed[["late_adas", "late_dsrs"]].isna().any(axis=1)
    observed.loc[missing, "maintained"] = np.nan
    samples = pd.read_csv(HERE / "seed_predictions.csv")
    ensemble = pd.read_csv(HERE / "predictions.csv").assign(seed="ensemble")
    data = pd.concat([ensemble, samples[samples.seed != 0]], ignore_index=True)
    ids = ["key", "fold", "assigned_arm", "method", "setting", "seed", "updates"]
    arms = (
        data.pivot(index=ids, columns="forecast_arm", values="probability")
        .reset_index()
        .rename(columns={0: "placebo", 1: "extract"})
    )
    arms["probability"] = np.where(arms.assigned_arm.eq(1), arms.extract, arms.placebo)
    arms["difference"] = arms.extract - arms.placebo
    df = arms.merge(
        observed.rename(columns={"arm": "assigned_arm"}),
        on=["key", "fold", "assigned_arm"],
        validate="many_to_one",
    )
    df["flagged"] = df.probability < 0.2
    df["error"] = (df.probability - df.maintained) ** 2
    results = []
    for group, panel in df.groupby(
        ["method", "setting", "seed", "updates"], sort=False
    ):
        ev = panel.dropna(subset=["maintained"])
        flagged = ev[ev.flagged]
        results.append(
            dict(zip(["method", "setting", "seed", "updates"], group))
            | {
                "evaluable": len(ev),
                "mean_probability": ev.probability.mean(),
                "observed": ev.maintained.mean(),
                "brier": ev.error.mean(),
                "flagged_measured": len(flagged),
                "flagged_maintainers": int(flagged.maintained.sum()),
                "flagged_missing": int((panel.flagged & panel.maintained.isna()).sum()),
                "median_abs_arm_gap": panel.difference.abs().median(),
                "largest_abs_arm_gap": panel.difference.abs().max(),
                "identical_arm_probabilities": int(panel.difference.eq(0).sum()),
            }
        )
    result = table(results, "clinical_scores.csv", write)
    final = df[
        (df.seed == "ensemble")
        & (
            ((df.setting == "primary") & (df.updates == 3000))
            | (df.setting == "reference")
        )
    ]
    table(final.sort_values(["key", "method"]), "clinical_decisions.csv", write)
    errors = (
        final.pivot(index=["assigned_arm", "key"], columns="method", values="error")
        .dropna()
        .sort_index()
    )
    assert len(errors) == 25 and len(observed) == 28
    # Paired stratified resampling keeps both forecasts and the two measurements together.
    rng = np.random.default_rng(27119)
    groups = [np.flatnonzero(errors.index.get_level_values(0) == arm) for arm in [0, 1]]
    ix = np.column_stack([rng.choice(g, (20000, len(g)), replace=True) for g in groups])
    rows = []
    r = result[
        (result.seed == "ensemble")
        & result.setting.isin(["primary", "reference"])
        & result.updates.isin([0, 3000])
    ]
    for name in ["shared", "arm_mean_corrected", "separate", "arm_frequency"]:
        for baseline in ["shared", "pooled_frequency"]:
            delta = (errors[name] - errors[baseline]).to_numpy()
            lo, hi = np.quantile(delta[ix].mean(axis=1), [0.025, 0.975])
            rows.append(
                {
                    "method": name,
                    "baseline": baseline,
                    "n": len(delta),
                    "brier_difference": delta.mean(),
                    "bootstrap_low": lo,
                    "bootstrap_high": hi,
                }
            )
    table(rows, "clinical_comparisons.csv", write)
    decision = []
    for name in ["arm_mean_corrected", "separate"]:
        v = r[(r.method == name) & (r.updates == 3000)].iloc[0]
        decision.append(
            {
                "method": name,
                "beats_both": bool(
                    all(
                        v.brier < errors[b].mean()
                        for b in ["shared", "pooled_frequency"]
                    )
                ),
                "flags_at_least_four": bool(v.flagged_measured >= 4),
                "no_missed_maintainers": bool(v.flagged_maintainers == 0),
            }
        )
    table(decision, "clinical_criteria.csv", write)
    contrasts = pd.read_csv(HERE / "arm_contrasts.csv")
    last = contrasts[
        (contrasts.updates == 3000) & contrasts.case.isin(["positive", "sham"])
    ]
    criteria = []
    for group, panel in last.groupby(["method", "setting", "seed"]):
        p = panel[panel.case == "positive"].iloc[0]
        s = panel[panel.case == "sham"].iloc[0]
        criteria.append(
            dict(zip(["method", "setting", "seed"], group))
            | {
                "positive_adas_contrast_sd": p.late_adas_contrast_sd,
                "positive_dsrs_contrast_sd": p.late_dsrs_contrast_sd,
                "sham_adas_contrast_sd": s.late_adas_contrast_sd,
                "sham_dsrs_contrast_sd": s.late_dsrs_contrast_sd,
                "positive_pass": min(p.late_adas_contrast_sd, p.late_dsrs_contrast_sd)
                >= 1,
                "sham_pass": max(
                    abs(s.late_adas_contrast_sd), abs(s.late_dsrs_contrast_sd)
                )
                < 0.25,
            }
        )
    table(criteria, "control_criteria.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    score(p.parse_args().write)
