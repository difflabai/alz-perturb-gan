"""Evaluate frozen forecasts and calculate decision-relevant clinical uncertainty."""

import numpy as np
import pandas as pd
from scipy.stats import norm
from train import ROOT, program_pairs

BASELINES = ["zero", "same", "half", "linear", "empirical"]


def write(d, name):
    d.to_csv(ROOT / name, index=False, float_format="%.10f")


def holdout(frozen):
    directory = ROOT.parent / "trial_replication"
    trials = pd.concat(
        [
            pd.read_csv(directory / "anchors.csv").assign(role="anchor"),
            pd.read_csv(directory / "confirmations.csv").assign(role="confirmation"),
        ],
        ignore_index=True,
    )
    scores = program_pairs(trials).rename(columns={"y": "observed"})
    forecasts = frozen[frozen.panel == "holdout"]
    result = forecasts.merge(
        scores[["key", "observed"]], on="key", validate="many_to_one"
    )
    if len(result) != len(forecasts) or result.key.nunique() != 4:
        raise ValueError("Incomplete local program outcomes")
    result["absolute_error"] = (result.prediction - result.observed).abs()
    write(
        result[["key", "method", "observed", "prediction", "absolute_error"]],
        "holdout.csv",
    )
    return result.groupby("method").absolute_error.mean()


def supplement(frozen):
    observed = pd.read_csv(ROOT / "vitamin_d_outcomes.csv")
    anchors = pd.read_csv(ROOT / "vitamin_d_anchors.csv").set_index("key")
    merged = frozen[frozen.panel == "supplement"].merge(
        observed, on="key", how="left", validate="many_to_many"
    )
    if (
        observed.study.duplicated().any()
        or merged.ratio.isna().any()
        or set(observed.key) != set(anchors.index)
    ):
        raise ValueError("Supplement comparison identities do not match")
    merged["abs_log_error"] = np.abs(np.log(merged.forecast_ratio / merged.ratio))
    merged["inside_published_ci"] = merged.forecast_ratio.between(
        merged.lower, merged.upper
    )
    write(
        merged[
            [
                "key",
                "study",
                "method",
                "forecast_ratio",
                "ratio",
                "abs_log_error",
                "inside_published_ci",
            ]
        ],
        "supplement_scores.csv",
    )
    comparisons = []
    precision = []
    for v in observed.itertuples():
        a = anchors.loc[v.key]
        ase = np.log(a.upper / a.lower) / 3.92
        se = np.log(v.upper / v.lower) / 3.92
        # Independent populations. The ratio of the two ratios measures effect drift.
        gap = np.log(v.ratio / a.ratio)
        width = 1.96 * np.hypot(se, ase)
        comparisons.append(
            {
                "key": v.key,
                "study": v.study,
                "ratio": v.ratio,
                "lower": v.lower,
                "upper": v.upper,
                "target_over_anchor": np.exp(gap),
                "drift_low": np.exp(gap - width),
                "drift_high": np.exp(gap + width),
                "allows_10pct_benefit": v.lower <= 0.9,
                "allows_10pct_harm": v.upper >= 1.1,
            }
        )
        for rr in (0.8, 0.9, 1.1):
            required_se = abs(np.log(rr)) / (norm.ppf(0.975) + norm.ppf(0.8))
            factor = (se / required_se) ** 2
            precision.append(
                {
                    "study": v.study,
                    "ratio_to_detect": rr,
                    "achieved_se": se,
                    "required_se": required_se,
                    "information_multiplier": factor,
                    "analyzed_population": v.n,
                    "approx_people": int(np.ceil(v.n * factor)),
                }
            )
    write(pd.DataFrame(comparisons), "compatibility.csv")
    write(pd.DataFrame(precision), "precision.csv")
    return merged[merged.primary_analysis == 1].set_index("method")


def main():
    frozen = pd.read_csv(ROOT / "forecasts.csv")
    longer = holdout(frozen)
    trial = supplement(frozen)
    assert trial.index.is_unique and len(trial) == len(longer)
    methods = trial[["abs_log_error", "supported"]].join(longer.rename("holdout_mae"))
    methods["advance"] = False
    for method in ("primary", "challenger"):
        m = methods.loc[method]
        methods.loc[method, "advance"] = bool(
            m.supported
            and (m.holdout_mae < methods.loc[BASELINES, "holdout_mae"]).all()
            and (m.abs_log_error < methods.loc[BASELINES, "abs_log_error"]).all()
        )
    write(methods.reset_index(), "decision.csv")


if __name__ == "__main__":
    main()
