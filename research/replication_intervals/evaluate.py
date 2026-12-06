"""Compare the frozen intervals with independent trial outcomes in clinical units."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from absolute_benefit.score import risk_difference


def write(table, filename):
    table.to_csv(ROOT / filename, index=False, float_format="%.10f")


def interval_metrics(frame):
    below = (frame.lower80 - frame.observed).clip(lower=0)
    above = (frame.observed - frame.upper80).clip(lower=0)
    return frame.assign(
        covered=(below + above).eq(0),
        absolute_error=(frame.estimate - frame.observed).abs(),
        interval_score=frame.upper80 - frame.lower80 + 10 * (below + above),
    )


def clinical_contrasts(evidence):
    rows = []
    for item in evidence["contrasts"]:
        if "events" in item:
            a, n, c, m = item["events"]
            # Input order is intervention, comparator. Report comparator minus intervention.
            lower, observed, upper = 100 * risk_difference(c, m, a, n)
            if "published_limits" in item:
                lower, upper = item["published_limits"]
        else:
            observed, lower, upper = item["estimate_and_limits"]
        if not lower <= observed <= upper:
            raise ValueError("Observed contrast outside sampling interval")
        rows.append(
            dict(
                endpoint=item["endpoint"],
                estimate=observed,
                lower95=lower,
                upper95=upper,
                scale=item["scale"],
                source=item["source"],
            )
        )
    return pd.DataFrame(rows)


def old_programs(frozen):
    old = ROOT.parent / "forecast_support"
    keys = ["panel", "key", "method"]
    prior = (
        pd.read_csv(old / "scores.csv")
        .query("panel != 'holdout'")
        .merge(
            pd.read_csv(old / "forecasts.csv")[
                keys + ["audit_prediction", "x", "eligible"]
            ],
            on=keys,
            suffixes=("", "_forecast"),
            validate="many_to_one",
        )
    )
    fallback = prior.loc[prior.method.eq("primary")].copy()
    fallback["method"] = "primary_with_fallback"
    fallback["audit_prediction"] = fallback.audit_prediction.where(
        fallback.eligible, fallback.x
    )
    prior = pd.concat([prior, fallback], ignore_index=True)
    prior = prior.merge(
        frozen[["method", "radius_standardized"]], on="method", validate="many_to_one"
    ).rename(columns={"audit_prediction": "estimate"})
    prior["lower80"] = prior.estimate - prior.radius_standardized
    prior["upper80"] = prior.estimate + prior.radius_standardized
    return interval_metrics(prior)


def main():
    evidence = json.loads((ROOT / "confirmation.json").read_text())
    plan = json.loads((ROOT / "pilot.json").read_text())
    contrasts = clinical_contrasts(evidence)
    write(contrasts, "clinical.csv")
    primary = contrasts.set_index("endpoint", verify_integrity=True).loc[
        evidence["primary"]
    ]
    if plan["scale"] != primary.scale:
        raise ValueError("Pilot and confirmation scales differ")
    forecast = pd.read_csv(ROOT / "forecasts.csv")
    result = interval_metrics(forecast.assign(observed=primary.estimate))
    write(result, "scores.csv")
    previous = old_programs(forecast)
    cols = ["key", "study", "method", "covered", "absolute_error", "interval_score"]
    current = result.assign(study=evidence["trial"])
    for field in ["absolute_error", "interval_score"]:
        current[field] /= current.unit
    cases = pd.concat([previous[cols], current[cols]], ignore_index=True)
    write(cases, "external_checks.csv")
    # Average several measurements of a single program before weighting programs equally.
    program = cases.groupby(["method", "key"])[cols[-3:]].mean()
    summary = program.groupby("method").mean().add_prefix("mean_program_")
    summary["programs"] = program.groupby("method").size()
    write(summary.reset_index(), "external_summary.csv")
    threshold = plan["threshold"]
    simple = result.loc[
        result.method.isin(["zero", "same", "half", "linear", "empirical"])
    ]
    decisions = []
    for row in result.itertuples():
        decisions.append(
            dict(
                method=row.method,
                rules_out_threshold_benefit=row.upper80 < threshold,
                rules_out_threshold_harm=row.lower80 > -threshold,
                beats_all_simple_on_both=bool(
                    (row.absolute_error < simple.absolute_error.min())
                    and (row.interval_score < simple.interval_score.min())
                ),
                trial_rules_out_threshold_benefit=bool(primary.upper95 < threshold),
                trial_rules_out_threshold_harm=bool(primary.lower95 > -threshold),
            )
        )
    write(pd.DataFrame(decisions), "decisions.csv")


if __name__ == "__main__":
    main()
