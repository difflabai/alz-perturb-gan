"""Score locked absolute and cohort-calibrated forecasts, and contrast disjoint subgroups."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm

from sources import HERE, table


def score(target):
    f = pd.read_csv(HERE / "forecasts.csv").set_index("copies")
    rows, groups = [], []
    for population, endpoint, calibration, scale in [
        ("combined", "CDR-SB", "matched_spline", 0.67),
        ("combined", "CDR-SB", "primary_trial_MMRM", 0.70),
        ("combined", "CDR-SB", "source_only", 0.45),
        ("combined", "iADRS", "matched_spline", 2.92),
        ("low_medium", "CDR-SB", "matched_spline", 0.68),
        ("low_medium", "iADRS", "matched_spline", 3.25),
    ]:
        d = (
            target[(target.population == population) & (target.endpoint == endpoint)]
            .set_index("copies")
            .loc[f.index]
        )
        n = d.active_n + d.placebo_n
        for method, ratios in f.items():
            pred = ratios * scale
            err = (pred - d.benefit).abs()
            groups.extend(
                (
                    population,
                    endpoint,
                    calibration,
                    method,
                    g,
                    n[g],
                    pred[g],
                    d.benefit[g],
                    err[g],
                )
                for g in f.index
            )
            rows.append(
                (
                    population,
                    endpoint,
                    calibration,
                    method,
                    err.mean(),
                    np.average(err, weights=n),
                    err[2],
                )
            )
    return (
        pd.DataFrame(
            rows,
            columns=[
                "population",
                "endpoint",
                "calibration",
                "method",
                "mae",
                "weighted_mae",
                "two_copy_error",
            ],
        ),
        pd.DataFrame(
            groups,
            columns=[
                "population",
                "endpoint",
                "calibration",
                "method",
                "copies",
                "n",
                "forecast",
                "observed",
                "absolute_error",
            ],
        ),
    )


def interactions(data):
    out = []
    for (trial, endpoint), group in data.groupby(["trial", "endpoint"]):
        d = group.set_index("copies").loc[[0, 1, 2]]
        se = (d.upper - d.lower).to_numpy() / (2 * norm.ppf(0.975))
        raw = d.benefit.to_numpy()
        weights = 1 / se[:2] ** 2
        weights /= weights.sum()
        for other, contrast in [
            ("zero", np.array([-1, 0, 1.0])),
            ("one", np.array([0, -1, 1.0])),
            ("zero_one_inverse_variance", np.r_[-weights, 1.0]),
        ]:
            point = contrast @ raw
            for corr in (-0.25, 0, 0.25):
                covariance = np.outer(se, se) * corr
                np.fill_diagonal(covariance, se**2)
                err = np.sqrt(contrast @ covariance @ contrast)
                out.append(
                    (
                        trial,
                        endpoint,
                        other,
                        corr,
                        point,
                        point - 1.96 * err,
                        point + 1.96 * err,
                        2 * norm.sf(abs(point) / err),
                    )
                )
    return pd.DataFrame(
        out,
        columns=[
            "trial",
            "endpoint",
            "comparison_with_two_copies",
            "assumed_correlation",
            "two_minus_other_benefit",
            "lower",
            "upper",
            "nominal_p",
        ],
    )


def followup():
    # Both genotype counts in the safety population sum to all 289 randomized
    # homozygotes. The spline analysis can also use earlier recorded scores.
    d = pd.read_csv(HERE / "donanemab.csv").query("copies == 2").copy()
    d["randomized_active"] = 143
    d["randomized_placebo"] = 146
    for arm in ("active", "placebo"):
        d[f"unobserved_{arm}"] = 1 - d[f"{arm}_n"] / d[f"randomized_{arm}"]
    # Sensitivity around the fitted subgroup difference. Shift all unobserved
    # endpoint means on active or both arms. Positive shifts signify worse active
    # and better placebo outcomes than assumed by the longitudinal analysis.
    d["active_only_offset_to_zero"] = d.benefit / d.unobserved_active
    d["symmetric_offset_to_zero"] = d.benefit / (
        d.unobserved_active + d.unobserved_placebo
    )
    return d[
        [
            "endpoint",
            "active_n",
            "placebo_n",
            "randomized_active",
            "randomized_placebo",
            "unobserved_active",
            "unobserved_placebo",
            "active_only_offset_to_zero",
            "symmetric_offset_to_zero",
        ]
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    leq = pd.read_csv(HERE / "lecanemab.csv").assign(trial="lecanemab")
    dona = pd.read_csv(HERE / "donanemab.csv").assign(trial="donanemab")
    cohort = pd.concat(
        [
            dona.assign(population="combined"),
            pd.read_csv(HERE / "lower_tau.csv").assign(population="low_medium"),
        ]
    )
    scores, rows = score(cohort)
    for d, n in [
        (scores, "scores.csv"),
        (rows, "predictions.csv"),
        (interactions(pd.concat([leq, dona])), "interactions.csv"),
        (followup(), "followup.csv"),
    ]:
        table(d, n, a.write)
