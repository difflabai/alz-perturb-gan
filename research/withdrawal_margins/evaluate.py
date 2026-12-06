"""Audit historical borrowing for a one-sided withdrawal decision."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
Z = norm.isf(0.025)


def measurements(spec):
    if "counts" in spec:
        stop, keep = np.asarray(spec["counts"], dtype=float)
        a, n = stop
        b, m = keep
        if not (0 < a < n and 0 < b < m):
            raise ValueError("The uncorrected log risk ratio requires nonempty cells")
        return np.log((a / n) / (b / m)), np.sqrt(1 / a - 1 / n + 1 / b - 1 / m)
    return spec["estimate"], (spec["upper"] - spec["lower"]) / (2 * Z)


def audit(observed, se, center, ratio, margin):
    # The prior precision divided by the new trial's precision is ratio.
    posterior = (observed + ratio * center) / (1 + ratio)
    post_se = se / np.sqrt(1 + ratio)
    upper = posterior + Z * post_se
    cutoff = margin + ratio * (margin - center) - Z * se * np.sqrt(1 + ratio)
    false_clear = norm.cdf((cutoff - margin) / se)
    calibrated_z = (Z + ratio * (margin - center) / se) / np.sqrt(1 + ratio)
    calibrated_upper = posterior + calibrated_z * post_se
    return dict(
        posterior=posterior,
        upper975=upper,
        clears=upper < margin,
        required_observed_below=cutoff,
        boundary_error=false_clear,
        calibrated_z=calibrated_z,
        calibrated_clears=calibrated_upper < margin,
        calibrated_boundary_error=norm.cdf(-Z),
    )


def main():
    policy = json.loads((ROOT / "design.json").read_text())
    spec = json.loads((ROOT / "observed.json").read_text())
    observations = pd.read_csv(ROOT / "forecasts.csv", float_precision="round_trip")
    observed, se = measurements(spec)
    rows, curves, scores = [], [], []
    for model in observations.itertuples():
        scores.append(
            dict(
                method=model.method,
                forecast=model.center,
                observed=observed,
                absolute_error=abs(model.center - observed),
                negative_log_predictive_density=-norm.logpdf(
                    observed, model.center, np.hypot(se, model.unit)
                ),
            )
        )
    methods = [("new_trial_only", 0.0, 0.0, 0.0)]
    for model in observations.itertuples():
        for cap in policy["precision_caps"]:
            ratio = min(cap, (se / model.unit) ** 2)
            methods.append((model.method, model.center, cap, ratio))
        if model.method == "primary":
            cap = policy["primary_cap"]
            methods.append(
                (
                    "primary_guarded",
                    model.center,
                    cap,
                    min(cap, (se / model.unit) ** 2) if model.eligible else 0.0,
                )
            )
    for displayed in policy["margins"]:
        margin = np.log(displayed) if policy["log_margin"] else displayed
        for method, center, cap, ratio in methods:
            detail = audit(observed, se, center, ratio, margin)
            rows.append(
                dict(
                    method=method,
                    margin=displayed,
                    margin_on_analysis_scale=margin,
                    cap=cap,
                    precision_ratio=ratio,
                    prior_fraction=ratio / (1 + ratio),
                    observed=observed,
                    trial_se=se,
                    center=center,
                    **detail,
                )
            )
            if displayed == policy["primary_margin"]:
                for factor in [0, 0.5, 1, 1.5, 2]:
                    truth = factor * margin
                    curves.append(
                        dict(
                            method=method,
                            cap=cap,
                            true_loss=truth,
                            margin_multiple_on_analysis_scale=factor,
                            nominal_clearance=norm.cdf(
                                (detail["required_observed_below"] - truth) / se
                            ),
                            calibrated_clearance=norm.cdf((margin - truth) / se - Z),
                        )
                    )
    for name, table in [("borrowing", rows), ("operating", curves), ("errors", scores)]:
        pd.DataFrame(table).to_csv(
            ROOT / (name + ".csv"), index=False, float_format="%.12g"
        )
    main_rows = [
        r
        for r in rows
        if r["margin"] == policy["primary_margin"]
        and r["method"] in ("new_trial_only", "primary_guarded")
    ]
    if len(main_rows) != 2:
        raise ValueError("Missing trial or guarded model comparison")
    decision = {
        r["method"]: {key: bool(r[key]) for key in ("clears", "calibrated_clears")}
        for r in main_rows
    }
    (ROOT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")


if __name__ == "__main__":
    main()
