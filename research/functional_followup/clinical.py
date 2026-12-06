"""Calculate randomized-arm functional results, ascertainment and sensitivity to missing data."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from cohort_input import CONTROL, cohort, extra_endpoints

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "local_risk"))
from calibrate import observed_effect


def transitions(data):
    def state(value, target):
        return np.select(
            [value.isna() | target.isna(), value >= target],
            ["missing", "at_goal"],
            default="below",
        )

    before = state(data.current, data.target)
    after = state(data.final, data.target)
    counts = (
        data.assign(current_state=before, final_state=after)
        .groupby(["arm", "current_state", "final_state"])
        .size()
    )
    return counts.rename("participants").reset_index()


def adjusted_difference(data):
    # Only baseline was measured before randomization in every study.
    x = data.dropna(subset=["baseline", "final"]).copy()
    design = np.column_stack(
        [np.ones(len(x)), x.arm.ne(CONTROL), x.baseline - x.baseline.mean()]
    )
    coefficient = np.linalg.lstsq(design, x.final, rcond=None)[0]
    residual = x.final.to_numpy() - design @ coefficient
    inverse = np.linalg.inv(design.T @ design)
    leverage = np.sum((design @ inverse) * design, axis=1)
    weighted = design * (residual / np.sqrt(1 - leverage))[:, None]
    covariance = inverse @ weighted.T @ weighted @ inverse
    half_width = t.ppf(0.975, len(x) - design.shape[1]) * np.sqrt(covariance[1, 1])
    return dict(
        n=len(x),
        active_minus_control=coefficient[1],
        lower95=coefficient[1] - half_width,
        upper95=coefficient[1] + half_width,
    )


def main():
    data = cohort()
    transitions(data).to_csv(ROOT / "transitions.csv", index=False)
    known = data.final.notna() & data.target.notna()
    success = (data.final >= data.target).where(known)
    endpoints = {"followup_goal": success, **extra_endpoints(data, success)}
    all_rows = []
    differences = []
    for name, endpoint in endpoints.items():
        counts = {}
        for arm, group in data.groupby("arm"):
            measured = endpoint.loc[group.index]
            counts[arm] = (int(measured.sum()), len(group), int(measured.isna().sum()))
            y, n, u = counts[arm]
            all_rows.append(
                dict(
                    endpoint=name,
                    arm=arm,
                    randomized=n,
                    measured=n - u,
                    success=y,
                    unknown=u,
                    documented_risk=y / n,
                    upper_risk=(y + u) / n,
                )
            )
        b, m, v = counts[CONTROL]
        for arm, (a, n, u) in counts.items():
            if arm != CONTROL:
                differences.append(
                    dict(
                        endpoint=name,
                        arm=arm,
                        control=CONTROL,
                        **observed_effect(a, n, b, m),
                        missing_lower=a / n - (b + v) / m,
                        missing_upper=(a + u) / n - b / m,
                    )
                )
    pd.DataFrame(all_rows).to_csv(ROOT / "arm_outcomes.csv", index=False)
    pd.DataFrame(differences).to_csv(ROOT / "clinical_differences.csv", index=False)
    summary = []
    for arm, g in data.groupby("arm"):
        complete = g.dropna(subset=["baseline", "current", "final"])
        group = dict(
            arm=arm,
            n=len(g),
            complete=len(complete),
            mean_baseline=complete.baseline.mean(),
            mean_current=complete.current.mean(),
            mean_final=complete.final.mean(),
            mean_change_from_baseline=(complete.final - complete.baseline).mean(),
            mean_change_after_current=(complete.final - complete.current).mean(),
        )
        summary.append(group)
    (ROOT / "clinical.json").write_text(
        json.dumps(
            {
                "arms": summary,
                "baseline_adjusted_final": adjusted_difference(data),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
