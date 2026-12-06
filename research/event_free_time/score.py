"""Measure observed restricted mean time and score the frozen second-half forecasts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARMS = ("active", "control")
BASELINES = ("all_intervals", "recent_four", "no_events", "weibull")


def integrate(t, survival, step):
    dt = np.diff(t)
    if (
        (dt <= 0).any()
        or (np.diff(survival) > 1e-9).any()
        or not np.isfinite(survival).all()
    ):
        raise ValueError("Invalid time or event-free survival")
    left = dt @ survival[:-1]
    right = dt @ survival[1:]
    return np.array([left if step else (left + right) / 2, right, left])


def main():
    design = json.loads((ROOT / "design.json").read_text())
    early = pd.read_csv(ROOT / "early_curve.csv")
    later = pd.read_csv(ROOT / "later_curve.csv")
    if len(early) != 33 or len(later) != 32:
        raise ValueError("Unexpected landmark count")
    observed = pd.concat([early, later], ignore_index=True)
    days = design["days_per_unit"]
    if not np.allclose(observed.time, np.linspace(0, design["horizon"], 65)):
        raise ValueError("Landmarks do not match protocol")
    areas = []
    for window, section in [
        ("early", observed.iloc[:33]),
        ("later", observed.iloc[32:]),
        ("full", observed),
    ]:
        arm_areas = []
        for arm in ARMS:
            values = days * integrate(
                section.time, section[arm].to_numpy(), design["weekly_steps"]
            )
            arm_areas.append(values)
            areas.append((window, arm, *values))
        active, control = arm_areas
        effect = active[0] - control[0]
        areas.append(
            (
                window,
                "active_minus_control",
                effect,
                active[1] - control[2],
                active[2] - control[1],
            )
        )
        if window == "later":
            later_effect = effect
    pd.DataFrame(
        areas, columns=["window", "arm", "days", "grid_lower_days", "grid_upper_days"]
    ).to_csv(ROOT / "areas.csv", index=False, float_format="%.9f")

    future = observed.iloc[32:]
    rows = []
    forecasts = pd.read_csv(ROOT / "forecasts.csv")
    for method, frame in forecasts.groupby("method"):
        pred = frame.pivot(index="time", columns="arm", values="survival")
        if not np.allclose(pred.index, future.time) or not np.allclose(
            pred.iloc[0], future[list(ARMS)].iloc[0]
        ):
            raise ValueError("Forecast grid or midpoint anchor differs")
        errors = [
            np.abs(future[arm].to_numpy()[1:] - pred[arm].to_numpy()[1:]).mean()
            for arm in ARMS
        ]
        active, control = [
            integrate(pred.index, pred[arm].to_numpy(), False)[0] for arm in ARMS
        ]
        effect = days * (active - control)
        rows.append(
            (method, *errors, np.mean(errors), effect, abs(effect - later_effect))
        )
    metrics = pd.DataFrame(
        rows,
        columns=[
            "method",
            "active_mae",
            "control_mae",
            "mean_arm_mae",
            "predicted_gain_days",
            "gain_error_days",
        ],
    ).set_index("method")
    metrics.to_csv(ROOT / "metrics.csv", float_format="%.9f")
    scores = ["mean_arm_mae", "gain_error_days"]
    best = metrics.loc[list(BASELINES), scores].min()
    decision = {
        v: bool((metrics.loc[v, scores] < best).all())
        for v in ("primary", "challenger")
    }
    (ROOT / "decision.json").write_text(
        json.dumps({"advance_to_independent_trial": decision}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
