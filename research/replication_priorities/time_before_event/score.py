"""Integrate the measured curves and score the frozen forecasts against later follow-up."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARMS = ["active", "control"]
BASELINES = ["all_early", "recent", "zero", "weibull", "historical_observed"]


def areas(curve, days_per_unit):
    s = curve[ARMS].to_numpy()
    if (
        not np.isfinite(s).all()
        or np.any(np.diff(s, axis=0) > 1e-9)
        or np.any((s < 0) | (s > 1))
    ):
        raise ValueError("Invalid survival curve")
    widths = np.diff(curve.index.to_numpy()) * days_per_unit
    if (widths <= 0).any():
        raise ValueError("Unsorted landmarks")
    left, right = widths @ s[:-1], widths @ s[1:]
    active, control = (left + right) / 2
    return {
        "active_days": active,
        "control_days": control,
        "difference_days": active - control,
        "grid_low_days": right[0] - left[1],
        "grid_high_days": left[0] - right[1],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    spec = json.loads((HERE / "design.json").read_text())
    unit = spec["days_per_unit"]
    h = spec["horizon"]
    midpoint = h / 2
    y0, y1, yt = spec["y_axis"]
    early, later, dense = [
        pd.read_csv(HERE / (name + ".csv")).set_index("time")
        for name in ("early", "later", "dense")
    ]
    measured = pd.concat([early, later])
    for curve, n in [(measured, 65), (dense, 257)]:
        if (
            len(curve) != n
            or not np.allclose(curve.index, np.linspace(0, h, n))
            or not (curve.iloc[0][ARMS] == 1).all()
        ):
            raise ValueError("Inconsistent follow-up grid")
    rows = []
    for window, start, end in [
        ("early", 0, midpoint),
        ("later", midpoint, h),
        ("full", 0, h),
    ]:
        a = areas(measured.loc[start:end], unit)
        a["dense_difference_days"] = areas(dense.loc[start:end], unit)[
            "difference_days"
        ]
        a["one_pixel_per_arm_days"] = 2 * yt / (y0 - y1) * (end - start) * unit
        rows.append(dict(window=window, **a))
    observed = measured.loc[midpoint:]
    actual = areas(observed, unit)["difference_days"]
    scores = []
    frozen = pd.read_csv(HERE / "forecasts.csv")
    for method, group in frozen.groupby("method", sort=True):
        forecast = group.pivot(index="time", columns="arm", values="survival")[ARMS]
        if not forecast.index.equals(observed.index) or not np.allclose(
            forecast.iloc[0], observed[ARMS].iloc[0]
        ):
            raise ValueError("Forecast landmarks differ from measured follow-up")
        mae = np.abs((forecast - observed[ARMS]).iloc[1:].to_numpy()).mean() * 100
        gain = areas(forecast, unit)["difference_days"]
        scores.append(
            {
                "method": method,
                "arm_mae_pp": mae,
                "forecast_gain_days": gain,
                "gain_error_days": abs(gain - actual),
            }
        )
    scores = pd.DataFrame(scores).set_index("method")
    cols = ["arm_mae_pp", "gain_error_days"]
    best = scores.loc[BASELINES, cols].min()
    scores["beats_all_baselines"] = (scores[cols] < best - 1e-9).all(axis=1)
    for name, output in [
        ("areas", pd.DataFrame(rows)),
        ("scores", scores.reset_index()),
    ]:
        path = HERE / (name + ".csv")
        content = output.to_csv(index=False, float_format="%.8f")
        if args.write:
            path.write_text(content)
        elif path.read_text() != content:
            raise ValueError(f"{name} differs from the recorded result")


if __name__ == "__main__":
    main()
