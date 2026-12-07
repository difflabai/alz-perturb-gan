"""Estimate uncertainty in restricted mean days from published curves and risk tables."""

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARMS = ["active", "control"]
Z = NormalDist().inv_cdf(0.975)


def read(name):
    return pd.read_csv(HERE / (name + ".csv")).set_index("time")


def landmarks(curve, times):
    if times[0] < curve.index[0] or times[-1] > curve.index[-1]:
        raise ValueError("Requested landmarks extend outside the published curve")
    return np.stack([np.interp(times, curve.index, curve[a]) for a in ARMS], axis=1)


def summarize(t, s, risk, days_per_unit, where):
    """A grouped Kaplan-Meier drop sits at each grid interval's midpoint."""
    if (
        not np.isfinite(s).all()
        or (s <= 0).any()
        or (s > 1).any()
        or (np.diff(s, axis=0) > 1e-9).any()
    ):
        raise ValueError("Expected positive nonincreasing survival")
    width = np.diff(t)[:, None] * days_per_unit
    center = (t[1:] + t[:-1]) / 2
    j = np.searchsorted(risk.index, center)
    if np.any((j == 0) | (j == len(risk))) or np.any(width <= 0):
        raise ValueError("Risk table does not bracket all curve intervals")
    if where == "interpolated":
        n = landmarks(risk, center)
    else:
        n = risk[ARMS].to_numpy()[j - 1 if where == "larger_count" else j]
    # d/n = 1 - S_after/S_before. This gives d/[n(n-d)] without
    # treating the digitized fractional counts as reconstructed individuals.
    green = (s[:-1] / s[1:] - 1) / n
    areas = width * (s[:-1] + s[1:]) / 2
    from_end = np.cumsum(areas[::-1], axis=0)[::-1]
    # Remaining area starts at the survival drop halfway across the interval.
    tail = np.vstack([from_end[1:], np.zeros(2)]) + width * s[1:] / 2
    mean = areas.sum(axis=0)
    se = np.sqrt(np.sum(green * tail**2))
    endpoint_se = np.sqrt(np.sum(green.sum(axis=0) * s[-1] ** 2))
    gain = mean[0] - mean[1]
    endpoint = s[-1, 0] - s[-1, 1]
    return {
        "active_days": mean[0],
        "control_days": mean[1],
        "difference_days": gain,
        "se_days": se,
        "low_days": gain - Z * se,
        "high_days": gain + Z * se,
        "endpoint_difference_pp": endpoint * 100,
        "endpoint_low_pp": (endpoint - Z * endpoint_se) * 100,
        "endpoint_high_pp": (endpoint + Z * endpoint_se) * 100,
    }


def split_later(name, t, s, days_per_unit):
    widths = np.diff(t)[:, None] * days_per_unit
    later = (widths * (s[1:] + s[:-1]) / 2).sum(axis=0)
    remaining = later / s[0]
    advantage = (s[0, 0] - s[0, 1]) * remaining.mean()
    subsequent = s[0].mean() * (remaining[0] - remaining[1])
    gain = later[0] - later[1]
    if abs(advantage + subsequent - gain) > 1e-8:
        raise ArithmeticError("Components do not reproduce the later difference")
    return {
        "method": name,
        "active_midpoint_probability": s[0, 0],
        "control_midpoint_probability": s[0, 1],
        "active_remaining_days": remaining[0],
        "control_remaining_days": remaining[1],
        "midpoint_component_days": advantage,
        "subsequent_component_days": subsequent,
        "later_gain_days": gain,
    }


def audit_counts(t, survival, counts, unit):
    """At-risk retention cannot exceed the KM survival ratio in a closed cohort."""
    at_labels = np.column_stack([np.interp(counts.index, t, s) for s in survival.T])
    rows = []
    alternatives = []
    for col, arm in enumerate(ARMS):
        reported = counts[arm].to_numpy()
        maximum = reported[:-1] * at_labels[1:, col] / at_labels[:-1, col]
        for j, (start, stop) in enumerate(
            zip(counts.index[:-1], counts.index[1:], strict=True)
        ):
            excess = reported[j + 1] - maximum[j]
            rows.append(
                {
                    "arm": arm,
                    "start": start,
                    "stop": stop,
                    "reported_end": reported[j + 1],
                    "maximum_end_from_trace": maximum[j],
                    "excess_people": excess,
                }
            )
            if excess <= 1:
                continue
            # Recalculate with either interior count interpolated from its two
            # neighbors to disclose the impact of the incompatible readings.
            for i in (j, j + 1):
                if 0 < i < len(reported) - 1:
                    keep = np.arange(len(reported)) != i
                    amended = counts.astype(float).copy()
                    amended.loc[counts.index[i], arm] = np.interp(
                        counts.index[i], counts.index[keep], reported[keep]
                    )
                    alternatives.append(
                        {
                            "arm": arm,
                            "omitted_time": counts.index[i],
                            **summarize(t, survival, amended, unit, "interpolated"),
                        }
                    )
    return pd.DataFrame(rows), alternatives


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    spec = json.loads((HERE / "design.json").read_text())
    unit = spec["days_per_unit"]
    risk = read("at_risk")
    if (
        (risk[ARMS] <= 0).any().any()
        or (risk[ARMS].diff().dropna() > 0).any().any()
        or not risk.index.is_monotonic_increasing
        or not risk.index.is_unique
    ):
        raise ValueError("Invalid risk table")
    horizon = min(spec["horizon"], risk.index[-1])
    mid = spec["horizon"] / 2
    if not risk.index[0] == 0 < mid < horizon:
        raise ValueError("Risk table does not cover the forecast cutoff")
    precision = []
    components = []
    conditional = []
    audits = []
    for label, curve in [
        ("dense", read("dense")),
        ("coarse", pd.concat([read("early"), read("later")])),
    ]:
        t = np.unique(
            np.r_[
                curve.index[curve.index <= horizon],
                risk.index[risk.index <= horizon],
                mid,
                horizon,
            ]
        )
        s = landmarks(curve, t)
        after = t >= mid
        for counts in ["interpolated", "larger_count", "smaller_count"]:
            precision.append(
                {
                    "grid": label,
                    "risk_counts": counts,
                    "horizon": horizon,
                    **summarize(t, s, risk, unit, counts),
                }
            )
            conditional.append(
                {
                    "grid": label,
                    "risk_counts": counts,
                    "midpoint": mid,
                    "horizon": horizon,
                    **summarize(t[after], s[after] / s[after][0], risk, unit, counts),
                }
            )
        if label == "dense":
            components.append(split_later("observed", t[after], s[after], unit))
            audit, alternatives = audit_counts(t, s, risk, unit)
            audits.append(("risk_audit", audit))
            if alternatives:
                audits.append(("risk_sensitivity", pd.DataFrame(alternatives)))
    predictions = pd.read_csv(HERE / "forecasts.csv")
    for method, group in predictions.groupby("method", sort=True):
        curve = group.pivot(index="time", columns="arm", values="survival")
        t = np.unique(
            np.r_[
                curve.index[(curve.index >= mid) & (curve.index <= horizon)],
                mid,
                horizon,
            ]
        )
        components.append(split_later(method, t, landmarks(curve, t), unit))
    components = pd.DataFrame(components)
    components["subsequent_error_days"] = (
        components.subsequent_component_days
        - components.subsequent_component_days.iloc[0]
    )
    components["later_gain_error_days"] = (
        components.later_gain_days - components.later_gain_days.iloc[0]
    )
    precision = pd.DataFrame(precision)
    cautious = precision.loc[precision.risk_counts == "smaller_count"]
    pixel = (
        2
        * spec["y_axis"][2]
        / abs(spec["y_axis"][0] - spec["y_axis"][1])
        * horizon
        * unit
    )
    envelope_low = cautious.low_days.min() - pixel
    envelope_high = cautious.high_days.max() + pixel
    benchmarks = []
    for threshold in (0, 7, 30, 60):
        assessment = (
            "above"
            if envelope_low > threshold
            else "below"
            if envelope_high < threshold
            else "overlaps"
        )
        benchmarks.append(
            {
                "benchmark_days": threshold,
                "reading_and_sampling_low_days": envelope_low,
                "reading_and_sampling_high_days": envelope_high,
                "assessment": assessment,
            }
        )
    for name, frame in [
        ("precision", precision),
        ("midpoint_survivors", pd.DataFrame(conditional)),
        ("later_components", components),
        ("day_benchmarks", pd.DataFrame(benchmarks)),
        *audits,
    ]:
        path = HERE / (name + ".csv")
        result = frame.to_csv(index=False, float_format="%.8f")
        if args.write:
            path.write_text(result)
        elif result != path.read_text():
            raise ValueError(f"{name} differs from published analysis")


if __name__ == "__main__":
    main()
